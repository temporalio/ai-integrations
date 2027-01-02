package googleadk_test

import (
	"context"
	"encoding/json"
	"errors"
	"iter"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/a2aproject/a2a-go/v2/a2a"
	"github.com/a2aproject/a2a-go/v2/a2asrv"
	"github.com/nexus-rpc/sdk-go/nexus"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go.temporal.io/sdk/activity"
	"go.temporal.io/sdk/converter"
	"go.temporal.io/sdk/temporal"
	"go.temporal.io/sdk/testsuite"
	"go.temporal.io/sdk/workflow"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	remoteagent "google.golang.org/adk/v2/agent/remoteagent/v2"
	"google.golang.org/adk/v2/agent/workflowagents/sequentialagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/plugin"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
	"google.golang.org/adk/v2/tool/functiontool"

	"go.temporal.io/googleadk"
)

// toolSpec describes an in-workflow function tool the agent advertises to the
// model. Its handler runs in-workflow (on the deterministic Temporal dispatcher)
// and returns a constant result; a test can assert its effect via the returned
// events or a package-level flag.
type toolSpec struct {
	Name        string
	Description string
}

// subAgentSpec describes a child agent in a SubAgents tree.
type subAgentSpec struct {
	Name        string
	Description string
	ModelName   string
	// RemoteCardURL, when set, makes the child ADK's remote A2A agent, with its
	// agent card at this URL, instead of an LLM agent. It uses the plugin's
	// card and client providers.
	RemoteCardURL string
	// WorkflowSideA2A makes that remote agent use ADK's own providers instead,
	// which fetch the card and send messages from Workflow code.
	WorkflowSideA2A bool
	// AsTool gives that remote agent to the root as a tool, wrapped with
	// agenttool, instead of as a sub-agent.
	AsTool bool
}

// remoteSubAgent is a remote A2A sub-agent named "remote" with its card at url.
func remoteSubAgent(url string) subAgentSpec {
	return subAgentSpec{Name: "remote", Description: "remote A2A agent", RemoteCardURL: url}
}

// transferToRemoteModel is a root model that transfers to the "remote" agent.
func transferToRemoteModel() googleadk.ModelFactory {
	return scriptedModelFactory(
		googleadk.FunctionCallResponse("c1", "transfer_to_agent", map[string]any{"agent_name": "remote"}),
	)
}

// a2aServer configures startA2AServer.
type a2aServer struct {
	// Reply answers each message by yielding events or an error.
	Reply func(ec *a2asrv.ExecutorContext, yield func(a2a.Event, error) bool)
	// Token, when set, makes the server answer A2A calls that lack
	// "Authorization: Bearer <Token>" with HTTP 401. The card stays public.
	Token string
	// StreamErrorAfter, when positive, ends every stream with an error after
	// that many events.
	StreamErrorAfter int
	// REST makes the card name the REST transport instead of JSON-RPC.
	REST bool
	// Path is the path of the A2A interface the card names; "/" by default.
	Path string
	// Front, when set, sees every A2A request first and answers it itself
	// when it returns true. The card is not passed to it.
	Front func(w http.ResponseWriter, r *http.Request) bool
	// AlsoRESTPath, when set, makes the card also name a REST interface at
	// that path, after the first one.
	AlsoRESTPath string
	// CardFile returns a trusted local card file as the source. ADK
	// validates all interface URLs in network-fetched cards before client
	// construction; a local card lets transport-fallback tests reach it.
	CardFile bool
}

// streamErrorHandler ends every stream with an error after its first n events.
type streamErrorHandler struct {
	a2asrv.RequestHandler
	n int
}

func (h streamErrorHandler) SendStreamingMessage(ctx context.Context, req *a2a.SendMessageRequest) iter.Seq2[a2a.Event, error] {
	return func(yield func(a2a.Event, error) bool) {
		sent := 0
		for ev, err := range h.RequestHandler.SendStreamingMessage(ctx, req) {
			if !yield(ev, err) || err != nil {
				return
			}
			if sent++; sent == h.n {
				yield(nil, errors.New("stream broke"))
				return
			}
		}
	}
}

// a2aReply answers every message with ev and err.
func a2aReply(ev a2a.Event, err error) func(*a2asrv.ExecutorContext, func(a2a.Event, error) bool) {
	return func(_ *a2asrv.ExecutorContext, yield func(a2a.Event, error) bool) { yield(ev, err) }
}

// startA2AServer starts an in-process A2A server and returns its card source
// (the server URL, or a local file with CardFile) and request count.
func startA2AServer(t *testing.T, cfg a2aServer) (string, *atomic.Int32) {
	t.Helper()
	var requests atomic.Int32
	mux := http.NewServeMux()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests.Add(1)
		if cfg.Token != "" && r.URL.Path != a2asrv.WellKnownAgentCardPath && r.Header.Get("Authorization") != "Bearer "+cfg.Token {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		if cfg.Front != nil && r.URL.Path != a2asrv.WellKnownAgentCardPath && cfg.Front(w, r) {
			return
		}
		mux.ServeHTTP(w, r)
	}))
	t.Cleanup(srv.Close)
	path, binding := cfg.Path, a2a.TransportProtocolJSONRPC
	if path == "" {
		path = "/"
	}
	if cfg.REST {
		binding = a2a.TransportProtocolHTTPJSON
	}
	card := &a2a.AgentCard{
		Name: "remote", Description: "Answers questions.", Version: "1.0.0",
		SupportedInterfaces: []*a2a.AgentInterface{{
			URL: srv.URL + path, ProtocolBinding: binding, ProtocolVersion: a2a.Version,
		}},
		DefaultInputModes: []string{"text/plain"}, DefaultOutputModes: []string{"text/plain"},
		Capabilities: a2a.AgentCapabilities{Streaming: true},
	}
	if cfg.AlsoRESTPath != "" {
		card.SupportedInterfaces = append(card.SupportedInterfaces, &a2a.AgentInterface{
			URL: srv.URL + cfg.AlsoRESTPath, ProtocolBinding: a2a.TransportProtocolHTTPJSON, ProtocolVersion: a2a.Version,
		})
	}
	executor := a2asrv.AgentExecutorFunc(func(_ context.Context, ec *a2asrv.ExecutorContext) iter.Seq2[a2a.Event, error] {
		return func(yield func(a2a.Event, error) bool) { cfg.Reply(ec, yield) }
	})
	mux.Handle(a2asrv.WellKnownAgentCardPath, a2asrv.NewStaticAgentCardHandler(card))
	handler := a2asrv.NewHandler(executor)
	if cfg.StreamErrorAfter > 0 {
		handler = streamErrorHandler{RequestHandler: handler, n: cfg.StreamErrorAfter}
	}
	if cfg.REST {
		mux.Handle("/", a2asrv.NewRESTHandler(handler))
	} else {
		mux.Handle("/", a2asrv.NewJSONRPCHandler(handler))
	}
	if cfg.CardFile {
		data, err := json.Marshal(card)
		require.NoError(t, err)
		source := filepath.Join(t.TempDir(), "agent-card.json")
		require.NoError(t, os.WriteFile(source, data, 0600))
		return source, &requests
	}
	return srv.URL, &requests
}

// runInput is the serializable input to agentRunWorkflow.
type runInput struct {
	ModelName        string
	UserMessage      string
	Tools            []toolSpec
	SubAgents        []subAgentSpec
	MCPToolset       string
	Sequential       bool
	StreamingTopic   string
	PerModelTimeouts map[string]time.Duration
	UseCustomSummary bool
	// SSE runs ADK in streaming mode without a model streaming topic: model
	// calls still return one response, and a remote A2A agent streams. Without
	// it, the run uses agent.StreamingModeNone, the only mode in which ADK
	// does not stream to a remote A2A agent.
	SSE bool
	// SequentialRoot makes the root a sequential agent of the sub-agents
	// instead of an LLM agent.
	SequentialRoot bool
	// RunnerPlugin adds googleadk.NewRunnerPlugin to the runner.
	RunnerPlugin bool
	// RequestModel, when set, installs a BeforeModelCallback on the root agent
	// that sets LLMRequest.Model to it.
	RequestModel *string
	// CallToolFromCallback, when set, installs a BeforeModelCallback on the
	// root agent that answers instead of the model: it calls this tool, then
	// ends the turn.
	CallToolFromCallback string
	// KeepRunError makes the workflow return the events it got before an error
	// from runner.Run, with that error in runResult.RunError, instead of
	// failing with it.
	KeepRunError bool
}

// runResult is the serializable output of agentRunWorkflow.
type runResult struct {
	Texts                []string
	FunctionCalls        []string
	ToolResponses        []string
	ToolResponsePayloads map[string]map[string]any
	Authors              []string
	// Errors holds the error messages of the run's events.
	Errors []string
	// ErrorCodes holds the error codes of the run's events.
	ErrorCodes []string
	// RunError is the error runner.Run returned, with runInput.KeepRunError.
	RunError *runError
	// StateFlag carries a session-state value a test workflow read back after the
	// run (used by the in-workflow state-mutation regression test). Empty when
	// unused.
	StateFlag string
}

// runError describes an error runner.Run returned. Type and NonRetryable are
// those of the Temporal ApplicationError in its chain, if it has one.
type runError struct {
	Message      string
	Type         string
	NonRetryable bool
}

// summaryFnCalled is flipped by the custom summary function installed when
// runInput.UseCustomSummary is set (via googleadk.WithModelSummary), so a test
// can prove the function ran on the dispatch path rather than merely being
// stored on the model.
var summaryFnCalled atomic.Bool

// inWorkflowToolRan is flipped by a pure-compute in-workflow function tool,
// proving its handler ran inside the workflow coroutine rather than in an
// Activity.
var inWorkflowToolRan atomic.Bool

// agentBuild is the fully-built input to runAgent: a real ADK agent tree plus the
// model options and context options used to drive it.
type agentBuild struct {
	ctxOpts        []googleadk.ContextOption
	modelName      string
	modelOpts      []googleadk.ModelOption
	model          model.LLM
	outputSchema   *genai.Schema
	modelConfig    *genai.GenerateContentConfig
	runConfig      agent.RunConfig
	streamingTopic string
	sse            bool
	sequentialRoot bool
	runnerPlugin   bool
	userMessage    string
	tools          []tool.Tool
	toolsets       []tool.Toolset
	subAgents      []agent.Agent
	requestModel   *string
	callTool       string
	keepRunError   bool
	// sessionService overrides the default in-memory session service. Tests that
	// need to inspect session state/events after the run (state mutation,
	// continue-as-new) supply their own and read it back via ExportSession.
	sessionService session.Service
	// appName/userID/sessionID override the default run identity so a caller can
	// look the session up afterward. Defaults are used when empty.
	appName   string
	userID    string
	sessionID string
}

// runAgent builds a real ADK llmagent + runner using a durable model and the
// bridged context, then drives runner.Run — the native ADK
// entry point — entirely inside the workflow. Model calls are dispatched to the
// InvokeModel Activity; ordinary function tools run in-workflow; ActivityAsTool
// and MCP tools dispatch their own Activities.
func runAgent(ctx workflow.Context, b agentBuild) (runResult, error) {
	var beforeModel []llmagent.BeforeModelCallback
	if b.requestModel != nil {
		beforeModel = append(beforeModel, func(_ agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
			req.Model = *b.requestModel
			return nil, nil
		})
	}
	if b.callTool != "" {
		beforeModel = append(beforeModel, func(_ agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
			for _, p := range req.Contents[len(req.Contents)-1].Parts {
				if p.FunctionResponse != nil {
					return googleadk.TextResponse("done"), nil
				}
			}
			return googleadk.FunctionCallResponse("c1", b.callTool, map[string]any{"request": "hello"}), nil
		})
	}
	var root agent.Agent
	var err error
	if b.sequentialRoot {
		root, err = sequentialagent.New(sequentialagent.Config{
			AgentConfig: agent.Config{Name: "assistant", Description: "root sequence", SubAgents: b.subAgents},
		})
	} else {
		llm := b.model
		if llm == nil {
			llm = googleadk.NewModelWithCapabilities(b.modelName, b.modelOpts...)
		}
		root, err = llmagent.New(llmagent.Config{
			Name:                  "assistant",
			Description:           "root assistant",
			Model:                 llm,
			Instruction:           "be helpful",
			OutputSchema:          b.outputSchema,
			GenerateContentConfig: b.modelConfig,
			Tools:                 b.tools,
			Toolsets:              b.toolsets,
			SubAgents:             b.subAgents,
			BeforeModelCallbacks:  beforeModel,
		})
	}
	if err != nil {
		return runResult{}, err
	}

	svc := b.sessionService
	if svc == nil {
		svc = session.InMemoryService()
	}
	appName := b.appName
	if appName == "" {
		appName = "test-app"
	}
	userID := b.userID
	if userID == "" {
		userID = "user-1"
	}
	sessionID := b.sessionID
	if sessionID == "" {
		sessionID = "session-1"
	}
	var plugins []*plugin.Plugin
	if b.runnerPlugin {
		p, perr := googleadk.NewRunnerPlugin(root)
		if perr != nil {
			return runResult{}, perr
		}
		plugins = append(plugins, p)
	}
	r, err := runner.New(runner.Config{
		AppName:           appName,
		Agent:             root,
		SessionService:    svc,
		AutoCreateSession: true,
		PluginConfig:      runner.PluginConfig{Plugins: plugins},
	})
	if err != nil {
		return runResult{}, err
	}

	runCfg := b.runConfig
	runCfg.StreamingMode = agent.StreamingModeNone
	if b.sse {
		runCfg.StreamingMode = agent.StreamingModeSSE
	}
	if b.streamingTopic != "" {
		runCfg.StreamingMode = agent.StreamingModeSSE
		// Streaming to external consumers requires the workflow-side stream server
		// so the InvokeModel Activity's published chunks have somewhere to land.
		if err := googleadk.StreamServer(ctx); err != nil {
			return runResult{}, err
		}
	}

	adkCtx := googleadk.NewContext(ctx, b.ctxOpts...)
	msg := genai.NewContentFromText(b.userMessage, genai.RoleUser)

	var res runResult
	for ev, rerr := range r.Run(adkCtx, userID, sessionID, msg, runCfg) {
		if rerr != nil {
			if !b.keepRunError {
				return res, rerr
			}
			res.RunError = &runError{Message: rerr.Error()}
			var appErr *temporal.ApplicationError
			if errors.As(rerr, &appErr) {
				res.RunError.Type, res.RunError.NonRetryable = appErr.Type(), appErr.NonRetryable()
			}
			return res, nil
		}
		collectEvent(&res, ev)
	}
	return res, nil
}

// collectEvent folds one ADK event into the serializable runResult.
func collectEvent(res *runResult, ev *session.Event) {
	if ev == nil {
		return
	}
	res.Authors = append(res.Authors, ev.Author)
	if ev.ErrorMessage != "" {
		res.Errors = append(res.Errors, ev.ErrorMessage)
	}
	if ev.ErrorCode != "" {
		res.ErrorCodes = append(res.ErrorCodes, ev.ErrorCode)
	}
	if ev.Content == nil {
		return
	}
	for _, p := range ev.Content.Parts {
		if p == nil {
			continue
		}
		if p.Text != "" {
			res.Texts = append(res.Texts, p.Text)
		}
		if p.FunctionCall != nil {
			res.FunctionCalls = append(res.FunctionCalls, p.FunctionCall.Name)
		}
		if p.FunctionResponse != nil {
			res.ToolResponses = append(res.ToolResponses, p.FunctionResponse.Name)
			if res.ToolResponsePayloads == nil {
				res.ToolResponsePayloads = make(map[string]map[string]any)
			}
			res.ToolResponsePayloads[p.FunctionResponse.Name] = p.FunctionResponse.Response
		}
	}
}

// agentRunWorkflow assembles an agentBuild from a serializable runInput and runs
// it. Tools are REAL in-workflow function tools whose no-op handlers run on the
// deterministic dispatcher; sub-agents each get their own NewModel; the MCP
// toolset (if any) is wired through NewMCPToolset.
func agentRunWorkflow(ctx workflow.Context, in runInput) (runResult, error) {
	var modelOpts []googleadk.ModelOption
	if in.StreamingTopic != "" {
		modelOpts = append(modelOpts, googleadk.WithStreaming(in.StreamingTopic, 0))
	}
	if in.UseCustomSummary {
		modelOpts = append(modelOpts, googleadk.WithModelSummary(func(*model.LLMRequest) string {
			summaryFnCalled.Store(true)
			return "custom-summary"
		}))
	}
	if d, ok := in.PerModelTimeouts[in.ModelName]; ok {
		modelOpts = append(modelOpts, googleadk.WithModelActivityOptions(workflow.ActivityOptions{
			StartToCloseTimeout: d,
		}))
	}

	var tools []tool.Tool
	for _, ts := range in.Tools {
		t, terr := noopTool(ts.Name, ts.Description)
		if terr != nil {
			return runResult{}, terr
		}
		tools = append(tools, t)
	}

	var toolsets []tool.Toolset
	if in.MCPToolset != "" {
		toolsets = append(toolsets, googleadk.NewMCPToolset(googleadk.MCPToolsetOptions{Name: in.MCPToolset}))
	}

	var subAgents []agent.Agent
	for _, sa := range in.SubAgents {
		if sa.RemoteCardURL != "" {
			cfg := remoteagent.A2AConfig{
				Name:              sa.Name,
				Description:       sa.Description,
				AgentCardProvider: googleadk.NewA2AAgentCardProvider(sa.RemoteCardURL, workflow.ActivityOptions{}),
				ClientProvider:    googleadk.NewA2AClientProvider(workflow.ActivityOptions{}),
			}
			if sa.WorkflowSideA2A {
				cfg.AgentCardProvider = remoteagent.NewAgentCardProvider(sa.RemoteCardURL)
				cfg.ClientProvider = nil
			}
			remote, rerr := remoteagent.NewA2A(cfg)
			if rerr != nil {
				return runResult{}, rerr
			}
			if sa.AsTool {
				tools = append(tools, agenttool.New(remote, nil))
			} else {
				subAgents = append(subAgents, remote)
			}
			continue
		}
		child, cerr := llmagent.New(llmagent.Config{
			Name:        sa.Name,
			Description: sa.Description,
			Model:       googleadk.NewModelWithCapabilities(sa.ModelName),
			Instruction: "child agent",
		})
		if cerr != nil {
			return runResult{}, cerr
		}
		subAgents = append(subAgents, child)
	}

	var ctxOpts []googleadk.ContextOption
	if in.Sequential {
		ctxOpts = append(ctxOpts, googleadk.WithSequentialToolFanout())
	}

	return runAgent(ctx, agentBuild{
		ctxOpts:        ctxOpts,
		modelName:      in.ModelName,
		modelOpts:      modelOpts,
		streamingTopic: in.StreamingTopic,
		sse:            in.SSE,
		sequentialRoot: in.SequentialRoot,
		runnerPlugin:   in.RunnerPlugin,
		userMessage:    in.UserMessage,
		tools:          tools,
		toolsets:       toolsets,
		subAgents:      subAgents,
		requestModel:   in.RequestModel,
		callTool:       in.CallToolFromCallback,
		keepRunError:   in.KeepRunError,
	})
}

// ----------------------------------------------------------------------------
// Test helpers.
// ----------------------------------------------------------------------------

// runNatively runs root with ADK's runner and no Temporal, and returns its
// events, folded as runAgent folds them, and the error runner.Run returned.
// Where an outcome depends on the ADK release, a test compares the workflow
// run with this one instead of naming releases.
func runNatively(t *testing.T, root agent.Agent, userMessage string) (runResult, error) {
	t.Helper()
	r, err := runner.New(runner.Config{
		AppName:           "test-app",
		Agent:             root,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
	})
	require.NoError(t, err)
	var res runResult
	msg := genai.NewContentFromText(userMessage, genai.RoleUser)
	for ev, rerr := range r.Run(t.Context(), "user-1", "session-1", msg, agent.RunConfig{StreamingMode: agent.StreamingModeNone}) {
		if rerr != nil {
			return res, rerr
		}
		collectEvent(&res, ev)
	}
	return res, nil
}

// nativeAssistant is the root agent runAgent builds, on a model that runs in
// the test process instead of the InvokeModel Activity.
func nativeAssistant(t *testing.T, llm model.LLM) agent.Agent {
	t.Helper()
	root, err := llmagent.New(llmagent.Config{
		Name:        "assistant",
		Description: "root assistant",
		Model:       llm,
		Instruction: "be helpful",
	})
	require.NoError(t, err)
	return root
}

// remoteCallErrorIsReturned reports how this ADK release ends a remote A2A
// call the remote agent refuses, without Temporal: true when runner.Run
// returns the error, as from ADK v2.8.0, and false when the run yields an
// error event instead, as with ADK v2.6.0 to v2.7.1.
func remoteCallErrorIsReturned(t *testing.T) bool {
	t.Helper()
	url, _ := startA2AServer(t, a2aServer{Reply: a2aReply(nil, a2a.ErrInvalidParams)})
	remote, err := remoteagent.NewA2A(remoteagent.A2AConfig{
		Name:              "remote",
		AgentCardProvider: remoteagent.NewAgentCardProvider(url),
	})
	require.NoError(t, err)
	res, err := runNatively(t, remote, "hello")
	if err != nil {
		require.Empty(t, res.Errors, "ADK returned the error and also yielded an error event")
		return true
	}
	require.Len(t, res.Errors, 1, "ADK neither returned the error nor yielded an error event")
	return false
}

// requireRemoteCallError checks that the error of a failed remote A2A call
// reached the workflow as this ADK release delivers it. With returned (see
// remoteCallErrorIsReturned), runner.Run returned it, as a non-retryable
// A2AError. Otherwise one error event carries it.
func requireRemoteCallError(t *testing.T, res runResult, returned bool, want string) {
	t.Helper()
	if !returned {
		require.Nil(t, res.RunError, "ADK turns the failed call into an error event")
		require.Len(t, res.Errors, 1, "ADK turns the failed call into an error event")
		assert.Contains(t, res.Errors[0], want)
		return
	}
	require.Empty(t, res.Errors, "ADK returns the failed call's error from the run")
	require.NotNil(t, res.RunError, "ADK returns the failed call's error from the run")
	assert.Contains(t, res.RunError.Message, want)
	assert.Equal(t, googleadk.ErrorTypeA2A, res.RunError.Type)
	assert.True(t, res.RunError.NonRetryable, "the error must be non-retryable; got %s", res.RunError.Message)
}

// warnLog keeps the messages of the warnings logged to it.
type warnLog struct {
	mu    sync.Mutex
	warns []string
}

func (*warnLog) Debug(string, ...any) {}
func (*warnLog) Info(string, ...any)  {}
func (*warnLog) Error(string, ...any) {}

func (l *warnLog) Warn(msg string, _ ...any) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.warns = append(l.warns, msg)
}

// count returns how many of the warnings start with prefix.
func (l *warnLog) count(prefix string) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	n := 0
	for _, w := range l.warns {
		if strings.HasPrefix(w, prefix) {
			n++
		}
	}
	return n
}

// noopTool builds a real in-workflow function tool whose handler is a no-op. The
// agent advertises it to the model; its Run executes in-workflow.
func noopTool(name, description string) (tool.Tool, error) {
	return functiontool.New[map[string]any, map[string]any](
		functiontool.Config{Name: name, Description: description},
		func(agent.Context, map[string]any) (map[string]any, error) { return map[string]any{}, nil },
	)
}

// funcTool builds a real in-workflow function tool with the given handler.
func funcTool(name string, handler func(agent.Context, map[string]any) (map[string]any, error)) (tool.Tool, error) {
	return functiontool.New[map[string]any, map[string]any](
		functiontool.Config{Name: name, Description: name + " tool"},
		handler,
	)
}

// testRegistry adapts a TestWorkflowEnvironment to worker.Registry so the real
// Activities.Register path (the exported worker-wiring helper) is exercised by
// the tests. The Nexus method is unused here.
type testRegistry struct {
	*testsuite.TestWorkflowEnvironment
}

func (testRegistry) RegisterNexusService(*nexus.Service) {}

// activityCounter records how many times each Activity type is scheduled, so
// tests can assert exact per-Activity counts (the side-effects criterion).
type activityCounter struct {
	mu     sync.Mutex
	counts map[string]int
}

func newActivityCounter() *activityCounter {
	return &activityCounter{counts: map[string]int{}}
}

func (c *activityCounter) record(name string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.counts[name]++
}

func (c *activityCounter) get(name string) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.counts[name]
}

// wireActivities registers the plugin Activities (via the real Register path)
// onto env and installs an activity-start counter.
func wireActivities(t *testing.T, env *testsuite.TestWorkflowEnvironment, cfg googleadk.Config) *activityCounter {
	t.Helper()
	acts, err := googleadk.NewActivities(cfg)
	require.NoError(t, err)
	acts.Register(testRegistry{env})

	counter := newActivityCounter()
	env.SetOnActivityStartedListener(func(info *activity.Info, _ context.Context, _ converter.EncodedValues) {
		counter.record(info.ActivityType.Name)
	})
	return counter
}

// newEnv builds a test workflow environment with agentRunWorkflow registered and
// the plugin Activities wired from cfg.
func newEnv(t *testing.T, s *testsuite.WorkflowTestSuite, cfg googleadk.Config) (*testsuite.TestWorkflowEnvironment, *activityCounter) {
	t.Helper()
	env := s.NewTestWorkflowEnvironment()
	env.RegisterWorkflow(agentRunWorkflow)
	counter := wireActivities(t, env, cfg)
	return env, counter
}

// scriptedModelFactory returns a ModelFactory that yields a single shared
// FakeModel replaying the given scripted responses. Sharing one instance across
// Activity invocations lets the scripted sequence advance turn by turn (turn 1
// returns the first response, turn 2 the second, ...).
func scriptedModelFactory(responses ...*model.LLMResponse) googleadk.ModelFactory {
	fm := googleadk.NewFakeModelWithCapabilities("fake-model", responses...)
	return func(context.Context, string) (model.LLM, error) {
		return fm, nil
	}
}

// recordingTool builds a real in-workflow function tool whose handler records
// the args it was called with and returns the supplied result.
func recordingTool(t *testing.T, name string, result map[string]any, onCall func(map[string]any)) tool.Tool {
	t.Helper()
	ft, err := funcTool(name, func(_ agent.Context, args map[string]any) (map[string]any, error) {
		if onCall != nil {
			onCall(args)
		}
		return result, nil
	})
	require.NoError(t, err)
	return ft
}
