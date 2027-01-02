package googleadk_test

import (
	"context"
	"encoding/json"
	"net/http"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go.temporal.io/sdk/activity"
	"go.temporal.io/sdk/converter"
	"go.temporal.io/sdk/temporal"
	"go.temporal.io/sdk/testsuite"
	"go.temporal.io/sdk/workflow"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/genai"

	"go.temporal.io/googleadk"
)

// TestSingleAgentRoutesModelToActivity is the cardinal end-to-end test: a real
// llmagent + runner is driven through the plugin inside a workflow environment
// (no env-var gate), and the single LLM turn is serviced by the InvokeModel
// Activity rather than an in-workflow model call.
func TestSingleAgentRoutesModelToActivity(t *testing.T) {
	var s testsuite.WorkflowTestSuite
	env, counter := newEnv(t, &s, googleadk.Config{
		Models: map[string]googleadk.ModelFactory{
			"fake-model": scriptedModelFactory(googleadk.TextResponse("hello from the worker")),
		},
	})

	env.ExecuteWorkflow(agentRunWorkflow, runInput{
		ModelName:   "fake-model",
		UserMessage: "hi",
	})

	require.True(t, env.IsWorkflowCompleted())
	require.NoError(t, env.GetWorkflowError())

	var res runResult
	require.NoError(t, env.GetWorkflowResult(&res))
	assert.Contains(t, res.Texts, "hello from the worker")
	// Exactly one model turn => exactly one InvokeModel Activity.
	assert.Equal(t, 1, counter.get(googleadk.InvokeModelActivityName))
}

func TestRunnerContextCacheRejected(t *testing.T) {
	if !googleadk.ADKAtLeast(t, "v2.9.0") {
		t.Skip("runner context caching requires ADK v2.9.0")
	}
	for _, tc := range []struct {
		name string
		mode agent.StreamingMode
		opts []googleadk.ModelOption
	}{
		{name: "nonstreaming", mode: agent.StreamingModeNone},
		{name: "streaming", mode: agent.StreamingModeSSE, opts: []googleadk.ModelOption{googleadk.WithStreaming("model", 0)}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			root, err := llmagent.New(llmagent.Config{
				Name:  "assistant",
				Model: googleadk.NewModelWithCapabilities("fake-model", tc.opts...),
			})
			require.NoError(t, err)
			cfg := runner.Config{
				AppName:           "test-app",
				Agent:             root,
				SessionService:    session.InMemoryService(),
				AutoCreateSession: true,
			}
			// Set &model.ContextCacheConfig{} without a dependency on the v2.9 type.
			field := reflect.ValueOf(&cfg).Elem().FieldByName("ContextCache")
			require.True(t, field.IsValid())
			field.Set(reflect.New(field.Type().Elem()))
			r, err := runner.New(cfg)
			require.NoError(t, err)

			var s testsuite.WorkflowTestSuite
			env, counter := newEnv(t, &s, googleadk.Config{})
			env.ExecuteWorkflow(func(ctx workflow.Context) error {
				msg := genai.NewContentFromText("hello", genai.RoleUser)
				for _, err := range r.Run(googleadk.NewContext(ctx), "user", "session", msg, agent.RunConfig{StreamingMode: tc.mode}) {
					if err != nil {
						return err
					}
				}
				return nil
			})
			requireNonRetryableModelError(t, env.GetWorkflowError(), "leave runner.Config.ContextCache unset")
			assert.Zero(t, counter.get(googleadk.InvokeModelActivityName))
		})
	}
}

func TestInvokeModelRejectsContextCache(t *testing.T) {
	if !googleadk.ADKAtLeast(t, "v2.9.0") {
		t.Skip("runner context caching requires ADK v2.9.0")
	}
	acts, err := googleadk.NewActivities(googleadk.Config{})
	require.NoError(t, err)
	var s testsuite.WorkflowTestSuite
	env := s.NewTestActivityEnvironment()
	env.RegisterActivityWithOptions(acts.InvokeModel, activity.RegisterOptions{Name: googleadk.InvokeModelActivityName})
	_, err = env.ExecuteActivity(googleadk.InvokeModelActivityName, map[string]any{
		"WithCapabilities": true,
		"Request":          map[string]any{"Model": "unregistered-model", "CacheConfig": map[string]any{}},
	})
	requireNonRetryableModelError(t, err, "leave runner.Config.ContextCache unset")
}

func requireNonRetryableModelError(t *testing.T, err error, message string) {
	t.Helper()
	var appErr *temporal.ApplicationError
	require.ErrorAs(t, err, &appErr)
	assert.Equal(t, googleadk.ErrorTypeModel, appErr.Type())
	assert.True(t, appErr.NonRetryable())
	assert.ErrorContains(t, err, message)
}

func TestModelOutputSchemaWithTools(t *testing.T) {
	schema := &genai.Schema{
		Type:       genai.TypeObject,
		Properties: map[string]*genai.Schema{"city": {Type: genai.TypeString}},
		Required:   []string{"city"},
	}
	for _, tc := range []struct {
		name       string
		modelName  string
		model      model.LLM
		options    []googleadk.ModelOption
		wantNative bool
	}{
		{name: "Gemini default", modelName: "publishers/google/models/Gemini-3-flash"},
		{name: "Gemini alias with dotted I", modelName: "publishers/google/models/GEMİNİ-3-flash"},
		{name: "custom model default", modelName: "custom-model", wantNative: true},
		{name: "zero TemporalModel", model: googleadk.AdaptModelForTest(&googleadk.TemporalModel{}), wantNative: true},
		{
			name:       "Gemini with native support",
			modelName:  "gemini-3-flash",
			options:    []googleadk.ModelOption{googleadk.WithNativeOutputSchemaAndTools(true)},
			wantNative: true,
		},
		{
			name:      "custom model without native support",
			modelName: "custom-model",
			options:   []googleadk.ModelOption{googleadk.WithNativeOutputSchemaAndTools(false)},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if len(tc.options) > 0 && !googleadk.ADKAtLeast(t, "v2.9.0") {
				t.Skip("configuring model capabilities requires ADK v2.9.0")
			}
			backend := &ruleModel{name: tc.modelName, rule: func(req *model.LLMRequest) *model.LLMResponse {
				if assert.NotNil(t, req.Config) {
					if tc.wantNative {
						assert.Equal(t, schema, req.Config.ResponseSchema)
						assert.Equal(t, "application/json", req.Config.ResponseMIMEType)
						assert.ElementsMatch(t, []string{"lookup"}, declaredNames(req))
					} else {
						assert.Nil(t, req.Config.ResponseSchema)
						assert.Empty(t, req.Config.ResponseMIMEType)
						assert.ElementsMatch(t, []string{"lookup", "set_model_response"}, declaredNames(req))
					}
				}
				return googleadk.TextResponse(`{"city":"Paris"}`)
			}}
			var s testsuite.WorkflowTestSuite
			env, counter := newEnv(t, &s, googleadk.Config{
				Models: map[string]googleadk.ModelFactory{tc.modelName: backend.factory()},
			})
			env.ExecuteWorkflow(func(ctx workflow.Context) (runResult, error) {
				lookup, err := noopTool("lookup", "Look up a city")
				if err != nil {
					return runResult{}, err
				}
				return runAgent(ctx, agentBuild{
					modelName:    tc.modelName,
					model:        tc.model,
					modelOpts:    tc.options,
					outputSchema: schema,
					userMessage:  "Name a city",
					tools:        []tool.Tool{lookup},
				})
			})
			require.NoError(t, env.GetWorkflowError())
			assert.Equal(t, 1, counter.get(googleadk.InvokeModelActivityName))
		})
	}
}

func TestEmptyFakeModelWithOutputSchemaAndTools(t *testing.T) {
	var s testsuite.WorkflowTestSuite
	env, counter := newEnv(t, &s, googleadk.Config{})
	env.ExecuteWorkflow(func(ctx workflow.Context) (runResult, error) {
		lookup, err := noopTool("lookup", "Look up a city")
		if err != nil {
			return runResult{}, err
		}
		return runAgent(ctx, agentBuild{
			model:        googleadk.NewFakeModelWithCapabilities(""),
			outputSchema: &genai.Schema{Type: genai.TypeObject},
			userMessage:  "Name a city",
			tools:        []tool.Tool{lookup},
		})
	})
	require.NoError(t, env.GetWorkflowError())
	assert.Zero(t, counter.get(googleadk.InvokeModelActivityName))
}

type requestFilteringModel struct {
	*googleadk.FakeModel
}

func (m *requestFilteringModel) RunHTTPOptions(opts *genai.HTTPOptions) *genai.HTTPOptions {
	return &genai.HTTPOptions{APIVersion: opts.APIVersion}
}

func (m *requestFilteringModel) RunLabels(labels map[string]string) map[string]string {
	return map[string]string{"team": labels["team"]}
}

func TestModelAdapterPreservesRunFilters(t *testing.T) {
	if !googleadk.ADKAtLeast(t, "v2.9.0") {
		t.Skip("ADK v2.9 adds the model request filters")
	}

	fake := googleadk.NewFakeModel()
	opts := &genai.HTTPOptions{APIVersion: "v1", BaseURL: "https://unused.invalid"}
	labels := map[string]string{"team": "agents", "test": "adapter"}
	for _, tc := range []struct {
		name       string
		model      model.LLM
		wantOpts   *genai.HTTPOptions
		wantLabels map[string]string
	}{
		{
			name:       "forward filters",
			model:      googleadk.AdaptModelForTest(&requestFilteringModel{FakeModel: fake}),
			wantOpts:   &genai.HTTPOptions{APIVersion: "v1"},
			wantLabels: map[string]string{"team": "agents"},
		},
		{
			name:       "pass through without filters",
			model:      googleadk.AdaptModelForTest(fake),
			wantOpts:   opts,
			wantLabels: labels,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			filters, ok := tc.model.(interface {
				RunHTTPOptions(*genai.HTTPOptions) *genai.HTTPOptions
				RunLabels(map[string]string) map[string]string
			})
			require.True(t, ok, "adapter must expose ADK's run filters")
			assert.Equal(t, tc.wantOpts, filters.RunHTTPOptions(opts))
			assert.Equal(t, tc.wantLabels, filters.RunLabels(labels))
		})
	}
}

func TestDurableModelFiltersRunOptions(t *testing.T) {
	if !googleadk.ADKAtLeast(t, "v2.9.0") {
		t.Skip("ADK v2.9 adds run-level HTTP options and labels")
	}

	retryEnabled := &genai.HTTPRetryOptions{Attempts: new(int32(3))}
	runLabels := map[string]string{"billing": "gemini"}
	for _, tc := range []struct {
		name   string
		retry  *genai.HTTPRetryOptions
		opts   []googleadk.ModelOption
		filter bool
	}{
		{name: "pass through without retries", retry: &genai.HTTPRetryOptions{Attempts: new(int32(1))}},
		{name: "limit multiple attempts", retry: retryEnabled},
		{name: "limit default attempts", retry: &genai.HTTPRetryOptions{}},
		{
			name:  "filter before merge",
			retry: retryEnabled,
			opts: []googleadk.ModelOption{
				googleadk.WithRunHTTPOptionsFilter(func(opts *genai.HTTPOptions) *genai.HTTPOptions {
					return &genai.HTTPOptions{Headers: opts.Headers}
				}),
				googleadk.WithRunLabelsFilter(func(map[string]string) map[string]string { return nil }),
			},
			filter: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			runHTTP := &genai.HTTPOptions{
				Headers:      http.Header{"X-Trace": {"run-trace"}},
				RetryOptions: tc.retry,
				ExtraBody:    map[string]any{"gatewayID": int64(9007199254740993), "weight": 0.5},
			}
			var runCfg agent.RunConfig
			// These fields are unavailable when this test package builds with older ADK.
			config := reflect.ValueOf(&runCfg).Elem()
			config.FieldByName("HTTPOptions").Set(reflect.ValueOf(runHTTP))
			config.FieldByName("Labels").Set(reflect.ValueOf(&runLabels))

			backend := &ruleModel{name: "filtered-worker", rule: func(req *model.LLMRequest) *model.LLMResponse {
				if assert.NotNil(t, req.Config) && assert.NotNil(t, req.Config.HTTPOptions) {
					httpOpts := req.Config.HTTPOptions
					assert.Equal(t, "agent-value", httpOpts.Headers.Get("X-Agent"))
					assert.Equal(t, "run-trace", httpOpts.Headers.Get("X-Trace"))
					assert.Equal(t, "agent", req.Config.Labels["local"])
					if tc.filter {
						assert.Nil(t, httpOpts.RetryOptions)
						assert.Nil(t, httpOpts.ExtraBody)
						assert.NotContains(t, req.Config.Labels, "billing")
					} else {
						assert.Equal(t, &genai.HTTPRetryOptions{Attempts: new(int32(1))}, httpOpts.RetryOptions)
						assert.Equal(t, map[string]any{"gatewayID": json.Number("9007199254740993"), "weight": 0.5}, httpOpts.ExtraBody)
						assert.Equal(t, "gemini", req.Config.Labels["billing"])
					}
				}
				return googleadk.TextResponse("done")
			}}
			var s testsuite.WorkflowTestSuite
			env, counter := newEnv(t, &s, googleadk.Config{
				Models: map[string]googleadk.ModelFactory{"filtered-worker": backend.factory()},
			})
			env.ExecuteWorkflow(func(ctx workflow.Context) (runResult, error) {
				return runAgent(ctx, agentBuild{
					modelName: "filtered-worker",
					modelOpts: append([]googleadk.ModelOption{googleadk.WithAllowedRequestHeaders("x-trace", "X-Agent")}, tc.opts...),
					modelConfig: &genai.GenerateContentConfig{
						HTTPOptions: &genai.HTTPOptions{Headers: http.Header{"X-Agent": {"agent-value"}}},
						Labels:      map[string]string{"local": "agent"},
					},
					runConfig:   runCfg,
					userMessage: "hi",
				})
			})
			assert.Equal(t, 1, counter.get(googleadk.InvokeModelActivityName))
			require.NoError(t, env.GetWorkflowError())
		})
	}
}

func TestInvokeModelHTTPRetryOptions(t *testing.T) {
	for _, tc := range []struct {
		name             string
		withCapabilities bool
		wantAttempts     *int32
	}{
		{name: "1.0.0 Activity input"},
		{name: "Activity input with capabilities", withCapabilities: true, wantAttempts: new(int32(1))},
	} {
		t.Run(tc.name, func(t *testing.T) {
			backend := &ruleModel{name: "worker-model", rule: func(req *model.LLMRequest) *model.LLMResponse {
				assert.Equal(t, &genai.HTTPRetryOptions{
					Attempts:        tc.wantAttempts,
					HTTPStatusCodes: []int32{http.StatusServiceUnavailable},
				}, req.Config.HTTPOptions.RetryOptions)
				return googleadk.TextResponse("done")
			}}
			acts, err := googleadk.NewActivities(googleadk.Config{
				Models: map[string]googleadk.ModelFactory{"worker-model": backend.factory()},
			})
			require.NoError(t, err)
			var s testsuite.WorkflowTestSuite
			env := s.NewTestActivityEnvironment()
			env.RegisterActivityWithOptions(acts.InvokeModel, activity.RegisterOptions{Name: googleadk.InvokeModelActivityName})
			req := &model.LLMRequest{
				Model: "worker-model",
				Config: &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{
					RetryOptions: &genai.HTTPRetryOptions{HTTPStatusCodes: []int32{http.StatusServiceUnavailable}},
				}},
			}
			input := map[string]any{"Model": "worker-model", "Request": req}
			if tc.withCapabilities {
				input["WithCapabilities"] = true
			}
			result, err := env.ExecuteActivity(googleadk.InvokeModelActivityName, input)
			require.NoError(t, err)
			var response model.LLMResponse
			require.NoError(t, result.Get(&response))
			require.Equal(t, "done", response.Content.Parts[0].Text)
		})
	}
}

func TestNewModelPreservesRequestHTTPOptions(t *testing.T) {
	backend := &ruleModel{name: "worker-model", rule: func(req *model.LLMRequest) *model.LLMResponse {
		opts := req.Config.HTTPOptions
		assert.Equal(t, "trace-value", opts.Headers.Get("X-Trace-ID"))
		assert.Equal(t, map[string]any{"gatewayID": float64(9007199254740992)}, opts.ExtraBody)
		return googleadk.TextResponse("done")
	}}
	var s testsuite.WorkflowTestSuite
	env, counter := newEnv(t, &s, googleadk.Config{
		Models: map[string]googleadk.ModelFactory{"worker-model": backend.factory()},
	})
	env.SetOnActivityStartedListener(func(info *activity.Info, _ context.Context, args converter.EncodedValues) {
		counter.record(info.ActivityType.Name)
		if info.ActivityType.Name == googleadk.InvokeModelActivityName {
			var input map[string]json.RawMessage
			assert.NoError(t, args.Get(&input))
			assert.NotContains(t, input, "WithCapabilities")
		}
	})
	env.ExecuteWorkflow(func(ctx workflow.Context) (runResult, error) {
		return runAgent(ctx, agentBuild{
			model: googleadk.AdaptModelForTest(googleadk.NewModel("worker-model")),
			modelConfig: &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{
				Headers:   http.Header{"X-Trace-Id": {"trace-value"}},
				ExtraBody: map[string]any{"gatewayID": int64(9007199254740993)},
			}},
			userMessage: "hello",
		})
	})
	require.NoError(t, env.GetWorkflowError())
	assert.Equal(t, 1, counter.get(googleadk.InvokeModelActivityName))
}

func TestModelWithCapabilitiesRejectsWorkflowHTTPOverrides(t *testing.T) {
	bodyCallback := &genai.HTTPOptions{ExtrasRequestProvider: func(body map[string]any) map[string]any { return body }}
	for _, tc := range []struct {
		name      string
		opts      *genai.HTTPOptions
		approved  []string
		runLevel  bool
		wantError string
	}{
		{name: "authorization", opts: &genai.HTTPOptions{Headers: http.Header{"authorization": {"stub-token"}}}},
		{name: "api key", opts: &genai.HTTPOptions{Headers: http.Header{"X-Goog-API-Key": {"stub-key"}}}},
		{name: "endpoint", opts: &genai.HTTPOptions{BaseURL: "https://run.invalid"}},
		{name: "run endpoint", opts: &genai.HTTPOptions{BaseURL: "https://run.invalid"}, runLevel: true},
		{
			name: "unapproved run header", opts: &genai.HTTPOptions{Headers: http.Header{"X-Gateway-Token": {"stub-token"}}},
			runLevel: true, wantError: "approve non-secret request headers",
		},
		{
			name: "credential header explicitly named", opts: &genai.HTTPOptions{Headers: http.Header{"X-API-Key": {"stub-key"}}},
			approved: []string{"x-api-key"}, wantError: "approve non-secret request headers",
		},
		{name: "agent body callback", opts: bodyCallback, wantError: "ExtrasRequestProvider cannot cross the Activity boundary"},
		{name: "run body callback", opts: bodyCallback, runLevel: true, wantError: "ExtrasRequestProvider cannot cross the Activity boundary"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			build := agentBuild{
				modelName: "unregistered-model", userMessage: "hello",
				modelOpts: []googleadk.ModelOption{googleadk.WithAllowedRequestHeaders(tc.approved...)},
			}
			if tc.runLevel {
				if !googleadk.ADKAtLeast(t, "v2.9.0") {
					t.Skip("run-level HTTP options require ADK v2.9.0")
				}
				reflect.ValueOf(&build.runConfig).Elem().FieldByName("HTTPOptions").Set(reflect.ValueOf(tc.opts))
			} else {
				build.modelConfig = &genai.GenerateContentConfig{HTTPOptions: tc.opts}
			}
			var s testsuite.WorkflowTestSuite
			env, counter := newEnv(t, &s, googleadk.Config{})
			env.ExecuteWorkflow(func(ctx workflow.Context) (runResult, error) {
				return runAgent(ctx, build)
			})
			wantError := tc.wantError
			if wantError == "" {
				wantError = "in the Worker ModelFactory"
			}
			requireNonRetryableModelError(t, env.GetWorkflowError(), wantError)
			assert.Zero(t, counter.get(googleadk.InvokeModelActivityName))
		})
	}
}

func TestInvokeModelWithCapabilitiesRejectsHTTPOverrides(t *testing.T) {
	acts, err := googleadk.NewActivities(googleadk.Config{})
	require.NoError(t, err)
	var s testsuite.WorkflowTestSuite
	env := s.NewTestActivityEnvironment()
	env.RegisterActivityWithOptions(acts.InvokeModel, activity.RegisterOptions{Name: googleadk.InvokeModelActivityName})
	req := &model.LLMRequest{
		Model: "unregistered-model",
		Config: &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{
			BaseURL: "https://run.invalid",
			Headers: http.Header{"Authorization": {"stub-token"}},
		}},
	}
	_, err = env.ExecuteActivity(googleadk.InvokeModelActivityName, map[string]any{"WithCapabilities": true, "Request": req})
	requireNonRetryableModelError(t, err, "in the Worker ModelFactory")
}

func TestFakeModelAdapterDuringAgentConstruction(t *testing.T) {
	if !googleadk.ADKAtLeast(t, "v2.9.0") {
		t.Skip("OutputArtifact requires ADK v2.9.0")
	}

	fake := googleadk.NewFakeModel()
	lookup, err := noopTool("lookup", "Look up a city")
	require.NoError(t, err)
	cfg := llmagent.Config{
		Name:         "assistant",
		Model:        googleadk.AdaptModelForTest(fake),
		OutputSchema: &genai.Schema{Type: genai.TypeObject},
		Tools:        []tool.Tool{lookup},
	}
	// This field was added in ADK v2.9. Setting it makes llmagent.New check
	// the model's capabilities before the agent runs.
	artifact := reflect.ValueOf(&cfg).Elem().FieldByName("OutputArtifact")
	require.True(t, artifact.IsValid())
	artifact.SetString("reply.json")

	start := make(chan struct{})
	var renames sync.WaitGroup
	renames.Go(func() {
		<-start
		for range 100 {
			fake.WithName("gemini-2.5-flash")
			fake.WithName("fake-model")
		}
		fake.WithName("gemini-2.5-flash")
	})

	close(start)
	var constructionErr error
	for range 100 {
		if _, err := llmagent.New(cfg); err != nil {
			constructionErr = err
			break
		}
	}
	renames.Wait()
	require.NoError(t, constructionErr)
	_, err = llmagent.New(cfg)
	require.NoError(t, err)
}

func TestRenamedFakeModelOutputSchemaWithTools(t *testing.T) {
	if !googleadk.ADKAtLeast(t, "v2.9.0") {
		t.Skip("ADK versions before v2.9 use the fake model directly")
	}

	const nativeName = "fake-model"
	const geminiName = "publishers/google/models/Gemini-2.5-flash"
	fake := googleadk.NewFakeModel(googleadk.TextResponse(`{"city":"Paris"}`)).WithName(nativeName)
	before := googleadk.AdaptModelForTest(fake)
	fake.WithName(geminiName)

	for _, tc := range []struct {
		name, modelName string
		llm             model.LLM
		wantNative      bool
	}{
		{name: "original adapter", modelName: nativeName, llm: before, wantNative: true},
		{name: "adapter after rename", modelName: geminiName, llm: googleadk.AdaptModelForTest(fake)},
	} {
		t.Run(tc.name, func(t *testing.T) {
			lookup, err := noopTool("lookup", "Look up a city")
			require.NoError(t, err)
			schema := &genai.Schema{
				Type:       genai.TypeObject,
				Properties: map[string]*genai.Schema{"city": {Type: genai.TypeString}},
				Required:   []string{"city"},
			}
			var gotRequest *model.LLMRequest
			root, err := llmagent.New(llmagent.Config{
				Name:         "assistant",
				Model:        tc.llm,
				OutputSchema: schema,
				Tools:        []tool.Tool{lookup},
				BeforeModelCallbacks: []llmagent.BeforeModelCallback{
					func(_ agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
						gotRequest = req
						return nil, nil
					},
				},
			})
			require.NoError(t, err)
			_, err = runNatively(t, root, "Name a city")
			require.NoError(t, err)
			require.NotNil(t, gotRequest)
			require.NotNil(t, gotRequest.Config)
			assert.Equal(t, tc.modelName, gotRequest.Model)
			if tc.wantNative {
				assert.Equal(t, schema, gotRequest.Config.ResponseSchema)
				assert.ElementsMatch(t, []string{"lookup"}, declaredNames(gotRequest))
			} else {
				assert.Nil(t, gotRequest.Config.ResponseSchema)
				assert.ElementsMatch(t, []string{"lookup", "set_model_response"}, declaredNames(gotRequest))
			}
		})
	}
}

// TestModelFactoryLookupByName proves the Activity reconstructs the model from
// the worker-side registry keyed by the TemporalModel's name: two model names
// resolve to two different scripted backends, selected by the name the agent
// carries. A BeforeModelCallback that changes LLMRequest.Model, or clears it,
// does not pick another backend; the agent's model receives the request as is,
// as ADK's own models do outside Temporal.
func TestModelFactoryLookupByName(t *testing.T) {
	for _, tc := range []struct {
		name             string
		requestModel     *string
		wantRequestModel string
	}{
		{name: "agent model", wantRequestModel: "thinking-model"},
		{name: "callback changes request model", requestModel: new("fast-model"), wantRequestModel: "fast-model"},
		{name: "callback clears request model", requestModel: new(""), wantRequestModel: ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			thinking := newRecordingModel("thinking-model", googleadk.TextResponse("thoughtful answer"))
			var s testsuite.WorkflowTestSuite
			env, _ := newEnv(t, &s, googleadk.Config{
				Models: map[string]googleadk.ModelFactory{
					"fast-model": scriptedModelFactory(googleadk.TextResponse("fast answer")),
					"thinking-model": func(context.Context, string) (model.LLM, error) {
						return googleadk.AdaptModelForTest(thinking), nil
					},
				},
			})

			env.ExecuteWorkflow(agentRunWorkflow, runInput{
				ModelName:    "thinking-model",
				UserMessage:  "hi",
				RequestModel: tc.requestModel,
			})

			require.True(t, env.IsWorkflowCompleted())
			require.NoError(t, env.GetWorkflowError())
			var res runResult
			require.NoError(t, env.GetWorkflowResult(&res))
			assert.Contains(t, res.Texts, "thoughtful answer")
			assert.NotContains(t, res.Texts, "fast answer")
			assert.Equal(t, []string{tc.wantRequestModel}, thinking.requestModels())
		})
	}
}

// TestWorkerModelIsAskedForItsOwnName registers a ModelFactory under an alias
// that builds a model with another name: the model is asked for its own name,
// as it is outside Temporal, and a name a BeforeModelCallback set passes through.
func TestWorkerModelIsAskedForItsOwnName(t *testing.T) {
	for _, tc := range []struct {
		name             string
		requestModel     *string
		wantRequestModel string
	}{
		{name: "agent model", wantRequestModel: "gemini-2.5-flash"},
		{name: "callback changes request model", requestModel: new("gemini-2.5-pro"), wantRequestModel: "gemini-2.5-pro"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			flash := newRecordingModel("gemini-2.5-flash", googleadk.TextResponse("fast answer"))
			var s testsuite.WorkflowTestSuite
			env, _ := newEnv(t, &s, googleadk.Config{
				Models: map[string]googleadk.ModelFactory{
					"fast": func(context.Context, string) (model.LLM, error) { return googleadk.AdaptModelForTest(flash), nil },
				},
			})

			env.ExecuteWorkflow(agentRunWorkflow, runInput{
				ModelName:    "fast",
				UserMessage:  "hi",
				RequestModel: tc.requestModel,
			})

			require.True(t, env.IsWorkflowCompleted())
			require.NoError(t, env.GetWorkflowError())
			var res runResult
			require.NoError(t, env.GetWorkflowResult(&res))
			assert.Contains(t, res.Texts, "fast answer")
			assert.Equal(t, []string{tc.wantRequestModel}, flash.requestModels())
		})
	}
}

// TestInvokeModelInputWithoutModel runs InvokeModel on an input as a Workflow
// scheduled it before TemporalModel sent its name: with no Model field, the
// worker-side model comes from LLMRequest.Model. An empty Model, as
// NewModel("") sends, is not such an input and fails to resolve.
func TestInvokeModelInputWithoutModel(t *testing.T) {
	acts, err := googleadk.NewActivities(googleadk.Config{Models: map[string]googleadk.ModelFactory{
		"fast-model": scriptedModelFactory(googleadk.TextResponse("fast answer")),
	}})
	require.NoError(t, err)
	for _, tc := range []struct {
		name    string
		input   map[string]any
		wantErr string
	}{
		{name: "scheduled before the Model field", input: map[string]any{"Request": map[string]any{"Model": "fast-model"}}},
		{name: "empty TemporalModel name", input: map[string]any{"Model": "", "Request": map[string]any{"Model": "fast-model"}}, wantErr: `resolve model ""`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var s testsuite.WorkflowTestSuite
			env := s.NewTestActivityEnvironment()
			env.RegisterActivityWithOptions(acts.InvokeModel, activity.RegisterOptions{Name: googleadk.InvokeModelActivityName})
			val, err := env.ExecuteActivity(googleadk.InvokeModelActivityName, tc.input)
			if tc.wantErr != "" {
				require.ErrorContains(t, err, tc.wantErr)
				return
			}
			require.NoError(t, err)
			var resp model.LLMResponse
			require.NoError(t, val.Get(&resp))
			assert.Equal(t, "fast answer", resp.Content.Parts[0].Text)
		})
	}
}

// TestPerModelTimeoutApplied flips Options.PerModelTimeouts to a non-default
// value and asserts the workflow still completes through the configured
// per-model Activity budget. The default-timeout path is covered by the other
// model tests, so observing a successful run under the override exercises the
// non-default branch.
func TestPerModelTimeoutApplied(t *testing.T) {
	var s testsuite.WorkflowTestSuite
	env, _ := newEnv(t, &s, googleadk.Config{
		Models: map[string]googleadk.ModelFactory{
			"thinking-model": scriptedModelFactory(googleadk.TextResponse("done thinking")),
		},
	})

	env.ExecuteWorkflow(agentRunWorkflow, runInput{
		ModelName:        "thinking-model",
		UserMessage:      "hi",
		PerModelTimeouts: map[string]time.Duration{"thinking-model": 10 * time.Minute},
	})

	require.True(t, env.IsWorkflowCompleted())
	require.NoError(t, env.GetWorkflowError())
	var res runResult
	require.NoError(t, env.GetWorkflowResult(&res))
	assert.Contains(t, res.Texts, "done thinking")
}

// TestSummaryFnOnModelActivity sets a custom SummaryFn and asserts it is invoked
// to compute the Activity summary (proving the non-default branch is read on the
// dispatch path, not just stored).
func TestSummaryFnOnModelActivity(t *testing.T) {
	summaryFnCalled.Store(false)
	var s testsuite.WorkflowTestSuite
	env, _ := newEnv(t, &s, googleadk.Config{
		Models: map[string]googleadk.ModelFactory{
			"fake-model": scriptedModelFactory(googleadk.TextResponse("ok")),
		},
	})

	env.ExecuteWorkflow(agentRunWorkflow, runInput{
		ModelName:        "fake-model",
		UserMessage:      "hi",
		UseCustomSummary: true,
	})

	require.True(t, env.IsWorkflowCompleted())
	require.NoError(t, env.GetWorkflowError())
	assert.True(t, summaryFnCalled.Load(), "custom SummaryFn should have been invoked on the dispatch path")
}

// TestDefaultSummaryIsAgentName runs with no SummaryFn and confirms the default
// summary path (ADK agent name) is taken without error.
func TestDefaultSummaryIsAgentName(t *testing.T) {
	var s testsuite.WorkflowTestSuite
	env, _ := newEnv(t, &s, googleadk.Config{
		Models: map[string]googleadk.ModelFactory{
			"fake-model": scriptedModelFactory(googleadk.TextResponse("ok")),
		},
	})
	env.ExecuteWorkflow(agentRunWorkflow, runInput{ModelName: "fake-model", UserMessage: "hi"})
	require.True(t, env.IsWorkflowCompleted())
	require.NoError(t, env.GetWorkflowError())
}

// TestModelResolvedViaRegistry proves Config.Models is optional: when a model
// name has no registered ModelFactory, InvokeModel falls back to ADK's name-based
// model registry (model.NewLLM), mirroring adk-python's LLMRegistry. Here the
// model is registered only in the adk registry — not in Config.Models — yet the
// run resolves it worker-side and returns its response.
func TestModelResolvedViaRegistry(t *testing.T) {
	model.Register("^registry-only-model$", func(context.Context, string) (model.LLM, error) {
		return googleadk.NewFakeModelWithCapabilities("fake-model", googleadk.TextResponse("hello from the registry")), nil
	})

	var s testsuite.WorkflowTestSuite
	// Config.Models is intentionally empty: the model must resolve via the registry.
	env, counter := newEnv(t, &s, googleadk.Config{})

	env.ExecuteWorkflow(agentRunWorkflow, runInput{
		ModelName:   "registry-only-model",
		UserMessage: "hi",
	})

	require.True(t, env.IsWorkflowCompleted())
	require.NoError(t, env.GetWorkflowError())
	var res runResult
	require.NoError(t, env.GetWorkflowResult(&res))
	assert.Contains(t, res.Texts, "hello from the registry")
	assert.Equal(t, 1, counter.get(googleadk.InvokeModelActivityName))
}
