package googleadk_test

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"go.temporal.io/sdk/testsuite"
	"go.temporal.io/sdk/workflow"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/genai"

	"go.temporal.io/googleadk"
)

// stubGeminiAPI is an http.RoundTripper standing in for the Gemini
// generateContent endpoint. It returns canned responses in the real wire format,
// so a genuine ADK gemini model (real genai client, real request/response
// serialization) can be driven entirely offline — the same technique adk-go's own
// gemini tests use to inject an httprr transport. It records each request so
// the test can assert what the genai client actually sent.
//
// Turn 1 (no functionResponse in the request yet) -> a functionCall to get_weather.
// Turn 2 (after the tool result is sent back)      -> a final text answer.
type stubGeminiAPI struct {
	mu       sync.Mutex
	requests []geminiRequest
}

type geminiRequest struct {
	body   []byte
	host   string
	header http.Header
}

func (s *stubGeminiAPI) RoundTrip(req *http.Request) (*http.Response, error) {
	var body []byte
	if req.Body != nil {
		body, _ = io.ReadAll(req.Body)
		_ = req.Body.Close()
	}
	s.mu.Lock()
	s.requests = append(s.requests, geminiRequest{body: body, host: req.URL.Host, header: req.Header.Clone()})
	s.mu.Unlock()

	payload := geminiFunctionCallResponse
	if bytes.Contains(body, []byte("functionResponse")) {
		payload = geminiFinalTextResponse
	}
	return &http.Response{
		StatusCode: http.StatusOK,
		Status:     "200 OK",
		Proto:      "HTTP/1.1",
		ProtoMajor: 1,
		ProtoMinor: 1,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(payload)),
		Request:    req,
	}, nil
}

const geminiFunctionCallResponse = `{
  "candidates": [{
    "content": {"role": "model", "parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}]},
    "finishReason": "STOP",
    "index": 0
  }],
  "usageMetadata": {"promptTokenCount": 20, "candidatesTokenCount": 8, "totalTokenCount": 28},
  "modelVersion": "gemini-2.5-flash"
}`

const geminiFinalTextResponse = `{
  "candidates": [{
    "content": {"role": "model", "parts": [{"text": "It is sunny and 24C in Paris."}]},
    "finishReason": "STOP",
    "index": 0
  }],
  "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 9, "totalTokenCount": 39},
  "modelVersion": "gemini-2.5-flash"
}`

// geminiWeatherTool is set by TestGeminiModelEndToEnd before executing
// geminiWeatherWorkflow (the test does not run in parallel), so the in-workflow
// tool can carry a test-owned handler across the workflow boundary.
var geminiWeatherTool tool.Tool

// geminiWeatherWorkflow drives the agent with the test's in-workflow weather
// tool against a real gemini model.
func geminiWeatherWorkflow(ctx workflow.Context) (runResult, error) {
	return runAgent(ctx, agentBuild{
		modelName:   "gemini-2.5-flash",
		userMessage: "What is the weather in Paris?",
		tools:       []tool.Tool{geminiWeatherTool},
		modelConfig: &genai.GenerateContentConfig{HTTPOptions: &genai.HTTPOptions{
			ExtraBody: map[string]any{"gatewayRouting": map[string]any{
				"ids": []any{int64(9007199254740993), uint64(18446744073709551615), json.Number("1.234567890123456789")},
			}},
		}},
	})
}

// TestGeminiModelEndToEnd drives a REAL ADK gemini model
// (google.golang.org/adk/model/gemini) through the plugin: the genai client builds
// and serializes a real generateContent request, the model call happens worker-side
// inside the InvokeModel Activity, the canned response is parsed by the real genai
// client, and a real function-calling loop runs the tool in-workflow before the
// model returns its final answer. Only the HTTP backend is stubbed (canned
// generateContent JSON), exactly as adk-go's own gemini tests inject an httprr
// transport — so this exercises the genuine ADK<->Temporal seam end to end, not a
// FakeModel.
func TestGeminiModelEndToEnd(t *testing.T) {
	stub := &stubGeminiAPI{}
	geminiFactory := func(ctx context.Context, name string) (model.LLM, error) {
		return gemini.NewModel(ctx, name, &genai.ClientConfig{
			Backend:    genai.BackendGeminiAPI,
			APIKey:     "stub-key",
			HTTPClient: &http.Client{Transport: stub},
			HTTPOptions: genai.HTTPOptions{
				BaseURL: "https://worker-gemini.invalid",
				Headers: http.Header{"Authorization": {"Bearer worker-token"}},
			},
		})
	}

	geminiWeatherTool = recordingTool(t, "get_weather", map[string]any{"forecast": "sunny and 24C"}, nil)

	var s testsuite.WorkflowTestSuite
	env := s.NewTestWorkflowEnvironment()
	env.RegisterWorkflow(geminiWeatherWorkflow)
	counter := wireActivities(t, env, googleadk.Config{
		Models: map[string]googleadk.ModelFactory{"gemini-2.5-flash": geminiFactory},
	})

	env.ExecuteWorkflow(geminiWeatherWorkflow)

	require.True(t, env.IsWorkflowCompleted())
	require.NoError(t, env.GetWorkflowError())

	var res runResult
	require.NoError(t, env.GetWorkflowResult(&res))

	// The real gemini model emitted a function call, the tool ran in-workflow, and
	// the model produced a final answer on the following turn.
	assert.Contains(t, res.FunctionCalls, "get_weather")
	assert.Contains(t, strings.Join(res.Texts, " "), "sunny")
	assert.Equal(t, 2, counter.get(googleadk.InvokeModelActivityName), "two real model turns")

	// Two real generateContent round-trips: the genai client serialized the tool
	// declaration into the first request and the tool result into the second.
	stub.mu.Lock()
	defer stub.mu.Unlock()
	require.Len(t, stub.requests, 2)
	for _, req := range stub.requests {
		assert.Equal(t, "worker-gemini.invalid", req.host)
		assert.Equal(t, "Bearer worker-token", req.header.Get("Authorization"))
		assert.Equal(t, "stub-key", req.header.Get("X-Goog-Api-Key"))
		var body struct {
			GatewayRouting struct{ IDs []json.Number }
		}
		require.NoError(t, json.Unmarshal(req.body, &body))
		assert.Equal(t, []json.Number{"9007199254740993", "18446744073709551615", "1.234567890123456789"}, body.GatewayRouting.IDs)
	}
	assert.Contains(t, string(stub.requests[0].body), "get_weather", "tool declaration should reach the model request")
	assert.Contains(t, string(stub.requests[1].body), "functionResponse", "tool result should be sent back to the model")
	assert.Contains(t, string(stub.requests[1].body), "sunny and 24C")
}

// errStubGeminiAPI returns a fixed Gemini response so the test can verify how the
// plugin classifies what the real genai client and ADK gemini model return, and
// maps it onto Temporal's retry contract.
type errStubGeminiAPI struct {
	status int
	body   string
}

func (e errStubGeminiAPI) RoundTrip(req *http.Request) (*http.Response, error) {
	if req.Body != nil {
		_, _ = io.Copy(io.Discard, req.Body)
		_ = req.Body.Close()
	}
	return &http.Response{
		StatusCode: e.status,
		Status:     http.StatusText(e.status),
		Proto:      "HTTP/1.1",
		ProtoMajor: 1,
		ProtoMinor: 1,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(strings.NewReader(e.body)),
		Request:    req,
	}, nil
}

// TestGeminiModelErrorIsNonRetryable drives a real ADK gemini model whose backend
// returns HTTP 400, or HTTP 200 with no candidates, which is how the Gemini API
// answers a blocked prompt. The run must end as it does without Temporal, after
// exactly one model Activity attempt. Where ADK returns an error, the plugin
// classifies it as non-retryable and the workflow fails fast: the genai
// APIError and, before ADK v2.8.0, the "empty response" ADK returns for a reply
// with no candidates. From ADK v2.8.0 that reply is a response, and the run's
// events carry the block reason as their error code.
func TestGeminiModelErrorIsNonRetryable(t *testing.T) {
	for _, tc := range []struct {
		name string
		stub errStubGeminiAPI
		// wantCodes are the error codes of the run's events when ADK returns
		// the reply as a response.
		wantCodes  []string
		wantErrors []string
	}{
		{name: "http 400", stub: errStubGeminiAPI{status: http.StatusBadRequest, body: `{"error":{"code":400,"message":"invalid argument","status":"INVALID_ARGUMENT"}}`}},
		{
			name:       "blocked prompt",
			stub:       errStubGeminiAPI{status: http.StatusOK, body: `{"promptFeedback":{"blockReason":"SAFETY","blockReasonMessage":"blocked for safety"}}`},
			wantCodes:  []string{"SAFETY"},
			wantErrors: []string{"blocked for safety"},
		},
		{name: "empty reply", stub: errStubGeminiAPI{status: http.StatusOK, body: `{"usageMetadata":{"promptTokenCount":3}}`}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			geminiFactory := func(ctx context.Context, name string) (model.LLM, error) {
				return gemini.NewModel(ctx, name, &genai.ClientConfig{
					APIKey:     "stub-key",
					HTTPClient: &http.Client{Transport: tc.stub},
				})
			}
			llm, err := geminiFactory(t.Context(), "gemini-2.5-flash")
			require.NoError(t, err)
			native, nativeErr := runNatively(t, nativeAssistant(t, llm), "hi")

			var s testsuite.WorkflowTestSuite
			env, counter := newEnv(t, &s, googleadk.Config{
				Models: map[string]googleadk.ModelFactory{"gemini-2.5-flash": geminiFactory},
			})

			env.ExecuteWorkflow(agentRunWorkflow, runInput{
				ModelName:   "gemini-2.5-flash",
				UserMessage: "hi",
			})

			require.True(t, env.IsWorkflowCompleted())
			err = env.GetWorkflowError()
			if nativeErr != nil {
				require.Error(t, err)
				assert.True(t, googleadk.IsNonRetryable(err), "the model error must be non-retryable; got %v", err)
			} else {
				require.NoError(t, err)
				var res runResult
				require.NoError(t, env.GetWorkflowResult(&res))
				assert.Equal(t, native, res, "the run must end as it does without Temporal")
				assert.Equal(t, tc.wantCodes, res.ErrorCodes)
				assert.Equal(t, tc.wantErrors, res.Errors)
			}
			// Neither an error nor a response is retried: exactly one model
			// Activity attempt.
			assert.Equal(t, 1, counter.get(googleadk.InvokeModelActivityName))
		})
	}
}
