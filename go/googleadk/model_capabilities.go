package googleadk

import (
	"context"
	"errors"
	"iter"
	"net/http"
	"reflect"
	"strings"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/genai"
)

type modelAdapterInput interface {
	Name() string
	GenerateContent(context.Context, *model.LLMRequest, bool) iter.Seq2[*model.LLMResponse, error]
}

// TemporalModelWithCapabilities is a durable model for the installed version
// of ADK. Construct one with NewModelWithCapabilities.
type TemporalModelWithCapabilities interface {
	model.LLM
}

// NewModelWithCapabilities returns a durable model ready to pass to
// llmagent.Config.Model. Model calls run in the InvokeModel Activity.
// Configure endpoints and credentials in the Worker ModelFactory. Use
// WithAllowedRequestHeaders to approve non-secret request headers.
func NewModelWithCapabilities(name string, opts ...ModelOption) TemporalModelWithCapabilities {
	m := NewModel(name, opts...)
	m.withCapabilities = true
	return adaptModel(m)
}

// adaptModel supplies the methods required by the installed ADK version.
// If a wrapper is needed, it captures the name and capabilities together.
func adaptModel(m modelAdapterInput) model.LLM {
	if llm, ok := m.(model.LLM); ok {
		return llm
	}

	adapter := &modelWithCapabilities{model: m, name: m.Name()}

	// Before v2.9, ADK lowercased the final model name segment.
	modelName := strings.ToLower(adapter.name[strings.LastIndexByte(adapter.name, '/')+1:])
	nativeSchema := !strings.HasPrefix(modelName, "gemini-")
	if temporalModel, ok := m.(*TemporalModel); ok {
		if temporalModel.nativeOutputSchema != nil {
			nativeSchema = *temporalModel.nativeOutputSchema
		}
		adapter.runHTTPOptionsFilter = temporalModel.runHTTPOptionsFilter
		adapter.runLabelsFilter = temporalModel.runLabelsFilter
	} else {
		// Use structural assertions to compile against ADK versions that
		// predate the named filter interfaces.
		if filter, ok := m.(interface {
			RunHTTPOptions(*genai.HTTPOptions) *genai.HTTPOptions
		}); ok {
			adapter.runHTTPOptionsFilter = filter.RunHTTPOptions
		}
		if filter, ok := m.(interface {
			RunLabels(map[string]string) map[string]string
		}); ok {
			adapter.runLabelsFilter = filter.RunLabels
		}
	}
	adapter.LLM = toolSchemaDelegate
	if nativeSchema {
		adapter.LLM = nativeSchemaDelegate
	}
	return adapter
}

// Embedding model.LLM supplies Capabilities starting with ADK v2.9 without
// referring to the return type that was absent in earlier versions. An
// adapter captures the model name, capability delegate, and filters at
// construction time.
type modelWithCapabilities struct {
	model.LLM
	model                modelAdapterInput
	name                 string
	runHTTPOptionsFilter func(*genai.HTTPOptions) *genai.HTTPOptions
	runLabelsFilter      func(map[string]string) map[string]string
}

func (m *modelWithCapabilities) Name() string { return m.name }

func (m *modelWithCapabilities) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return m.model.GenerateContent(ctx, req, stream)
}

func (m *modelWithCapabilities) RunHTTPOptions(opts *genai.HTTPOptions) *genai.HTTPOptions {
	if m.runHTTPOptionsFilter != nil {
		return m.runHTTPOptionsFilter(opts)
	}
	return opts
}

func (m *modelWithCapabilities) RunLabels(labels map[string]string) map[string]string {
	if m.runLabelsFilter != nil {
		return m.runLabelsFilter(labels)
	}
	return labels
}

var nativeSchemaDelegate, toolSchemaDelegate = initCapabilityDelegates()

func initCapabilityDelegates() (model.LLM, model.LLM) {
	if _, ok := reflect.TypeFor[model.LLM]().MethodByName("Capabilities"); !ok {
		return nil, nil
	}
	// ADK reports native schema-with-tools support for Gemma on the Gemini
	// API and uses its structured-response tool for Gemini. Build both
	// delegates at package initialization, with no transport for real calls.
	newDelegate := func(name string) model.LLM {
		llm, err := gemini.NewModel(context.Background(), name, &genai.ClientConfig{
			Backend:     genai.BackendGeminiAPI,
			APIKey:      "metadata-only",
			HTTPOptions: genai.HTTPOptions{BaseURL: "https://capabilities.invalid"},
			HTTPClient:  &http.Client{Transport: capabilityTransport{}},
		})
		if err != nil {
			panic("googleadk: initializing ADK model capabilities: " + err.Error())
		}
		return llm
	}
	return newDelegate("gemma-3-27b-it"), newDelegate("gemini-2.5-flash")
}

type capabilityTransport struct{}

func (capabilityTransport) RoundTrip(*http.Request) (*http.Response, error) {
	return nil, errors.New("googleadk: model capabilities cannot make HTTP requests")
}
