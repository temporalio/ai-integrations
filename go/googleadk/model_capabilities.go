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

// Model is the model interface implemented by TemporalModel and FakeModel.
// Use AsLLM to pass either model to any supported version of ADK.
type Model interface {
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
func NewModelWithCapabilities(name string, opts ...ModelOption) TemporalModelWithCapabilities {
	return AsLLM(NewModel(name, opts...))
}

// AsLLM adapts a model to the installed version of ADK. Models that already
// implement model.LLM are returned directly. An adapter captures the name and
// capabilities together. Call AsLLM again after renaming the underlying model
// to use the new name in an agent.
//
// On ADK v2.9, Gemini model names use ADK's structured-response tool when
// both an output schema and tools are configured. Other model names use a
// native schema. Use WithNativeOutputSchemaAndTools to override this default
// for a Temporal model.
func AsLLM(m Model) model.LLM {
	if llm, ok := m.(model.LLM); ok {
		return llm
	}

	// Before v2.9, ADK lowercased the final model name segment.
	name := m.Name()
	modelName := strings.ToLower(name[strings.LastIndexByte(name, '/')+1:])
	nativeSchema := !strings.HasPrefix(modelName, "gemini-")
	if temporalModel, ok := m.(*TemporalModel); ok && temporalModel.nativeOutputSchema != nil {
		nativeSchema = *temporalModel.nativeOutputSchema
	}
	delegate := toolSchemaDelegate
	if nativeSchema {
		delegate = nativeSchemaDelegate
	}
	return &modelWithCapabilities{LLM: delegate, model: m, name: name}
}

// Embedding model.LLM supplies Capabilities on ADK v2.9 without referring
// to the return type that was absent in earlier versions. The selected
// delegate and name are immutable once the adapter is constructed.
type modelWithCapabilities struct {
	model.LLM
	model Model
	name  string
}

func (m *modelWithCapabilities) Name() string { return m.name }

func (m *modelWithCapabilities) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return m.model.GenerateContent(ctx, req, stream)
}

// ADK v2.9 looks for these filters on the agent's model. Structural type
// assertions keep the adapter usable with ADK releases before the filters.
func (m *modelWithCapabilities) RunHTTPOptions(opts *genai.HTTPOptions) *genai.HTTPOptions {
	if filter, ok := m.model.(interface {
		RunHTTPOptions(*genai.HTTPOptions) *genai.HTTPOptions
	}); ok {
		return filter.RunHTTPOptions(opts)
	}
	return opts
}

func (m *modelWithCapabilities) RunLabels(labels map[string]string) map[string]string {
	if filter, ok := m.model.(interface {
		RunLabels(map[string]string) map[string]string
	}); ok {
		return filter.RunLabels(labels)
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
