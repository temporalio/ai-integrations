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

// AsLLM adapts a model to the installed version of ADK. Models that already
// implement model.LLM are returned directly. On ADK v2.9, Gemini model names
// use ADK's structured-response tool when both an output schema and tools are
// configured. Other model names use a native schema. Pass
// WithNativeOutputSchemaAndTools to NewModel to override this default.
func AsLLM(m Model) model.LLM {
	if llm, ok := m.(model.LLM); ok {
		return llm
	}

	if fake, ok := m.(*FakeModel); ok {
		return fake.asLLM()
	}

	delegate := defaultCapabilityDelegate(m.Name())
	if temporalModel, ok := m.(*TemporalModel); ok && temporalModel.nativeOutputSchema != nil {
		delegate = capabilityDelegate(*temporalModel.nativeOutputSchema)
	}
	return &modelWithCapabilities{LLM: delegate, model: m}
}

func defaultCapabilityDelegate(name string) model.LLM {
	// Preserve the pre-v2.9 strategy for model names, including qualified names.
	modelName := name[strings.LastIndexByte(name, '/')+1:]
	return capabilityDelegate(!geminiNameRE.MatchString(modelName))
}

func capabilityDelegate(nativeSchema bool) model.LLM {
	if nativeSchema {
		return nativeSchemaDelegate
	}
	return toolSchemaDelegate
}

func (m *FakeModel) asLLM() model.LLM {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.llm == nil {
		m.llm = &modelWithCapabilities{LLM: defaultCapabilityDelegate(m.name), model: m}
	}
	return m.llm
}

// Embedding model.LLM supplies Capabilities on ADK v2.9 without referring
// to the return type that was absent in earlier versions. Name and
// GenerateContent always go to the wrapped model.
type modelWithCapabilities struct {
	model.LLM
	model Model
}

func (m *modelWithCapabilities) Name() string { return m.model.Name() }

func (m *modelWithCapabilities) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	return m.model.GenerateContent(ctx, req, stream)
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
