package googleadk

import (
	"context"
	"errors"
	"net/http"
	"reflect"
	"strings"

	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/gemini"
	"google.golang.org/genai"
)

// Embedding model.LLM promotes Capabilities on ADK v2.9 and later. This keeps
// the method signature compatible with ADK v2.6, where the return type is
// absent. TemporalModel and FakeModel define their own Name and GenerateContent.
type modelCapabilityDelegate = model.LLM

var nativeSchemaDelegate, toolSchemaDelegate = initCapabilityDelegates()

func initCapabilityDelegates() (model.LLM, model.LLM) {
	if _, ok := reflect.TypeFor[model.LLM]().MethodByName("Capabilities"); !ok {
		return nil, nil
	}
	// ADK reports native schema-with-tools support for Gemma on the Gemini API
	// and uses its structured-response tool for Gemini. Construct both models
	// once outside Workflow execution, with a transport that rejects requests.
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

func defaultCapabilityDelegate(name string) model.LLM {
	// Preserve how ADK before v2.9 selected the structured-output strategy
	// for models wrapped by this plugin, including qualified model names.
	modelName := name[strings.LastIndexByte(name, '/')+1:]
	if strings.HasPrefix(strings.ToLower(modelName), "gemini-") {
		return toolSchemaDelegate
	}
	return nativeSchemaDelegate
}
