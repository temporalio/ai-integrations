package googleadk

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"google.golang.org/adk/v2/model"
)

// TestRequestForModel covers the name the worker-side model is asked for: its
// own name when the request still carries the TemporalModel's name, and the
// request's name otherwise.
func TestRequestForModel(t *testing.T) {
	for _, tc := range []struct {
		name, temporalModel, requestModel, workerModel, want string
	}{
		{name: "alias", temporalModel: "fast", requestModel: "fast", workerModel: "gemini-2.5-flash", want: "gemini-2.5-flash"},
		{name: "same name", temporalModel: "gemini-2.5-flash", requestModel: "gemini-2.5-flash", workerModel: "gemini-2.5-flash", want: "gemini-2.5-flash"},
		{name: "callback changed it", temporalModel: "fast", requestModel: "gemini-2.5-pro", workerModel: "gemini-2.5-flash", want: "gemini-2.5-pro"},
		{name: "callback cleared it", temporalModel: "fast", requestModel: "", workerModel: "gemini-2.5-flash", want: ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			req := &model.LLMRequest{Model: tc.requestModel}
			got := requestForModel(req, AsLLM(NewFakeModel().WithName(tc.workerModel)), tc.temporalModel)
			assert.Equal(t, tc.want, got.Model)
			assert.Equal(t, tc.requestModel, req.Model, "the Activity's input is not changed")
		})
	}
}
