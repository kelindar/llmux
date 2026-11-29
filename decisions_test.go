// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

package llmux

import (
	"context"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/kelindar/llmux/chat"
	"github.com/kelindar/llmux/decision"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const (
	openAIPredicate = `{"model":"guard","input":"sample","questions":[{"type":"predicate","instructions":"Does it pass?"}]}`
	systemOneNoul   = `{"model":"guard","state":"sample","questions":{"check":{"type":"noul","instructions":"Does it pass?"}}}`
)

func TestDecisionProtocols(t *testing.T) {
	t.Run("OpenAI preserves order and typed values", func(t *testing.T) {
		handler := New(nil, WithDecider(decision.DeciderFunc(func(_ context.Context, req decision.Request) (decision.Result, error) {
			assert.Equal(t, "guard", req.Model)
			assert.JSONEq(t, `"sample"`, string(req.Input))
			assert.Equal(t, []decision.Question{
				{Name: "z\n", Type: decision.Binary, Instructions: "Does it pass?"},
				{Name: "a", Type: decision.Choice, Instructions: "Pick the exact type.", Choices: []decision.Option{
					{Value: false}, {Value: "false", Description: "Text"},
				}},
				{Type: decision.Binary, Instructions: "Can you answer?"},
			}, req.Questions)
			return decision.Result{Model: "guard\"v1", Usage: chat.Usage{Input: 10, Output: 3, Total: 13, Cached: 2, Reasoning: 1}, Answers: []decision.Answer{
				{Probability: 0},
				{Probabilities: []float64{0.5, 0.5}, Confidence: 0.4},
				{Refused: true},
			}}, nil
		})))
		recorder := postJSON(t, handler, "/decisions", `{"model":"guard","input":"sample","questions":[
			{"name":"z\n","type":"predicate","instructions":"Does it pass?"},
			{"name":"a","type":"choice","instructions":"Pick the exact type.","choices":[{"value":false},{"value":"false","description":"Text"}]},
			{"type":"predicate","instructions":"Can you answer?"}
		]}`, nil)
		require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
		body := decodeResponse(t, recorder)
		assert.Equal(t, "guard\"v1", body["model"])
		usage := body["usage"].(map[string]any)
		assert.Equal(t, float64(10), usage["input_tokens"])
		assert.Equal(t, float64(3), usage["output_tokens"])
		assert.Equal(t, float64(13), usage["total_tokens"])
		assert.Equal(t, float64(2), usage["input_tokens_details"].(map[string]any)["cached_tokens"])
		assert.Equal(t, float64(1), usage["output_tokens_details"].(map[string]any)["reasoning_tokens"])
		assert.Equal(t, []any{
			map[string]any{"type": "predicate", "name": "z\n", "probability": float64(0)},
			map[string]any{"type": "choice", "name": "a", "choice": false, "confidence": 0.4, "probabilities": []any{
				map[string]any{"value": false, "probability": 0.5},
				map[string]any{"value": "false", "probability": 0.5},
			}},
			map[string]any{"type": "refusal", "name": nil},
		}, body["answers"])
	})

	t.Run("System One preserves named results", func(t *testing.T) {
		handler := New(nil, WithDecider(decision.DeciderFunc(func(_ context.Context, req decision.Request) (decision.Result, error) {
			assert.Equal(t, "guard", req.Model)
			assert.JSONEq(t, `{"message":"sample"}`, string(req.Input))
			assert.Equal(t, []decision.Question{
				{Name: "a", Type: decision.Binary, Instructions: "Check", Yes: "Matches", No: "Other"},
				{Name: "z\\", Type: decision.Choice, Choices: []decision.Option{
					{Value: "billing", Description: "Billing"}, {Value: "support\"é", Description: "Support"},
				}},
			}, req.Questions)
			return decision.Result{Usage: chat.Usage{Input: 10, Output: 3, Total: 13}, Answers: []decision.Answer{
				{Probability: 1}, {Probabilities: []float64{0.25, 0.75}, Confidence: 0.8},
			}}, nil
		})))
		recorder := postJSON(t, handler, "/systemone", `{"model":"guard","state":{"message":"sample"},"questions":{
			"z\\":{"type":"choice","criteria":{"support\"é":"Support","billing":"Billing"}},
			"a":{"type":"noul","instructions":"Check","criteria":{"true":"Matches","false":"Other"}}
		}}`, nil)
		require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
		body := decodeResponse(t, recorder)
		assert.Equal(t, "guard", body["model"])
		assert.Equal(t, map[string]any{"input_tokens": float64(10), "output_tokens": float64(3)}, body["usage"])
		assert.Equal(t, map[string]any{
			"a": map[string]any{"type": "noul", "noul": float64(1)},
			"z\\": map[string]any{"type": "choice", "choice": "support\"é", "confidence": 0.8,
				"probabilities": map[string]any{"billing": 0.25, "support\"é": 0.75}},
		}, body["answers"])
	})

	t.Run("OpenAI derives omitted token total", func(t *testing.T) {
		handler := New(nil, WithDecider(decision.DeciderFunc(func(context.Context, decision.Request) (decision.Result, error) {
			return decision.Result{Answers: []decision.Answer{{Probability: 0.8}}, Usage: chat.Usage{Input: 7, Output: 3}}, nil
		})))
		recorder := postJSON(t, handler, "/decisions", openAIPredicate, map[string]string{"Content-Type": "application/json; charset=utf-8"})
		require.Equal(t, http.StatusOK, recorder.Code, recorder.Body.String())
		usage := decodeResponse(t, recorder)["usage"].(map[string]any)
		assert.Equal(t, float64(10), usage["total_tokens"])
	})
}

func TestDecisionRequests(t *testing.T) {
	t.Run("routes and body limit", func(t *testing.T) {
		disabled := New(nil)
		enabled := New(nil, WithLimits(chat.Limits{MaxRequestBytes: 8}), WithDecider(decision.DeciderFunc(func(context.Context, decision.Request) (decision.Result, error) {
			t.Fatal("invalid request reached the decider")
			return decision.Result{}, nil
		})))
		for _, path := range []string{"/decisions", "/systemone"} {
			assert.Equal(t, http.StatusNotFound, postJSON(t, disabled, path, `{}`, nil).Code)
			assert.Equal(t, http.StatusRequestEntityTooLarge, postJSON(t, enabled, path, strings.Repeat("x", 9), nil).Code)
			assert.Equal(t, http.StatusUnsupportedMediaType, postJSON(t, enabled, path, `{}`, map[string]string{"Content-Encoding": "gzip"}).Code)
			assert.Equal(t, http.StatusBadRequest, postJSON(t, enabled, path, `{}`, map[string]string{"Content-Type": "text/plain"}).Code)
			recorder := httptest.NewRecorder()
			enabled.ServeHTTP(recorder, httptest.NewRequest(http.MethodGet, path, nil))
			assert.Equal(t, http.StatusMethodNotAllowed, recorder.Code)
			assert.Equal(t, http.MethodPost, recorder.Header().Get("Allow"))
		}
	})

	for _, tc := range []struct {
		name, path, body string
		status           int
	}{
		{"malformed JSON", "/decisions", `{"model":`, 400},
		{"unknown field", "/decisions", `{"extra":true,"model":"guard","input":"sample","questions":[{"type":"predicate","instructions":"Check"}]}`, 400},
		{"missing input", "/decisions", `{"model":"guard","questions":[{"type":"predicate","instructions":"Check"}]}`, 400},
		{"missing model", "/decisions", `{"input":"sample","questions":[{"type":"predicate","instructions":"Check"}]}`, 400},
		{"empty questions", "/decisions", `{"model":"guard","input":"sample","questions":[]}`, 400},
		{"missing instructions", "/decisions", `{"model":"guard","input":"sample","questions":[{"type":"predicate"}]}`, 400},
		{"reused question name", "/decisions", `{"model":"guard","input":"sample","questions":[{"type":"predicate","instructions":"Check","name":"same"},{"type":"predicate","instructions":"Check again","name":"same"}]}`, 400},
		{"predicate with choices", "/decisions", `{"model":"guard","input":"sample","questions":[{"type":"predicate","instructions":"Check","choices":[{"value":"yes"},{"value":"no"}]}]}`, 400},
		{"unsupported score", "/decisions", `{"model":"guard","input":"sample","questions":[{"type":"score","instructions":"Check"}]}`, 400},
		{"one OpenAI choice", "/decisions", `{"model":"guard","input":"sample","questions":[{"type":"choice","instructions":"Pick","choices":[{"value":"only"}]}]}`, 400},
		{"duplicate choice", "/decisions", `{"model":"guard","input":"sample","questions":[{"type":"choice","instructions":"Pick","choices":[{"value":false},{"value":false}]}]}`, 400},
		{"null choice", "/decisions", `{"model":"guard","input":"sample","questions":[{"type":"choice","instructions":"Pick","choices":[{"value":null},{"value":"other"}]}]}`, 400},
		{"invalid state", "/systemone", `{"model":"guard","state":true,"questions":{"check":{"type":"noul","instructions":"Check"}}}`, 422},
		{"wrong field type", "/systemone", `{"model":"guard","state":"sample","questions":[]}`, 422},
		{"empty named questions", "/systemone", `{"model":"guard","state":"sample","questions":{}}`, 422},
		{"blank question name", "/systemone", `{"model":"guard","state":"sample","questions":{" ":{"type":"noul","instructions":"Check"}}}`, 422},
		{"nonfinite state number", "/systemone", `{"model":"guard","state":{"number":1e400},"questions":{"check":{"type":"noul","instructions":"Check"}}}`, 400},
		{"excessive state nesting", "/systemone", `{"model":"guard","state":` + strings.Repeat("[", 65) + "0" + strings.Repeat("]", 65) + `,"questions":{"check":{"type":"noul","instructions":"Check"}}}`, 400},
		{"duplicate question", "/systemone", `{"model":"guard","state":"sample","questions":{"check":{"type":"noul","instructions":"Check"},"check":{"type":"noul","instructions":"Again"}}}`, 400},
		{"invalid binary criteria", "/systemone", `{"model":"guard","state":"sample","questions":{"check":{"type":"noul","instructions":"Check","criteria":{"maybe":"Unclear"}}}}`, 422},
		{"null binary criterion", "/systemone", `{"model":"guard","state":"sample","questions":{"check":{"type":"noul","instructions":"Check","criteria":{"true":null}}}}`, 422},
		{"null choice criterion", "/systemone", `{"model":"guard","state":"sample","questions":{"route":{"type":"choice","criteria":{"a":null,"b":"Second"}}}}`, 422},
		{"unsupported question kind", "/systemone", `{"model":"guard","state":"sample","questions":{"check":{"type":"score","instructions":"Check"}}}`, 422},
		{"missing question context", "/systemone", `{"model":"guard","state":"sample","questions":{"check":{"type":"noul"}}}`, 422},
		{"one choice", "/systemone", `{"model":"guard","state":"sample","questions":{"route":{"type":"choice","instructions":"Pick","criteria":{"only":"Only one"}}}}`, 422},
	} {
		t.Run(tc.name, func(t *testing.T) {
			handler := New(nil, WithDecider(decision.DeciderFunc(func(context.Context, decision.Request) (decision.Result, error) {
				t.Fatal("invalid request reached the decider")
				return decision.Result{}, nil
			})))
			recorder := postJSON(t, handler, tc.path, tc.body, nil)
			require.Equal(t, tc.status, recorder.Code, recorder.Body.String())
			if tc.status == http.StatusUnprocessableEntity {
				detail, ok := decodeResponse(t, recorder)["detail"].([]any)
				require.True(t, ok)
				require.NotEmpty(t, detail)
				assert.Contains(t, detail[0], "loc")
				assert.Contains(t, detail[0], "msg")
				assert.Contains(t, detail[0], "type")
			}
		})
	}
}

func TestDecisionResults(t *testing.T) {
	const choice = `{"model":"guard","input":"sample","questions":[{"type":"choice","instructions":"Pick","choices":[{"value":"one"},{"value":"two"}]}]}`
	for _, tc := range []struct {
		name, path, body string
		model            string
		answers          []decision.Answer
		usage            chat.Usage
		err              error
	}{
		{name: "backend error", path: "/decisions", body: openAIPredicate, err: errors.New("private backend error")},
		{name: "missing answer", path: "/decisions", body: openAIPredicate},
		{name: "blank result model", path: "/decisions", body: openAIPredicate, model: " ", answers: []decision.Answer{{Probability: 0.5}}},
		{name: "negative token usage", path: "/decisions", body: openAIPredicate, usage: chat.Usage{Input: -1}, answers: []decision.Answer{{Probability: 0.5}}},
		{name: "implied token total out of range", path: "/decisions", body: openAIPredicate, usage: chat.Usage{Input: math.MaxInt32, Output: 1}, answers: []decision.Answer{{Probability: 0.5}}},
		{name: "invalid binary probability", path: "/decisions", body: openAIPredicate, answers: []decision.Answer{{Probability: math.NaN()}}},
		{name: "missing choice probability", path: "/decisions", body: choice, answers: []decision.Answer{{Probabilities: []float64{1}}}},
		{name: "choice probability out of range", path: "/decisions", body: choice, answers: []decision.Answer{{Probabilities: []float64{-0.25, 1.25}}}},
		{name: "invalid distribution", path: "/decisions", body: choice, answers: []decision.Answer{{Probabilities: []float64{0.5, 0.25}}}},
		{name: "invalid confidence", path: "/decisions", body: choice, answers: []decision.Answer{{Probabilities: []float64{0.5, 0.5}, Confidence: 1.1}}},
		{name: "System One refusal", path: "/systemone", body: systemOneNoul, answers: []decision.Answer{{Refused: true}}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			handler := New(nil, WithDecider(decision.DeciderFunc(func(context.Context, decision.Request) (decision.Result, error) {
				return decision.Result{Model: tc.model, Answers: tc.answers, Usage: tc.usage}, tc.err
			})))
			recorder := postJSON(t, handler, tc.path, tc.body, nil)
			assert.Equal(t, http.StatusInternalServerError, recorder.Code, recorder.Body.String())
			assert.NotContains(t, recorder.Body.String(), "private backend error")
		})
	}
}
