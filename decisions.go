// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

package llmux

import (
	"bytes"
	"cmp"
	"encoding/json/jsontext"
	json "encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"mime"
	"net/http"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/kelindar/llmux/chat"
	"github.com/kelindar/llmux/decision"
)

func (h *Handler) serveDecision(w http.ResponseWriter, r *http.Request, systemOne bool) {
	switch {
	case h.decider == nil:
		writeProtocolError(w, protocolChat, notFoundError())
		return
	case r.Method != http.MethodPost:
		w.Header().Set("Allow", http.MethodPost)
		writeProtocolError(w, protocolChat, methodError(r.Method))
		return
	}
	if contentType := r.Header.Get("Content-Type"); contentType != "" {
		mediaType, _, err := mime.ParseMediaType(contentType)
		if err != nil || mediaType != "application/json" {
			writeProtocolError(w, protocolChat, chat.Unsupported("content_type", "decisions require application/json"))
			return
		}
	}
	if encoding := r.Header.Get("Content-Encoding"); encoding != "" && !strings.EqualFold(encoding, "identity") {
		writeProtocolError(w, protocolChat, &chat.Error{
			Status: http.StatusUnsupportedMediaType, Type: "invalid_request_error", Code: "unsupported",
			Param: "content_encoding", Message: "compressed decision requests are not supported",
		})
		return
	}
	body, err := h.readBody(w, r, h.limits.MaxRequestBytes)
	if err != nil {
		writeProtocolError(w, protocolChat, err)
		return
	}
	req, err := decodeDecision(body, systemOne)
	if err != nil {
		if api := asAPIError(err); systemOne && api.Status == http.StatusUnprocessableEntity {
			writeJSON(w, api.Status, systemOneValidationError{Detail: []systemOneIssue{{
				Location: []string{"body", api.Param}, Message: api.Message, Type: "value_error",
			}}})
		} else {
			writeProtocolError(w, protocolChat, err)
		}
		return
	}
	result, err := h.decider.Decide(r.Context(), req)
	if err == nil {
		err = validateDecisionResult(req, result, systemOne)
	}
	if err != nil {
		h.logError(r.Context(), err)
		writeProtocolError(w, protocolChat, err)
		return
	}
	result.Model = cmp.Or(result.Model, req.Model)
	if systemOne {
		writeJSON(w, http.StatusOK, encodeSystemOne(req, result))
		return
	}
	writeJSON(w, http.StatusOK, encodeOpenAIDecision(req, result))
}

func validateDecisionResult(req decision.Request, result decision.Result, systemOne bool) error {
	switch {
	case result.Model != "" && (strings.TrimSpace(result.Model) == "" || !utf8.ValidString(result.Model)):
		return errors.New("decide: invalid model name")
	case len(result.Answers) != len(req.Questions):
		return fmt.Errorf("decide: got %d answers for %d questions", len(result.Answers), len(req.Questions))
	}
	u := result.Usage
	switch err := (chat.Outcome{Usage: &u}).Validate(); {
	case err != nil:
		return fmt.Errorf("decide: %w", err)
	case !systemOne && (max(u.Input, u.Output, u.Total, u.Cached, u.Reasoning) > math.MaxInt32 ||
		(u.Total == 0 && int64(u.Input)+int64(u.Output) > math.MaxInt32)):
		return errors.New("decide: usage exceeds OpenAI's token count range")
	}
	for i, answer := range result.Answers {
		question := req.Questions[i]
		switch {
		case answer.Refused && systemOne:
			return fmt.Errorf("decide: System One cannot encode a refusal for question %d", i+1)
		case answer.Refused:
		case question.Type == decision.Binary:
			if !validDecisionProbability(answer.Probability) {
				return fmt.Errorf("decide: invalid binary probability for question %d", i+1)
			}
		default:
			if !validDecisionProbability(answer.Confidence) || len(answer.Probabilities) != len(question.Choices) {
				return fmt.Errorf("decide: invalid choice answer for question %d", i+1)
			}
			var total float64
			for _, probability := range answer.Probabilities {
				if !validDecisionProbability(probability) {
					return fmt.Errorf("decide: invalid choice probability for question %d", i+1)
				}
				total += probability
			}
			if math.Abs(total-1) > 1e-6 {
				return fmt.Errorf("decide: probabilities for question %d sum to %g", i+1, total)
			}
		}
	}
	return nil
}

func validDecisionProbability(probability float64) bool { return probability >= 0 && probability <= 1 }

type openAIDecisionRequest struct {
	Model     string           `json:"model"`
	Input     jsontext.Value   `json:"input"`
	Questions []openAIQuestion `json:"questions"`
}

type openAIQuestion struct {
	Name         string            `json:"name"`
	Type         string            `json:"type"`
	Instructions string            `json:"instructions"`
	Choices      []decision.Option `json:"choices"`
}

type systemOneRequest struct {
	Model     string                       `json:"model"`
	State     jsontext.Value               `json:"state"`
	Questions map[string]systemOneQuestion `json:"questions"`
}

type systemOneQuestion struct {
	Type         string             `json:"type"`
	Instructions string             `json:"instructions"`
	Criteria     map[string]*string `json:"criteria"`
}

func decodeDecision(body []byte, systemOne bool) (decision.Request, error) {
	if systemOne {
		req, err := decodeSystemOne(body)
		if api, ok := errors.AsType[*chat.Error](err); ok && api.Param != "body" {
			api.Status = http.StatusUnprocessableEntity
		}
		return req, err
	}
	var wire openAIDecisionRequest
	switch err := json.Unmarshal(body, &wire, json.RejectUnknownMembers(true)); {
	case err != nil:
		return decision.Request{}, fmtError("body", "invalid OpenAI Decisions request", err)
	case wire.Input.Kind() != '"':
		return decision.Request{}, chat.Invalid("input", "input must be a JSON string")
	}
	req, err := newDecisionRequest(wire.Model, wire.Input, len(wire.Questions))
	if err != nil {
		return decision.Request{}, err
	}
	names := make(map[string]struct{}, len(wire.Questions))
	for i, q := range wire.Questions {
		if strings.TrimSpace(q.Instructions) == "" {
			return decision.Request{}, questionError(i, "instructions are required")
		}
		if q.Name != "" {
			if _, exists := names[q.Name]; exists {
				return decision.Request{}, questionError(i, "names must be unique")
			}
			names[q.Name] = struct{}{}
		}
		question := decision.Question{Name: q.Name, Instructions: q.Instructions}
		switch q.Type {
		case "predicate":
			if q.Choices != nil {
				return decision.Request{}, questionError(i, "predicate questions cannot have choices")
			}
			question.Type = decision.Binary
		case "choice":
			if err := validateDecisionChoices(q.Choices); err != nil {
				return decision.Request{}, questionError(i, err.Error())
			}
			question.Type, question.Choices = decision.Choice, q.Choices
		default:
			return decision.Request{}, questionError(i, "type must be predicate or choice")
		}
		req.Questions = append(req.Questions, question)
	}
	return req, nil
}

func decodeSystemOne(body []byte) (decision.Request, error) {
	var wire systemOneRequest
	if err := json.Unmarshal(body, &wire, json.RejectUnknownMembers(true)); err != nil {
		if _, ok := errors.AsType[*json.SemanticError](err); ok {
			return decision.Request{}, fmtError("request", "invalid System One request fields", err)
		}
		return decision.Request{}, fmtError("body", "invalid System One JSON", err)
	}
	switch wire.State.Kind() {
	case '"':
	case '[', '{':
		if err := validateDecisionState(wire.State); err != nil {
			return decision.Request{}, fmtError("body", err.Error(), err)
		}
	default:
		return decision.Request{}, chat.Invalid("state", "state must be a JSON string, object, or array")
	}
	req, err := newDecisionRequest(wire.Model, wire.State, len(wire.Questions))
	if err != nil {
		return decision.Request{}, err
	}
	for i, name := range slices.Sorted(maps.Keys(wire.Questions)) {
		if strings.TrimSpace(name) == "" {
			return decision.Request{}, questionError(i, "a nonblank question name is required")
		}
		q := wire.Questions[name]
		question := decision.Question{Name: name, Instructions: q.Instructions}
		hasCriteria := false
		switch q.Type {
		case "noul":
			question.Type = decision.Binary
			for key, value := range q.Criteria {
				switch {
				case value == nil:
					return decision.Request{}, questionError(i, "noul criteria must be strings")
				case key == "true":
					question.Yes = *value
				case key == "false":
					question.No = *value
				default:
					return decision.Request{}, questionError(i, "noul criteria must use true and false keys")
				}
				hasCriteria = hasCriteria || strings.TrimSpace(*value) != ""
			}
		case "choice":
			if !validDecisionChoiceCount(len(q.Criteria)) {
				return decision.Request{}, questionError(i, "choice requires 2 to 255 options")
			}
			question.Type = decision.Choice
			question.Choices = make([]decision.Option, 0, len(q.Criteria))
			for _, key := range slices.Sorted(maps.Keys(q.Criteria)) {
				value := q.Criteria[key]
				if strings.TrimSpace(key) == "" || value == nil {
					return decision.Request{}, questionError(i, "choice criteria require nonblank names and string descriptions")
				}
				question.Choices = append(question.Choices, decision.Option{Value: key, Description: *value})
				hasCriteria = hasCriteria || strings.TrimSpace(*value) != ""
			}
		default:
			return decision.Request{}, questionError(i, "type must be noul or choice")
		}
		if !hasCriteria && strings.TrimSpace(q.Instructions) == "" {
			return decision.Request{}, questionError(i, "instructions or criteria are required")
		}
		req.Questions = append(req.Questions, question)
	}
	return req, nil
}

func newDecisionRequest(model string, input jsontext.Value, count int) (decision.Request, error) {
	switch {
	case strings.TrimSpace(model) == "":
		return decision.Request{}, chat.Invalid("model", "model is required")
	case count < 1 || count > 400:
		return decision.Request{}, chat.Invalid("questions", "1 to 400 questions are required")
	}
	return decision.Request{Model: model, Input: input, Questions: make([]decision.Question, 0, count)}, nil
}

func questionError(index int, message string) *chat.Error {
	return chat.Invalid(fmt.Sprintf("questions[%d]", index), message)
}

func validDecisionChoiceCount(count int) bool { return count >= 2 && count <= 255 }

func validateDecisionChoices(choices []decision.Option) error {
	if !validDecisionChoiceCount(len(choices)) {
		return errors.New("choice requires 2 to 255 options")
	}
	seen := make(map[any]struct{}, len(choices))
	for _, choice := range choices {
		switch choice.Value.(type) {
		case string, bool:
		default:
			return errors.New("choice values must be strings or booleans")
		}
		if _, exists := seen[choice.Value]; exists {
			return errors.New("choice values must be unique")
		}
		seen[choice.Value] = struct{}{}
	}
	return nil
}

func validateDecisionState(state jsontext.Value) error {
	decoder := jsontext.NewDecoder(bytes.NewReader(state))
	for {
		switch token, err := decoder.ReadToken(); {
		case err == io.EOF:
			return nil
		case err != nil || decoder.StackDepth() > 64:
			return errors.New("state must be JSON with at most 64 nested levels")
		case token.Kind() == '0':
			if _, err := strconv.ParseFloat(token.String(), 64); err != nil {
				return errors.New("state numbers must be finite")
			}
		}
	}
}

type openAIDecisionResponse struct {
	Model   string              `json:"model"`
	Answers []openAIAnswer      `json:"answers"`
	Usage   openAIDecisionUsage `json:"usage"`
}

type openAIAnswer struct {
	Type          string              `json:"type"`
	Name          *string             `json:"name"`
	Probability   *float64            `json:"probability,omitzero"`
	Choice        any                 `json:"choice,omitzero"`
	Probabilities []openAIProbability `json:"probabilities,omitempty"`
	Confidence    *float64            `json:"confidence,omitzero"`
}

type openAIProbability struct {
	Value       any     `json:"value"`
	Probability float64 `json:"probability"`
}

type decisionUsage struct {
	Input  int `json:"input_tokens"`
	Output int `json:"output_tokens"`
}

type openAIDecisionUsage struct {
	decisionUsage `json:",inline"`
	Total         int `json:"total_tokens"`
	InputDetails  struct {
		Cached     int `json:"cached_tokens"`
		CacheWrite int `json:"cache_write_tokens"`
	} `json:"input_tokens_details"`
	OutputDetails struct {
		Reasoning int `json:"reasoning_tokens"`
	} `json:"output_tokens_details"`
}

type systemOneResponse struct {
	Model   string                     `json:"model"`
	Answers map[string]systemOneAnswer `json:"answers"`
	Usage   decisionUsage              `json:"usage"`
}

type systemOneAnswer struct {
	Type          string             `json:"type"`
	Noul          *float64           `json:"noul,omitzero"`
	Choice        string             `json:"choice,omitempty"`
	Probabilities map[string]float64 `json:"probabilities,omitempty"`
	Confidence    *float64           `json:"confidence,omitzero"`
}

type systemOneValidationError struct {
	Detail []systemOneIssue `json:"detail"`
}

type systemOneIssue struct {
	Location []string `json:"loc"`
	Message  string   `json:"msg"`
	Type     string   `json:"type"`
}

func encodeOpenAIDecision(req decision.Request, result decision.Result) openAIDecisionResponse {
	usage := result.Usage
	response := openAIDecisionResponse{Model: result.Model, Answers: make([]openAIAnswer, len(result.Answers))}
	response.Usage.decisionUsage = decisionUsage{Input: usage.Input, Output: usage.Output}
	response.Usage.Total = cmp.Or(usage.Total, usage.Input+usage.Output)
	response.Usage.InputDetails.Cached = usage.Cached
	response.Usage.OutputDetails.Reasoning = usage.Reasoning
	for i := range result.Answers {
		question, answer := &req.Questions[i], &result.Answers[i]
		wire := &response.Answers[i]
		if question.Name != "" {
			wire.Name = &question.Name
		}
		switch {
		case answer.Refused:
			wire.Type = "refusal"
		case question.Type == decision.Binary:
			wire.Type, wire.Probability = "predicate", &answer.Probability
		default:
			wire.Type, wire.Confidence = "choice", &answer.Confidence
			wire.Probabilities = make([]openAIProbability, len(question.Choices))
			for j, option := range question.Choices {
				wire.Probabilities[j] = openAIProbability{Value: option.Value, Probability: answer.Probabilities[j]}
			}
			wire.Choice = question.Choices[winningChoice(answer.Probabilities)].Value
		}
	}
	return response
}

func encodeSystemOne(req decision.Request, result decision.Result) systemOneResponse {
	response := systemOneResponse{
		Model: result.Model, Answers: make(map[string]systemOneAnswer, len(result.Answers)),
		Usage: decisionUsage{Input: result.Usage.Input, Output: result.Usage.Output},
	}
	for i := range result.Answers {
		question, answer := req.Questions[i], &result.Answers[i]
		if question.Type == decision.Binary {
			response.Answers[question.Name] = systemOneAnswer{Type: "noul", Noul: &answer.Probability}
			continue
		}
		probabilities := make(map[string]float64, len(question.Choices))
		for j, option := range question.Choices {
			probabilities[option.Value.(string)] = answer.Probabilities[j]
		}
		response.Answers[question.Name] = systemOneAnswer{
			Type: "choice", Confidence: &answer.Confidence, Probabilities: probabilities,
			Choice: question.Choices[winningChoice(answer.Probabilities)].Value.(string),
		}
	}
	return response
}

func winningChoice(probabilities []float64) int {
	winner := 0
	for i := 1; i < len(probabilities); i++ {
		if probabilities[i] > probabilities[winner] {
			winner = i
		}
	}
	return winner
}
