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
	internalprotocol "github.com/kelindar/llmux/internal/protocol"
	internalwire "github.com/kelindar/llmux/internal/wire"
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
	body := h.readProtocolBody(w, r, protocolChat)
	if body == nil {
		return
	}
	req, invalid := decodeDecision(body, systemOne)
	switch {
	case invalid == nil:
	case systemOne && invalid.Param != "body":
		internalprotocol.WriteJSON(w, http.StatusUnprocessableEntity, map[string][]map[string]any{"detail": {{
			"loc": [2]string{"body", invalid.Param}, "msg": invalid.Message, "type": "value_error",
		}}})
		return
	default:
		writeProtocolError(w, protocolChat, invalid)
		return
	}
	result, err := h.decider.Decide(r.Context(), req)
	if err == nil {
		var response jsontext.Value
		response, err = encodeDecision(req, result, systemOne)
		if err == nil {
			internalprotocol.WriteJSON(w, http.StatusOK, response)
			return
		}
	}
	h.logError(r.Context(), err)
	writeProtocolError(w, protocolChat, err)
}

func decodeDecision(body []byte, systemOne bool) (decision.Request, *chat.Error) {
	if systemOne {
		return decodeSystemOne(body)
	}
	var req decision.Request
	switch err := json.Unmarshal(body, &req, json.RejectUnknownMembers(true)); {
	case err != nil:
		return decision.Request{}, internalwire.Error("body", "invalid OpenAI Decisions request", err)
	case req.Input.Kind() != '"':
		return decision.Request{}, chat.Invalid("input", "input must be a JSON string")
	}
	if err := validateDecisionRequest(req.Model, len(req.Questions)); err != nil {
		return decision.Request{}, err
	}
	names := make(map[string]struct{}, len(req.Questions))
	for i := range req.Questions {
		q := &req.Questions[i]
		switch _, exists := names[q.Name]; {
		case strings.TrimSpace(q.Instructions) == "":
			return decision.Request{}, questionError(i, "instructions are required")
		case exists:
			return decision.Request{}, questionError(i, "names must be unique")
		case q.Name != "":
			names[q.Name] = struct{}{}
		}
		switch q.Type {
		case "predicate":
			if q.Choices != nil {
				return decision.Request{}, questionError(i, "predicate questions cannot have choices")
			}
			q.Type = decision.Binary
		case decision.Choice:
			if !validDecisionChoiceCount(len(q.Choices)) {
				return decision.Request{}, questionError(i, "choice requires 2 to 255 options")
			}
			seen := make(map[any]struct{}, len(q.Choices))
			for _, choice := range q.Choices {
				switch value := choice.Value; value.(type) {
				case string, bool:
					if _, exists := seen[value]; exists {
						return decision.Request{}, questionError(i, "choice values must be unique")
					}
					seen[value] = struct{}{}
				default:
					return decision.Request{}, questionError(i, "choice values must be strings or booleans")
				}
			}
		default:
			return decision.Request{}, questionError(i, "type must be predicate or choice")
		}
	}
	return req, nil
}

func decodeSystemOne(body []byte) (decision.Request, *chat.Error) {
	var wire struct {
		Model     string         `json:"model"`
		State     jsontext.Value `json:"state"`
		Questions map[string]struct {
			Type         string             `json:"type"`
			Instructions string             `json:"instructions"`
			Criteria     map[string]*string `json:"criteria"`
		} `json:"questions"`
	}
	if err := json.Unmarshal(body, &wire, json.RejectUnknownMembers(true)); err != nil {
		if _, ok := errors.AsType[*json.SemanticError](err); ok {
			return decision.Request{}, internalwire.Error("request", "invalid System One request fields", err)
		}
		return decision.Request{}, internalwire.Error("body", "invalid System One JSON", err)
	}
	switch wire.State.Kind() {
	case '"':
	case '[', '{':
		decoder := jsontext.NewDecoder(bytes.NewReader(wire.State))
		for decoder.PeekKind() != 0 {
			switch token, err := decoder.ReadToken(); {
			case err != nil || decoder.StackDepth() > 64:
				return decision.Request{}, chat.Invalid("body", "state must be JSON with at most 64 nested levels")
			case token.Kind() == '0':
				if _, err := strconv.ParseFloat(token.String(), 64); err != nil {
					return decision.Request{}, chat.Invalid("body", "state numbers must be finite")
				}
			}
		}
	default:
		return decision.Request{}, chat.Invalid("state", "state must be a JSON string, object, or array")
	}
	if err := validateDecisionRequest(wire.Model, len(wire.Questions)); err != nil {
		return decision.Request{}, err
	}
	req := decision.Request{Model: wire.Model, Input: wire.State, Questions: make([]decision.Question, 0, len(wire.Questions))}
	for i, name := range slices.Sorted(maps.Keys(wire.Questions)) {
		if strings.TrimSpace(name) == "" {
			return decision.Request{}, questionError(i, "a nonblank question name is required")
		}
		q := wire.Questions[name]
		question := decision.Question{Name: name, Instructions: q.Instructions}
		switch q.Type {
		case "noul":
			question.Type = decision.Binary
		case "choice":
			if !validDecisionChoiceCount(len(q.Criteria)) {
				return decision.Request{}, questionError(i, "choice requires 2 to 255 options")
			}
			question.Type = decision.Choice
			question.Choices = make([]decision.Option, 0, len(q.Criteria))
		default:
			return decision.Request{}, questionError(i, "type must be noul or choice")
		}
		hasContext := strings.TrimSpace(q.Instructions) != ""
		for key, value := range q.Criteria {
			switch {
			case question.Type == decision.Choice && (value == nil || strings.TrimSpace(key) == ""):
				return decision.Request{}, questionError(i, "choice criteria require nonblank names and string descriptions")
			case question.Type == decision.Choice:
				question.Choices = append(question.Choices, decision.Option{Value: key, Description: *value})
			case value == nil:
				return decision.Request{}, questionError(i, "noul criteria must be strings")
			case key == "true":
				question.Yes = *value
			case key == "false":
				question.No = *value
			default:
				return decision.Request{}, questionError(i, "noul criteria must use true and false keys")
			}
			hasContext = hasContext || strings.TrimSpace(*value) != ""
		}
		if !hasContext {
			return decision.Request{}, questionError(i, "instructions or criteria are required")
		}
		if question.Type == decision.Choice {
			slices.SortFunc(question.Choices, func(a, b decision.Option) int {
				return strings.Compare(a.Value.(string), b.Value.(string))
			})
		}
		req.Questions = append(req.Questions, question)
	}
	return req, nil
}

func validateDecisionRequest(model string, count int) *chat.Error {
	switch {
	case strings.TrimSpace(model) == "":
		return chat.Invalid("model", "model is required")
	case count < 1 || count > 400:
		return chat.Invalid("questions", "1 to 400 questions are required")
	}
	return nil
}

func questionError(index int, message string) *chat.Error {
	return chat.Invalid(fmt.Sprintf("questions[%d]", index), message)
}

func validDecisionChoiceCount(count int) bool { return count >= 2 && count <= 255 }

func encodeDecision(req decision.Request, result decision.Result, systemOne bool) (jsontext.Value, error) {
	u := result.Usage
	switch {
	case result.Model != "" && (strings.TrimSpace(result.Model) == "" || !utf8.ValidString(result.Model)):
		return nil, errors.New("decide: invalid model name")
	case len(result.Answers) != len(req.Questions):
		return nil, fmt.Errorf("decide: got %d answers for %d questions", len(result.Answers), len(req.Questions))
	}
	total := cmp.Or(int64(u.Total), int64(u.Input)+int64(u.Output))
	switch err := (chat.Outcome{Usage: &u}).Validate(); {
	case err != nil:
		return nil, fmt.Errorf("decide: %w", err)
	case !systemOne && max(int64(max(u.Input, u.Output, u.Cached, u.Reasoning)), total) > math.MaxInt32:
		return nil, errors.New("decide: usage exceeds OpenAI's token count range")
	}

	// The model and request strings have already been validated as UTF-8.
	body, _ := jsontext.AppendQuote(append(make([]byte, 0, 256), `{"model":`...), cmp.Or(result.Model, req.Model))
	body = fmt.Appendf(body, `,"usage":{"input_tokens":%d,"output_tokens":%d`, u.Input, u.Output)
	if systemOne {
		body = append(body, `},"answers":{`...)
	} else {
		body = fmt.Appendf(body, `,"total_tokens":%d,"input_tokens_details":{"cached_tokens":%d,"cache_write_tokens":0},`+
			`"output_tokens_details":{"reasoning_tokens":%d}},"answers":[`, total, u.Cached, u.Reasoning)
	}
	for i, q := range req.Questions {
		if i > 0 {
			body = append(body, ',')
		}
		switch {
		case systemOne:
			body, _ = jsontext.AppendQuote(body, q.Name)
			body = append(body, ':', '{')
		case q.Name == "":
			body = append(body, `{"name":null,`...)
		default:
			body, _ = jsontext.AppendQuote(append(body, `{"name":`...), q.Name)
			body = append(body, ',')
		}
		var err error
		body, err = appendDecisionAnswer(body, q, result.Answers[i], systemOne)
		if err != nil {
			return nil, fmt.Errorf("decide: question %d: %w", i+1, err)
		}
		body = append(body, '}')
	}
	if systemOne {
		return append(body, "}}"...), nil
	}
	return append(body, "]}"...), nil
}

func appendDecisionAnswer(body []byte, q decision.Question, a decision.Answer, systemOne bool) ([]byte, error) {
	switch {
	case a.Refused && systemOne:
		return nil, errors.New("System One cannot encode a refusal")
	case a.Refused:
		return append(body, `"type":"refusal"`...), nil
	case q.Type == decision.Binary && !validDecisionProbability(a.Probability):
		return nil, errors.New("invalid binary probability")
	case q.Type == decision.Binary && systemOne:
		return jsontext.AppendFloat(append(body, `"type":"noul","noul":`...), a.Probability, 64), nil
	case q.Type == decision.Binary:
		return jsontext.AppendFloat(append(body, `"type":"predicate","probability":`...), a.Probability, 64), nil
	case !validDecisionProbability(a.Confidence) || len(a.Probabilities) != len(q.Choices):
		return nil, errors.New("invalid choice answer")
	}
	var sum float64
	for _, p := range a.Probabilities {
		if !validDecisionProbability(p) {
			return nil, errors.New("invalid choice probability")
		}
		sum += p
	}
	if math.Abs(sum-1) > 1e-6 {
		return nil, fmt.Errorf("probabilities sum to %g", sum)
	}
	winner := slices.Index(a.Probabilities, slices.Max(a.Probabilities))
	body = jsontext.AppendFloat(append(body, `"type":"choice","confidence":`...), a.Confidence, 64)
	body = appendDecisionValue(append(body, `,"choice":`...), q.Choices[winner].Value)
	open, close := byte('['), byte(']')
	if systemOne {
		open, close = '{', '}'
	}
	body = append(append(body, `,"probabilities":`...), open)
	for i, option := range q.Choices {
		if i > 0 {
			body = append(body, ',')
		}
		if systemOne {
			body, _ = jsontext.AppendQuote(body, option.Value.(string))
			body = jsontext.AppendFloat(append(body, ':'), a.Probabilities[i], 64)
		} else {
			body = appendDecisionValue(append(body, `{"value":`...), option.Value)
			body = jsontext.AppendFloat(append(body, `,"probability":`...), a.Probabilities[i], 64)
			body = append(body, '}')
		}
	}
	return append(body, close), nil
}

func appendDecisionValue(body []byte, value any) []byte {
	if s, ok := value.(string); ok {
		body, _ = jsontext.AppendQuote(body, s)
		return body
	}
	return strconv.AppendBool(body, value.(bool))
}

func validDecisionProbability(p float64) bool { return p >= 0 && p <= 1 }
