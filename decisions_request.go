// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

package llmux

import (
	"bytes"
	"encoding/json/jsontext"
	json "encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"slices"
	"strconv"
	"strings"

	"github.com/kelindar/llmux/chat"
	"github.com/kelindar/llmux/decision"
)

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
		var api *chat.Error
		if errors.As(err, &api) && api.Param != "body" {
			api.Status = http.StatusUnprocessableEntity
		}
		return req, err
	}
	var wire openAIDecisionRequest
	if err := json.Unmarshal(body, &wire, json.RejectUnknownMembers(true)); err != nil {
		return decision.Request{}, fmtError("body", "invalid OpenAI Decisions request", err)
	}
	if wire.Input.Kind() != '"' {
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
		token, err := decoder.ReadToken()
		if err == io.EOF {
			return nil
		}
		if err != nil || decoder.StackDepth() > 64 {
			return errors.New("state must be JSON with at most 64 nested levels")
		}
		if token.Kind() == '0' {
			if _, err := strconv.ParseFloat(token.String(), 64); err != nil {
				return errors.New("state numbers must be finite")
			}
		}
	}
}
