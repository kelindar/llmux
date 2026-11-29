// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

package llmux

import (
	"cmp"
	"fmt"
	"math"
	"mime"
	"net/http"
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
	if result.Model != "" && (strings.TrimSpace(result.Model) == "" || !utf8.ValidString(result.Model)) {
		return fmt.Errorf("decide: invalid model name")
	}
	if len(result.Answers) != len(req.Questions) {
		return fmt.Errorf("decide: got %d answers for %d questions", len(result.Answers), len(req.Questions))
	}
	if err := (chat.Outcome{Usage: &result.Usage}).Validate(); err != nil {
		return fmt.Errorf("decide: %w", err)
	}
	u := result.Usage
	if !systemOne && (u.Input > math.MaxInt32 || u.Output > math.MaxInt32 || u.Total > math.MaxInt32 ||
		u.Cached > math.MaxInt32 || u.Reasoning > math.MaxInt32 || (u.Total == 0 && int64(u.Input)+int64(u.Output) > math.MaxInt32)) {
		return fmt.Errorf("decide: usage exceeds OpenAI's token count range")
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
