// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

package llmux

import (
	"net/http"
	"strings"

	"github.com/kelindar/llmux/chat"
	"github.com/kelindar/llmux/internal/anthropic"
	completions "github.com/kelindar/llmux/internal/completions"
	"github.com/kelindar/llmux/internal/responses"
)

func (h *Handler) serveChat(w http.ResponseWriter, r *http.Request) {
	h.serveConversation(w, r, protocolChat, completions.ParseRequest)
}

func (h *Handler) serveResponses(w http.ResponseWriter, r *http.Request) {
	h.serveConversation(w, r, protocolResponses, responses.ParseRequest)
}

func (h *Handler) serveMessages(w http.ResponseWriter, r *http.Request) {
	if strings.TrimSpace(r.Header.Get("anthropic-version")) == "" {
		writeProtocolError(w, protocolAnthropic, chat.Invalid("anthropic-version", "anthropic-version header is required"))
		return
	}
	h.serveConversation(w, r, protocolAnthropic, anthropic.ParseRequest)
}

func (h *Handler) serveConversation(w http.ResponseWriter, r *http.Request, p protocol, parse func([]byte) (parsedRequest, error)) {
	body := h.readProtocolBody(w, r, p)
	if body == nil {
		return
	}
	parsed, err := parse(body)
	if err != nil {
		writeProtocolError(w, p, err)
		return
	}
	h.serveParsed(w, r, parsed)
}

func (h *Handler) readProtocolBody(w http.ResponseWriter, r *http.Request, p protocol) []byte {
	body, err := h.readBody(w, r, 0)
	if err != nil {
		writeProtocolError(w, p, err)
	}
	return body
}
