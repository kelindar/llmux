// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

// Package decision defines the service behind llmux's decision endpoints.
package decision

import (
	"context"
	"encoding/json/jsontext"
	"errors"

	"github.com/kelindar/llmux/chat"
)

// Decider evaluates a batch of questions about shared input. Implementations
// must support concurrent calls and honor cancellation.
type Decider interface {
	Decide(context.Context, Request) (Result, error)
}

// DeciderFunc adapts a function to Decider.
type DeciderFunc func(context.Context, Request) (Result, error)

func (f DeciderFunc) Decide(ctx context.Context, req Request) (Result, error) {
	if f == nil {
		return Result{}, errors.New("llmux: nil decider function")
	}
	return f(ctx, req)
}

// Request is the validated input and its questions. Input is a JSON string,
// object, or array. Questions follow request order for OpenAI and name order
// for System One. Treat the request as read-only.
type Request struct {
	Model     string         `json:"model"`
	Input     jsontext.Value `json:"input"`
	Questions []Question     `json:"questions"`
}

// Kind specifies how a question is answered.
type Kind string

const (
	Binary Kind = "binary"
	Choice Kind = "choice"
)

// Question is a predicate or an ordered list of choices.
type Question struct {
	Name         string   `json:"name,omitempty"`
	Type         Kind     `json:"type"`
	Instructions string   `json:"instructions"`
	Choices      []Option `json:"choices,omitempty"`
	Yes, No      string   `json:"-"` // Optional descriptions of the binary outcomes.
}

// Option is one possible choice. Value is a string or an OpenAI boolean.
type Option struct {
	Value       any    `json:"value"`
	Description string `json:"description,omitempty"`
}

// Result has one answer per question, in request order. An empty Model uses
// the request model. Do not mutate answer slices after returning.
type Result struct {
	Model   string
	Answers []Answer
	Usage   chat.Usage
}

// Answer uses Probability for a binary question and Probabilities and
// Confidence for a choice. All probability and confidence values must be in
// [0, 1]. Probabilities must correspond to Choices and sum to one. The highest
// value wins, with ties going to the first choice. Refused skips evaluation of
// the other fields and requires a protocol that supports per-question refusals.
type Answer struct {
	Probability   float64
	Probabilities []float64
	Confidence    float64
	Refused       bool
}
