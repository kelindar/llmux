// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

package fixtures

import (
	"context"
	"testing"

	"github.com/kelindar/llmux"
	"github.com/kelindar/llmux/chat"
	"github.com/kelindar/llmux/decision"
	"github.com/stretchr/testify/assert"
)

func fixtureDecider(t *testing.T, choices ...decision.Option) llmux.Option {
	t.Helper()
	return llmux.WithDecider(decision.DeciderFunc(func(_ context.Context, req decision.Request) (decision.Result, error) {
		assert.Equal(t, "support", req.Model)
		assert.Equal(t, []decision.Question{
			{Name: "check", Type: decision.Binary, Instructions: "Is this about shipping?"},
			{Name: "route", Type: decision.Choice, Instructions: "Which option fits?", Choices: choices},
		}, req.Questions)
		return decision.Result{
			Answers: []decision.Answer{{Probability: 0.85}, {Probabilities: []float64{0.75, 0.25}, Confidence: 0.9}},
			Usage:   chat.Usage{Input: 8},
		}, nil
	}))
}
