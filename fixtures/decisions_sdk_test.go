// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

package fixtures

import (
	"testing"

	"github.com/kelindar/llmux/chat"
	"github.com/kelindar/llmux/decision"
	"github.com/openai/openai-go/v3"
	typesafe "github.com/stacklok/typesafe-go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestDecisionSDKs(t *testing.T) {
	t.Run("OpenAI", func(t *testing.T) {
		server := startServer(nil, chat.Info{}, fixtureDecider(t, decision.Option{Value: false}, decision.Option{Value: "false"}))
		defer server.Close()
		client := openaiClient(server)

		out, err := client.Decisions.New(t.Context(), openai.DecisionNewParams{
			Model: "support",
			Input: openai.DecisionNewParamsInputUnion{OfString: openai.String("My order is late")},
			Questions: []openai.DecisionNewParamsQuestionUnion{
				{OfPredicate: &openai.DecisionNewParamsQuestionPredicate{
					Name: openai.String("check"),
					Instructions: openai.DecisionNewParamsQuestionPredicateInstructionsUnion{
						OfString: openai.String("Is this about shipping?"),
					},
				}},
				{OfChoice: &openai.DecisionNewParamsQuestionChoice{
					Name: openai.String("route"),
					Instructions: openai.DecisionNewParamsQuestionChoiceInstructionsUnion{
						OfString: openai.String("Which option fits?"),
					},
					Choices: []openai.DecisionNewParamsQuestionChoiceChoice{
						{Value: openai.DecisionNewParamsQuestionChoiceChoiceValueUnion{OfBool: openai.Bool(false)}},
						{Value: openai.DecisionNewParamsQuestionChoiceChoiceValueUnion{OfString: openai.String("false")}},
					},
				}},
			},
		})
		require.NoError(t, err)
		require.Len(t, out.Answers, 2)
		assert.Equal(t, "support", out.Model)
		assert.EqualValues(t, 8, out.Usage.InputTokens)
		binary, ok := out.Answers[0].AsAny().(openai.DecisionAnswerPredicate)
		require.True(t, ok)
		assert.Equal(t, "check", binary.Name)
		assert.Equal(t, 0.85, binary.Probability)
		choice, ok := out.Answers[1].AsAny().(openai.DecisionAnswerChoice)
		require.True(t, ok)
		assert.Equal(t, "route", choice.Name)
		assert.Equal(t, `false`, choice.Choice.RawJSON())
		require.Len(t, choice.Probabilities, 2)
		assert.Equal(t, 0.75, choice.Probabilities[0].Probability)
		assert.Equal(t, "false", choice.Probabilities[1].Value.AsString())
	})

	t.Run("System One", func(t *testing.T) {
		server := startServer(nil, chat.Info{}, fixtureDecider(t,
			decision.Option{Value: "billing", Description: "Billing"}, decision.Option{Value: "shipping", Description: "Shipping"},
		))
		defer server.Close()
		client, err := typesafe.NewClient(typesafe.WithBaseURL(server.URL), typesafe.WithAPIKey("test"))
		require.NoError(t, err)

		out, err := client.SystemOne(t.Context(), typesafe.SystemOneRequest{
			Model: "support",
			State: map[string]string{"message": "My order is late"},
			Questions: map[string]typesafe.Question{
				"check": typesafe.Noul("Is this about shipping?", nil),
				"route": typesafe.Choice("Which option fits?", map[string]typesafe.Content{"shipping": "Shipping", "billing": "Billing"}),
			},
		})
		require.NoError(t, err)
		assert.Equal(t, "support", out.Model)
		assert.Equal(t, 8, out.Usage.InputTokens)
		assert.Equal(t, typesafe.NoulAnswer{Noul: 0.85}, out.Answers["check"])
		assert.Equal(t, typesafe.ChoiceAnswer{
			Choice: "billing", Probabilities: map[string]float64{"billing": 0.75, "shipping": 0.25}, Confidence: 0.9,
		}, out.Answers["route"])
	})
}
