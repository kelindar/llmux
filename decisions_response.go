// Copyright (c) Roman Atachiants and contributors. All rights reserved.
// Licensed under the MIT license. See LICENSE file in the project root for details.

package llmux

import "github.com/kelindar/llmux/decision"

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
	response := openAIDecisionResponse{Model: result.Model, Answers: make([]openAIAnswer, len(result.Answers))}
	response.Usage.decisionUsage = decisionUsage{Input: result.Usage.Input, Output: result.Usage.Output}
	response.Usage.Total = result.Usage.Total
	if response.Usage.Total == 0 {
		response.Usage.Total = result.Usage.Input + result.Usage.Output
	}
	response.Usage.InputDetails.Cached = result.Usage.Cached
	response.Usage.OutputDetails.Reasoning = result.Usage.Reasoning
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
