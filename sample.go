package maia3

import (
	"fmt"
	"math"
	"math/rand/v2"
	"sort"
)

// SamplingOptions adjusts move selection without changing the model prediction.
// It does not specify or guarantee an effective Elo rating.
type SamplingOptions struct {
	// Temperature flattens the distribution above 1 and sharpens it below 1.
	// Zero defaults to 1; negative and non-finite values are invalid.
	Temperature float64
	// TopK keeps the K highest-probability positive moves. Zero keeps all moves.
	TopK int
	// TopP keeps the smallest sorted prefix reaching this fraction of the
	// temperature-adjusted mass after TopK. Zero or 1 disables this filter.
	TopP float64
}

// Sample chooses a legal move according to this prediction's probabilities.
// Use it for varied, human-like play; Moves[0] always chooses the most likely
// move instead. Sampling does not change the prediction or its rating inputs.
func (p *Prediction) Sample() (Move, error) {
	return p.SampleWithOptions(SamplingOptions{})
}

// SampleWithOptions samples after applying temperature, top-k, and nucleus
// filtering. It never mutates the prediction. The returned Move.Probability
// remains the original model probability, not the adjusted sampling weight.
func (p *Prediction) SampleWithOptions(options SamplingOptions) (Move, error) {
	if p == nil {
		return Move{}, fmt.Errorf("cannot sample a nil prediction")
	}
	return sampleMoveWithOptions(p.Moves, options, rand.Float64())
}

func sampleMove(moves []Move, unit float64) (Move, error) {
	return sampleMoveWithOptions(moves, SamplingOptions{}, unit)
}

func sampleMoveWithOptions(moves []Move, options SamplingOptions, unit float64) (Move, error) {
	if options.Temperature < 0 || math.IsNaN(options.Temperature) || math.IsInf(options.Temperature, 0) {
		return Move{}, fmt.Errorf("temperature must be finite and non-negative (0 defaults to 1)")
	}
	if options.TopK < 0 {
		return Move{}, fmt.Errorf("top-k must be non-negative")
	}
	if options.TopP < 0 || options.TopP > 1 || math.IsNaN(options.TopP) {
		return Move{}, fmt.Errorf("top-p must be between 0 and 1 (0 disables filtering)")
	}
	if options.Temperature == 0 {
		options.Temperature = 1
	}
	if options.TopP == 0 {
		options.TopP = 1
	}
	type candidate struct {
		move   Move
		weight float64
	}
	candidates := make([]candidate, 0, len(moves))
	var maximum float64
	for _, move := range moves {
		probability := float64(move.Probability)
		if probability < 0 || math.IsNaN(probability) || math.IsInf(probability, 0) {
			return Move{}, fmt.Errorf("invalid probability for %s", move.UCI)
		}
		if probability > 0 {
			candidates = append(candidates, candidate{move, probability})
			maximum = max(maximum, probability)
		}
	}
	if len(candidates) == 0 {
		return Move{}, fmt.Errorf("cannot sample without positive move probabilities")
	}
	if options.TopK > 0 || options.TopP < 1 {
		sort.SliceStable(candidates, func(i, j int) bool { return candidates[i].weight > candidates[j].weight })
	}
	if options.TopK > 0 && options.TopK < len(candidates) {
		candidates = candidates[:options.TopK]
	}
	var total float64
	for i := range candidates {
		if options.Temperature != 1 {
			// Subtracting the maximum log probability prevents overflow at low T.
			candidates[i].weight = math.Exp(math.Log(candidates[i].weight/maximum) / options.Temperature)
		}
		total += candidates[i].weight
	}
	if options.TopP < 1 {
		var cumulative float64
		for i, c := range candidates {
			cumulative += c.weight
			if cumulative >= options.TopP*total {
				candidates, total = candidates[:i+1], cumulative
				break
			}
		}
	}
	target := unit * total
	for _, c := range candidates {
		target -= c.weight
		if target < 0 {
			return c.move, nil
		}
	}
	for i := len(candidates) - 1; i >= 0; i-- {
		if candidates[i].weight > 0 {
			return candidates[i].move, nil
		}
	}
	return Move{}, fmt.Errorf("no positive sampling weights")
}
