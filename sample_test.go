package maia3

import (
	"math"
	"slices"
	"testing"
)

func TestSampleMove(t *testing.T) {
	// Weights need not sum to exactly one. Zero weights must never be sampled.
	moves := []Move{{"zero", 0}, {"a", 1}, {"b", 3}, {"trailing-zero", 0}}
	original := slices.Clone(moves)
	for _, tc := range []struct {
		unit float64
		want string
	}{{0, "a"}, {0.249, "a"}, {0.25, "b"}, {0.5, "b"}, {math.Nextafter(1, 0), "b"}} {
		got, err := sampleMove(moves, tc.unit)
		if err != nil || got.UCI != tc.want {
			t.Errorf("sample(%g) = %v, %v; want %s", tc.unit, got, err, tc.want)
		}
	}
	counts := map[string]int{}
	for i := range 1000 {
		move, err := sampleMove(moves, (float64(i)+0.5)/1000)
		if err != nil {
			t.Fatal(err)
		}
		counts[move.UCI]++
	}
	if counts["a"] != 250 || counts["b"] != 750 {
		t.Fatalf("weighted selection: %v", counts)
	}
	if !slices.Equal(moves, original) {
		t.Fatal("sampling mutated the prediction")
	}
	prediction := &Prediction{Moves: []Move{{"e2e4", 1}}}
	if got, err := prediction.Sample(); err != nil || got.UCI != "e2e4" {
		t.Fatalf("Sample: %v, %v", got, err)
	}
}

func TestSampleRejectsInvalidProbabilities(t *testing.T) {
	for _, moves := range [][]Move{
		nil, {{"zero", 0}}, {{"negative", -1}},
		{{"nan", float32(math.NaN())}}, {{"inf", float32(math.Inf(1))}},
		{{"valid", 1}, {"invalid", -1}},
	} {
		if _, err := sampleMove(moves, 0); err == nil {
			t.Errorf("accepted %v", moves)
		}
	}
	var prediction *Prediction
	if _, err := prediction.Sample(); err == nil {
		t.Error("accepted nil prediction")
	}
}

func TestSamplingControls(t *testing.T) {
	for _, tc := range []struct {
		name    string
		moves   []Move
		options SamplingOptions
		points  int
		counts  map[string]int
	}{
		{"defaults", []Move{{"a", 9}, {"b", 1}}, SamplingOptions{}, 1000, map[string]int{"a": 900, "b": 100}},
		{"temperature", []Move{{"a", 9}, {"b", 1}, {"zero", 0}}, SamplingOptions{Temperature: 2}, 1000, map[string]int{"a": 750, "b": 250}},
		{"very low temperature", []Move{{"b", 1}, {"a", 9}}, SamplingOptions{Temperature: math.SmallestNonzeroFloat64}, 1000, map[string]int{"a": 1000}},
		{"very high temperature", []Move{{"a", 9}, {"b", 1}}, SamplingOptions{Temperature: 1e300}, 1000, map[string]int{"a": 500, "b": 500}},
		{"extreme probabilities", []Move{{"a", math.MaxFloat32}, {"b", math.SmallestNonzeroFloat32}}, SamplingOptions{Temperature: 1e300}, 1000, map[string]int{"a": 500, "b": 500}},
		{"top k unsorted", []Move{{"a", 1}, {"b", 5}, {"c", 3}, {"d", 1}}, SamplingOptions{TopK: 2}, 1000, map[string]int{"b": 625, "c": 375}},
		{"top k above move count", []Move{{"a", 9}, {"b", 1}}, SamplingOptions{TopK: 20}, 1000, map[string]int{"a": 900, "b": 100}},
		{"top k ties", []Move{{"b", 1}, {"a", 1}}, SamplingOptions{TopK: 1}, 1000, map[string]int{"b": 1000}},
		{"nucleus includes crossing move", []Move{{"a", 6}, {"b", 3}, {"c", 1}}, SamplingOptions{TopP: 0.7}, 9, map[string]int{"a": 6, "b": 3}},
		{"nucleus exact boundary", []Move{{"a", 6}, {"b", 3}, {"c", 1}}, SamplingOptions{TopP: 0.6}, 9, map[string]int{"a": 9}},
		{"nucleus disabled", []Move{{"a", 6}, {"b", 3}, {"c", 1}}, SamplingOptions{TopP: 1}, 10, map[string]int{"a": 6, "b": 3, "c": 1}},
		{"temperature then top k then nucleus", []Move{{"d", 1}, {"b", 9}, {"c", 4}, {"a", 16}}, SamplingOptions{Temperature: 2, TopK: 3, TopP: 0.7}, 7, map[string]int{"a": 4, "b": 3}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			original := slices.Clone(tc.moves)
			counts := map[string]int{}
			for i := range tc.points {
				move, err := sampleMoveWithOptions(tc.moves, tc.options, (float64(i)+0.5)/float64(tc.points))
				if err != nil {
					t.Fatal(err)
				}
				counts[move.UCI]++
				if !slices.Contains(original, move) {
					t.Fatalf("returned an altered move: %v", move)
				}
			}
			for move, want := range tc.counts {
				if counts[move] != want {
					t.Errorf("%s: %d samples, want %d", move, counts[move], want)
				}
			}
			if len(counts) != len(tc.counts) {
				t.Errorf("unexpected samples: %v", counts)
			}
			if !slices.Equal(tc.moves, original) {
				t.Fatal("sampling mutated the prediction")
			}
		})
	}
	prediction := &Prediction{Moves: []Move{{"a", 1}, {"b", 9}}}
	if got, err := prediction.SampleWithOptions(SamplingOptions{Temperature: 2, TopK: 1, TopP: 0.85}); err != nil || got != prediction.Moves[1] {
		t.Fatalf("SampleWithOptions: %v, %v", got, err)
	}
}

func TestInvalidSamplingOptions(t *testing.T) {
	for _, options := range []SamplingOptions{
		{Temperature: -1}, {Temperature: math.NaN()}, {Temperature: math.Inf(1)}, {Temperature: math.Inf(-1)},
		{TopK: -1}, {TopP: -0.1}, {TopP: 1.1}, {TopP: math.NaN()}, {TopP: math.Inf(1)},
	} {
		if _, err := sampleMoveWithOptions([]Move{{"a", 1}}, options, 0); err == nil {
			t.Errorf("accepted %v", options)
		}
	}
	if _, err := sampleMoveWithOptions([]Move{{"a", 1}, {"invalid", float32(math.NaN())}}, SamplingOptions{TopK: 1}, 0); err == nil {
		t.Error("filtering hid an invalid probability")
	}
	var prediction *Prediction
	if _, err := prediction.SampleWithOptions(SamplingOptions{}); err == nil {
		t.Error("accepted nil prediction")
	}
}
