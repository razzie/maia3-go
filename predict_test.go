package maia3

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"sync"
	"testing"

	"github.com/notnil/chess"
)

type reference struct {
	Fens           []string
	Self, Opponent int
	Ones           []int
	Moves          []struct {
		UCI                string
		Index              int
		Logit, Probability float64
	}
	Value, WDL []float64
}

func readReferences(t *testing.T) []reference {
	t.Helper()
	data, err := os.ReadFile("testdata/golden-5m.json")
	if err != nil {
		t.Fatal(err)
	}
	var file struct{ Fixtures []reference }
	if err := json.Unmarshal(data, &file); err != nil {
		t.Fatal(err)
	}
	if len(file.Fixtures) != 408 {
		t.Fatalf("expected 408 reference cases, got %d", len(file.Fixtures))
	}
	return file.Fixtures
}

func TestReferenceEncoding(t *testing.T) {
	for i, fixture := range readReferences(t) {
		tokens, pos, err := encodeHistory(fixture.Fens)
		if err != nil {
			t.Fatalf("case %d: %v", i, err)
		}
		var ones []int
		for i, v := range tokens {
			if v == 1 {
				ones = append(ones, i)
			} else if v != 0 {
				t.Fatal("non-binary encoding")
			}
		}
		if !slices.Equal(ones, fixture.Ones) {
			t.Fatalf("case %d: input encoding differs", i)
		}
		var indices, want []int
		for _, move := range pos.ValidMoves() {
			uci := (chess.UCINotation{}).Encode(pos, move)
			if pos.Turn() == chess.Black {
				uci = mirrorMove(uci)
			}
			index, err := moveIndex(uci)
			if err != nil {
				t.Fatal(err)
			}
			indices = append(indices, index)
		}
		for _, move := range fixture.Moves {
			want = append(want, move.Index)
		}
		sort.Ints(indices)
		sort.Ints(want)
		if !slices.Equal(indices, want) {
			t.Fatalf("case %d: legal move indices differ: %v vs %v", i, indices, want)
		}
	}
}

func TestMoveIndex(t *testing.T) {
	for _, tc := range []struct {
		uci   string
		index int
	}{{"a1a1", 0}, {"h8h8", 4095}, {"e1g1", 262}, {"a7a8q", 4096}, {"h7h8n", 4351}, {"b7a8n", 4131}} {
		if got, err := moveIndex(tc.uci); err != nil || got != tc.index {
			t.Errorf("%s: %d, %v; want %d", tc.uci, got, err, tc.index)
		}
		if mirrorMove(mirrorMove(tc.uci)) != tc.uci {
			t.Error("mirror not reversible")
		}
	}
	for _, uci := range []string{"", "a9a8", "e2e4qq", "a7a8k", "a2a1q"} {
		if _, err := moveIndex(uci); err == nil {
			t.Errorf("accepted %s", uci)
		}
	}
}

func TestInvalidInput(t *testing.T) {
	for _, fens := range [][]string{nil, {"bad"}, {"8/8/8/8/8/8/8/8 w - - 0 1"}, {StartFEN, "bad"}} {
		if _, _, err := encodeHistory(fens); err == nil {
			t.Errorf("accepted %v", fens)
		}
	}
	for _, fen := range []string{"7k/6Q1/6K1/8/8/8/8/8 b - - 0 1", "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"} {
		if _, err := new(Model).Predict(fen, 600, 600); err == nil {
			t.Fatal("accepted terminal position")
		}
	}
	if _, err := new(Model).Predict(StartFEN, -1, 600); err == nil {
		t.Fatal("accepted negative Elo")
	}
	if _, err := Load(filepath.Join(t.TempDir(), "missing.pt")); err == nil {
		t.Fatal("accepted missing file")
	}
	if _, err := newModel(nil); err == nil {
		t.Fatal("accepted missing tensors")
	}
}

func TestStaleCastlingRights(t *testing.T) {
	pos, err := parsePosition("r3k3/8/8/8/8/8/8/4K2R w KQkq - 0 1")
	if err != nil {
		t.Fatal(err)
	}
	for _, move := range pos.ValidMoves() {
		if (chess.UCINotation{}).Encode(pos, move) == "e1c1" {
			t.Fatal("generated a castle with a missing rook")
		}
	}
}

func modelDirectory(t *testing.T) string {
	t.Helper()
	dir := os.Getenv("MAIA3_TEST_MODELS_DIR")
	if dir == "" {
		t.Skip("set MAIA3_TEST_MODELS_DIR to a directory with released checkpoints")
	}
	return dir
}

func TestModelParity(t *testing.T) {
	m, err := Load(filepath.Join(modelDirectory(t), "maia3-5m.pt"))
	if err != nil {
		t.Fatal(err)
	}
	var maxLogit, maxProbability, maxValue float64
	for i, fixture := range readReferences(t) {
		tokens, _, err := encodeHistory(fixture.Fens)
		if err != nil {
			t.Fatal(err)
		}
		logits, value := m.forward(tokens, fixture.Self, fixture.Opponent)
		prediction, err := m.PredictWithHistory(fixture.Fens, fixture.Self, fixture.Opponent)
		if err != nil {
			t.Fatalf("case %d: %v", i, err)
		}
		if len(prediction.Moves) != len(fixture.Moves) {
			t.Fatalf("case %d: move count differs", i)
		}
		probabilities := map[string]float32{}
		var sum float64
		for _, move := range prediction.Moves {
			probabilities[move.UCI] = move.Probability
			sum += float64(move.Probability)
		}
		if math.Abs(sum-1) > 2e-6 {
			t.Errorf("case %d: probability sum %g", i, sum)
		}
		for _, move := range fixture.Moves {
			ld := math.Abs(float64(logits[move.Index]) - move.Logit)
			pd := math.Abs(float64(probabilities[move.UCI]) - move.Probability)
			maxLogit, maxProbability = max(maxLogit, ld), max(maxProbability, pd)
			if ld > 2e-4 || pd > 2e-5 {
				t.Errorf("case %d %s: logit error %g, probability error %g", i, move.UCI, ld, pd)
			}
		}
		if prediction.Moves[0].UCI != fixture.Moves[0].UCI && fixture.Moves[0].Probability-fixture.Moves[1].Probability > 2e-5 {
			t.Errorf("case %d: top move differs", i)
		}
		for j, v := range value {
			if delta := math.Abs(float64(v) - fixture.Value[j]); delta > 2e-4 {
				t.Errorf("case %d: value logit error %g", i, delta)
			}
		}
		actual := []float32{prediction.SideToMoveWDL.Loss, prediction.SideToMoveWDL.Draw, prediction.SideToMoveWDL.Win}
		for j, v := range actual {
			delta := math.Abs(float64(v) - fixture.WDL[j])
			maxValue = max(maxValue, delta)
			if delta > 2e-5 {
				t.Errorf("case %d: WDL error %g", i, delta)
			}
		}
		pos, _ := parsePosition(fixture.Fens[len(fixture.Fens)-1])
		white := prediction.SideToMoveWDL
		if pos.Turn() == chess.Black {
			white.Win, white.Loss = white.Loss, white.Win
		}
		if prediction.WhiteWDL != white || prediction.WhiteExpectedScore != white.Win+white.Draw/2 {
			t.Errorf("case %d: incorrect White perspective", i)
		}
	}
	t.Logf("408 cases: max legal logit error %.3g, probability error %.3g, WDL error %.3g", maxLogit, maxProbability, maxValue)
}

func TestReleasedModels(t *testing.T) {
	dir := modelDirectory(t)
	for _, size := range []string{"3m", "5m", "23m", "79m"} {
		t.Run(size, func(t *testing.T) {
			m, err := Load(filepath.Join(dir, "maia3-"+size+".pt"))
			if err != nil {
				t.Fatal(err)
			}
			low, err := m.Predict(StartFEN, 600, 800)
			if err != nil {
				t.Fatal(err)
			}
			higher, err := m.Predict(StartFEN, 800, 800)
			if err != nil {
				t.Fatal(err)
			}
			if slices.Equal(low.Moves, higher.Moves) {
				t.Fatal("600 and 800 inputs produced the same policy")
			}
			for _, p := range []*Prediction{low, higher} {
				if len(p.Moves) != 20 || math.Abs(float64(p.SideToMoveWDL.Win+p.SideToMoveWDL.Draw+p.SideToMoveWDL.Loss)-1) > 2e-6 {
					t.Fatal("invalid policy or WDL")
				}
				if _, err := p.SampleWithOptions(SamplingOptions{Temperature: 2, TopK: 5, TopP: 0.85}); err != nil {
					t.Fatal(err)
				}
			}
		})
	}
}

func TestConcurrentPredictions(t *testing.T) {
	m, err := Load(filepath.Join(modelDirectory(t), "maia3-5m.pt"))
	if err != nil {
		t.Fatal(err)
	}
	want, err := m.Predict(StartFEN, 600, 800)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 4 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			got, err := m.Predict(StartFEN, 600, 800)
			if err != nil {
				t.Error(err)
				return
			}
			if !slices.Equal(got.Moves, want.Moves) || got.WhiteWDL != want.WhiteWDL {
				t.Error("concurrent predictions differ")
			}
		}()
	}
	wg.Wait()
}
