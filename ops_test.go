package maia3

import (
	"math"
	"testing"
)

func TestLinear(t *testing.T) {
	l := linear{in: 2, out: 3, w: []float32{1, 2, 3, 4, 5, 6}, b: []float32{1, 2, 3}}
	got, want := l.apply([]float32{2, 3, 4, 5}), []float32{9, 20, 31, 15, 34, 53}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("got %v, want %v", got, want)
		}
	}
}

func TestNormalizations(t *testing.T) {
	x := (layerNorm{w: []float32{1, 1, 1}, b: []float32{0, 0, 0}}).apply([]float32{1, 2, 3, 7, 7, 7})
	if math.Abs(float64(x[0])+1.2247357) > 1e-6 || x[1] != 0 || x[3] != 0 {
		t.Fatalf("layer norm: %v", x)
	}
	x = rmsNorm([]float32{3, 4, 0, 0}, []float32{2, 1})
	if math.Abs(float64(x[0])-6/math.Sqrt(12.5+1.1920928955078125e-7)) > 1e-6 || x[2] != 0 || x[3] != 0 {
		t.Fatalf("RMS norm: %v", x)
	}
	scores := []float32{1000, 1001, 1002}
	softmax(scores)
	if math.Abs(float64(scores[2])-0.66524096) > 1e-6 {
		t.Fatalf("softmax: %v", scores)
	}
	v := []float32{-1, 0, 1}
	gelu(v)
	if math.Abs(float64(v[0])+0.15865525) > 1e-6 || v[1] != 0 || math.Abs(float64(v[2])-0.84134475) > 1e-6 {
		t.Fatalf("GELU: %v", v)
	}
}

func TestEloInterpolation(t *testing.T) {
	m := &Model{eloLow: make([]float32, 128), eloHigh: make([]float32, 128)}
	for i := range m.eloLow {
		m.eloLow[i] = 1
	}
	for _, tc := range []struct {
		rating int
		want   float32
	}{{-1, 0}, {0, 0}, {600, 0.12}, {800, 0.16}, {1500, 0.3}, {5000, 1}, {6000, 1}} {
		if got := m.elo(tc.rating)[0]; math.Abs(float64(got-tc.want)) > 1e-7 {
			t.Errorf("elo(%d)=%g, want %g", tc.rating, got, tc.want)
		}
	}
}
