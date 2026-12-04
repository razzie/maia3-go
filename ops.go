package maia3

import (
	"math"

	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/blas32"
)

type linear struct {
	in, out int
	w, b    []float32
}

func matrix(data []float32, rows, cols, stride int) blas32.General {
	return blas32.General{Rows: rows, Cols: cols, Stride: stride, Data: data}
}

func (l linear) apply(x []float32) []float32 {
	n := len(x) / l.in
	y := make([]float32, n*l.out)
	blas32.Gemm(blas.NoTrans, blas.Trans, 1, matrix(x, n, l.in, l.in), matrix(l.w, l.out, l.in, l.in), 0, matrix(y, n, l.out, l.out))
	if l.b != nil {
		for row := range n {
			add(y[row*l.out:(row+1)*l.out], l.b)
		}
	}
	return y
}

type layerNorm struct{ w, b []float32 }

func (l layerNorm) apply(x []float32) []float32 {
	y := make([]float32, len(x))
	d := len(l.w)
	for offset := 0; offset < len(x); offset += d {
		var mean, variance float64
		for _, v := range x[offset : offset+d] {
			mean += float64(v)
		}
		mean /= float64(d)
		for _, v := range x[offset : offset+d] {
			delta := float64(v) - mean
			variance += delta * delta
		}
		scale := 1 / math.Sqrt(variance/float64(d)+1e-5)
		for i := range d {
			y[offset+i] = float32((float64(x[offset+i])-mean)*scale)*l.w[i] + l.b[i]
		}
	}
	return y
}

// PyTorch RMSNorm defaults to float32's machine epsilon, not LayerNorm's 1e-5.
func rmsNorm(x, w []float32) []float32 {
	y := make([]float32, len(x))
	d := len(w)
	for offset := 0; offset < len(x); offset += d {
		var sum float64
		for _, v := range x[offset : offset+d] {
			sum += float64(v) * float64(v)
		}
		scale := float32(1 / math.Sqrt(sum/float64(d)+1.1920928955078125e-7))
		for i := range d {
			y[offset+i] = x[offset+i] * scale * w[i]
		}
	}
	return y
}

func meanRows(x []float32, rows int) []float32 {
	d := len(x) / rows
	y := make([]float32, d)
	for row := range rows {
		for i := range d {
			y[i] += x[row*d+i] / float32(rows)
		}
	}
	return y
}

func add(x, y []float32) {
	for i := range x {
		x[i] += y[i]
	}
}
func relu(x []float32) {
	for i, v := range x {
		x[i] = max(v, 0)
	}
}
func gelu(x []float32) {
	for i, v := range x {
		x[i] = float32(float64(v) * 0.5 * (1 + math.Erf(float64(v)/math.Sqrt2)))
	}
}
func softmax(x []float32) {
	m := x[0]
	for _, v := range x {
		m = max(m, v)
	}
	var sum float64
	for i, v := range x {
		x[i] = float32(math.Exp(float64(v - m)))
		sum += float64(x[i])
	}
	for i := range x {
		x[i] /= float32(sum)
	}
}
