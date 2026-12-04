// Package maia3 implements Maia-3 CPU inference in Go, without CGO or a Python
// runtime. Models are loaded from their original released float32 checkpoints.
// This subproject is licensed under AGPL-3.0; see LICENSE.
package maia3

import (
	"fmt"
	"math"
	"slices"

	"maia3-go/internal/weights"

	"gonum.org/v1/gonum/blas"
	"gonum.org/v1/gonum/blas/blas32"
)

type block struct {
	qkv, out, ff1, ff2 linear
	sm1, sm2, sm3      linear
	ln1, ln2           layerNorm
	norm1, norm2       []float32
}

// Model is immutable after Load and safe for concurrent prediction calls.
type Model struct {
	dim, heads                                           int
	projection, from, to, promotion, value1, value2, gab linear
	eloLow, eloHigh                                      []float32
	blocks                                               [8]block
	finalNorm, lastNorm                                  layerNorm
}

// Load reads a released 3M-ablation, 5M, 23M, or 79M Maia3 checkpoint. Its
// architecture is inferred from validated tensor shapes; no conversion is needed.
func Load(filename string) (*Model, error) {
	tensors, err := weights.Load(filename)
	if err != nil {
		return nil, err
	}
	return newModel(tensors)
}

func newModel(tensors map[string]weights.Tensor) (*Model, error) {
	projection := tensors["token_projection.weight"].Shape
	if len(projection) != 2 || projection[1] != 352 {
		return nil, fmt.Errorf("expected Maia3 eight-position input projection with shape [dim,352]")
	}
	d := projection[0]
	if !slices.Contains([]int{192, 256, 512, 1024}, d) {
		return nil, fmt.Errorf("unsupported Maia3 dimension %d", d)
	}
	gen, perSquare, hidden := 64, 0, 64
	if d >= 512 {
		gen, perSquare, hidden = 128, 32, 128
	}
	m := &Model{dim: d, heads: d / 32}
	var err error
	get := func(name string, shape ...int) []float32 {
		t, ok := tensors[name]
		if !ok || !slices.Equal(t.Shape, shape) {
			if err == nil {
				err = fmt.Errorf("%s: expected shape %v, got %v (present: %t)", name, shape, t.Shape, ok)
			}
			return nil
		}
		return t.Data
	}
	lin := func(name string, in, out int, bias bool) linear {
		l := linear{in: in, out: out, w: get(name+".weight", out, in)}
		if bias {
			l.b = get(name+".bias", out)
		}
		return l
	}
	norm := func(name string, dim int) layerNorm {
		return layerNorm{get(name+".weight", dim), get(name+".bias", dim)}
	}
	m.projection = lin("token_projection", 352, d, true)
	m.eloLow, m.eloHigh = get("elo_embedding_low.weight", 1, 128), get("elo_embedding_high.weight", 1, 128)
	m.gab = linear{in: gen, out: 4096, w: get("gab_shared_weight", 4096, gen)}
	for i := range m.blocks {
		prefix := fmt.Sprintf("transformer.layers.%d.", i)
		a := prefix + "self_attn."
		b := block{
			qkv: linear{in: d, out: 3 * d, w: get(a+"mha.in_proj_weight", 3*d, d)},
			out: lin(a+"mha.out_proj", d, d, false),
			ff1: lin(prefix+"linear1", d, 2*d, true), ff2: lin(prefix+"linear2", 2*d, d, true),
			norm1: get(prefix+"norm1.weight", d), norm2: get(prefix+"norm2.weight", d),
			ln1: norm(a+"ln1", hidden), ln2: norm(a+"ln2", m.heads*gen),
			sm3: lin(a+"sm3", hidden, m.heads*gen, true),
		}
		if perSquare == 0 {
			b.sm2 = lin(a+"sm2", d, hidden, true)
		} else {
			b.sm1 = lin(a+"sm1", d, perSquare, true)
			b.sm2 = lin(a+"sm2", 64*perSquare, hidden, true)
		}
		m.blocks[i] = b
	}
	m.finalNorm, m.lastNorm = norm("transformer.norm", d), norm("last_ln", d)
	m.from, m.to, m.promotion = lin("proj_sq_from", d, d, false), lin("proj_sq_to", d, d, false), lin("promo_bias_proj", d, 4, false)
	m.value1, m.value2 = lin("fc_value_hid", d, d, true), lin("fc_value", d, 3, true)
	if err != nil {
		return nil, err
	}
	return m, nil
}

func (m *Model) attention(b block, x []float32) []float32 {
	var summary []float32
	if b.sm1.w == nil {
		summary = meanRows(x, 64)
	} else {
		summary = b.sm1.apply(x)
	}
	y := b.sm2.apply(summary)
	gelu(y)
	y = b.sm3.apply(b.ln1.apply(y))
	gelu(y)
	bias := m.gab.apply(b.ln2.apply(y))
	qkv := b.qkv.apply(x)
	out := make([]float32, len(x))
	const headDim = 32
	for head := range m.heads {
		offset := head * headDim
		q := matrix(qkv[offset:], 64, headDim, 3*m.dim)
		k := matrix(qkv[m.dim+offset:], 64, headDim, 3*m.dim)
		v := matrix(qkv[2*m.dim+offset:], 64, headDim, 3*m.dim)
		scores := bias[head*4096 : (head+1)*4096]
		scoreMatrix := matrix(scores, 64, 64, 64)
		blas32.Gemm(blas.NoTrans, blas.Trans, float32(1/math.Sqrt(headDim)), q, k, 1, scoreMatrix)
		for row := range 64 {
			softmax(scores[row*64 : (row+1)*64])
		}
		blas32.Gemm(blas.NoTrans, blas.NoTrans, 1, scoreMatrix, v, 0, matrix(out[offset:], 64, headDim, m.dim))
	}
	return b.out.apply(out)
}

// Elo interpolation intentionally matches upstream's endpoint ordering.
func (m *Model) elo(elo int) []float32 {
	w := float32(min(max(elo, 0), 5000)) / 5000
	embedding := make([]float32, 128)
	for i := range embedding {
		embedding[i] = w*m.eloLow[i] + (1-w)*m.eloHigh[i]
	}
	return embedding
}

func (m *Model) forward(tokens []float32, self, opponent int) ([]float32, []float32) {
	input := make([]float32, 64*352)
	selfEmbedding, opponentEmbedding := m.elo(self), m.elo(opponent)
	for square := range 64 {
		copy(input[square*352:], tokens[square*96:(square+1)*96])
		copy(input[square*352+96:], selfEmbedding)
		copy(input[square*352+224:], opponentEmbedding)
	}
	x := m.projection.apply(input)
	for _, b := range m.blocks {
		add(x, m.attention(b, x))
		x = rmsNorm(x, b.norm1)
		y := b.ff1.apply(x)
		gelu(y)
		add(x, b.ff2.apply(y))
		x = rmsNorm(x, b.norm2)
	}
	x = m.finalNorm.apply(x)
	from, to := m.from.apply(x), m.to.apply(x)
	logits := make([]float32, 4352)
	scale := float32(math.Sqrt(float64(m.dim)))
	blas32.Gemm(blas.NoTrans, blas.Trans, 1/scale, matrix(from, 64, m.dim, m.dim), matrix(to, 64, m.dim, m.dim), 0, matrix(logits[:4096], 64, 64, 64))
	promotions := m.promotion.apply(to[56*m.dim:])
	for source := range 8 {
		for target := range 8 {
			for piece := range 4 {
				logits[4096+(source*8+target)*4+piece] = logits[(48+source)*64+56+target] + promotions[target*4+piece]*scale
			}
		}
	}
	pooled := m.lastNorm.apply(meanRows(x, 64))
	value := m.value1.apply(pooled)
	relu(value)
	return logits, m.value2.apply(value)
}
