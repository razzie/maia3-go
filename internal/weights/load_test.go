package weights

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// Build a small torch.save-compatible archive in Go, without a Python fixture
// generator. The tensor is a contiguous float32 matrix with a module. prefix.
func checkpoint(t *testing.T, data []float32) string {
	t.Helper()
	var pickle bytes.Buffer
	pickle.WriteString("\x80\x02}")
	str := func(s string) {
		pickle.WriteByte('X')
		_ = binary.Write(&pickle, binary.LittleEndian, uint32(len(s)))
		pickle.WriteString(s)
	}
	str("model_state_dict")
	pickle.WriteByte('}')
	str("module.test")
	pickle.WriteString("ctorch._utils\n_rebuild_tensor_v2\n((")
	str("storage")
	pickle.WriteString("ctorch\nFloatStorage\n")
	str("0")
	str("cpu")
	pickle.WriteString("K\x04tQK\x00K\x02K\x02\x86K\x02K\x01\x86\x89}tRss.")
	filename := filepath.Join(t.TempDir(), "model.pt")
	f, err := os.Create(filename)
	if err != nil {
		t.Fatal(err)
	}
	z := zip.NewWriter(f)
	entry, err := z.Create("archive/data.pkl")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := entry.Write(pickle.Bytes()); err != nil {
		t.Fatal(err)
	}
	entry, err = z.Create("archive/data/0")
	if err != nil {
		t.Fatal(err)
	}
	if err := binary.Write(entry, binary.LittleEndian, data); err != nil {
		t.Fatal(err)
	}
	if err := z.Close(); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return filename
}

func TestLoad(t *testing.T) {
	want := []float32{1, 2, -3, 4}
	got, err := Load(checkpoint(t, want))
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got["test"].Shape, []int{2, 2}) || !slices.Equal(got["test"].Data, want) {
		t.Fatalf("decoded %v", got)
	}
}

func TestRejectInvalidWeights(t *testing.T) {
	if _, err := Load(checkpoint(t, []float32{1, 2, 3, float32(math.NaN())})); err == nil {
		t.Fatal("accepted NaN")
	}
	if _, err := Load(checkpoint(t, []float32{1, 2})); err == nil {
		t.Fatal("accepted truncated storage")
	}
	filename := filepath.Join(t.TempDir(), "bad.pt")
	if err := os.WriteFile(filename, []byte("not a checkpoint"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(filename); err == nil {
		t.Fatal("accepted malformed file")
	}
}
