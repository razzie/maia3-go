// Package weights reads Maia3 checkpoints as data, without a Python runtime.
package weights

import (
	"archive/zip"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"path"
	"slices"
	"strings"

	"github.com/nlpodyssey/gopickle/pickle"
	"github.com/nlpodyssey/gopickle/pytorch"
	"github.com/nlpodyssey/gopickle/types"
)

type Tensor struct {
	Shape []int
	Data  []float32
}

type dictionary interface {
	Get(interface{}) (interface{}, bool)
}

// Storage is resolved lazily so loading the original training archive never
// allocates the optimizer tensors. ReadFull (via binary.Read) detects truncation.
type storage struct {
	file  *zip.File
	size  int
	dtype string
}

func (*storage) SetFromFile(io.Reader) error              { return fmt.Errorf("lazy storage") }
func (*storage) SetFromFileWithSize(io.Reader, int) error { return fmt.Errorf("lazy storage") }

func readArchive(archive *zip.ReadCloser) (any, error) {
	files := make(map[string]*zip.File)
	for _, f := range archive.File {
		name := path.Base(f.Name)
		if _, exists := files[name]; exists {
			return nil, fmt.Errorf("duplicate archive entry %s", name)
		}
		files[name] = f
	}
	meta := files["data.pkl"]
	if meta == nil || meta.UncompressedSize64 > 16<<20 {
		return nil, fmt.Errorf("missing or oversized checkpoint metadata")
	}
	if order := files["byteorder"]; order != nil {
		r, err := order.Open()
		if err != nil {
			return nil, err
		}
		data, err := io.ReadAll(io.LimitReader(r, 16))
		r.Close()
		if err != nil || string(data) != "little" {
			return nil, fmt.Errorf("only little-endian checkpoints are supported")
		}
	}
	r, err := meta.Open()
	if err != nil {
		return nil, err
	}
	defer r.Close()
	u := pickle.NewUnpickler(io.LimitReader(r, 16<<20))
	u.FindClass = func(module, name string) (any, error) {
		switch module + "." + name {
		case "collections.OrderedDict":
			return &types.OrderedDictClass{}, nil
		case "torch._utils._rebuild_tensor_v2":
			return &pytorch.RebuildTensorV2{}, nil
		case "torch.FloatStorage":
			return "float32", nil
		case "torch.LongStorage":
			return "int64", nil
		default:
			return nil, fmt.Errorf("unsupported checkpoint class %s.%s", module, name)
		}
	}
	u.PersistentLoad = func(id any) (any, error) {
		tuple, ok := id.(*types.Tuple)
		if !ok || tuple.Len() != 5 || tuple.Get(0) != "storage" {
			return nil, fmt.Errorf("invalid storage reference")
		}
		dtype, okType := tuple.Get(1).(string)
		key, okKey := tuple.Get(2).(string)
		size, okSize := tuple.Get(4).(int)
		if !okType || !okKey || !okSize || size < 0 || size > 30_000_000 {
			return nil, fmt.Errorf("invalid storage metadata")
		}
		width := uint64(4)
		if dtype == "int64" {
			width = 8
		} else if dtype != "float32" {
			return nil, fmt.Errorf("unsupported storage %s", dtype)
		}
		file := files[key]
		if file == nil || file.UncompressedSize64 != uint64(size)*width {
			return nil, fmt.Errorf("missing or truncated storage %s", key)
		}
		return &storage{file, size, dtype}, nil
	}
	return u.Load()
}

// Load reads a trusted, local, float32 Maia3 state dict or training checkpoint.
func Load(filename string) (result map[string]Tensor, err error) {
	// The third-party decoder can panic on malformed pickle data.
	defer func() {
		if r := recover(); r != nil {
			result, err = nil, fmt.Errorf("decode checkpoint: %v", r)
		}
	}()
	archive, err := zip.OpenReader(filename)
	if err != nil {
		return nil, fmt.Errorf("open checkpoint ZIP: %w", err)
	}
	defer archive.Close()
	value, err := readArchive(archive)
	if err != nil {
		return nil, fmt.Errorf("decode checkpoint: %w", err)
	}
	if dict, ok := value.(dictionary); ok {
		if state, exists := dict.Get("model_state_dict"); exists {
			value = state
		}
	}
	entries := make(map[string]interface{})
	switch dict := value.(type) {
	case *types.OrderedDict:
		for key, entry := range dict.Map {
			name, ok := key.(string)
			if !ok {
				return nil, fmt.Errorf("non-string tensor name")
			}
			entries[name] = entry.Value
		}
	case *types.Dict:
		for _, entry := range *dict {
			name, ok := entry.Key.(string)
			if !ok {
				return nil, fmt.Errorf("non-string tensor name")
			}
			entries[name] = entry.Value
		}
	default:
		return nil, fmt.Errorf("expected a state dictionary, got %T", value)
	}
	result = make(map[string]Tensor)
	decoded := make(map[*zip.File][]float32)
	for name, value := range entries {
		name = strings.TrimPrefix(name, "module.")
		name = strings.ReplaceAll(name, "smolgen", "gab")
		if strings.HasPrefix(name, "fc_ponder") {
			continue // Clock-time prediction is not used for move or WDL inference.
		}
		t, ok := value.(*pytorch.Tensor)
		if !ok {
			return nil, fmt.Errorf("%s: expected tensor, got %T", name, value)
		}
		s, ok := t.Source.(*storage)
		if !ok || s.dtype != "float32" {
			return nil, fmt.Errorf("%s: expected float32 storage", name)
		}
		n := 1
		for i := len(t.Size) - 1; i >= 0; i-- {
			if t.Size[i] <= 0 || t.Stride[i] != n || t.Size[i] > 30_000_000/n {
				return nil, fmt.Errorf("%s: unsupported shape or non-contiguous tensor", name)
			}
			n *= t.Size[i]
		}
		if t.StorageOffset < 0 || n > s.size-t.StorageOffset {
			return nil, fmt.Errorf("%s: tensor outside storage", name)
		}
		data, exists := decoded[s.file]
		if !exists {
			data = make([]float32, s.size)
			r, err := s.file.Open()
			if err != nil {
				return nil, err
			}
			err = binary.Read(r, binary.LittleEndian, data)
			r.Close()
			if err != nil {
				return nil, fmt.Errorf("%s: %w", name, err)
			}
			decoded[s.file] = data
		}
		data = data[t.StorageOffset : t.StorageOffset+n]
		for _, v := range data {
			if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
				return nil, fmt.Errorf("%s: non-finite weight", name)
			}
		}
		if _, exists := result[name]; exists {
			return nil, fmt.Errorf("duplicate tensor %s", name)
		}
		result[name] = Tensor{Shape: slices.Clone(t.Size), Data: data}
	}
	return result, nil
}
