package weights

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

type asset struct{ repo, revision, filename, sha string }

// Revisions and LFS SHA-256 values from the official UofTCSSLab repositories.
var assets = map[string]asset{
	"5m":  {"Maia3-5M", "b6559de2398d7140b985f28fd2c19fb5e47ddabe", "maia3-5m.pt", "ba14208b2992d85502f5fb501934abf6aaaeb355e9f3fdf90e326911f562524f"},
	"23m": {"Maia3-23M", "51a0145a8178046f7de23119160b136672deeb2b", "maia3-23m.pt", "bce6cd1af5f0399ac7eed33fabb7a6a2ef6193662c2740f262bf93af7bfb3569"},
	"79m": {"Maia3-79M", "a107d6ceb7b298cb04ae1da4edffe2939858b894", "maia3-79m.pt", "3fc6181d5db789b45a15305732148757ae74efa3e0028e81ba335b462dac45c2"},
	"3m":  {"Maia3-ablate-3M", "990dfd78e6403805dbbbb5fcfccd4b3d3e778cc1", "maia3-3m.pt", "3a18b880cfc845658125d47ed4b3e5eff949d66420682d113886bce993817fa9"},
}

// Download verifies an existing checkpoint, or downloads and atomically installs
// the published original. The network is only used by this explicit operation.
func Download(ctx context.Context, kind, directory string) (string, error) {
	a, ok := assets[kind]
	if !ok {
		return "", fmt.Errorf("model type must be 5m, 23m, 79m, or 3m (ablation)")
	}
	if err := os.MkdirAll(directory, 0755); err != nil {
		return "", err
	}
	filename := filepath.Join(directory, a.filename)
	if f, err := os.Open(filename); err == nil {
		h := sha256.New()
		_, copyErr := io.Copy(h, f)
		closeErr := f.Close()
		if copyErr != nil {
			return "", copyErr
		}
		if closeErr != nil {
			return "", closeErr
		}
		if hex.EncodeToString(h.Sum(nil)) != a.sha {
			return "", fmt.Errorf("checksum mismatch for %s; remove or move it before downloading again", filename)
		}
		return filename, nil
	} else if !os.IsNotExist(err) {
		return "", err
	}
	url := "https://huggingface.co/UofTCSSLab/" + a.repo + "/resolve/" + a.revision + "/" + a.filename
	client := &http.Client{Timeout: 15 * time.Minute}
	if err := download(ctx, client, url, filename, a.sha); err != nil {
		return "", err
	}
	return filename, nil
}

func download(ctx context.Context, client *http.Client, url, filename, expectedSHA string) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("download model: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download model: HTTP %s", resp.Status)
	}
	f, err := os.CreateTemp(filepath.Dir(filename), ".maia3-*.part")
	if err != nil {
		return err
	}
	defer os.Remove(f.Name())
	defer f.Close()
	h := sha256.New()
	const limit = 512 << 20
	n, err := io.Copy(io.MultiWriter(f, h), io.LimitReader(resp.Body, limit+1))
	if err != nil {
		return err
	}
	if n > limit {
		return fmt.Errorf("checkpoint exceeds 512 MiB")
	}
	if hex.EncodeToString(h.Sum(nil)) != expectedSHA {
		return fmt.Errorf("download checksum mismatch; expected %s", expectedSHA)
	}
	if err := f.Chmod(0644); err != nil {
		return err
	}
	if err := f.Sync(); err != nil {
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	return os.Rename(f.Name(), filename)
}
