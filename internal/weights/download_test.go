package weights

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

type transport func(*http.Request) (*http.Response, error)

func (f transport) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func TestDownloadIntegrity(t *testing.T) {
	data := "a model checkpoint"
	digest := sha256.Sum256([]byte(data))
	client := &http.Client{Transport: transport(func(r *http.Request) (*http.Response, error) {
		return &http.Response{StatusCode: 200, Body: io.NopCloser(strings.NewReader(data)), Header: make(http.Header)}, nil
	})}
	dir := t.TempDir()
	filename := filepath.Join(dir, "model.pt")
	if err := download(context.Background(), client, "https://example.test/model", filename, hex.EncodeToString(digest[:])); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(filename)
	if err != nil || string(got) != data {
		t.Fatalf("download: %q, %v", got, err)
	}
	if err := download(context.Background(), client, "https://example.test/model", filename, "wrong hash"); err == nil {
		t.Fatal("accepted a bad hash")
	}
	got, err = os.ReadFile(filename)
	if err != nil || string(got) != data {
		t.Fatal("failed download changed existing checkpoint")
	}
	entries, err := os.ReadDir(dir)
	if err != nil || len(entries) != 1 {
		t.Fatal("partial file was not cleaned up")
	}
}

func TestDownloadRejectsCorruptCache(t *testing.T) {
	dir := t.TempDir()
	filename := filepath.Join(dir, "maia3-5m.pt")
	if err := os.WriteFile(filename, []byte("corrupt"), 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := Download(context.Background(), "5m", dir); err == nil {
		t.Fatal("accepted corrupt cached checkpoint")
	}
	if _, err := Download(context.Background(), "unknown", dir); err == nil {
		t.Fatal("accepted unknown model")
	}
}
