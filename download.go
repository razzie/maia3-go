package maia3

import (
	"context"

	"maia3-go/internal/weights"
)

// Download verifies a cached checkpoint or downloads the original released
// model ("5m", "23m", "79m", or "3m" ablation) into directory, returning its filename.
// Load and Predict never download anything automatically.
func Download(ctx context.Context, kind, directory string) (string, error) {
	return weights.Download(ctx, kind, directory)
}
