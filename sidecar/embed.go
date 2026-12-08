// Package sidecar embeds the Python FastAPI service source and requirements
// into the Go binary so standalone releases require zero manual file copying.
package sidecar

import (
	"embed"
	"fmt"
	"os"
	"path/filepath"
)

//go:embed main.py requirements.txt
var Files embed.FS

// ExtractTo writes the embedded main.py and requirements.txt into targetDir,
// overwriting only when file contents differ so existing .venv state stays intact.
func ExtractTo(targetDir string) error {
	if err := os.MkdirAll(targetDir, 0o755); err != nil {
		return fmt.Errorf("sidecar: create dir %q: %w", targetDir, err)
	}
	for _, name := range []string{"main.py", "requirements.txt"} {
		data, err := Files.ReadFile(name)
		if err != nil {
			return fmt.Errorf("sidecar: read embedded %s: %w", name, err)
		}
		dst := filepath.Join(targetDir, name)
		if existing, err := os.ReadFile(dst); err == nil && string(existing) == string(data) {
			continue
		}
		if err := os.WriteFile(dst, data, 0o644); err != nil {
			return fmt.Errorf("sidecar: write %q: %w", dst, err)
		}
	}
	return nil
}
