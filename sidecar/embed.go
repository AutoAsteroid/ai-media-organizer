// Package sidecar embeds the Python FastAPI service source and requirements
// into the Go binary so standalone releases require zero manual file copying.
package sidecar

import (
	"crypto/sha256"
	"embed"
	"encoding/hex"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
)

//go:embed *.py requirements.txt README.md
var Files embed.FS

// ExtractTo writes the embedded sidecar sources into targetDir. A content hash
// marks the source version; the virtual environment is kept across source updates.
func ExtractTo(targetDir string) error {
	if err := os.MkdirAll(targetDir, 0o755); err != nil {
		return fmt.Errorf("sidecar: create dir %q: %w", targetDir, err)
	}
	names, err := fs.Glob(Files, "*")
	if err != nil {
		return fmt.Errorf("sidecar: list embedded files: %w", err)
	}
	sort.Strings(names)
	h := sha256.New()
	contents := make(map[string][]byte, len(names))
	for _, name := range names {
		data, err := Files.ReadFile(name)
		if err != nil {
			return fmt.Errorf("sidecar: read embedded %s: %w", name, err)
		}
		contents[name] = data
		_, _ = h.Write([]byte(name))
		_, _ = h.Write([]byte{0})
		_, _ = h.Write(data)
	}
	version := hex.EncodeToString(h.Sum(nil))
	versionPath := filepath.Join(targetDir, ".embedded-version")
	oldVersion, _ := os.ReadFile(versionPath)
	versionChanged := string(oldVersion) != version
	for _, name := range names {
		data := contents[name]
		dst := filepath.Join(targetDir, name)
		if existing, err := os.ReadFile(dst); err == nil && string(existing) == string(data) {
			continue
		}
		if err := os.WriteFile(dst, data, 0o644); err != nil {
			return fmt.Errorf("sidecar: write %q: %w", dst, err)
		}
	}
	if versionChanged {
		if err := os.WriteFile(versionPath, []byte(version), 0o644); err != nil {
			return fmt.Errorf("sidecar: write version marker: %w", err)
		}
	}
	return nil
}
