package ai_test

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
)

func TestResolvePythonPrefersVenvAndOverride(t *testing.T) {
	sidecarDir := t.TempDir()

	// Create fake sidecar/.venv interpreter matching current OS layout.
	var venvPy string
	if runtime.GOOS == "windows" {
		venvPy = filepath.Join(sidecarDir, ".venv", "Scripts", "python.exe")
	} else {
		venvPy = filepath.Join(sidecarDir, ".venv", "bin", "python")
	}
	if err := os.MkdirAll(filepath.Dir(venvPy), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(venvPy, []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}

	res, err := ai.ResolvePython(sidecarDir, "")
	if err != nil {
		t.Fatalf("ResolvePython venv: %v", err)
	}
	if !res.FromVenv || res.Path != venvPy {
		t.Fatalf("expected .venv python %q, got %+v", venvPy, res)
	}

	overrideRes, err := ai.ResolvePython(sidecarDir, "/custom/python")
	if err != nil {
		t.Fatalf("ResolvePython override: %v", err)
	}
	if overrideRes.FromVenv || overrideRes.Path != "/custom/python" {
		t.Fatalf("expected override python, got %+v", overrideRes)
	}
}

func TestSetupInstructionsAndMissingDepsError(t *testing.T) {
	msg := ai.SetupInstructions("sidecar")
	if !strings.Contains(msg, ".venv") || !strings.Contains(msg, "requirements.txt") {
		t.Fatalf("expected .venv and requirements.txt in setup instructions, got %q", msg)
	}

	// If python exists on PATH, verify CheckDependencies returns ErrSidecarDepsMissing
	// with setup instructions when a nonexistent module is checked.
	py, err := ai.ResolvePython(t.TempDir(), "")
	if err != nil {
		t.Skip("no system python available for CheckDependencies test")
	}
	err = ai.CheckDependencies(context.Background(), py.Path, "sidecar", "nonexistent_pkg_xyz_12345")
	if !errors.Is(err, ai.ErrSidecarDepsMissing) {
		t.Fatalf("expected ErrSidecarDepsMissing, got %v", err)
	}
	if !strings.Contains(err.Error(), "requirements.txt") {
		t.Fatalf("expected setup instructions in error, got %v", err)
	}
}
