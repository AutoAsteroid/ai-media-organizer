package ai_test

import (
	"archive/tar"
	"archive/zip"
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/sidecar"
)

func TestResolvePythonMSYS2BinPythonExeOnWindows(t *testing.T) {
	if runtime.GOOS != "windows" {
		t.Skip("Windows-specific MSYS2 bin/python.exe check")
	}
	dir := t.TempDir()
	msysPy := filepath.Join(dir, ".venv", "bin", "python.exe")
	if err := os.MkdirAll(filepath.Dir(msysPy), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(msysPy, []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}
	res, err := ai.ResolvePython(dir, "")
	if err != nil {
		t.Fatalf("ResolvePython: %v", err)
	}
	if !res.FromVenv || res.Path != msysPy {
		t.Fatalf("expected MSYS2 bin/python.exe %q, got %+v", msysPy, res)
	}
}

func TestExtractEmbeddedSidecarAndConsentGuard(t *testing.T) {
	target := filepath.Join(t.TempDir(), "sidecar")
	if err := sidecar.ExtractTo(target); err != nil {
		t.Fatalf("sidecar.ExtractTo: %v", err)
	}
	for _, f := range []string{"main.py", "requirements.txt"} {
		info, err := os.Stat(filepath.Join(target, f))
		if err != nil || info.Size() == 0 {
			t.Fatalf("expected extracted %s in %s, err=%v", f, target, err)
		}
	}

	// BootstrapSidecar must refuse without explicit user consent.
	_, err := ai.BootstrapSidecar(context.Background(), ai.DefaultSidecarConfig(target), false, nil)
	if !errors.Is(err, ai.ErrConsentRequired) {
		t.Fatalf("expected ErrConsentRequired, got %v", err)
	}
}

func TestUVAssetMappingAndEnsureUVExtraction(t *testing.T) {
	arch, bin, err := ai.UVAssetForPlatform("windows", "amd64")
	if err != nil || arch != "uv-x86_64-pc-windows-msvc.zip" || bin != "uv.exe" {
		t.Fatalf("windows/amd64 asset mismatch: %q %q err=%v", arch, bin, err)
	}
	archMac, binMac, err := ai.UVAssetForPlatform("darwin", "arm64")
	if err != nil || archMac != "uv-aarch64-apple-darwin.tar.gz" || binMac != "uv" {
		t.Fatalf("darwin/arm64 asset mismatch: %q %q err=%v", archMac, binMac, err)
	}

	// Build an in-memory archive matching the current OS so EnsureUV extracts it cleanly.
	curArch, curBin, err := ai.UVAssetForPlatform(runtime.GOOS, runtime.GOARCH)
	if err != nil {
		t.Skip("unsupported test host platform")
	}

	var payload bytes.Buffer
	if runtime.GOOS == "windows" {
		zw := zip.NewWriter(&payload)
		fw, err := zw.Create("uv-pkg/" + curBin)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = fw.Write([]byte("fake-uv-binary"))
		_ = zw.Close()
	} else {
		gw := gzip.NewWriter(&payload)
		tw := tar.NewWriter(gw)
		body := []byte("fake-uv-binary")
		_ = tw.WriteHeader(&tar.Header{Name: "uv-pkg/" + curBin, Mode: 0o755, Size: int64(len(body))})
		_, _ = tw.Write(body)
		_ = tw.Close()
		_ = gw.Close()
	}

	rt := roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if req.URL.Path != "/"+curArch {
			return &http.Response{StatusCode: 404, Body: io.NopCloser(bytes.NewReader(nil))}, nil
		}
		return &http.Response{
			StatusCode:    200,
			ContentLength: int64(payload.Len()),
			Body:          io.NopCloser(bytes.NewReader(payload.Bytes())),
		}, nil
	})

	t.Setenv("PATH", t.TempDir())
	toolsDir := filepath.Join(t.TempDir(), "tools")
	var phases []string
	gotBin, err := ai.EnsureUV(context.Background(), toolsDir, "http://uv.local", &http.Client{Transport: rt}, func(p ai.ModelDownloadProgress) {
		phases = append(phases, p.Phase)
	})
	if err != nil {
		t.Fatalf("EnsureUV: %v", err)
	}
	if filepath.Base(gotBin) != curBin {
		t.Fatalf("expected binary %q, got %q", curBin, gotBin)
	}
	data, err := os.ReadFile(gotBin)
	if err != nil || string(data) != "fake-uv-binary" {
		t.Fatalf("unexpected extracted binary content: %q err=%v", string(data), err)
	}
	if len(phases) == 0 || phases[0] != "bootstrapping" {
		t.Fatalf("expected bootstrapping progress events, got %v", phases)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
