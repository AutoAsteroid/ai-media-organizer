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

func TestBootstrapSidecarUsesAbsolutePathsForUVCommands(t *testing.T) {
	// Pass a RELATIVE SidecarDir computed via filepath.Rel from current working dir
	// so we test relative-to-absolute normalization without calling Chdir.
	workDir := t.TempDir()
	absSidecar := filepath.Join(workDir, "rel-sidecar")
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	relSidecar, err := filepath.Rel(wd, absSidecar)
	if err != nil {
		t.Skipf("cannot form relative path between %q and %q: %v", wd, absSidecar, err)
	}
	if filepath.IsAbs(relSidecar) {
		t.Fatalf("expected relative path, got %q", relSidecar)
	}

	// Put a fake uv binary inside toolsDir and empty PATH so EnsureUV picks it cleanly.
	toolsDir := filepath.Join(workDir, "tools")
	if err := os.MkdirAll(toolsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	_, binName, err := ai.UVAssetForPlatform(runtime.GOOS, runtime.GOARCH)
	if err != nil {
		t.Skip("unsupported host platform")
	}
	fakeUV := filepath.Join(toolsDir, binName)
	if err := os.WriteFile(fakeUV, []byte("stub"), 0o755); err != nil {
		t.Fatal(err)
	}
	t.Setenv("PATH", t.TempDir())

	expectedVenv := filepath.Join(absSidecar, ".venv")
	expectedReq := filepath.Join(absSidecar, "requirements.txt")
	var expectedPy string
	if runtime.GOOS == "windows" {
		expectedPy = filepath.Join(expectedVenv, "Scripts", "python.exe")
	} else {
		expectedPy = filepath.Join(expectedVenv, "bin", "python")
	}

	type recordedCmd struct {
		dir  string
		bin  string
		args []string
	}
	var calls []recordedCmd

	runner := func(ctx context.Context, dir, bin string, args []string, onLine func(string)) error {
		calls = append(calls, recordedCmd{dir: dir, bin: bin, args: append([]string(nil), args...)})
		// Simulate `uv venv` creating the venv python executable.
		if len(args) > 0 && args[0] == "venv" {
			if err := os.MkdirAll(filepath.Dir(expectedPy), 0o755); err != nil {
				return err
			}
			return os.WriteFile(expectedPy, []byte("py"), 0o755)
		}
		return nil
	}

	depsChecker := func(ctx context.Context, pyPath, dir string) error {
		if !filepath.IsAbs(pyPath) || pyPath != expectedPy {
			t.Fatalf("expected absolute venv python %q, got %q", expectedPy, pyPath)
		}
		return nil
	}

	cfg := ai.SidecarConfig{
		SidecarDir: relSidecar,
		ToolsDir:   toolsDir,
	}
	gotPy, err := ai.BootstrapSidecarWithDeps(context.Background(), cfg, true, nil, runner, depsChecker)
	if err != nil {
		t.Fatalf("BootstrapSidecarWithDeps: %v", err)
	}
	if gotPy != expectedPy {
		t.Fatalf("expected %q, got %q", expectedPy, gotPy)
	}

	// Verify both `uv venv` and `uv pip install ... -r <abs>/requirements.txt` used
	// empty cmd.Dir and strictly absolute paths.
	var sawVenv, sawPipReq bool
	for _, c := range calls {
		if c.dir != "" {
			t.Fatalf("expected empty cmd.Dir for uv command %v, got %q", c.args, c.dir)
		}
		if len(c.args) >= 5 && c.args[0] == "venv" {
			sawVenv = true
			venvArg := c.args[len(c.args)-1]
			if !filepath.IsAbs(venvArg) || venvArg != expectedVenv {
				t.Fatalf("expected absolute venv path %q, got %q", expectedVenv, venvArg)
			}
		}
		if len(c.args) >= 6 && c.args[0] == "pip" && c.args[1] == "install" && c.args[4] == "-r" {
			sawPipReq = true
			if c.args[2] != "--python" || !filepath.IsAbs(c.args[3]) || c.args[3] != expectedPy {
				t.Fatalf("expected --python %q, got %v", expectedPy, c.args)
			}
			if !filepath.IsAbs(c.args[5]) || c.args[5] != expectedReq {
				t.Fatalf("expected absolute requirements.txt %q, got %q", expectedReq, c.args[5])
			}
		}
	}
	if !sawVenv || !sawPipReq {
		t.Fatalf("missing expected uv commands; calls=%+v", calls)
	}
}
