package ai_test

import (
	"archive/tar"
	"archive/zip"
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"errors"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"runtime"
	"strings"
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
		if len(c.args) >= 8 && c.args[0] == "pip" && c.args[1] == "install" && c.args[6] == "-r" {
			sawPipReq = true
			if c.args[4] != "--python" || !filepath.IsAbs(c.args[5]) || c.args[5] != expectedPy {
				t.Fatalf("expected --python %q, got %v", expectedPy, c.args)
			}
			if !filepath.IsAbs(c.args[7]) || c.args[7] != expectedReq {
				t.Fatalf("expected absolute requirements.txt %q, got %q", expectedReq, c.args[7])
			}
		}
	}
	if !sawVenv || !sawPipReq {
		t.Fatalf("missing expected uv commands; calls=%+v", calls)
	}
	if !strings.Contains(ai.CUDAIndexURL, "cu128") {
		t.Fatalf("expected CUDAIndexURL to target cu128 for Blackwell GPUs, got %q", ai.CUDAIndexURL)
	}
}

func TestScanLinesOrCRAndUVByteParsing(t *testing.T) {
	sc := bufio.NewScanner(strings.NewReader("first\rsecond\r\nthird\nfourth"))
	sc.Split(ai.ScanLinesOrCR)
	var lines []string
	for sc.Scan() {
		lines = append(lines, sc.Text())
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	want := []string{"first", "second", "third", "fourth"}
	if len(lines) != len(want) {
		t.Fatalf("expected %v, got %v", want, lines)
	}
	for i := range want {
		if lines[i] != want[i] {
			t.Fatalf("line %d: got %q want %q", i, lines[i], want[i])
		}
	}

	dl, tot := ai.ParseUVByteSizes("Downloading torch (2.4GiB)")
	if dl != 0 || tot < 2_400_000_000 {
		t.Fatalf("expected ~2.4GiB total, got dl=%d tot=%d", dl, tot)
	}
	dl2, tot2 := ai.ParseUVByteSizes("torch 512.0 MiB / 2.0 GiB")
	if dl2 != 512*1024*1024 || tot2 != 2*1024*1024*1024 {
		t.Fatalf("expected 512MiB / 2GiB, got dl=%d tot=%d", dl2, tot2)
	}
}

func TestBootstrapProgressLinesAndCancellation(t *testing.T) {
	workDir := t.TempDir()
	toolsDir := filepath.Join(workDir, "tools")
	sidecarDir := filepath.Join(workDir, "sidecar")
	_ = os.MkdirAll(toolsDir, 0o755)
	_, binName, err := ai.UVAssetForPlatform(runtime.GOOS, runtime.GOARCH)
	if err != nil {
		t.Skip("unsupported host platform")
	}
	_ = os.WriteFile(filepath.Join(toolsDir, binName), []byte("stub"), 0o755)
	t.Setenv("PATH", t.TempDir())

	pyPath := filepath.Join(sidecarDir, ".venv", "bin", "python")
	if runtime.GOOS == "windows" {
		pyPath = filepath.Join(sidecarDir, ".venv", "Scripts", "python.exe")
	}

	ctx, cancel := context.WithCancel(context.Background())
	var events []ai.ModelDownloadProgress

	runner := func(c context.Context, dir, bin string, args []string, onLine func(string)) error {
		if len(args) > 0 && args[0] == "venv" {
			_ = os.MkdirAll(filepath.Dir(pyPath), 0o755)
			return os.WriteFile(pyPath, []byte("py"), 0o755)
		}
		if onLine != nil {
			onLine("Downloading torch (2.0GiB)")
			onLine("torch 512.0 MiB / 2.0 GiB")
		}
		// Simulate user clicking Cancel mid-install.
		cancel()
		return c.Err()
	}

	_, err = ai.BootstrapSidecarWithDeps(ctx, ai.SidecarConfig{
		SidecarDir: sidecarDir,
		ToolsDir:   toolsDir,
	}, true, func(p ai.ModelDownloadProgress) {
		events = append(events, p)
	}, runner, func(context.Context, string, string) error { return nil })

	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	var sawParsedBytes bool
	for _, ev := range events {
		if ev.DownloadedBytes == 512*1024*1024 && ev.TotalBytes == 2*1024*1024*1024 {
			sawParsedBytes = true
		}
	}
	if !sawParsedBytes {
		t.Fatalf("expected progress event with parsed 512MiB/2GiB, got %+v", events)
	}
}
