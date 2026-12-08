package ai

import (
	"archive/tar"
	"archive/zip"
	"bufio"
	"compress/gzip"
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/sidecar"
)

const defaultUVBaseURL = "https://github.com/astral-sh/uv/releases/latest/download"

// UVAssetForPlatform returns the official Astral uv release archive filename and
// executable name for goos/goarch.
func UVAssetForPlatform(goos, goarch string) (archiveName, binName string, err error) {
	switch goos {
	case "windows":
		switch goarch {
		case "amd64":
			return "uv-x86_64-pc-windows-msvc.zip", "uv.exe", nil
		case "arm64":
			return "uv-aarch64-pc-windows-msvc.zip", "uv.exe", nil
		}
	case "darwin":
		switch goarch {
		case "arm64":
			return "uv-aarch64-apple-darwin.tar.gz", "uv", nil
		case "amd64":
			return "uv-x86_64-apple-darwin.tar.gz", "uv", nil
		}
	case "linux":
		switch goarch {
		case "amd64":
			return "uv-x86_64-unknown-linux-gnu.tar.gz", "uv", nil
		case "arm64":
			return "uv-aarch64-unknown-linux-gnu.tar.gz", "uv", nil
		}
	}
	return "", "", fmt.Errorf("ai: unsupported OS/arch for uv bootstrap: %s/%s", goos, goarch)
}

// DetectNvidiaGPU returns true when nvidia-smi is available and reports at least one GPU.
func DetectNvidiaGPU() bool {
	if runtime.GOOS != "windows" && runtime.GOOS != "linux" {
		return false
	}
	bin, err := exec.LookPath("nvidia-smi")
	if err != nil {
		return false
	}
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, bin, "-L").Output()
	return err == nil && strings.Contains(string(out), "GPU")
}

// EnsureUV locates uv on PATH or inside toolsDir, downloading and extracting the
// standalone release binary if missing.
func EnsureUV(
	ctx context.Context,
	toolsDir, baseURL string,
	httpClient *http.Client,
	progressFn func(ModelDownloadProgress),
) (string, error) {
	archiveName, binName, err := UVAssetForPlatform(runtime.GOOS, runtime.GOARCH)
	if err != nil {
		return "", err
	}

	if found, err := exec.LookPath(binName); err == nil {
		return found, nil
	}

	if toolsDir == "" {
		toolsDir = DefaultSidecarConfig("").ToolsDir
	}
	targetBin := filepath.Join(toolsDir, binName)
	if info, err := os.Stat(targetBin); err == nil && !info.IsDir() && info.Size() > 0 {
		return targetBin, nil
	}

	if baseURL == "" {
		baseURL = defaultUVBaseURL
	}
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 5 * time.Minute}
	}

	if err := os.MkdirAll(toolsDir, 0o755); err != nil {
		return "", fmt.Errorf("ai: create tools dir: %w", err)
	}

	url := strings.TrimRight(baseURL, "/") + "/" + archiveName
	emitBootstrapProgress(progressFn, "bootstrapping", 8, 0, 0, fmt.Sprintf("Downloading standalone uv runtime (%s)...", archiveName))

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return "", err
	}
	resp, err := httpClient.Do(req)
	if err != nil {
		return "", fmt.Errorf("ai: download uv: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		return "", fmt.Errorf("ai: download uv HTTP %d from %s", resp.StatusCode, url)
	}

	archiveTmp, err := os.CreateTemp(toolsDir, "uv-archive-*")
	if err != nil {
		return "", err
	}
	archivePath := archiveTmp.Name()
	defer os.Remove(archivePath)

	total := resp.ContentLength
	var downloaded int64
	buf := make([]byte, 64*1024)
	lastEmit := time.Time{}

	for {
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			if _, wErr := archiveTmp.Write(buf[:n]); wErr != nil {
				_ = archiveTmp.Close()
				return "", wErr
			}
			downloaded += int64(n)
			if progressFn != nil && (time.Since(lastEmit) > 150*time.Millisecond || readErr == io.EOF) {
				pct := 12.0
				if total > 0 {
					pct = 8.0 + (float64(downloaded)/float64(total))*17.0 // 8%..25%
				}
				emitBootstrapProgress(progressFn, "bootstrapping", pct, downloaded, total, "Downloading uv runtime...")
				lastEmit = time.Now()
			}
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			_ = archiveTmp.Close()
			return "", fmt.Errorf("ai: read uv archive: %w", readErr)
		}
	}
	if err := archiveTmp.Close(); err != nil {
		return "", err
	}

	if strings.HasSuffix(archiveName, ".zip") {
		err = extractBinaryFromZip(archivePath, binName, targetBin)
	} else {
		err = extractBinaryFromTarGz(archivePath, binName, targetBin)
	}
	if err != nil {
		return "", fmt.Errorf("ai: extract uv binary: %w", err)
	}
	return targetBin, nil
}

// BootstrapCmdRunner executes an external command (overridable in unit tests).
type BootstrapCmdRunner func(ctx context.Context, dir, bin string, args []string, onLine func(string)) error

// BootstrapSidecar extracts the embedded sidecar files, downloads standalone uv
// if missing, provisions a managed Python venv, and installs requirements.txt
// (selecting CUDA PyTorch on Windows/Linux NVIDIA GPUs). Requires allowInstall=true.
func BootstrapSidecar(
	ctx context.Context,
	cfg SidecarConfig,
	allowInstall bool,
	progressFn func(ModelDownloadProgress),
) (string, error) {
	return BootstrapSidecarWithDeps(ctx, cfg, allowInstall, progressFn, nil, nil)
}

// BootstrapSidecarWithDeps is the testable core of BootstrapSidecar allowing
// custom command runners and dependency checks while always normalizing paths to
// absolute paths.
func BootstrapSidecarWithDeps(
	ctx context.Context,
	cfg SidecarConfig,
	allowInstall bool,
	progressFn func(ModelDownloadProgress),
	runner BootstrapCmdRunner,
	depsChecker func(ctx context.Context, pythonPath, sidecarDir string) error,
) (string, error) {
	if !allowInstall {
		return "", fmt.Errorf("%w: explicit user consent is required to install the local AI runtime", ErrConsentRequired)
	}
	if cfg.SidecarDir == "" {
		cfg.SidecarDir = ManagedSidecarDir()
	}
	absSidecarDir, err := filepath.Abs(cfg.SidecarDir)
	if err != nil {
		return "", fmt.Errorf("ai: resolve sidecar dir %q: %w", cfg.SidecarDir, err)
	}
	if cfg.ToolsDir == "" {
		cfg.ToolsDir = DefaultSidecarConfig(absSidecarDir).ToolsDir
	}
	if runner == nil {
		runner = runStreamedCmd
	}
	if depsChecker == nil {
		depsChecker = func(c context.Context, pyPath, dir string) error {
			return CheckDependencies(c, pyPath, dir)
		}
	}

	emitBootstrapProgress(progressFn, "bootstrapping", 3, 0, 0, "Extracting sidecar service files...")
	if err := sidecar.ExtractTo(absSidecarDir); err != nil {
		return "", err
	}

	// Fast exit if an existing .venv already passes dependency checks.
	if py, err := ResolvePython(absSidecarDir, cfg.PythonPath); err == nil && py.FromVenv {
		if depsChecker(ctx, py.Path, absSidecarDir) == nil {
			emitBootstrapProgress(progressFn, "ready", 100, 0, 0, "Python AI sidecar environment is ready")
			return py.Path, nil
		}
	}

	uvPath, err := EnsureUV(ctx, cfg.ToolsDir, cfg.UVBaseURL, nil, progressFn)
	if err != nil {
		return "", err
	}

	// Pass absolute paths for .venv, --python, and requirements.txt without relying
	// on cmd.Dir so relative SidecarDir inputs never get double-prefixed.
	absVenvDir := filepath.Join(absSidecarDir, ".venv")
	emitBootstrapProgress(progressFn, "bootstrapping", 28, 0, 0, "Provisioning managed Python 3.11 environment with uv...")
	if err := runner(ctx, "", uvPath, []string{
		"venv", "--python", "3.11", "--allow-existing", absVenvDir,
	}, func(line string) {
		emitBootstrapProgress(progressFn, "bootstrapping", 32, 0, 0, line)
	}); err != nil {
		return "", fmt.Errorf("ai: uv venv failed: %w", err)
	}

	py, err := ResolvePython(absSidecarDir, "")
	if err != nil {
		return "", fmt.Errorf("ai: locate python inside new venv: %w", err)
	}
	absPyPath, err := filepath.Abs(py.Path)
	if err != nil {
		absPyPath = py.Path
	}

	if DetectNvidiaGPU() {
		emitBootstrapProgress(progressFn, "bootstrapping", 40, 0, 0, "NVIDIA GPU detected — installing CUDA-enabled PyTorch...")
		if err := runner(ctx, "", uvPath, []string{
			"pip", "install", "--python", absPyPath, "torch",
			"--index-url", "https://download.pytorch.org/whl/cu124",
		}, func(line string) {
			emitBootstrapProgress(progressFn, "bootstrapping", 55, 0, 0, line)
		}); err != nil {
			// Fall back to standard PyPI wheel if CUDA index is unreachable.
			emitBootstrapProgress(progressFn, "bootstrapping", 55, 0, 0, "Falling back to standard PyTorch wheel...")
		}
	}

	absReqPath := filepath.Join(absSidecarDir, "requirements.txt")
	emitBootstrapProgress(progressFn, "bootstrapping", 65, 0, 0, "Installing FastAPI, OpenCLIP, and clustering packages...")
	if err := runner(ctx, "", uvPath, []string{
		"pip", "install", "--python", absPyPath, "-r", absReqPath,
	}, func(line string) {
		emitBootstrapProgress(progressFn, "bootstrapping", 82, 0, 0, line)
	}); err != nil {
		return "", fmt.Errorf("ai: uv pip install failed: %w", err)
	}

	emitBootstrapProgress(progressFn, "bootstrapping", 96, 0, 0, "Verifying Python AI imports...")
	if err := depsChecker(ctx, absPyPath, absSidecarDir); err != nil {
		return "", err
	}

	emitBootstrapProgress(progressFn, "ready", 100, 0, 0, "AI runtime installed and ready")
	return absPyPath, nil
}

func emitBootstrapProgress(
	fn func(ModelDownloadProgress),
	phase string,
	pct float64,
	downloaded, total int64,
	msg string,
) {
	if fn == nil {
		return
	}
	fn(ModelDownloadProgress{
		Phase:           phase,
		ModelID:         "sidecar-runtime",
		DownloadedBytes: downloaded,
		TotalBytes:      total,
		Percent:         pct,
		Message:         msg,
	})
}

func runStreamedCmd(ctx context.Context, dir, bin string, args []string, onLine func(string)) error {
	cmd := exec.CommandContext(ctx, bin, args...)
	cmd.Dir = dir
	pr, pw := io.Pipe()
	cmd.Stdout = pw
	cmd.Stderr = pw

	if err := cmd.Start(); err != nil {
		_ = pw.Close()
		_ = pr.Close()
		return err
	}

	var tail []string
	done := make(chan struct{})
	go func() {
		defer close(done)
		sc := bufio.NewScanner(pr)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if line == "" {
				continue
			}
			tail = append(tail, line)
			if len(tail) > 10 {
				tail = tail[1:]
			}
			if onLine != nil {
				onLine(line)
			}
		}
	}()

	waitErr := cmd.Wait()
	_ = pw.Close()
	<-done
	_ = pr.Close()

	if waitErr != nil {
		return fmt.Errorf("%w: %s", waitErr, strings.Join(tail, " | "))
	}
	return nil
}

func extractBinaryFromZip(zipPath, targetBase, dstPath string) error {
	zr, err := zip.OpenReader(zipPath)
	if err != nil {
		return err
	}
	defer zr.Close()

	for _, f := range zr.File {
		if f.FileInfo().IsDir() || filepath.Base(f.Name) != targetBase {
			continue
		}
		rc, err := f.Open()
		if err != nil {
			return err
		}
		err = writeAtomicBinary(dstPath, rc)
		_ = rc.Close()
		return err
	}
	return fmt.Errorf("binary %q not found inside zip archive", targetBase)
}

func extractBinaryFromTarGz(tgzPath, targetBase, dstPath string) error {
	f, err := os.Open(tgzPath)
	if err != nil {
		return err
	}
	defer f.Close()

	gz, err := gzip.NewReader(f)
	if err != nil {
		return err
	}
	defer gz.Close()

	tr := tar.NewReader(gz)
	for {
		hdr, err := tr.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		if hdr.Typeflag == tar.TypeReg && filepath.Base(hdr.Name) == targetBase {
			return writeAtomicBinary(dstPath, tr)
		}
	}
	return fmt.Errorf("binary %q not found inside tar.gz archive", targetBase)
}

func writeAtomicBinary(dstPath string, r io.Reader) error {
	tmp, err := os.CreateTemp(filepath.Dir(dstPath), ".uv_*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	if _, err := io.Copy(tmp, r); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if err := os.Chmod(tmpName, 0o755); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if err := os.Rename(tmpName, dstPath); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}
