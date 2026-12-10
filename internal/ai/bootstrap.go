package ai

import (
	"archive/tar"
	"archive/zip"
	"bufio"
	"compress/gzip"
	"context"
	"fmt"
	"io"
	"io/fs"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/procutil"
	"github.com/AutoAsteroid/ai-media-organizer/sidecar"
)

const (
	defaultUVBaseURL = "https://github.com/astral-sh/uv/releases/latest/download"
	// CUDAIndexURL targets PyTorch CUDA 12.8 wheels with Blackwell (sm_120 / RTX 50-series) support.
	CUDAIndexURL = "https://download.pytorch.org/whl/cu128"
)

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
	cmd := exec.CommandContext(ctx, bin, "-L")
	procutil.ConfigureNoWindow(cmd)
	out, err := cmd.Output()
	return err == nil && strings.Contains(string(out), "GPU")
}

// CheckCUDAKernel verifies that pythonPath's PyTorch wheel can execute an actual
// CUDA kernel on the GPU (catching unsupported GPU architectures like Blackwell sm_120
// on older cu124 wheels).
func CheckCUDAKernel(ctx context.Context, pythonPath string) error {
	cmd := exec.CommandContext(ctx, pythonPath, "-B", "-c",
		"import torch; assert torch.cuda.is_available(); (torch.zeros(4, device='cuda') + 1).sum().item()")
	procutil.ConfigureNoWindow(cmd)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("cuda kernel check failed: %v (%s)", err, strings.TrimSpace(string(out)))
	}
	return nil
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
	emitBootstrapProgress(progressFn, "bootstrapping", 8, 0, 0, 0, fmt.Sprintf("Downloading standalone uv runtime (%s)...", archiveName))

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
	var downloaded, prevDownloaded int64
	buf := make([]byte, 64*1024)
	lastEmit := time.Now()
	var emaSpeed float64

	for {
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			if _, wErr := archiveTmp.Write(buf[:n]); wErr != nil {
				_ = archiveTmp.Close()
				return "", wErr
			}
			downloaded += int64(n)
			dt := time.Since(lastEmit).Seconds()
			if progressFn != nil && (dt >= 0.25 || readErr == io.EOF) {
				if dt > 0 {
					inst := float64(downloaded-prevDownloaded) / (1024 * 1024) / dt
					if emaSpeed == 0 {
						emaSpeed = inst
					} else {
						emaSpeed = 0.4*inst + 0.6*emaSpeed
					}
					prevDownloaded = downloaded
					lastEmit = time.Now()
				}
				pct := 12.0
				if total > 0 {
					pct = 8.0 + (float64(downloaded)/float64(total))*17.0 // 8%..25%
				}
				emitBootstrapProgress(progressFn, "bootstrapping", pct, downloaded, total, emaSpeed, "Downloading standalone uv runtime...")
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
			if err := CheckDependencies(c, pyPath, dir,
				"fastapi", "uvicorn", "open_clip", "torch", "PIL", "sklearn",
				"transformers", "sentencepiece", "google.protobuf",
			); err != nil {
				return err
			}
			if DetectNvidiaGPU() {
				return CheckCUDAKernel(c, pyPath)
			}
			return nil
		}
	}

	emitBootstrapProgress(progressFn, "bootstrapping", 3, 0, 0, 0, "Extracting sidecar service files...")
	if err := sidecar.ExtractTo(absSidecarDir); err != nil {
		return "", err
	}

	// Fast exit if an existing .venv already passes dependency checks.
	if py, err := ResolvePython(absSidecarDir, cfg.PythonPath); err == nil && py.FromVenv {
		if depsChecker(ctx, py.Path, absSidecarDir) == nil {
			emitBootstrapProgress(progressFn, "ready", 100, 0, 0, 0, "Python AI sidecar environment is ready")
			return py.Path, nil
		}
	}

	uvPath, err := EnsureUV(ctx, cfg.ToolsDir, cfg.UVBaseURL, nil, progressFn)
	if err != nil {
		return "", err
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}

	uvCacheDir := filepath.Join(cfg.ToolsDir, "uv-cache")
	_ = os.MkdirAll(uvCacheDir, 0o755)

	// Pass absolute paths for .venv, --python, and requirements.txt without relying
	// on cmd.Dir so relative SidecarDir inputs never get double-prefixed.
	absVenvDir := filepath.Join(absSidecarDir, ".venv")
	emitBootstrapProgress(progressFn, "bootstrapping", 28, 0, 0, 0, "Provisioning managed Python 3.11 environment with uv...")
	if err := runner(ctx, "", uvPath, []string{
		"venv", "--python", "3.11", "--allow-existing", absVenvDir,
	}, func(line string) {
		emitBootstrapProgress(progressFn, "bootstrapping", 32, 0, 0, 0, line)
	}); err != nil {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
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

	hasNvidia := DetectNvidiaGPU()
	reqStartPct := 35.0
	if hasNvidia {
		reqStartPct = 70.0
		err := runPipWithProgress(ctx, uvPath, []string{
			"pip", "install", "--upgrade", "--reinstall-package", "torch",
			"--cache-dir", uvCacheDir, "--python", absPyPath, "torch",
			"--index-url", CUDAIndexURL,
		}, uvCacheDir, 35.0, 70.0, 2800*1024*1024, "Installing CUDA 12.8 PyTorch (Blackwell/RTX support)...", progressFn, runner)
		if err != nil {
			if ctx.Err() != nil {
				return "", ctx.Err()
			}
			// Fall back to standard PyPI wheel if CUDA index is unreachable.
			emitBootstrapProgress(progressFn, "bootstrapping", 68, 0, 0, 0, "Falling back to standard PyTorch wheel...")
		}
	}

	absReqPath := filepath.Join(absSidecarDir, "requirements.txt")
	if err := runPipWithProgress(ctx, uvPath, []string{
		"pip", "install", "--cache-dir", uvCacheDir, "--python", absPyPath, "-r", absReqPath,
	}, uvCacheDir, reqStartPct, 95.0, 700*1024*1024, "Installing FastAPI, OpenCLIP, and clustering packages...", progressFn, runner); err != nil {
		if ctx.Err() != nil {
			return "", ctx.Err()
		}
		return "", fmt.Errorf("ai: uv pip install failed: %w", err)
	}

	emitBootstrapProgress(progressFn, "bootstrapping", 96, 0, 0, 0, "Verifying Python AI imports...")
	if err := depsChecker(ctx, absPyPath, absSidecarDir); err != nil {
		return "", err
	}

	emitBootstrapProgress(progressFn, "ready", 100, 0, 0, 0, "AI runtime installed and ready")
	return absPyPath, nil
}

func runPipWithProgress(
	ctx context.Context,
	uvPath string,
	args []string,
	uvCacheDir string,
	startPct, endPct float64,
	defaultExpectedBytes int64,
	initialMsg string,
	progressFn func(ModelDownloadProgress),
	runner BootstrapCmdRunner,
) error {
	baseCacheBytes := dirSizeBytes(uvCacheDir)

	var (
		mu             sync.Mutex
		activeMsg      = initialMsg
		parsedDown     int64
		parsedTotal    int64
		expectedTotal  = defaultExpectedBytes
		prevCacheDelta int64
		prevTick       = time.Now()
		emaSpeedMBps   float64
	)

	emit := func() {
		mu.Lock()
		msg := activeMsg
		pDown := parsedDown
		pTotal := parsedTotal
		expTotal := expectedTotal
		spd := emaSpeedMBps
		mu.Unlock()

		cacheDelta := max(int64(0), dirSizeBytes(uvCacheDir)-baseCacheBytes)
		downloaded := cacheDelta
		if pDown > downloaded {
			downloaded = pDown
		}
		total := expTotal
		if pTotal > total {
			total = pTotal
		}
		if downloaded > total && downloaded > 0 {
			total = downloaded
		}

		pct := startPct
		if total > 0 {
			ratio := float64(downloaded) / float64(total)
			if ratio > 0.98 {
				ratio = 0.98
			}
			pct = startPct + ratio*(endPct-startPct)
		}
		emitBootstrapProgress(progressFn, "bootstrapping", pct, downloaded, total, spd, msg)
	}

	emit()
	stopTick := make(chan struct{})
	var tickWG sync.WaitGroup
	tickWG.Add(1)
	go func() {
		defer tickWG.Done()
		ticker := time.NewTicker(500 * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-stopTick:
				return
			case <-ctx.Done():
				return
			case now := <-ticker.C:
				curDelta := max(int64(0), dirSizeBytes(uvCacheDir)-baseCacheBytes)
				dt := now.Sub(prevTick).Seconds()
				if dt > 0 {
					inst := float64(curDelta-prevCacheDelta) / (1024 * 1024) / dt
					if inst < 0 {
						inst = 0
					}
					mu.Lock()
					if emaSpeedMBps == 0 {
						emaSpeedMBps = inst
					} else {
						emaSpeedMBps = 0.4*inst + 0.6*emaSpeedMBps
					}
					mu.Unlock()
					prevCacheDelta = curDelta
					prevTick = now
				}
				emit()
			}
		}
	}()

	err := runner(ctx, "", uvPath, args, func(line string) {
		dl, tot := ParseUVByteSizes(line)
		mu.Lock()
		activeMsg = line
		if dl > 0 {
			parsedDown = dl
		}
		if tot > 0 {
			parsedTotal = tot
			if tot > expectedTotal {
				expectedTotal = tot
			}
		}
		mu.Unlock()
		emit()
	})
	close(stopTick)
	tickWG.Wait()
	return err
}

func emitBootstrapProgress(
	fn func(ModelDownloadProgress),
	phase string,
	pct float64,
	downloaded, total int64,
	speedMBps float64,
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
		SpeedMBps:       speedMBps,
		Message:         msg,
	})
}

var (
	ansiRe      = regexp.MustCompile(`\x1b\[[0-9;?]*[a-zA-Z]`)
	uvRatioRe   = regexp.MustCompile(`(\d+(?:\.\d+)?)\s*([KMG]?i?B)\s*/\s*(\d+(?:\.\d+)?)\s*([KMG]?i?B)`)
	uvBracketRe = regexp.MustCompile(`\((\d+(?:\.\d+)?)\s*([KMG]?i?B)\)`)
)

// ParseUVByteSizes extracts (downloadedBytes, totalBytes) from uv output lines
// such as "Downloading torch (2.4GiB)" or "120.5 MiB / 2.4 GiB".
func ParseUVByteSizes(line string) (downloaded, total int64) {
	if m := uvRatioRe.FindStringSubmatch(line); len(m) == 5 {
		return parseHumanSize(m[1], m[2]), parseHumanSize(m[3], m[4])
	}
	if m := uvBracketRe.FindStringSubmatch(line); len(m) == 3 {
		return 0, parseHumanSize(m[1], m[2])
	}
	return 0, 0
}

func parseHumanSize(numStr, unit string) int64 {
	val, err := strconv.ParseFloat(numStr, 64)
	if err != nil || val < 0 {
		return 0
	}
	switch strings.ToLower(unit) {
	case "b":
		return int64(val)
	case "kb":
		return int64(val * 1000)
	case "kib":
		return int64(val * 1024)
	case "mb":
		return int64(val * 1000 * 1000)
	case "mib":
		return int64(val * 1024 * 1024)
	case "gb":
		return int64(val * 1000 * 1000 * 1000)
	case "gib":
		return int64(val * 1024 * 1024 * 1024)
	default:
		return int64(val)
	}
}

func dirSizeBytes(root string) int64 {
	var total int64
	_ = filepath.WalkDir(root, func(_ string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		if info, infoErr := d.Info(); infoErr == nil {
			total += info.Size()
		}
		return nil
	})
	return total
}

// ScanLinesOrCR is a bufio.SplitFunc that splits on both '\n' and '\r' (including
// '\r\n') so live terminal progress bars emit tokens immediately.
func ScanLinesOrCR(data []byte, atEOF bool) (advance int, token []byte, err error) {
	if atEOF && len(data) == 0 {
		return 0, nil, nil
	}
	for i := 0; i < len(data); i++ {
		if data[i] == '\n' {
			return i + 1, data[:i], nil
		}
		if data[i] == '\r' {
			if i+1 < len(data) && data[i+1] == '\n' {
				return i + 2, data[:i], nil
			}
			return i + 1, data[:i], nil
		}
	}
	if atEOF {
		return len(data), data, nil
	}
	return 0, nil, nil
}

func runStreamedCmd(ctx context.Context, dir, bin string, args []string, onLine func(string)) error {
	cmd := exec.CommandContext(ctx, bin, args...)
	cmd.Dir = dir
	cmd.WaitDelay = 2 * time.Second
	configureCmdCancellation(cmd)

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
		sc.Split(ScanLinesOrCR)
		sc.Buffer(make([]byte, 0, 16*1024), 256*1024)
		for sc.Scan() {
			line := strings.TrimSpace(ansiRe.ReplaceAllString(sc.Text(), ""))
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
		if ctx.Err() != nil {
			return ctx.Err()
		}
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
