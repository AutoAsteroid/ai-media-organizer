package scanner

import (
	"archive/zip"
	"context"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

const (
	ffmpegWindowsURL = "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip"
	ffmpegMacOSURL   = "https://evermeet.cx/ffmpeg/getrelease/zip"
)

// FFmpegDownloadProgress reports the local FFmpeg download and installation state.
type FFmpegDownloadProgress struct {
	Phase           string  `json:"phase"`
	DownloadedBytes int64   `json:"downloaded_bytes"`
	TotalBytes      int64   `json:"total_bytes"`
	Percent         float64 `json:"percent"`
	Message         string  `json:"message"`
	Error           string  `json:"error,omitempty"`
}

// FFmpegAsset returns the static FFmpeg archive URL and local executable filename.
func FFmpegAsset(goos, goarch string) (string, string, error) {
	switch {
	case goos == "windows" && goarch == "amd64":
		return ffmpegWindowsURL, "ffmpeg.exe", nil
	case goos == "darwin" && (goarch == "arm64" || goarch == "amd64"):
		return ffmpegMacOSURL, "ffmpeg", nil
	default:
		return "", "", fmt.Errorf("no FFmpeg download is available for %s/%s", goos, goarch)
	}
}

// DownloadFFmpeg streams the platform archive and installs only its FFmpeg executable.
func DownloadFFmpeg(ctx context.Context, progressFn func(FFmpegDownloadProgress)) error {
	url, filename, err := FFmpegAsset(runtime.GOOS, runtime.GOARCH)
	if err != nil {
		return err
	}
	target := LocalFFmpegPath()
	if target == "" {
		return fmt.Errorf("resolve user config directory for FFmpeg installation")
	}
	binDir := filepath.Dir(target)
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		return fmt.Errorf("create FFmpeg directory: %w", err)
	}

	client := &http.Client{Timeout: 30 * time.Minute}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
	if err != nil {
		return err
	}
	resp, err := client.Do(req)
	if err != nil {
		return fmt.Errorf("download FFmpeg archive: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("download FFmpeg archive: server returned %s", resp.Status)
	}

	archive, err := os.CreateTemp(binDir, ".ffmpeg-archive-*.zip")
	if err != nil {
		return fmt.Errorf("create temporary FFmpeg archive: %w", err)
	}
	archivePath := archive.Name()
	defer os.Remove(archivePath)
	if progressFn != nil {
		progressFn(FFmpegDownloadProgress{Phase: "downloading", TotalBytes: resp.ContentLength, Message: "Downloading static FFmpeg archive..."})
	}
	buf := make([]byte, 128*1024)
	var downloaded int64
	lastProgress := time.Time{}
	for {
		n, readErr := resp.Body.Read(buf)
		if n > 0 {
			written, writeErr := archive.Write(buf[:n])
			downloaded += int64(written)
			if writeErr != nil {
				_ = archive.Close()
				return fmt.Errorf("write FFmpeg archive: %w", writeErr)
			}
			if progressFn != nil && (time.Since(lastProgress) >= 150*time.Millisecond || readErr == io.EOF) {
				pct := 0.0
				if resp.ContentLength > 0 {
					pct = float64(downloaded) * 100 / float64(resp.ContentLength)
				}
				progressFn(FFmpegDownloadProgress{Phase: "downloading", DownloadedBytes: downloaded, TotalBytes: resp.ContentLength, Percent: pct, Message: "Downloading static FFmpeg archive..."})
				lastProgress = time.Now()
			}
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			_ = archive.Close()
			return fmt.Errorf("read FFmpeg archive response: %w", readErr)
		}
	}
	if err := archive.Sync(); err != nil {
		_ = archive.Close()
		return fmt.Errorf("flush FFmpeg archive: %w", err)
	}
	if err := archive.Close(); err != nil {
		return fmt.Errorf("close FFmpeg archive: %w", err)
	}
	if resp.ContentLength > 0 && downloaded != resp.ContentLength {
		return fmt.Errorf("incomplete FFmpeg archive download: received %d of %d bytes", downloaded, resp.ContentLength)
	}

	if progressFn != nil {
		progressFn(FFmpegDownloadProgress{Phase: "extracting", DownloadedBytes: downloaded, TotalBytes: downloaded, Percent: 100, Message: "Extracting FFmpeg executable..."})
	}
	zipArchive, err := zip.OpenReader(archivePath)
	if err != nil {
		return fmt.Errorf("open FFmpeg archive: %w", err)
	}
	entry := findFFmpegEntry(zipArchive.File, runtime.GOOS, runtime.GOARCH)
	if entry == nil {
		_ = zipArchive.Close()
		return fmt.Errorf("FFmpeg executable not found in archive")
	}
	entryReader, err := entry.Open()
	if err != nil {
		_ = zipArchive.Close()
		return fmt.Errorf("open FFmpeg executable in archive: %w", err)
	}
	mode := os.FileMode(0o644)
	if runtime.GOOS == "darwin" {
		mode = 0o755
	}
	tmpPattern := ".ffmpeg-install-*"
	if runtime.GOOS == "windows" {
		tmpPattern += ".exe"
	}
	tmp, err := os.CreateTemp(binDir, tmpPattern)
	if err != nil {
		_ = entryReader.Close()
		_ = zipArchive.Close()
		return fmt.Errorf("create temporary FFmpeg executable: %w", err)
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	_, copyErr := io.Copy(tmp, entryReader)
	entryCloseErr := entryReader.Close()
	zipCloseErr := zipArchive.Close()
	if copyErr != nil {
		_ = tmp.Close()
		return fmt.Errorf("extract FFmpeg executable: %w", copyErr)
	}
	if entryCloseErr != nil {
		_ = tmp.Close()
		return fmt.Errorf("close extracted FFmpeg executable: %w", entryCloseErr)
	}
	if zipCloseErr != nil {
		_ = tmp.Close()
		return fmt.Errorf("close FFmpeg archive: %w", zipCloseErr)
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return fmt.Errorf("flush extracted FFmpeg executable: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return fmt.Errorf("close extracted FFmpeg executable: %w", err)
	}
	if err := os.Chmod(tmpPath, mode); err != nil {
		return fmt.Errorf("set FFmpeg executable permissions: %w", err)
	}
	if progressFn != nil {
		progressFn(FFmpegDownloadProgress{Phase: "verifying", DownloadedBytes: downloaded, TotalBytes: downloaded, Percent: 100, Message: "Verifying FFmpeg executable..."})
	}
	if _, err := exec.CommandContext(ctx, tmpPath, "-version").CombinedOutput(); err != nil {
		return fmt.Errorf("downloaded FFmpeg failed its version check: %w", err)
	}

	target = filepath.Join(binDir, filename)
	if runtime.GOOS == "windows" {
		_ = os.Remove(target)
	}
	if err := os.Rename(tmpPath, target); err != nil {
		return fmt.Errorf("install FFmpeg to %s: %w", target, err)
	}
	if progressFn != nil {
		progressFn(FFmpegDownloadProgress{Phase: "ready", DownloadedBytes: downloaded, TotalBytes: downloaded, Percent: 100, Message: "FFmpeg is ready"})
	}
	return nil
}

func findFFmpegEntry(files []*zip.File, goos, goarch string) *zip.File {
	wanted := "ffmpeg"
	if goos == "windows" && goarch == "amd64" {
		wanted = "ffmpeg.exe"
	}
	for _, file := range files {
		if file.FileInfo().IsDir() || path.Base(file.Name) != wanted {
			continue
		}
		if goos == "windows" {
			if strings.EqualFold(path.Base(path.Dir(file.Name)), "bin") {
				return file
			}
			continue
		}
		return file
	}
	return nil
}
