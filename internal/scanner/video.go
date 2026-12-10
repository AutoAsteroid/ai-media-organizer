package scanner

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
)

// FFmpegStatus describes ffmpeg/ffprobe availability for the UI health banner.
type FFmpegStatus struct {
	Available   bool   `json:"available"`
	FFmpegPath  string `json:"ffmpeg_path"`
	FFprobePath string `json:"ffprobe_path"`
	Version     string `json:"version"`
	Error       string `json:"error,omitempty"`
}

// VideoMetadata holds probed dimensions, duration, thumbnail, and keyframe paths.
type VideoMetadata struct {
	Width         *int
	Height        *int
	DurationMs    *int
	ThumbPath     string
	KeyframePaths []string
}

var ffmpegDurationRe = regexp.MustCompile(`Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)`)

// CheckFFmpeg checks the explicit override, app-local binary, and system PATH, in that order.
func CheckFFmpeg(ffmpegOverride, ffprobeOverride string) FFmpegStatus {
	ffmpegBin := strings.TrimSpace(ffmpegOverride)
	var out []byte
	var err error
	if ffmpegBin == "" {
		if local := LocalFFmpegPath(); isFileCandidate(local) {
			out, err = exec.Command(local, "-version").CombinedOutput()
			if err == nil {
				ffmpegBin = local
			}
		}
		if ffmpegBin == "" {
			out = nil
			found, findErr := exec.LookPath("ffmpeg")
			if findErr != nil {
				return FFmpegStatus{
					Available: false,
					Error:     "ffmpeg not found in app data or on PATH; video thumbnails and AI keyframes will be skipped",
				}
			}
			ffmpegBin = found
		}
	}

	if out == nil {
		out, err = exec.Command(ffmpegBin, "-version").CombinedOutput()
	}
	if err != nil {
		return FFmpegStatus{
			Available:  false,
			FFmpegPath: ffmpegBin,
			Error:      fmt.Sprintf("ffmpeg failed health check: %v", err),
		}
	}

	firstLine := strings.TrimSpace(strings.SplitN(string(out), "\n", 2)[0])

	ffprobeBin := strings.TrimSpace(ffprobeOverride)
	if ffprobeBin == "" {
		if found, err := exec.LookPath("ffprobe"); err == nil {
			ffprobeBin = found
		}
	}

	return FFmpegStatus{
		Available:   true,
		FFmpegPath:  ffmpegBin,
		FFprobePath: ffprobeBin,
		Version:     firstLine,
	}
}

// LocalFFmpegPath returns the per-user app-data install path without modifying PATH.
func LocalFFmpegPath() string {
	configDir, err := os.UserConfigDir()
	if err != nil || configDir == "" {
		return ""
	}
	name := "ffmpeg"
	if runtime.GOOS == "windows" {
		name += ".exe"
	}
	return filepath.Join(configDir, "ai-media-organizer", "bin", name)
}

func isFileCandidate(path string) bool {
	if path == "" {
		return false
	}
	info, err := os.Stat(path)
	return err == nil && !info.IsDir()
}

// ExtractVideoKeyframes probes video duration/dimensions and extracts keyframes
// at cfg.KeyframePositions (default 15%, 50%, 85%) for AI embedding averaging,
// reusing cached keyframes when already present on disk.
func ExtractVideoKeyframes(
	ctx context.Context,
	status FFmpegStatus,
	videoPath, xxhash string,
	cfg Config,
) (VideoMetadata, error) {
	cfg = cfg.normalized()
	if status.FFmpegPath == "" {
		local := LocalFFmpegPath()
		if isFileCandidate(local) {
			status.FFmpegPath = local
		} else if found, err := exec.LookPath("ffmpeg"); err == nil {
			status.FFmpegPath = found
		}
		if status.FFmpegPath != "" {
			if _, err := exec.CommandContext(ctx, status.FFmpegPath, "-version").CombinedOutput(); err == nil {
				status.Available = true
			} else {
				status.Error = fmt.Sprintf("ffmpeg failed health check: %v", err)
			}
		}
	}
	if !status.Available {
		return VideoMetadata{}, fmt.Errorf("scanner: ffmpeg unavailable: %s", status.Error)
	}

	durMs, w, h := probeVideoInfo(ctx, status, videoPath)
	meta := VideoMetadata{
		Width:      w,
		Height:     h,
		DurationMs: durMs,
	}

	if cfg.ThumbnailDir == "" || xxhash == "" {
		return meta, nil
	}

	kfDir := filepath.Join(cfg.ThumbnailDir, "keyframes")
	if err := os.MkdirAll(kfDir, 0o755); err != nil {
		return meta, fmt.Errorf("scanner: create keyframes dir: %w", err)
	}
	if err := os.MkdirAll(cfg.ThumbnailDir, 0o755); err != nil {
		return meta, fmt.Errorf("scanner: create thumb dir: %w", err)
	}

	var durSec float64
	if durMs != nil && *durMs > 0 {
		durSec = float64(*durMs) / 1000.0
	}

	var kfPaths []string
	for i, pos := range cfg.KeyframePositions {
		if pos < 0 {
			pos = 0
		}
		if pos > 0.98 {
			pos = 0.98
		}
		kfPath := filepath.Join(kfDir, fmt.Sprintf("%s_%d.jpg", xxhash, i))
		if info, err := os.Stat(kfPath); err == nil && info.Size() > 0 {
			kfPaths = append(kfPaths, kfPath)
			continue
		}

		seekSec := durSec * pos
		args := []string{
			"-hide_banner", "-loglevel", "error",
			"-ss", fmt.Sprintf("%.3f", seekSec),
			"-i", videoPath,
			"-frames:v", "1",
			"-q:v", "3",
			"-y", kfPath,
		}
		if out, err := exec.CommandContext(ctx, status.FFmpegPath, args...).CombinedOutput(); err != nil {
			// Fallback to frame 0 if seeking near EOF fails on short clips.
			fallbackArgs := []string{
				"-hide_banner", "-loglevel", "error",
				"-i", videoPath,
				"-frames:v", "1",
				"-q:v", "3",
				"-y", kfPath,
			}
			if out2, err2 := exec.CommandContext(ctx, status.FFmpegPath, fallbackArgs...).CombinedOutput(); err2 != nil {
				return meta, fmt.Errorf("scanner: ffmpeg keyframe %d for %q failed: %v (%s / %s)",
					i, videoPath, err2, strings.TrimSpace(string(out)), strings.TrimSpace(string(out2)))
			}
		}
		kfPaths = append(kfPaths, kfPath)
	}
	meta.KeyframePaths = kfPaths

	// Produce the main UI thumbnail from the middle keyframe.
	if len(kfPaths) > 0 {
		midPath := kfPaths[len(kfPaths)/2]
		thumbPath := filepath.Join(cfg.ThumbnailDir, ThumbnailFilename(xxhash, cfg.ThumbnailMaxDim))
		if info, err := os.Stat(thumbPath); err == nil && info.Size() > 0 {
			meta.ThumbPath = thumbPath
		} else if img, err := decodeStillImage(midPath); err == nil {
			if written, err := EnsureImageThumbnail(img, cfg.ThumbnailDir, xxhash, cfg.ThumbnailMaxDim, cfg.ThumbnailQuality); err == nil {
				meta.ThumbPath = written
			}
		}
	}

	return meta, nil
}

func probeVideoInfo(ctx context.Context, status FFmpegStatus, videoPath string) (*int, *int, *int) {
	if status.FFprobePath != "" {
		out, err := exec.CommandContext(ctx, status.FFprobePath,
			"-v", "error",
			"-select_streams", "v:0",
			"-show_entries", "format=duration:stream=width,height",
			"-of", "default=noprint_wrappers=1",
			videoPath,
		).CombinedOutput()
		if err == nil {
			var durMs, w, h *int
			for _, line := range strings.Split(string(out), "\n") {
				k, v, ok := strings.Cut(strings.TrimSpace(line), "=")
				if !ok || v == "N/A" || v == "" {
					continue
				}
				switch k {
				case "duration":
					if sec, err := strconv.ParseFloat(v, 64); err == nil && sec >= 0 {
						ms := int(sec * 1000)
						durMs = &ms
					}
				case "width":
					if iv, err := strconv.Atoi(v); err == nil && iv > 0 {
						w = &iv
					}
				case "height":
					if iv, err := strconv.Atoi(v); err == nil && iv > 0 {
						h = &iv
					}
				}
			}
			if durMs != nil || w != nil {
				return durMs, w, h
			}
		}
	}

	// Fallback: parse Duration from `ffmpeg -i` stderr when ffprobe is unavailable.
	out, _ := exec.CommandContext(ctx, status.FFmpegPath, "-hide_banner", "-i", videoPath).CombinedOutput()
	if m := ffmpegDurationRe.FindStringSubmatch(string(out)); len(m) == 4 {
		hh, _ := strconv.Atoi(m[1])
		mm, _ := strconv.Atoi(m[2])
		ss, _ := strconv.ParseFloat(m[3], 64)
		ms := int((float64(hh*3600+mm*60) + ss) * 1000)
		return &ms, nil, nil
	}
	return nil, nil, nil
}
