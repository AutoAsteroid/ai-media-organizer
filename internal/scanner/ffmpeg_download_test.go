package scanner

import (
	"archive/zip"
	"bytes"
	"testing"
)

func TestFFmpegAssetPlatformMapping(t *testing.T) {
	tests := []struct {
		goos, goarch, asset, filename string
	}{
		{"windows", "amd64", ffmpegWindowsURL, "ffmpeg.exe"},
		{"darwin", "arm64", ffmpegMacOSURL, "ffmpeg"},
		{"darwin", "amd64", ffmpegMacOSURL, "ffmpeg"},
	}
	for _, tt := range tests {
		url, filename, err := FFmpegAsset(tt.goos, tt.goarch)
		if err != nil {
			t.Errorf("FFmpegAsset(%s/%s): %v", tt.goos, tt.goarch, err)
			continue
		}
		if filename != tt.filename || url != tt.asset {
			t.Errorf("unexpected asset for %s/%s: %q %q", tt.goos, tt.goarch, url, filename)
		}
	}
	if _, _, err := FFmpegAsset("linux", "amd64"); err == nil {
		t.Fatal("expected unsupported platform error")
	}
}

func TestFindFFmpegEntryOnlySelectsExecutable(t *testing.T) {
	var buffer bytes.Buffer
	zw := zip.NewWriter(&buffer)
	for _, name := range []string{"release/readme.txt", "release/bin/ffmpeg.exe", "release/bin/ffprobe.exe"} {
		if _, err := zw.Create(name); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	zr, err := zip.NewReader(bytes.NewReader(buffer.Bytes()), int64(buffer.Len()))
	if err != nil {
		t.Fatal(err)
	}
	entry := findFFmpegEntry(zr.File, "windows", "amd64")
	if entry == nil || entry.Name != "release/bin/ffmpeg.exe" {
		t.Fatalf("unexpected Windows executable entry: %#v", entry)
	}
	if entry := findFFmpegEntry(zr.File, "darwin", "arm64"); entry != nil {
		t.Fatalf("expected no macOS executable in this archive, got %q", entry.Name)
	}
}

func TestFindMacOSFFmpegEntry(t *testing.T) {
	var buffer bytes.Buffer
	zw := zip.NewWriter(&buffer)
	for _, name := range []string{"ffprobe", "ffmpeg", "README.txt"} {
		if _, err := zw.Create(name); err != nil {
			t.Fatal(err)
		}
	}
	if err := zw.Close(); err != nil {
		t.Fatal(err)
	}
	zr, err := zip.NewReader(bytes.NewReader(buffer.Bytes()), int64(buffer.Len()))
	if err != nil {
		t.Fatal(err)
	}
	entry := findFFmpegEntry(zr.File, "darwin", "arm64")
	if entry == nil || entry.Name != "ffmpeg" {
		t.Fatalf("unexpected macOS executable entry: %#v", entry)
	}
}
