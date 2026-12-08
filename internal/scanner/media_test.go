package scanner_test

import (
	"context"
	"image"
	"image/color"
	"image/gif"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/AutoAsteroid/ai-media-organizer/internal/scanner"
)

func makeCheckerboard(w, h int, dark color.RGBA) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			c := color.RGBA{R: 230, G: 230, B: 230, A: 255}
			if (x/8+y/8)%2 == 0 {
				c = dark
			}
			img.Set(x, y, c)
		}
	}
	return img
}

func makeGradient(w, h int, invert bool) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			nx := float64(x) / float64(w)
			ny := float64(y) / float64(h)
			r := nx * 200
			g := ny * 200
			b := 120.0
			// Add asymmetric foreground shapes so low-frequency DCT bins are strongly non-zero.
			if nx > 0.2 && nx < 0.6 && ny > 0.2 && ny < 0.7 {
				r, g, b = 30, 180, 220
			}
			if (nx-0.75)*(nx-0.75)+(ny-0.35)*(ny-0.35) < 0.04 {
				r, g, b = 240, 210, 40
			}
			if invert {
				r, g, b = 255-r, 255-g, 255-b
			}
			img.Set(x, y, color.RGBA{R: uint8(r), G: uint8(g), B: uint8(b), A: 255})
		}
	}
	return img
}

func TestXXHashAndPerceptualHashes(t *testing.T) {
	tmp := t.TempDir()
	p := filepath.Join(tmp, "sample.bin")
	if err := os.WriteFile(p, []byte("hello-media-organizer"), 0o644); err != nil {
		t.Fatal(err)
	}
	h1, err := scanner.ComputeXXHash64(p)
	if err != nil {
		t.Fatalf("ComputeXXHash64: %v", err)
	}
	if len(h1) != 16 {
		t.Fatalf("expected 16 hex chars, got %q", h1)
	}

	// Same image resized should yield small Hamming distance.
	imgLarge := makeGradient(128, 128, false)
	imgSmall := makeGradient(64, 64, false)
	imgInverted := makeGradient(128, 128, true)

	phLarge := scanner.ComputePHash64(imgLarge)
	phSmall := scanner.ComputePHash64(imgSmall)
	phInv := scanner.ComputePHash64(imgInverted)

	if dist := scanner.HammingDistance64(phLarge, phSmall); dist > 6 {
		t.Fatalf("expected similar gradients to have pHash dist <= 6, got %d", dist)
	}
	if dist := scanner.HammingDistance64(phLarge, phInv); dist < 15 {
		t.Fatalf("expected inverted gradient to have large pHash dist, got %d", dist)
	}

	dhLarge := scanner.ComputeDHash64(imgLarge)
	dhSmall := scanner.ComputeDHash64(imgSmall)
	if dist := scanner.HammingDistance64(dhLarge, dhSmall); dist > 6 {
		t.Fatalf("expected similar gradients to have dHash dist <= 6, got %d", dist)
	}
}

func TestProcessImageAndGIFThumbnailCache(t *testing.T) {
	tmp := t.TempDir()
	imgPath := filepath.Join(tmp, "test.png")
	f, err := os.Create(imgPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := png.Encode(f, makeCheckerboard(640, 480, color.RGBA{R: 20, G: 60, B: 180, A: 255})); err != nil {
		_ = f.Close()
		t.Fatal(err)
	}
	_ = f.Close()

	cfg := scanner.DefaultConfig("ws-img")
	cfg.ThumbnailDir = filepath.Join(tmp, "thumbs")
	cfg.ThumbnailMaxDim = 160

	meta, err := scanner.ProcessImage(imgPath, "abcd1234abcd1234", false, cfg)
	if err != nil {
		t.Fatalf("ProcessImage PNG: %v", err)
	}
	if meta.Width != 640 || meta.Height != 480 {
		t.Fatalf("unexpected dimensions %dx%d", meta.Width, meta.Height)
	}
	if _, err := os.Stat(meta.ThumbPath); err != nil {
		t.Fatalf("expected cached thumbnail at %q: %v", meta.ThumbPath, err)
	}

	// Verify animated GIF middle-frame decoding & hashing.
	gifPath := filepath.Join(tmp, "anim.gif")
	gf, err := os.Create(gifPath)
	if err != nil {
		t.Fatal(err)
	}
	palette := color.Palette{color.Black, color.White}
	frames := make([]*image.Paletted, 3)
	delays := []int{10, 10, 10}
	for i := range frames {
		pal := image.NewPaletted(image.Rect(0, 0, 64, 64), palette)
		for y := 0; y < 64; y++ {
			for x := 0; x < 64; x++ {
				if (x+i*10)%16 < 8 {
					pal.SetColorIndex(x, y, 1)
				}
			}
		}
		frames[i] = pal
	}
	if err := gif.EncodeAll(gf, &gif.GIF{Image: frames, Delay: delays}); err != nil {
		_ = gf.Close()
		t.Fatal(err)
	}
	_ = gf.Close()

	gifMeta, err := scanner.ProcessImage(gifPath, "1111222233334444", true, cfg)
	if err != nil {
		t.Fatalf("ProcessImage GIF: %v", err)
	}
	if gifMeta.Width != 64 || gifMeta.Height != 64 || gifMeta.ThumbPath == "" {
		t.Fatalf("unexpected GIF metadata: %+v", gifMeta)
	}
}

func TestCheckFFmpegMissingGraceful(t *testing.T) {
	st := scanner.CheckFFmpeg("/nonexistent/ffmpeg-binary-xyz", "")
	if st.Available {
		t.Fatal("expected Available=false for missing ffmpeg binary")
	}
	if st.Error == "" {
		t.Fatal("expected informative error message when ffmpeg is missing")
	}

	// If ffmpeg is absent, ExtractVideoKeyframes returns an explicit error cleanly.
	_, err := scanner.ExtractVideoKeyframes(context.Background(), st, "clip.mp4", "hash", scanner.DefaultConfig("ws"))
	if err == nil {
		t.Fatal("expected error when extracting keyframes with unavailable ffmpeg")
	}
}
