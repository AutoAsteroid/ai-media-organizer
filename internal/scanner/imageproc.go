package scanner

import (
	"fmt"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	_ "image/png"
	"os"
	"path/filepath"
	"time"

	"github.com/rwcarlsen/goexif/exif"
	_ "golang.org/x/image/bmp"
	"golang.org/x/image/draw"
	_ "golang.org/x/image/tiff"
	_ "golang.org/x/image/webp"
)

// ImageMetadata holds extracted dimensions, EXIF timestamp, perceptual hashes,
// and the cached thumbnail path for an image or GIF.
type ImageMetadata struct {
	Width       int
	Height      int
	PHash64     uint64
	DHash64     uint64
	ExifTakenAt *time.Time
	ThumbPath   string
}

// ProcessImage decodes an image or GIF, extracts EXIF date/orientation, computes
// pHash/dHash, and writes a disk-cached JPEG thumbnail keyed by xxhash64.
func ProcessImage(srcPath, xxhash string, isGIF bool, cfg Config) (ImageMetadata, error) {
	cfg = cfg.normalized()

	var img image.Image
	var err error
	var takenAt *time.Time
	orientation := 1

	if isGIF {
		img, err = decodeGIFMiddleFrame(srcPath)
	} else {
		takenAt, orientation = readEXIFMetadata(srcPath)
		img, err = decodeStillImage(srcPath)
	}
	if err != nil {
		return ImageMetadata{}, err
	}

	if orientation > 1 && orientation <= 8 {
		img = applyOrientation(img, orientation)
	}

	bounds := img.Bounds()
	w := bounds.Dx()
	h := bounds.Dy()

	ph := ComputePHash64(img)
	dh := ComputeDHash64(img)

	var thumbPath string
	if cfg.ThumbnailMaxDim > 0 && cfg.ThumbnailDir != "" && xxhash != "" {
		thumbPath, err = EnsureImageThumbnail(img, cfg.ThumbnailDir, xxhash, cfg.ThumbnailMaxDim, cfg.ThumbnailQuality)
		if err != nil {
			return ImageMetadata{}, err
		}
	}

	return ImageMetadata{
		Width:       w,
		Height:      h,
		PHash64:     ph,
		DHash64:     dh,
		ExifTakenAt: takenAt,
		ThumbPath:   thumbPath,
	}, nil
}

// ThumbnailFilename returns the dimension-keyed thumbnail filename so upgrading
// ThumbnailMaxDim automatically invalidates older lower-resolution cached files.
func ThumbnailFilename(xxhash string, maxDim int) string {
	return fmt.Sprintf("%s_%d.jpg", xxhash, maxDim)
}

// EnsureImageThumbnail writes a resized JPEG thumbnail to <thumbDir>/<xxhash>_<maxDim>.jpg
// if it does not already exist on disk, returning the thumbnail path.
func EnsureImageThumbnail(img image.Image, thumbDir, xxhash string, maxDim, quality int) (string, error) {
	if err := os.MkdirAll(thumbDir, 0o755); err != nil {
		return "", fmt.Errorf("scanner: create thumb dir: %w", err)
	}
	thumbPath := filepath.Join(thumbDir, ThumbnailFilename(xxhash, maxDim))
	if info, err := os.Stat(thumbPath); err == nil && info.Size() > 0 {
		// Content-addressed cache hit: identical xxhash64 reuses existing thumbnail.
		return thumbPath, nil
	}

	resized := resizeToMaxDim(img, maxDim)
	// Use a unique temp file per goroutine so parallel workers hashing exact-duplicate
	// files never race on the same temp path or Windows rename target.
	f, err := os.CreateTemp(thumbDir, xxhash+".*.tmp")
	if err != nil {
		return "", fmt.Errorf("scanner: create thumb %q: %w", thumbPath, err)
	}
	tmpPath := f.Name()
	if err := jpeg.Encode(f, resized, &jpeg.Options{Quality: quality}); err != nil {
		_ = f.Close()
		_ = os.Remove(tmpPath)
		return "", fmt.Errorf("scanner: encode thumb %q: %w", thumbPath, err)
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(tmpPath)
		return "", err
	}
	if err := os.Rename(tmpPath, thumbPath); err != nil {
		_ = os.Remove(tmpPath)
		if info, statErr := os.Stat(thumbPath); statErr == nil && info.Size() > 0 {
			// Another worker finished writing the identical content-addressed thumbnail first.
			return thumbPath, nil
		}
		return "", fmt.Errorf("scanner: commit thumb %q: %w", thumbPath, err)
	}
	return thumbPath, nil
}

func decodeStillImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("scanner: open image %q: %w", path, err)
	}
	defer f.Close()

	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("scanner: decode image %q: %w", path, err)
	}
	return img, nil
}

// decodeGIFMiddleFrame composites frames sequentially up to the middle frame so
// delta/partial GIF frames render cleanly onto the full canvas.
func decodeGIFMiddleFrame(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("scanner: open gif %q: %w", path, err)
	}
	defer f.Close()

	g, err := gif.DecodeAll(f)
	if err != nil {
		return nil, fmt.Errorf("scanner: decode gif %q: %w", path, err)
	}
	if len(g.Image) == 0 {
		return nil, fmt.Errorf("scanner: gif %q has no frames", path)
	}

	w, h := g.Config.Width, g.Config.Height
	if w <= 0 || h <= 0 {
		b := g.Image[0].Bounds()
		w, h = b.Dx(), b.Dy()
	}
	canvas := image.NewRGBA(image.Rect(0, 0, w, h))
	draw.Draw(canvas, canvas.Bounds(), image.NewUniform(color.White), image.Point{}, draw.Src)

	target := len(g.Image) / 2
	for i := 0; i <= target; i++ {
		frame := g.Image[i]
		draw.Draw(canvas, frame.Bounds(), frame, frame.Bounds().Min, draw.Over)
	}
	return canvas, nil
}

func readEXIFMetadata(path string) (*time.Time, int) {
	f, err := os.Open(path)
	if err != nil {
		return nil, 1
	}
	defer f.Close()

	x, err := exif.Decode(f)
	if err != nil {
		return nil, 1
	}

	var takenAt *time.Time
	if tm, err := x.DateTime(); err == nil && !tm.IsZero() {
		utc := tm.UTC()
		takenAt = &utc
	}

	orientation := 1
	if tag, err := x.Get(exif.Orientation); err == nil {
		if v, err := tag.Int(0); err == nil && v >= 1 && v <= 8 {
			orientation = v
		}
	}
	return takenAt, orientation
}

func resizeToMaxDim(src image.Image, maxDim int) image.Image {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()
	if maxDim <= 0 || (w <= maxDim && h <= maxDim) {
		return src
	}
	var newW, newH int
	if w >= h {
		newW = maxDim
		newH = int(float64(h) * float64(maxDim) / float64(w))
	} else {
		newH = maxDim
		newW = int(float64(w) * float64(maxDim) / float64(h))
	}
	if newW < 1 {
		newW = 1
	}
	if newH < 1 {
		newH = 1
	}
	dst := image.NewRGBA(image.Rect(0, 0, newW, newH))
	draw.CatmullRom.Scale(dst, dst.Bounds(), src, b, draw.Over, nil)
	return dst
}

// applyOrientation normalizes EXIF Orientation tags 2..8 so thumbnails and
// perceptual hashes evaluate upright pixels.
func applyOrientation(src image.Image, orientation int) image.Image {
	b := src.Bounds()
	w, h := b.Dx(), b.Dy()

	switch orientation {
	case 2: // Flip horizontal
		dst := image.NewRGBA(image.Rect(0, 0, w, h))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				dst.Set(w-1-x, y, src.At(b.Min.X+x, b.Min.Y+y))
			}
		}
		return dst
	case 3: // Rotate 180
		dst := image.NewRGBA(image.Rect(0, 0, w, h))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				dst.Set(w-1-x, h-1-y, src.At(b.Min.X+x, b.Min.Y+y))
			}
		}
		return dst
	case 4: // Flip vertical
		dst := image.NewRGBA(image.Rect(0, 0, w, h))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				dst.Set(x, h-1-y, src.At(b.Min.X+x, b.Min.Y+y))
			}
		}
		return dst
	case 5: // Transpose (flip horizontal + rotate 270)
		dst := image.NewRGBA(image.Rect(0, 0, h, w))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				dst.Set(y, x, src.At(b.Min.X+x, b.Min.Y+y))
			}
		}
		return dst
	case 6: // Rotate 90 CW
		dst := image.NewRGBA(image.Rect(0, 0, h, w))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				dst.Set(h-1-y, x, src.At(b.Min.X+x, b.Min.Y+y))
			}
		}
		return dst
	case 7: // Transverse
		dst := image.NewRGBA(image.Rect(0, 0, h, w))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				dst.Set(h-1-y, w-1-x, src.At(b.Min.X+x, b.Min.Y+y))
			}
		}
		return dst
	case 8: // Rotate 270 CW (90 CCW)
		dst := image.NewRGBA(image.Rect(0, 0, h, w))
		for y := 0; y < h; y++ {
			for x := 0; x < w; x++ {
				dst.Set(y, w-1-x, src.At(b.Min.X+x, b.Min.Y+y))
			}
		}
		return dst
	default:
		return src
	}
}
