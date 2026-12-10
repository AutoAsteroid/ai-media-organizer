package app

import (
	"fmt"
	"image"
	"image/color"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"strings"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/rwcarlsen/goexif/exif"
	_ "golang.org/x/image/tiff"
	_ "golang.org/x/image/webp"
)

const (
	KeepRuleBestVisualQuality = "best_visual_quality"
	KeepRuleHighestResolution = "highest_pixel_resolution"
)

type visualSignals struct {
	cameraEXIFFields     int
	zeroEXIFPNG          bool
	lossy, oddDimensions bool
	bpp                  float64
	sharpness            float64
}

type cachedVisualQuality struct {
	fingerprint string
	signals     visualSignals
}

func visualQualityScore(s visualSignals) float64 {
	score := 0.0
	if s.cameraEXIFFields > 0 {
		score += math.Min(60, float64(s.cameraEXIFFields)*15)
	}
	if s.zeroEXIFPNG {
		score -= 30
	}
	if s.lossy {
		switch {
		case s.bpp < 0.06:
			score -= 25
		case s.bpp < 0.12:
			score -= 10
		}
	} else {
		// For lossless/unknown formats, retain diminishing returns while
		// avoiding a reward for arbitrarily large files.
		switch {
		case s.bpp < 0.08:
			score -= 35
		case s.bpp < 0.2:
			score -= 22
		case s.bpp < 0.4:
			score -= 10
		case s.bpp > 0.4:
			score += math.Min(15, (math.Log2(s.bpp/0.4)+1)*5)
		}
	}
	if s.oddDimensions {
		score -= 12
	}
	score += math.Max(0, math.Min(30, math.Log1p(s.sharpness)*4))
	return score
}

func (s *Service) duplicateVisualSignals(item db.MediaItem) visualSignals {
	fingerprint := visualQualityFingerprint(item)
	s.rankingMu.Lock()
	if cached, ok := s.visualQualityCache[item.ID]; ok && cached.fingerprint == fingerprint {
		s.rankingMu.Unlock()
		return cached.signals
	}
	s.rankingMu.Unlock()
	signals := duplicateVisualSignals(item)
	s.rankingMu.Lock()
	if s.visualQualityCache == nil {
		s.visualQualityCache = make(map[string]cachedVisualQuality)
	}
	s.visualQualityCache[item.ID] = cachedVisualQuality{fingerprint: fingerprint, signals: signals}
	s.rankingMu.Unlock()
	return signals
}

func visualQualityFingerprint(item db.MediaItem) string {
	sourceStamp, thumbStamp := "missing", "missing"
	if info, err := os.Stat(item.SourcePath); err == nil {
		sourceStamp = fmt.Sprintf("%d:%d", info.Size(), info.ModTime().UnixNano())
	}
	if info, err := os.Stat(item.ThumbPath); err == nil {
		thumbStamp = fmt.Sprintf("%d:%d", info.Size(), info.ModTime().UnixNano())
	}
	return fmt.Sprintf("%s|%d|%s|%d|%d|%s|%s", item.SourcePath, item.SizeBytes, item.Filename, intValue(item.Width), intValue(item.Height), sourceStamp, thumbStamp)
}

func intValue(value *int) int {
	if value == nil {
		return 0
	}
	return *value
}

func duplicateVisualSignals(item db.MediaItem) visualSignals {
	ext := strings.ToLower(item.Extension)
	s := visualSignals{bpp: 0,
		lossy: ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".heic" || ext == ".avif"}
	area := int64(0)
	if item.Width != nil && item.Height != nil && *item.Width > 0 && *item.Height > 0 {
		area = int64(*item.Width) * int64(*item.Height)
	}
	if area > 0 {
		s.bpp = float64(item.SizeBytes) / float64(area)
	}
	if item.Width != nil && item.Height != nil {
		s.oddDimensions = *item.Width%2 != 0 || *item.Height%2 != 0
	}
	exifFields := cameraEXIFFieldCount(item.SourcePath)
	s.cameraEXIFFields = exifFields
	if strings.EqualFold(item.Extension, ".png") && exifFields == 0 {
		s.zeroEXIFPNG = true
	}
	// Thumbnails are already downsampled during scanning. Decode those for
	// sharpness analysis instead of decoding a multi-megapixel original and
	// only then shrinking it to a 64px grid.
	if item.ThumbPath == "" {
		return s
	}
	f, err := os.Open(item.ThumbPath)
	if err != nil {
		return s
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return s
	}
	b := img.Bounds()
	const max = 64
	// Ignore the outer 5% where crop boundaries, padding, and resampling
	// artifacts commonly create artificial high-frequency edges.
	marginX, marginY := b.Dx()/20, b.Dy()/20
	crop := image.Rect(b.Min.X+marginX, b.Min.Y+marginY, b.Max.X-marginX, b.Max.Y-marginY)
	if crop.Empty() {
		crop = b
	}
	w, h := crop.Dx(), crop.Dy()
	if w > max || h > max {
		scale := math.Min(float64(max)/float64(w), float64(max)/float64(h))
		w = int(float64(w) * scale)
		h = int(float64(h) * scale)
	}
	if w < 3 || h < 3 {
		return s
	}
	gray := make([]float64, w*h)
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			c := colorGray(img.At(crop.Min.X+x*crop.Dx()/w, crop.Min.Y+y*crop.Dy()/h))
			gray[y*w+x] = c * 255
		}
	}
	// A 3x3 box blur suppresses JPEG ringing and single-pixel noise before
	// measuring local detail.
	smoothed := make([]float64, len(gray))
	copy(smoothed, gray)
	for y := 1; y < h-1; y++ {
		for x := 1; x < w-1; x++ {
			total := 0.0
			for dy := -1; dy <= 1; dy++ {
				for dx := -1; dx <= 1; dx++ {
					total += gray[(y+dy)*w+x+dx]
				}
			}
			smoothed[y*w+x] = total / 9
		}
	}
	var sum, sum2 float64
	n := 0
	for y := 1; y < h-1; y++ {
		for x := 1; x < w-1; x++ {
			i := y*w + x
			lap := smoothed[i-1] + smoothed[i+1] + smoothed[i-w] + smoothed[i+w] - 4*smoothed[i]
			sum += lap
			sum2 += lap * lap
			n++
		}
	}
	if n > 0 {
		mean := sum / float64(n)
		s.sharpness = math.Max(0, sum2/float64(n)-mean*mean)
	}
	return s
}

func colorGray(c color.Color) float64 {
	r, g, b, _ := c.RGBA()
	return (.2126*float64(r) + .7152*float64(g) + .0722*float64(b)) / 65535
}

func cameraEXIFFieldCount(path string) int {
	f, err := os.Open(path)
	if err != nil {
		return 0
	}
	defer f.Close()
	x, err := exif.Decode(f)
	if err != nil {
		return 0
	}
	count := 0
	for _, tag := range []exif.FieldName{exif.Make, exif.Model, exif.ExposureTime, exif.FocalLength, exif.ISOSpeedRatings} {
		if _, err := x.Get(tag); err == nil {
			count++
		}
	}
	return count
}

func (s *Service) chooseDuplicateKeeper(rule string, members []db.MediaItem) (string, error) {
	if rule != KeepRuleBestVisualQuality && rule != KeepRuleHighestResolution {
		return "", fmt.Errorf("app: unknown keep rule %q", rule)
	}
	if rule == KeepRuleHighestResolution {
		return chooseHighestResolution(members), nil
	}
	signals := make(map[string]visualSignals, len(members))
	for _, item := range members {
		signals[item.ID] = s.duplicateVisualSignals(item)
	}
	return chooseBestVisualQuality(members, signals), nil
}

func chooseBestVisualQuality(members []db.MediaItem, signals map[string]visualSignals) string {
	bestID := ""
	bestPrimary, bestBytes := int64(-1), int64(-1)
	bestQuality := math.Inf(-1)
	for _, m := range members {
		area := int64(0)
		if m.Width != nil && m.Height != nil {
			area = int64(*m.Width) * int64(*m.Height)
		}
		quality := visualQualityScore(signals[m.ID])
		if quality > bestQuality || (quality == bestQuality && (area > bestPrimary || (area == bestPrimary && m.SizeBytes > bestBytes))) {
			bestID, bestQuality, bestPrimary, bestBytes = m.ID, quality, area, m.SizeBytes
		}
	}
	return bestID
}

func chooseHighestResolution(members []db.MediaItem) string {
	bestID := ""
	bestArea, bestBytes := int64(-1), int64(-1)
	for _, m := range members {
		area := int64(0)
		if m.Width != nil && m.Height != nil {
			area = int64(*m.Width) * int64(*m.Height)
		}
		if area > bestArea || area == bestArea && m.SizeBytes > bestBytes {
			bestID, bestArea, bestBytes = m.ID, area, m.SizeBytes
		}
	}
	return bestID
}
