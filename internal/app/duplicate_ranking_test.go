package app

import (
	"testing"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

func TestHighestResolutionRanksPixelAreaThenFileSize(t *testing.T) {
	w1, h1, w2, h2 := 100, 100, 200, 100
	members := []db.MediaItem{
		{ID: "camera", Width: &w1, Height: &h1, SizeBytes: 9000},
		{ID: "screenshot", Width: &w2, Height: &h2, SizeBytes: 1000},
	}
	if got := chooseHighestResolution(members); got != "screenshot" {
		t.Fatalf("highest resolution keeper = %q, want screenshot", got)
	}
	members = []db.MediaItem{
		{ID: "small", Width: &w1, Height: &h1, SizeBytes: 9000},
		{ID: "large-bytes", Width: &w1, Height: &h1, SizeBytes: 10000},
	}
	if got := chooseHighestResolution(members); got != "large-bytes" {
		t.Fatalf("tie-break keeper = %q, want large-bytes", got)
	}
}

func TestBestVisualQualityPrefersCameraOriginal(t *testing.T) {
	w1, h1, w2, h2 := 100, 100, 300, 200
	members := []db.MediaItem{
		{ID: "camera", Width: &w1, Height: &h1, SizeBytes: 80000},
		{ID: "screenshot", Width: &w2, Height: &h2, SizeBytes: 30000},
		{ID: "resave", Width: &w2, Height: &h2, SizeBytes: 10000},
	}
	signals := map[string]visualSignals{
		"camera":     {cameraEXIFFields: 4, bpp: .8, sharpness: .7},
		"screenshot": {bpp: .12, sharpness: .8},
		"resave":     {bpp: .02, sharpness: .04},
	}
	if got := chooseBestVisualQuality(members, signals); got != "camera" {
		t.Fatalf("best quality keeper = %q, want authentic camera original", got)
	}
}

func TestBestVisualQualityPrefersEvenDimensionsOverHighBitrateReencode(t *testing.T) {
	wOdd, h := 1079, 1440
	wEven := 1080
	members := []db.MediaItem{
		{ID: "reencode", Width: &wOdd, Height: &h, SizeBytes: 814800},
		{ID: "photo", Width: &wEven, Height: &h, SizeBytes: 215000},
	}
	signals := map[string]visualSignals{
		"reencode": {bpp: 814800.0 / (1079 * 1440), lossy: true, oddDimensions: true, sharpness: .02},
		"photo":    {bpp: 215000.0 / (1080 * 1440), lossy: true},
	}
	if got := chooseBestVisualQuality(members, signals); got != "photo" {
		t.Fatalf("best quality keeper = %q, want clean even-dimension photo", got)
	}
}

func TestBestVisualQualityPrefersEXIFOriginalToLargerStrippedResave(t *testing.T) {
	w, h, largerW, largerH := 1080, 1440, 1200, 1600
	members := []db.MediaItem{
		{ID: "original", Width: &w, Height: &h, SizeBytes: 215000},
		{ID: "stripped-resave", Width: &largerW, Height: &largerH, SizeBytes: 300000},
	}
	signals := map[string]visualSignals{
		"original":        {cameraEXIFFields: 4, bpp: .14, lossy: true},
		"stripped-resave": {bpp: .14, lossy: true, sharpness: 1e9},
	}
	if got := chooseBestVisualQuality(members, signals); got != "original" {
		t.Fatalf("best quality keeper = %q, want EXIF original", got)
	}
}

func TestBestVisualQualityPrefersNormalJPEGOverBlockyJPEG(t *testing.T) {
	w, h := 1080, 1440
	members := []db.MediaItem{
		{ID: "normal", Width: &w, Height: &h, SizeBytes: 217728},
		{ID: "blocky", Width: &w, Height: &h, SizeBytes: 77760},
	}
	signals := map[string]visualSignals{
		"normal": {bpp: .14, lossy: true},
		"blocky": {bpp: .05, lossy: true},
	}
	if got := chooseBestVisualQuality(members, signals); got != "normal" {
		t.Fatalf("best quality keeper = %q, want normal-bitrate JPEG", got)
	}
}
