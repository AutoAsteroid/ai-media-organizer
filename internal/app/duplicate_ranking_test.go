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
		"screenshot": {screenshot: true, bpp: .12, sharpness: .8},
		"resave":     {bpp: .02, sharpness: .04},
	}
	if got := chooseBestVisualQuality(members, signals); got != "camera" {
		t.Fatalf("best quality keeper = %q, want authentic camera original", got)
	}
}
