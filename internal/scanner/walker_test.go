package scanner_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/scanner"
)

func TestSimilarityScaleConversions(t *testing.T) {
	if got := scanner.SimilarityPercentToMaxHamming(100); got != 0 {
		t.Fatalf("100%% should map to 0 Hamming bits, got %d", got)
	}
	if got := scanner.SimilarityPercentToMaxHamming(90); got != 6 {
		t.Fatalf("90%% should map to 6 Hamming bits, got %d", got)
	}
	if got := scanner.SimilarityPercentToMaxHamming(60); got != 13 {
		t.Fatalf("60%% should clamp to the 80%% floor (13 bits), got %d", got)
	}
	legacyPct := 60
	if got := (scanner.PerceptualConfig{SimilarityPercent: &legacyPct}).EffectiveMaxHamming(); got != 13 {
		t.Fatalf("legacy config percentage should clamp to the 80%% floor (13 bits), got %d", got)
	}
	if got := scanner.MaxHammingToSimilarityPercent(6); got != 91 {
		t.Fatalf("6 bits should map to ~91%%, got %d", got)
	}

	pct := 85
	cfg := scanner.PerceptualConfig{SimilarityPercent: &pct, MaxHamming: 2}
	if got := cfg.EffectiveMaxHamming(); got != 10 {
		t.Fatalf("expected SimilarityPercent override to yield 10, got %d", got)
	}
	if got := (scanner.PerceptualConfig{MaxHamming: 26}).EffectiveMaxHamming(); got != 13 {
		t.Fatalf("legacy Hamming threshold should clamp to the 80%% floor (13 bits), got %d", got)
	}
}

func TestClassifyExtensionWithOverrides(t *testing.T) {
	overrides := map[string]db.MediaType{
		".log": db.MediaTypeDocument,
		"psd":  db.MediaTypeImage,
	}
	if got := scanner.ClassifyExtension(".JPG", overrides); got != db.MediaTypeImage {
		t.Fatalf("expected .JPG -> image, got %s", got)
	}
	if got := scanner.ClassifyExtension(".log", overrides); got != db.MediaTypeDocument {
		t.Fatalf("expected overridden .log -> document, got %s", got)
	}
	if got := scanner.ClassifyExtension(".psd", overrides); got != db.MediaTypeImage {
		t.Fatalf("expected overridden psd -> image, got %s", got)
	}
	if got := scanner.ClassifyExtension(".xmp", nil); got != db.MediaTypeOther {
		t.Fatalf("expected .xmp -> other, got %s", got)
	}
}

func TestDiscoverFilesFiltersAndDestinationIndex(t *testing.T) {
	root := t.TempDir()
	src := filepath.Join(root, "src")
	dst := filepath.Join(root, "dst")

	files := map[string]string{
		filepath.Join(src, "photo.jpg"):                 "img",
		filepath.Join(src, "photo.xmp"):                 "sidecar", // skipped companion
		filepath.Join(src, "clip.mp4"):                  "vid",
		filepath.Join(src, "notes.pdf"):                 "doc",
		filepath.Join(src, ".hidden", "secret.jpg"):     "hid",  // skipped hidden dir
		filepath.Join(src, "ignored_dir", "skip.png"):   "ign",  // skipped ignore pattern
		filepath.Join(dst, "Organized", "existing.jpg"): "keep", // destination existing
		filepath.Join(dst, "Duplicates", "dupe.jpg"):    "dup",  // skipped quarantine dir
		filepath.Join(dst, "Review", "rev.jpg"):         "rev",  // skipped system review dir
	}
	for p, content := range files {
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	ws := db.Workspace{
		ID:                "ws1",
		SourcePaths:       []string{src, src}, // duplicate root should dedup cleanly
		DestinationPath:   dst,
		IndexExistingDest: true,
	}
	cfg := scanner.DefaultConfig(ws.ID)
	cfg.IgnorePatterns = append(cfg.IgnorePatterns, "ignored_dir")

	found, err := scanner.DiscoverFiles(context.Background(), ws, cfg)
	if err != nil {
		t.Fatalf("DiscoverFiles: %v", err)
	}

	if len(found) != 4 {
		t.Fatalf("expected 4 discovered files, got %d: %+v", len(found), found)
	}

	byName := make(map[string]scanner.DiscoveredFile)
	for _, f := range found {
		byName[f.Filename] = f
	}
	if _, ok := byName["photo.xmp"]; ok {
		t.Fatal("companion .xmp file should be skipped during media discovery")
	}
	if !byName["existing.jpg"].IsDestinationExisting {
		t.Fatal("expected existing.jpg to be flagged IsDestinationExisting=true")
	}
	if byName["photo.jpg"].IsDestinationExisting {
		t.Fatal("expected photo.jpg to be flagged IsDestinationExisting=false")
	}
	if !scanner.IsInQuarantineDir(filepath.Join(dst, "Duplicates", "dupe.jpg"), dst) ||
		scanner.IsInQuarantineDir(filepath.Join(src, "Duplicates", "keep.jpg"), dst) {
		t.Fatal("unexpected IsInQuarantineDir boundary check result")
	}

	// Even if a source root includes the parent of dst, <dst>/Duplicates must still be excluded.
	wsOverlap := db.Workspace{
		ID:              "ws-overlap",
		SourcePaths:     []string{root},
		DestinationPath: dst,
	}
	overlapFound, err := scanner.DiscoverFiles(context.Background(), wsOverlap, cfg)
	if err != nil {
		t.Fatalf("DiscoverFiles overlap: %v", err)
	}
	for _, f := range overlapFound {
		if f.Filename == "dupe.jpg" {
			t.Fatalf("expected <dst>/Duplicates/dupe.jpg excluded even on overlapping source root, got %+v", f)
		}
	}
}
