package classifier_test

import (
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/classifier"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

func TestCompileRulesPriorityAndConditions(t *testing.T) {
	minW := 1920
	arMin := 1.7
	arMax := 1.85
	after := time.Date(2025, 1, 1, 0, 0, 0, 0, time.UTC)
	before := time.Date(2025, 12, 31, 23, 59, 59, 0, time.UTC)

	rules, err := classifier.CompileRules([]db.FolderRule{
		{
			ID:               "r-low",
			FolderID:         "f-all-jpg",
			Priority:         50,
			Enabled:          true,
			Extensions:       []string{"jpg"},
			DateSubfolderFmt: "YYYY/MM",
		},
		{
			ID:             "r-disabled",
			FolderID:       "f-disabled",
			Priority:       1,
			Enabled:        false,
			Extensions:     []string{".jpg"},
			FilenameRegex:  `.*`,
		},
		{
			ID:             "r-hd-screenshot",
			FolderID:       "f-screens",
			Priority:       10,
			Enabled:        true,
			Extensions:     []string{".png", ".jpg"},
			FilenameRegex:  `^Screenshot_`,
			MinWidth:       &minW,
			AspectRatioMin: &arMin,
			AspectRatioMax: &arMax,
			DateAfter:      &after,
			DateBefore:     &before,
		},
	})
	if err != nil {
		t.Fatalf("CompileRules: %v", err)
	}
	if len(rules) != 2 || rules[0].Rule.ID != "r-hd-screenshot" {
		t.Fatalf("expected 2 enabled rules sorted by priority, got %+v", rules)
	}

	w, h := 1920, 1080
	exifAt := time.Date(2025, 6, 15, 12, 0, 0, 0, time.UTC)
	screenshot := db.MediaItem{
		Filename:       "Screenshot_2025.jpg",
		Extension:      ".jpg",
		Width:          &w,
		Height:         &h,
		ExifTakenAt:    &exifAt,
		FileModifiedAt: exifAt,
	}

	matched, ok := classifier.MatchFirstRule(screenshot, rules)
	if !ok || matched.Rule.ID != "r-hd-screenshot" {
		t.Fatalf("expected r-hd-screenshot to match first, got ok=%v rule=%+v", ok, matched.Rule.ID)
	}

	// Lower resolution falls through r-hd-screenshot to r-low.
	wSmall, hSmall := 800, 600
	smallPhoto := db.MediaItem{
		Filename:       "Screenshot_2025.jpg",
		Extension:      ".JPG",
		Width:          &wSmall,
		Height:         &hSmall,
		ExifTakenAt:    &exifAt,
		FileModifiedAt: exifAt,
	}
	matched2, ok := classifier.MatchFirstRule(smallPhoto, rules)
	if !ok || matched2.Rule.ID != "r-low" {
		t.Fatalf("expected fallback to r-low, got ok=%v rule=%+v", ok, matched2.Rule.ID)
	}

	if sub := classifier.FormatDateSubfolder(smallPhoto, matched2.Rule.DateSubfolderFmt); sub != "2025/06" {
		t.Fatalf("expected 2025/06 date subfolder, got %q", sub)
	}
}

func TestCompileRulesInvalidRegex(t *testing.T) {
	_, err := classifier.CompileRules([]db.FolderRule{
		{ID: "bad", Enabled: true, FilenameRegex: "[unclosed"},
	})
	if err == nil {
		t.Fatal("expected error for invalid filename regex")
	}
}
