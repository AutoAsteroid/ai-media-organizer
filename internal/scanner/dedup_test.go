package scanner

import (
	"testing"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

func TestPerceptualDuplicatesDoNotMergeSimilarityChains(t *testing.T) {
	one, two, three := uint64(0), uint64(1), uint64(3)
	items := []db.MediaItem{
		{ID: "a", SourcePath: "a.jpg", Status: db.MediaStatusActive, MediaType: db.MediaTypeImage, PHash64: &one},
		{ID: "b", SourcePath: "b.jpg", Status: db.MediaStatusActive, MediaType: db.MediaTypeImage, PHash64: &two},
		{ID: "c", SourcePath: "c.jpg", Status: db.MediaStatusActive, MediaType: db.MediaTypeImage, PHash64: &three},
	}
	groups := FindPerceptualDuplicates(items, PerceptualConfig{MaxHamming: 1, Mode: MatchPHashOnly}, nil)
	if len(groups) != 1 {
		t.Fatalf("expected one keeper-anchored pair, got %d groups", len(groups))
	}
	if len(groups[0].Members) != 2 {
		t.Fatalf("expected A-B pair only; C must not join through B, got members %+v", groups[0].Members)
	}
	if *groups[0].Group.KeeperMediaID != "a" {
		t.Fatalf("expected deterministic keeper a, got %q", *groups[0].Group.KeeperMediaID)
	}
}
