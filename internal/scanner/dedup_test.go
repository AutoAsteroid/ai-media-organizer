package scanner

import (
	"reflect"
	"testing"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

func TestPerceptualDuplicatesDoNotMergeSimilarityChains(t *testing.T) {
	one, two, three := uint64(0), uint64(1), uint64(3)
	four, five, six := uint64((1<<10)|(1<<12)|(1<<14)), uint64((1<<10)|(1<<12)|(1<<14)|(1<<16)), uint64((1<<30)|(1<<31))
	items := []db.MediaItem{
		{ID: "a", SourcePath: "a.jpg", Status: db.MediaStatusActive, MediaType: db.MediaTypeImage, PHash64: &one},
		{ID: "b", SourcePath: "b.jpg", Status: db.MediaStatusActive, MediaType: db.MediaTypeImage, PHash64: &two},
		{ID: "c", SourcePath: "c.jpg", Status: db.MediaStatusActive, MediaType: db.MediaTypeImage, PHash64: &three},
		{ID: "d", SourcePath: "d.jpg", Status: db.MediaStatusActive, MediaType: db.MediaTypeImage, PHash64: &four},
		{ID: "e", SourcePath: "e.jpg", Status: db.MediaStatusActive, MediaType: db.MediaTypeImage, PHash64: &five},
		{ID: "f", SourcePath: "f.jpg", Status: db.MediaStatusActive, MediaType: db.MediaTypeImage, PHash64: &six},
	}
	groups := FindPerceptualDuplicates(items, PerceptualConfig{MaxHamming: 1, Mode: MatchPHashOnly}, nil)
	want := []db.DuplicateGroupInput{
		{
			Group:   db.DuplicateGroup{GroupType: db.DuplicateGroupPerceptual, SignatureKey: "0000000000000000", KeeperMediaID: stringPtr("a")},
			Members: []db.DuplicateMember{{MediaID: "a", DistanceToKeeper: 0, Decision: db.DecisionKeep}, {MediaID: "b", DistanceToKeeper: 1, Decision: db.DecisionUndecided}},
		},
		{
			Group:   db.DuplicateGroup{GroupType: db.DuplicateGroupPerceptual, SignatureKey: "0000000000005400", KeeperMediaID: stringPtr("d")},
			Members: []db.DuplicateMember{{MediaID: "d", DistanceToKeeper: 0, Decision: db.DecisionKeep}, {MediaID: "e", DistanceToKeeper: 1, Decision: db.DecisionUndecided}},
		},
	}
	if !reflect.DeepEqual(groups, want) {
		t.Fatalf("parallel result differs from expected anchored groups:\n got: %#v\nwant: %#v", groups, want)
	}
	for attempt := 0; attempt < 20; attempt++ {
		if got := FindPerceptualDuplicates(items, PerceptualConfig{MaxHamming: 1, Mode: MatchPHashOnly}, nil); !reflect.DeepEqual(got, want) {
			t.Fatalf("parallel result changed on attempt %d:\n got: %#v\nwant: %#v", attempt, got, want)
		}
	}
}

func stringPtr(value string) *string { return &value }
