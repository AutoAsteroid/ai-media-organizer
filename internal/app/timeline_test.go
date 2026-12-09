package app

import (
	"testing"
	"time"
)

func TestBuildTimelineClustersSplitsOnTimeGap(t *testing.T) {
	base := time.Date(2026, 9, 12, 8, 0, 0, 0, time.UTC)
	items := []TimelineItemDTO{{OrganizerItemDTO: OrganizerItemDTO{MediaID: "a", DateISO: base.Format(time.RFC3339)}, ReliableDate: true}, {OrganizerItemDTO: OrganizerItemDTO{MediaID: "b", DateISO: base.Add(3 * time.Hour).Format(time.RFC3339)}, ReliableDate: true}, {OrganizerItemDTO: OrganizerItemDTO{MediaID: "c", DateISO: base.Add(12 * time.Hour).Format(time.RFC3339)}, ReliableDate: true}}
	groups := BuildTimelineClusters(items, 8*time.Hour)
	if len(groups) != 2 || len(groups[0]) != 2 || len(groups[1]) != 1 {
		t.Fatalf("expected 2 time clusters, got %#v", groups)
	}
}

func TestBuildTimelineClustersSplitsOnGPSAndSeparatesFallback(t *testing.T) {
	base := time.Date(2026, 9, 12, 8, 0, 0, 0, time.UTC)
	la1, lo1 := 37.7749, -122.4194
	la2, lo2 := 34.0522, -118.2437
	items := []TimelineItemDTO{{OrganizerItemDTO: OrganizerItemDTO{MediaID: "sf", DateISO: base.Format(time.RFC3339)}, ReliableDate: true, Latitude: &la1, Longitude: &lo1}, {OrganizerItemDTO: OrganizerItemDTO{MediaID: "la", DateISO: base.Add(time.Hour).Format(time.RFC3339)}, ReliableDate: true, Latitude: &la2, Longitude: &lo2}, {OrganizerItemDTO: OrganizerItemDTO{MediaID: "fallback", DateISO: base.Add(2 * time.Hour).Format(time.RFC3339)}}}
	groups := BuildTimelineClusters(items, 8*time.Hour)
	if len(groups) != 3 || groups[0][0].MediaID != "sf" || groups[1][0].MediaID != "la" || groups[2][0].MediaID != "fallback" {
		t.Fatalf("expected GPS split and separate fallback section, got %#v", groups)
	}
}

func TestMatchTimelineLabelUsesClosestCentroid(t *testing.T) {
	label, score := matchTimelineLabel([]float32{1, 0}, []string{"Beach & Ocean Vacation", "Mountain Hiking & Nature"}, [][]float32{{0.1, 0.9}, {0.99, 0.01}})
	if label != "Mountain Hiking & Nature" || score < 0.98 {
		t.Fatalf("unexpected label %q score %.3f", label, score)
	}
}

func TestTimelineLocationAndUnavailableLabel(t *testing.T) {
	lat, lon := 37.8199, -122.4783
	if got := timelineClusterPlace([]TimelineItemDTO{{Latitude: &lat, Longitude: &lon}}); got != "37.8199, -122.4783" {
		t.Fatalf("expected original GPS coordinates, got %q", got)
	}
	label, score := matchTimelineLabel([]float32{1, 0}, tripPrompts, nil)
	if label != "" || score != 0 {
		t.Fatalf("missing model vectors should not create a fake label: %q %.2f", label, score)
	}
}

func TestFilterTimelineItemsExcludesQuarantinedAndSkippedByDefault(t *testing.T) {
	items := []TimelineItemDTO{{OrganizerItemDTO: OrganizerItemDTO{MediaID: "normal"}}, {OrganizerItemDTO: OrganizerItemDTO{MediaID: "skip"}, Triaged: true}, {OrganizerItemDTO: OrganizerItemDTO{MediaID: "quarantine"}, Triaged: true}}
	if got := filterTimelineItems(items, false); len(got) != 1 || got[0].MediaID != "normal" {
		t.Fatalf("default view should exclude triaged items: %#v", got)
	}
	if got := filterTimelineItems(items, true); len(got) != 3 {
		t.Fatalf("include resolved should show all items: %#v", got)
	}
}
