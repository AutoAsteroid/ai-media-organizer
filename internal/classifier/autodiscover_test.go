package classifier_test

import (
	"context"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/classifier"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

type fakeClusterLabeler struct{}

func (f fakeClusterLabeler) Cluster(ctx context.Context, req ai.ClusterRequest) (ai.ClusterResponse, error) {
	labels := make([]int, len(req.Vectors))
	for i, v := range req.Vectors {
		switch {
		case v[0] > 0.8:
			labels[i] = 0
		case v[1] > 0.8:
			labels[i] = 1
		default:
			labels[i] = -1 // HDBSCAN noise item
		}
	}
	return ai.ClusterResponse{
		Labels: labels,
		Centroids: map[string][]float32{
			"0": {1, 0, 0},
			"1": {0, 1, 0},
		},
		RepresentativeIndices: map[string][]int{
			"0": {0},
			"1": {2},
		},
	}, nil
}

func (f fakeClusterLabeler) SuggestLabels(ctx context.Context, req ai.LabelRequest) ([]ai.LabelSuggestion, error) {
	if req.Centroid[0] > 0.8 {
		return []ai.LabelSuggestion{
			{Label: "Travel", Score: 0.92, Source: "clip_vocab"},
			{Label: "Beach & Ocean", Score: 0.81, Source: "clip_vocab"},
		}, nil
	}
	return []ai.LabelSuggestion{
		{Label: "Travel", Score: 0.88, Source: "clip_vocab"}, // intentional duplicate label to test deduplication
		{Label: "Pets & Animals", Score: 0.77, Source: "clip_vocab"},
	}, nil
}

func TestAutoDiscoverAndMergeClusters(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("ModeCTest", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}

	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "c1", WorkspaceID: ws.ID, SourcePath: "/src/1.jpg", Filename: "1.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "1", FileModifiedAt: now},
		{ID: "c2", WorkspaceID: ws.ID, SourcePath: "/src/2.jpg", Filename: "2.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "2", FileModifiedAt: now},
		{ID: "c3", WorkspaceID: ws.ID, SourcePath: "/src/3.jpg", Filename: "3.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "3", FileModifiedAt: now},
		{ID: "noise", WorkspaceID: ws.ID, SourcePath: "/src/4.jpg", Filename: "4.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "4", FileModifiedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertMediaEmbeddings(ctx, []db.MediaEmbedding{
		{MediaID: "c1", ModelName: "ViT-B-32", Vector: []float32{1, 0, 0}},
		{MediaID: "c2", ModelName: "ViT-B-32", Vector: []float32{0.95, 0.05, 0}},
		{MediaID: "c3", ModelName: "ViT-B-32", Vector: []float32{0, 1, 0}},
		{MediaID: "noise", ModelName: "ViT-B-32", Vector: []float32{0, 0, 1}},
	}); err != nil {
		t.Fatal(err)
	}

	preview, err := classifier.DiscoverClusters(ctx, r, fakeClusterLabeler{}, ws, classifier.AutoDiscoverOptions{
		Method:    "hdbscan",
		NClusters: 2,
	})
	if err != nil {
		t.Fatalf("DiscoverClusters: %v", err)
	}
	if preview.TotalEmbedded != 4 || len(preview.Clusters) != 2 || len(preview.NoiseMediaIDs) != 1 {
		t.Fatalf("unexpected preview: %+v", preview)
	}
	// Duplicate top label "Travel" must be deduplicated cleanly ("Travel" vs "Travel (2)").
	if preview.Clusters[0].SuggestedName != "Travel" || preview.Clusters[1].SuggestedName != "Travel (2)" {
		t.Fatalf("expected deduplicated labels Travel & Travel (2), got %q & %q",
			preview.Clusters[0].SuggestedName, preview.Clusters[1].SuggestedName)
	}

	// User renames cluster 1 back to "Travel" to merge both clusters into one folder!
	preview.Clusters[1].SuggestedName = "Travel"
	res, err := classifier.ApplyDiscoveredClusters(ctx, r, nil, ws, preview.Clusters, preview.NoiseMediaIDs, false)
	if err != nil {
		t.Fatalf("ApplyDiscoveredClusters: %v", err)
	}
	if res.FoldersCreated != 1 || res.ItemsAssigned != 3 {
		t.Fatalf("expected 1 merged folder and 3 assigned items, got %+v", res)
	}
	foldersAfter, err := r.ListFolders(ctx, ws.ID)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range foldersAfter {
		if !f.IsSystem && f.SeedCount != 0 {
			t.Fatalf("expected Mode 3 folder %q SeedCount=0 (no fake examples badge), got %d", f.Name, f.SeedCount)
		}
	}

	noiseAssign, err := r.GetAssignment(ctx, "noise")
	if err != nil || noiseAssign.Source != db.SourceReview {
		t.Fatalf("expected noise item routed to Review, got %+v err=%v", noiseAssign, err)
	}
}
