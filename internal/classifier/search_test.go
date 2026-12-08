package classifier_test

import (
	"context"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/classifier"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

type countingTextEmbedder struct {
	calls atomic.Int32
	vecs  map[string][]float32
}

func (c *countingTextEmbedder) Health(ctx context.Context) (ai.SidecarStatus, error) {
	return ai.SidecarStatus{Status: "ok", LoadedModel: "ViT-B-32", Dim: 3}, nil
}

func (c *countingTextEmbedder) EmbedImages(ctx context.Context, paths []string) (ai.EmbeddingBatchResult, error) {
	return ai.EmbeddingBatchResult{}, nil
}

func (c *countingTextEmbedder) EmbedTexts(ctx context.Context, texts []string) ([][]float32, error) {
	c.calls.Add(1)
	out := make([][]float32, len(texts))
	for i, txt := range texts {
		if v, ok := c.vecs[txt]; ok {
			out[i] = v
		} else {
			out[i] = []float32{0, 0, 1}
		}
	}
	return out, nil
}

func TestRankSemanticMatchesCosineAndMinScore(t *testing.T) {
	candidates := []classifier.SearchCandidate{
		{
			Item:          db.MediaItem{ID: "exact", Filename: "exact.jpg"},
			Embedding:     []float32{1, 0, 0},
			ModelName:     "ViT-B-32",
			FolderID:      "f1",
			FolderName:    "Sunsets",
			FolderRelPath: "Nature/Sunsets",
		},
		{
			Item:       db.MediaItem{ID: "close", Filename: "close.jpg"},
			Embedding:  []float32{0.8, 0.6, 0},
			ModelName:  "ViT-B-32",
			FolderName: "Unassigned",
		},
		{
			Item:      db.MediaItem{ID: "weak", Filename: "weak.jpg"},
			Embedding: []float32{0.15, 0.988, 0},
			ModelName: "ViT-B-32",
		},
		{
			Item:      db.MediaItem{ID: "noise", Filename: "noise.jpg"},
			Embedding: []float32{0, 1, 0},
			ModelName: "ViT-B-32",
		},
		{
			Item:      db.MediaItem{ID: "wrong_model", Filename: "wrong_model.jpg"},
			Embedding: []float32{1, 0, 0},
			ModelName: "SigLIP-base-384",
		},
		{
			Item:      db.MediaItem{ID: "wrong_dim", Filename: "wrong_dim.jpg"},
			Embedding: []float32{1, 0},
			ModelName: "ViT-B-32",
		},
	}

	got := classifier.RankSemanticMatches([]float32{1, 0, 0}, "ViT-B-32", candidates, 10, 0.20, "exact")
	if len(got) != 1 {
		t.Fatalf("expected 1 match after exclusion, minScore=0.20, model/dim filters; got %d (%+v)", len(got), got)
	}
	if got[0].Item.ID != "close" || got[0].SimilarityPct != 80 || math.Abs(got[0].Score-0.8) > 1e-6 {
		t.Fatalf("unexpected top match: %+v", got[0])
	}

	// Lower minScore to 0.14 without exclusion, verify ordering and limit=2.
	allTop2 := classifier.RankSemanticMatches([]float32{1, 0, 0}, "ViT-B-32", candidates, 2, 0.14, "")
	if len(allTop2) != 2 {
		t.Fatalf("expected 2 matches with limit=2, got %d", len(allTop2))
	}
	if allTop2[0].Item.ID != "exact" || allTop2[1].Item.ID != "close" {
		t.Fatalf("unexpected ranking order: %s, %s", allTop2[0].Item.ID, allTop2[1].Item.ID)
	}
}

func TestFindSimilarWorkspaceMediaExcludesSelfAndNoise(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("SimSearch", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}
	folder, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Travel"})
	if err != nil {
		t.Fatal(err)
	}

	now := time.Now().UTC()
	items := []db.MediaItem{
		{ID: "anchor", WorkspaceID: ws.ID, SourcePath: "/src/anchor.jpg", Filename: "anchor.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "1", FileModifiedAt: now, Status: db.MediaStatusActive},
		{ID: "sim1", WorkspaceID: ws.ID, SourcePath: "/src/sim1.jpg", Filename: "sim1.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "2", FileModifiedAt: now, Status: db.MediaStatusActive},
		{ID: "low", WorkspaceID: ws.ID, SourcePath: "/src/low.jpg", Filename: "low.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "3", FileModifiedAt: now, Status: db.MediaStatusActive},
		{ID: "dest_only", WorkspaceID: ws.ID, SourcePath: "/dst/dest.jpg", Filename: "dest.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, IsDestinationExisting: true, SizeBytes: 100, XXHash64: "4", FileModifiedAt: now, Status: db.MediaStatusActive},
	}
	if err := r.UpsertMediaItems(ctx, items); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{{
		MediaID: "sim1", WorkspaceID: ws.ID, FolderID: &folder.ID, Source: db.SourceAI,
		ProposedRelPath: "Travel/sim1.jpg", UpdatedAt: now,
	}}, false); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertMediaEmbeddings(ctx, []db.MediaEmbedding{
		{MediaID: "anchor", ModelName: "ViT-B-32", Vector: []float32{1, 0, 0}},
		{MediaID: "sim1", ModelName: "ViT-B-32", Vector: []float32{0.9, 0.43589, 0}},
		{MediaID: "low", ModelName: "ViT-B-32", Vector: []float32{0.05, 0.99875, 0}},
		{MediaID: "dest_only", ModelName: "ViT-B-32", Vector: []float32{0.99, 0.141, 0}},
	}); err != nil {
		t.Fatal(err)
	}

	got, err := classifier.FindSimilarWorkspaceMedia(ctx, r, ws.ID, "anchor", 10, 0.18)
	if err != nil {
		t.Fatalf("FindSimilarWorkspaceMedia: %v", err)
	}
	if len(got) != 1 {
		t.Fatalf("expected exactly 1 similar match (excluding self, noise, and dest_only), got %d (%+v)", len(got), got)
	}
	if got[0].Item.ID != "sim1" || got[0].FolderName != "Travel" || got[0].SimilarityPct != 90 {
		t.Fatalf("unexpected FindSimilar match: %+v", got[0])
	}
}

func TestSearchWorkspaceByTextAndConcurrentQueryCache(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("TextSearch", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "sunset", WorkspaceID: ws.ID, SourcePath: "/src/sunset.jpg", Filename: "sunset.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "s1", FileModifiedAt: now, Status: db.MediaStatusActive},
		{ID: "receipt", WorkspaceID: ws.ID, SourcePath: "/src/receipt.jpg", Filename: "receipt.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "r1", FileModifiedAt: now, Status: db.MediaStatusActive},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertMediaEmbeddings(ctx, []db.MediaEmbedding{
		{MediaID: "sunset", ModelName: "ViT-B-32", Vector: []float32{1, 0, 0}},
		{MediaID: "receipt", ModelName: "ViT-B-32", Vector: []float32{0, 1, 0}},
	}); err != nil {
		t.Fatal(err)
	}

	emb := &countingTextEmbedder{
		vecs: map[string][]float32{
			"outdoor sunset": {0.95, 0.3122, 0},
		},
	}
	cache := classifier.NewQueryVectorCache(4)

	first, err := classifier.SearchWorkspaceByText(ctx, r, emb, cache, ws.ID, "ViT-B-32", "outdoor sunset", 10, 0.5)
	if err != nil {
		t.Fatalf("first SearchWorkspaceByText: %v", err)
	}
	if len(first) != 1 || first[0].Item.ID != "sunset" {
		t.Fatalf("unexpected first search result: %+v", first)
	}
	if emb.calls.Load() != 1 {
		t.Fatalf("expected 1 text encode call, got %d", emb.calls.Load())
	}

	// Second call with different minScore should hit cache and skip EmbedTexts.
	second, err := classifier.SearchWorkspaceByText(ctx, r, emb, cache, ws.ID, "ViT-B-32", "  outdoor sunset ", 10, 0.2)
	if err != nil {
		t.Fatalf("second SearchWorkspaceByText: %v", err)
	}
	if len(second) != 2 || second[0].Item.ID != "sunset" || second[1].Item.ID != "receipt" {
		t.Fatalf("unexpected second search result with lower minScore: %+v", second)
	}
	if emb.calls.Load() != 1 {
		t.Fatalf("expected query cache hit (still 1 embed call), got %d", emb.calls.Load())
	}

	// Verify eviction and -race thread safety across concurrent reads/writes.
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func(gid int) {
			defer wg.Done()
			for i := 0; i < 20; i++ {
				q := fmt.Sprintf("query-%d", (gid+i)%6)
				cache.Set("ViT-B-32", q, []float32{1, 0, 0})
				_, _ = classifier.SearchWorkspaceByText(ctx, r, emb, cache, ws.ID, "ViT-B-32", "outdoor sunset", 5, 0.2)
			}
		}(g)
	}
	wg.Wait()
	if cache.Len() > 4 {
		t.Fatalf("expected bounded cache size <= 4, got %d", cache.Len())
	}
}

func TestSuggestSearchQueriesAdaptive(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("AdaptiveSuggest", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := r.EnsureReviewFolder(ctx, ws.ID); err != nil {
		t.Fatal(err)
	}

	// 1. No user folders and no embeddings -> fallback defaults.
	fallback, err := classifier.SuggestSearchQueries(ctx, r, nil, nil, ws.ID, "ViT-B-32")
	if err != nil {
		t.Fatalf("fallback SuggestSearchQueries: %v", err)
	}
	wantFallback := []string{"screenshots", "receipts", "outdoor sunset"}
	if len(fallback) != len(wantFallback) {
		t.Fatalf("expected %v, got %v", wantFallback, fallback)
	}
	for i := range wantFallback {
		if fallback[i] != wantFallback[i] {
			t.Fatalf("expected fallback[%d]=%q, got %q (%v)", i, wantFallback[i], fallback[i], fallback)
		}
	}

	// 2. One user folder + embeddings -> folder name first + matched CLIP tags guaranteeing hits.
	f1, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Travel"})
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "pet1", WorkspaceID: ws.ID, SourcePath: "/src/pet1.jpg", Filename: "pet1.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "p1", FileModifiedAt: now, Status: db.MediaStatusActive},
		{ID: "pet2", WorkspaceID: ws.ID, SourcePath: "/src/pet2.jpg", Filename: "pet2.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "p2", FileModifiedAt: now, Status: db.MediaStatusActive},
		{ID: "car1", WorkspaceID: ws.ID, SourcePath: "/src/car1.jpg", Filename: "car1.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "c1", FileModifiedAt: now, Status: db.MediaStatusActive},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertMediaEmbeddings(ctx, []db.MediaEmbedding{
		{MediaID: "pet1", ModelName: "ViT-B-32", Vector: []float32{1, 0, 0}},
		{MediaID: "pet2", ModelName: "ViT-B-32", Vector: []float32{0.99, 0.141, 0}},
		{MediaID: "car1", ModelName: "ViT-B-32", Vector: []float32{0, 1, 0}},
	}); err != nil {
		t.Fatal(err)
	}

	emb := &countingTextEmbedder{
		vecs: map[string][]float32{
			"pets":        {1, 0, 0},
			"cars":        {0, 1, 0},
			"screenshots": {0, 0, 1}, // orthogonal -> 0 hits
			"receipts":    {0, 0, 1}, // orthogonal -> 0 hits
		},
	}
	cache := classifier.NewQueryVectorCache(64)
	mixed, err := classifier.SuggestSearchQueries(ctx, r, emb, cache, ws.ID, "ViT-B-32")
	if err != nil {
		t.Fatalf("mixed SuggestSearchQueries: %v", err)
	}
	if len(mixed) != 3 || mixed[0] != "Travel" || mixed[1] != "pets" || mixed[2] != "cars" {
		t.Fatalf("expected [Travel pets cars], got %v", mixed)
	}

	// Verify cached tag vectors make a second call hit 0 additional sidecar calls.
	if _, err := classifier.SuggestSearchQueries(ctx, r, emb, cache, ws.ID, "ViT-B-32"); err != nil {
		t.Fatal(err)
	}
	if emb.calls.Load() != 1 {
		t.Fatalf("expected cached tag vectors (1 embed call total), got %d", emb.calls.Load())
	}

	// 3. >= 3 user folders -> returns top 3 user folders without invoking embedder.
	f2, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Pets"})
	if err != nil {
		t.Fatal(err)
	}
	f3, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Cars"})
	if err != nil {
		t.Fatal(err)
	}
	_, err = r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Documents"})
	if err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "pet1", WorkspaceID: ws.ID, FolderID: &f2.ID, Source: db.SourceManual, UpdatedAt: now},
		{MediaID: "pet2", WorkspaceID: ws.ID, FolderID: &f2.ID, Source: db.SourceManual, UpdatedAt: now},
		{MediaID: "car1", WorkspaceID: ws.ID, FolderID: &f3.ID, Source: db.SourceManual, UpdatedAt: now},
	}, false); err != nil {
		t.Fatal(err)
	}
	_ = f1
	folderOnly, err := classifier.SuggestSearchQueries(ctx, r, emb, cache, ws.ID, "ViT-B-32")
	if err != nil {
		t.Fatalf("folderOnly SuggestSearchQueries: %v", err)
	}
	if len(folderOnly) != 3 || folderOnly[0] != "Pets" || folderOnly[1] != "Cars" || folderOnly[2] != "Documents" {
		t.Fatalf("expected top 3 non-system folders [Pets Cars Documents], got %v", folderOnly)
	}
	for _, p := range folderOnly {
		if p == "Review" {
			t.Fatalf("Review must never appear in suggestion pills: %v", folderOnly)
		}
	}
}
