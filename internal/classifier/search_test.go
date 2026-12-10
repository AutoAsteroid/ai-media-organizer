package classifier_test

import (
	"context"
	"fmt"
	"math"
	"strings"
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

func TestRankSemanticMatchesReportsMatchesBeyond150(t *testing.T) {
	candidates := make([]classifier.SearchCandidate, 175)
	for i := range candidates {
		candidates[i] = classifier.SearchCandidate{
			Item:      db.MediaItem{ID: fmt.Sprintf("item-%03d", i), Filename: fmt.Sprintf("%03d.jpg", i)},
			Embedding: []float32{1, 0}, ModelName: "model",
		}
	}
	got, total := classifier.RankSemanticMatchesWithTotal([]float32{1, 0}, "model", candidates, 5000, 0.5, "")
	if len(got) != 175 || total != 175 {
		t.Fatalf("expected all 175 matches, got results=%d total=%d", len(got), total)
	}
	got, total = classifier.RankSemanticMatchesWithTotal([]float32{1, 0}, "model", candidates, 150, 0.5, "")
	if len(got) != 150 || total != 175 {
		t.Fatalf("expected capped 150 results and 175 total, got results=%d total=%d", len(got), total)
	}
}

func TestEmbeddingCacheInvalidatesOnEmbeddingRevisionChange(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("EmbeddingCache", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "cache-a", WorkspaceID: ws.ID, SourcePath: "/src/a.jpg", Filename: "a.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "a", FileModifiedAt: now, Status: db.MediaStatusActive},
		{ID: "cache-b", WorkspaceID: ws.ID, SourcePath: "/src/b.jpg", Filename: "b.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "b", FileModifiedAt: now, Status: db.MediaStatusActive},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertMediaEmbeddings(ctx, []db.MediaEmbedding{{MediaID: "cache-a", ModelName: "model", Vector: []float32{1, 0}}}); err != nil {
		t.Fatal(err)
	}
	cache := classifier.NewEmbeddingCache()
	first, err := classifier.LoadSearchCandidatesCached(ctx, r, cache, ws.ID)
	if err != nil || len(first) != 1 {
		t.Fatalf("initial cached candidate load: len=%d err=%v", len(first), err)
	}
	if err := r.UpsertMediaEmbeddings(ctx, []db.MediaEmbedding{{MediaID: "cache-b", ModelName: "model", Vector: []float32{0, 1}, CreatedAt: now.Add(time.Second)}}); err != nil {
		t.Fatal(err)
	}
	second, err := classifier.LoadSearchCandidatesCached(ctx, r, cache, ws.ID)
	if err != nil || len(second) != 2 {
		t.Fatalf("cache did not refresh after embedding insert: len=%d err=%v", len(second), err)
	}
}

func TestEmbeddingCacheEvictsOldWorkspacesAndSupportsCachedFindSimilar(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	cache := classifier.NewEmbeddingCache()
	var workspaceIDs []string
	now := time.Now().UTC()
	for wi := 0; wi < classifier.MaxCachedEmbeddingWorkspaces+1; wi++ {
		ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace(fmt.Sprintf("Cache-%d", wi), []string{fmt.Sprintf("/src-%d", wi)}, fmt.Sprintf("/dst-%d", wi)))
		if err != nil {
			t.Fatal(err)
		}
		workspaceIDs = append(workspaceIDs, ws.ID)
		media := []db.MediaItem{
			{ID: fmt.Sprintf("%d-anchor", wi), WorkspaceID: ws.ID, SourcePath: fmt.Sprintf("/src-%d/a.jpg", wi), Filename: "a.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: fmt.Sprintf("a%d", wi), FileModifiedAt: now, Status: db.MediaStatusActive},
			{ID: fmt.Sprintf("%d-match", wi), WorkspaceID: ws.ID, SourcePath: fmt.Sprintf("/src-%d/b.jpg", wi), Filename: "b.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: fmt.Sprintf("b%d", wi), FileModifiedAt: now, Status: db.MediaStatusActive},
		}
		if err := r.UpsertMediaItems(ctx, media); err != nil {
			t.Fatal(err)
		}
		if err := r.UpsertMediaEmbeddings(ctx, []db.MediaEmbedding{
			{MediaID: media[0].ID, ModelName: "model", Vector: []float32{1, 0}},
			{MediaID: media[1].ID, ModelName: "model", Vector: []float32{0.9, 0.1}},
		}); err != nil {
			t.Fatal(err)
		}
		if _, err := classifier.LoadSearchCandidatesCached(ctx, r, cache, ws.ID); err != nil {
			t.Fatal(err)
		}
	}
	if got := cache.Len(); got != classifier.MaxCachedEmbeddingWorkspaces {
		t.Fatalf("expected cache cap %d after workspace switch, got %d", classifier.MaxCachedEmbeddingWorkspaces, got)
	}

	lastWorkspaceID := workspaceIDs[len(workspaceIDs)-1]
	got, err := classifier.FindSimilarWorkspaceMediaCached(ctx, r, cache, lastWorkspaceID, fmt.Sprintf("%d-anchor", len(workspaceIDs)-1), 10, 0)
	if err != nil {
		t.Fatalf("FindSimilarWorkspaceMediaCached: %v", err)
	}
	if len(got) != 1 || got[0].Item.ID != fmt.Sprintf("%d-match", len(workspaceIDs)-1) {
		t.Fatalf("unexpected cached FindSimilar results: %+v", got)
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

func TestDefaultTagTaxonomyAndMeanCenteredScoring(t *testing.T) {
	tax := classifier.DefaultTagTaxonomy()
	if len(tax) < 100 {
		t.Fatalf("expected >= 100 taxonomy tags, got %d", len(tax))
	}
	seen := make(map[string]bool, len(tax))
	for _, entry := range tax {
		if entry.Tag == "" || seen[entry.Tag] {
			t.Fatalf("duplicate or empty taxonomy tag: %+v", entry)
		}
		seen[entry.Tag] = true
		if !strings.HasPrefix(entry.Prompt, "a photo of ") {
			t.Fatalf("expected CLIP 'a photo of ' prompt prefix, got %q", entry.Prompt)
		}
	}
	for _, required := range []string{
		"bridge_landmark", "indoor_gathering", "group_selfie", "portrait",
		"chat_screenshot", "app_screenshot", "receipt_invoice", "document_page",
		"food_meal", "pet_animal", "car_vehicle", "sunset_sky", "beach_ocean",
		"mountain_hike", "night_city", "meme_graphic", "gaming_capture", "workspace_desk",
	} {
		if !seen[required] {
			t.Fatalf("expected required taxonomy tag %q", required)
		}
	}

	// Simulate a catch-all vector that scores ~0.707 raw similarity across all 3 orthogonal
	// media items, while each specific tag scores slightly lower raw cosine (~0.65) on its
	// own item and 0 on the others. Mean-centering/z-score must assign the specific tags.
	embs := []db.MediaEmbedding{
		{MediaID: "img_bridge", ModelName: "ViT-B-32", Vector: []float32{1, 0, 0, 0}},
		{MediaID: "img_chat", ModelName: "ViT-B-32", Vector: []float32{0, 1, 0, 0}},
		{MediaID: "img_sunset", ModelName: "ViT-B-32", Vector: []float32{0, 0, 1, 0}},
	}
	tags := []string{"catch_all", "bridge_landmark", "chat_screenshot", "sunset_sky"}
	tagVecs := map[string][]float32{
		"catch_all":       {0.57, 0.57, 0.57, 0.16},
		"bridge_landmark": {0.52, 0, 0, 0.854},
		"chat_screenshot": {0, 0.52, 0, 0.854},
		"sunset_sky":      {0, 0, 0.52, 0.854},
	}
	assigned := classifier.AssignMeanCenteredTags(embs, tags, tagVecs, "ViT-B-32")
	if assigned["img_bridge"] != "bridge_landmark" || assigned["img_chat"] != "chat_screenshot" || assigned["img_sunset"] != "sunset_sky" {
		t.Fatalf("expected diverse specific tags overriding catch_all, got %+v", assigned)
	}

	// Single-item workspace (zero variance) must fall back cleanly to raw argmax.
	single := classifier.AssignMeanCenteredTags(embs[:1], tags, map[string][]float32{
		"bridge_landmark": {0.95, 0, 0, 0.31},
		"chat_screenshot": {0, 1, 0, 0},
	}, "ViT-B-32")
	if single["img_bridge"] != "bridge_landmark" {
		t.Fatalf("expected single-item raw argmax fallback 'bridge_landmark', got %+v", single)
	}
}
