package ai_test

import (
	"context"
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

type fakeEmbedder struct {
	vecByPath   map[string][]float32
	textCalls   int
	imageInputs [][]string
}

func (f *fakeEmbedder) Health(ctx context.Context) (ai.SidecarStatus, error) {
	return ai.SidecarStatus{Status: "ok", Device: "cpu", LoadedModel: "ViT-B-32", Dim: 3}, nil
}

func (f *fakeEmbedder) EmbedImages(ctx context.Context, paths []string) (ai.EmbeddingBatchResult, error) {
	f.imageInputs = append(f.imageInputs, paths)
	vecs := make([][]float32, len(paths))
	for i, p := range paths {
		vecs[i] = f.vecByPath[p]
		if len(vecs[i]) == 0 {
			vecs[i] = []float32{1, 0, 0}
		}
	}
	return ai.EmbeddingBatchResult{
		ModelID: "ViT-B-32",
		Dim:     3,
		Vectors: vecs,
	}, nil
}

func TestEmbedWorkspaceMediaUsesBoundedChunksAndPersistsEachChunk(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("Chunked AI", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}
	items := make([]db.MediaItem, 130)
	for i := range items {
		name := fmt.Sprintf("image-%03d.jpg", i)
		items[i] = db.MediaItem{ID: fmt.Sprintf("img-%03d", i), WorkspaceID: ws.ID, SourcePath: "/src/" + name, Filename: name, Extension: ".jpg", MediaType: db.MediaTypeImage, Status: db.MediaStatusActive}
	}
	if err := r.UpsertMediaItems(ctx, items); err != nil {
		t.Fatal(err)
	}
	emb := &fakeEmbedder{vecByPath: make(map[string][]float32)}
	var progress []ai.EmbedProgress
	sum, err := ai.EmbedWorkspaceMedia(ctx, r, emb, ws.ID, nil, ai.EmbedOptions{
		ModelID:    "ViT-B-32",
		ProgressFn: func(p ai.EmbedProgress) { progress = append(progress, p) },
	})
	if err != nil {
		t.Fatalf("EmbedWorkspaceMedia: %v", err)
	}
	if len(emb.imageInputs) != 3 || len(emb.imageInputs[0]) != 64 || len(emb.imageInputs[1]) != 64 || len(emb.imageInputs[2]) != 2 {
		t.Fatalf("expected image requests of 64, 64, and 2 paths; got sizes %v", func() []int {
			out := make([]int, len(emb.imageInputs))
			for i, batch := range emb.imageInputs {
				out[i] = len(batch)
			}
			return out
		}())
	}
	if sum.EmbeddedCount != len(items) {
		t.Fatalf("expected %d embeddings, got %+v", len(items), sum)
	}
	stored, err := r.ListWorkspaceEmbeddings(ctx, ws.ID)
	if err != nil || len(stored) != len(items) {
		t.Fatalf("expected all chunk results persisted, got %d err=%v", len(stored), err)
	}
	if len(progress) < 4 || progress[len(progress)-1].Processed != len(items) {
		t.Fatalf("expected progress updates including completion, got %+v", progress)
	}
}

func TestEmbedWorkspaceMediaCancellationKeepsCompletedChunks(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	ws, err := r.CreateWorkspace(context.Background(), repo.DefaultWorkspace("Cancel AI", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}
	items := make([]db.MediaItem, 70)
	for i := range items {
		name := fmt.Sprintf("image-%03d.jpg", i)
		items[i] = db.MediaItem{ID: fmt.Sprintf("cancel-%03d", i), WorkspaceID: ws.ID, SourcePath: "/src/" + name, Filename: name, Extension: ".jpg", MediaType: db.MediaTypeImage, Status: db.MediaStatusActive}
	}
	if err := r.UpsertMediaItems(context.Background(), items); err != nil {
		t.Fatal(err)
	}
	emb := &fakeEmbedder{vecByPath: make(map[string][]float32)}
	sum, err := ai.EmbedWorkspaceMedia(ctx, r, emb, ws.ID, nil, ai.EmbedOptions{
		ModelID: "ViT-B-32",
		ProgressFn: func(p ai.EmbedProgress) {
			if p.Processed == 64 {
				cancel()
			}
		},
	})
	if err == nil || ctx.Err() == nil {
		t.Fatalf("expected cancellation error, got summary=%+v err=%v", sum, err)
	}
	stored, listErr := r.ListWorkspaceEmbeddings(context.Background(), ws.ID)
	if listErr != nil || len(stored) != 64 || sum.EmbeddedCount != 64 {
		t.Fatalf("expected completed first chunk to remain persisted (64), summary=%+v stored=%d err=%v", sum, len(stored), listErr)
	}
}

func (f *fakeEmbedder) EmbedTexts(ctx context.Context, texts []string) ([][]float32, error) {
	f.textCalls++
	out := make([][]float32, len(texts))
	for i := range texts {
		out[i] = []float32{2, 0, 0} // unnormalized; pipeline should L2-normalize to {1, 0, 0}
	}
	return out, nil
}

func TestVectorMathHelpers(t *testing.T) {
	avg := ai.AverageVectors([][]float32{
		{1, 0, 0},
		{0, 1, 0},
		{0, 0, 1},
	})
	expected := float32(1.0 / math.Sqrt(3.0))
	for i, v := range avg {
		if math.Abs(float64(v-expected)) > 1e-5 {
			t.Fatalf("avg[%d] = %v, want %v", i, v, expected)
		}
	}
	if sim := ai.CosineSimilarity([]float32{1, 0}, []float32{1, 0}); math.Abs(sim-1.0) > 1e-6 {
		t.Fatalf("expected cosine 1.0, got %v", sim)
	}
}

func TestEmbedWorkspaceMediaAndFolderTexts(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatalf("OpenMemory: %v", err)
	}
	defer store.Close()
	r := repo.New(store)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("AI", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatalf("CreateWorkspace: %v", err)
	}

	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "img1", WorkspaceID: ws.ID, SourcePath: "/src/photo.jpg", Filename: "photo.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "11", FileModifiedAt: now},
		{ID: "vid1", WorkspaceID: ws.ID, SourcePath: "/src/clip.mp4", Filename: "clip.mp4", Extension: ".mp4", MediaType: db.MediaTypeVideo, SizeBytes: 200, XXHash64: "22", FileModifiedAt: now},
		{ID: "doc1", WorkspaceID: ws.ID, SourcePath: "/src/bill.pdf", Filename: "bill.pdf", Extension: ".pdf", MediaType: db.MediaTypeDocument, SizeBytes: 50, XXHash64: "33", FileModifiedAt: now},
	}); err != nil {
		t.Fatalf("UpsertMediaItems: %v", err)
	}

	emb := &fakeEmbedder{
		vecByPath: map[string][]float32{
			"/src/photo.jpg": {0, 3, 4}, // normalized -> {0, 0.6, 0.8}
			"/tmp/kf0.jpg":   {1, 0, 0},
			"/tmp/kf1.jpg":   {1, 0, 0},
			"/tmp/kf2.jpg":   {0, 1, 0},
		},
	}
	kfs := map[string][]string{
		"vid1": {"/tmp/kf0.jpg", "/tmp/kf1.jpg", "/tmp/kf2.jpg"},
	}

	sum, err := ai.EmbedWorkspaceMedia(ctx, r, emb, ws.ID, kfs, ai.EmbedOptions{ModelID: "ViT-B-32"})
	if err != nil {
		t.Fatalf("EmbedWorkspaceMedia: %v", err)
	}
	if sum.EmbeddedCount != 2 || sum.SkippedDocs != 1 || sum.SkippedCached != 0 {
		t.Fatalf("unexpected EmbedSummary: %+v", sum)
	}

	// Verify video vector is the normalized average of the 3 keyframes: mean=(2/3, 1/3, 0).
	vidEmb, err := r.GetMediaEmbedding(ctx, "vid1")
	if err != nil {
		t.Fatalf("GetMediaEmbedding vid1: %v", err)
	}
	wantX := float32(2.0 / math.Sqrt(5.0))
	wantY := float32(1.0 / math.Sqrt(5.0))
	if math.Abs(float64(vidEmb.Vector[0]-wantX)) > 1e-5 || math.Abs(float64(vidEmb.Vector[1]-wantY)) > 1e-5 {
		t.Fatalf("unexpected averaged video vector: %+v", vidEmb.Vector)
	}

	// Running again for the same ModelID must skip both cached items.
	sum2, err := ai.EmbedWorkspaceMedia(ctx, r, emb, ws.ID, kfs, ai.EmbedOptions{ModelID: "ViT-B-32"})
	if err != nil {
		t.Fatalf("re-EmbedWorkspaceMedia: %v", err)
	}
	if sum2.EmbeddedCount != 0 || sum2.SkippedCached != 2 {
		t.Fatalf("expected 2 skipped cached on re-run, got %+v", sum2)
	}

	// Folder text embedding preserves existing image centroid and skips Review system folder.
	if _, err := r.EnsureReviewFolder(ctx, ws.ID); err != nil {
		t.Fatal(err)
	}
	f1, err := r.CreateFolder(ctx, db.Folder{
		WorkspaceID:   ws.ID,
		Name:          "Vacation",
		Description:   "Beaches and sunsets",
		ImageCentroid: []float32{0.5, 0.5, 0.707},
		SeedCount:     3,
	})
	if err != nil {
		t.Fatal(err)
	}
	nFolders, err := ai.EmbedFolderTexts(ctx, r, emb, ws.ID, "ViT-B-32", false)
	if err != nil || nFolders != 1 {
		t.Fatalf("expected 1 folder embedded, got %d err=%v", nFolders, err)
	}
	gotF1, err := r.GetFolder(ctx, f1.ID)
	if err != nil {
		t.Fatal(err)
	}
	if len(gotF1.TextVector) != 3 || math.Abs(float64(gotF1.TextVector[0]-1.0)) > 1e-5 || gotF1.SeedCount != 3 {
		t.Fatalf("unexpected folder vectors after EmbedFolderTexts: %+v", gotF1)
	}
}
