package classifier_test

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/classifier"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

func TestImportDestinationTreeDepthLimitAndSeeding(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatalf("OpenMemory: %v", err)
	}
	defer store.Close()
	r := repo.New(store)

	dest := t.TempDir()
	// Create 4 levels (depth 0..3) plus a 5th level (depth 4) that should be skipped when MaxDepth=4.
	dirs := []string{
		filepath.Join(dest, "Travel", "Japan", "Tokyo", "Shibuya", "TooDeep"),
		filepath.Join(dest, "Pets"),
		filepath.Join(dest, ".hidden"),
		filepath.Join(dest, "Duplicates"),
		filepath.Join(dest, "Review"),
		filepath.Join(dest, "_Duplicates"),
		filepath.Join(dest, "_Review"),
	}
	for _, d := range dirs {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("ImportTest", nil, dest))
	if err != nil {
		t.Fatal(err)
	}

	// Pre-populate an embedded existing destination file inside Travel/Japan.
	now := time.Now().UTC()
	existingFile := filepath.Join(dest, "Travel", "Japan", "temple.jpg")
	if err := os.WriteFile(existingFile, []byte("jpg"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{
			ID:                    "dest1",
			WorkspaceID:           ws.ID,
			SourcePath:            existingFile,
			Filename:              "temple.jpg",
			Extension:             ".jpg",
			MediaType:             db.MediaTypeImage,
			IsDestinationExisting: true,
			SizeBytes:             100,
			XXHash64:              "abcd",
			FileModifiedAt:        now,
		},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertMediaEmbeddings(ctx, []db.MediaEmbedding{
		{MediaID: "dest1", ModelName: "ViT-B-32", Vector: []float32{0.6, 0.8, 0}},
	}); err != nil {
		t.Fatal(err)
	}

	res, err := classifier.ImportDestinationTree(ctx, r, ws, classifier.ImportOptions{
		MaxDepth:              4,
		SkipHidden:            true,
		SeedFromExistingFiles: true,
	})
	if err != nil {
		t.Fatalf("ImportDestinationTree: %v", err)
	}
	// Expected imported: Travel (0), Pets (0), Japan (1), Tokyo (2), Shibuya (3) = 5 folders.
	if res.CreatedFolders != 5 || res.SeededFolders != 1 {
		t.Fatalf("expected 5 created & 1 seeded, got %+v", res)
	}

	// Verify Japan centroid was seeded.
	var japan db.Folder
	for _, f := range res.Folders {
		if f.Name == "TooDeep" || f.Name == ".hidden" || f.Name == "Duplicates" || f.Name == "_Duplicates" || f.Name == "Review" {
			t.Fatalf("unexpected excluded folder imported: %+v", f)
		}
		if f.Name == "Japan" {
			japan = f
		}
	}
	if japan.SeedCount != 1 || len(japan.ImageCentroid) != 3 || math.Abs(float64(japan.ImageCentroid[0]-0.6)) > 1e-5 {
		t.Fatalf("expected Japan folder seeded with {0.6,0.8,0}, got %+v", japan)
	}

	// Re-running import must be idempotent (0 created, 5 reused).
	res2, err := classifier.ImportDestinationTree(ctx, r, ws, classifier.ImportOptions{
		MaxDepth:   4,
		SkipHidden: true,
	})
	if err != nil {
		t.Fatalf("re-ImportDestinationTree: %v", err)
	}
	if res2.CreatedFolders != 0 || res2.ReusedFolders != 5 {
		t.Fatalf("expected 0 created & 5 reused on re-import, got %+v", res2)
	}
}
