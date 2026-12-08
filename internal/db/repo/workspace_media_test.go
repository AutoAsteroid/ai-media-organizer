package repo_test

import (
	"context"
	"errors"
	"math"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

func newTestRepo(t *testing.T) (*db.Store, *repo.Repo) {
	t.Helper()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatalf("OpenMemory: %v", err)
	}
	t.Cleanup(func() { _ = store.Close() })
	return store, repo.New(store)
}

func TestWorkspaceCRUD(t *testing.T) {
	ctx := context.Background()
	_, r := newTestRepo(t)

	w := repo.DefaultWorkspace("Photos 2026", []string{`C:\Unsorted`, `D:\Camera`}, `E:\Sorted`)
	created, err := r.CreateWorkspace(ctx, w)
	if err != nil {
		t.Fatalf("CreateWorkspace: %v", err)
	}
	if created.ID == "" {
		t.Fatal("expected generated workspace ID")
	}

	got, err := r.GetWorkspace(ctx, created.ID)
	if err != nil {
		t.Fatalf("GetWorkspace: %v", err)
	}
	if got.Name != "Photos 2026" || len(got.SourcePaths) != 2 || !got.IndexExistingDest {
		t.Fatalf("unexpected workspace roundtrip: %+v", got)
	}
	if got.LastScannedAt != nil {
		t.Fatalf("expected nil LastScannedAt on new workspace, got %v", got.LastScannedAt)
	}

	scannedAt := time.Date(2026, 3, 1, 12, 0, 0, 0, time.UTC)
	if err := r.MarkWorkspaceScanned(ctx, created.ID, scannedAt); err != nil {
		t.Fatalf("MarkWorkspaceScanned: %v", err)
	}
	got, err = r.GetWorkspace(ctx, created.ID)
	if err != nil {
		t.Fatalf("GetWorkspace after MarkWorkspaceScanned: %v", err)
	}
	if got.LastScannedAt == nil || !got.LastScannedAt.Equal(scannedAt) {
		t.Fatalf("expected LastScannedAt %v, got %v", scannedAt, got.LastScannedAt)
	}

	got.Name = "Renamed"
	got.ApplyMode = db.ApplyModeCopy
	got.MinConfidence = 0.42
	if err := r.UpdateWorkspace(ctx, got); err != nil {
		t.Fatalf("UpdateWorkspace: %v", err)
	}

	list, err := r.ListWorkspaces(ctx)
	if err != nil {
		t.Fatalf("ListWorkspaces: %v", err)
	}
	if len(list) != 1 || list[0].Name != "Renamed" || list[0].ApplyMode != db.ApplyModeCopy {
		t.Fatalf("unexpected ListWorkspaces result: %+v", list)
	}

	if err := r.DeleteWorkspace(ctx, created.ID); err != nil {
		t.Fatalf("DeleteWorkspace: %v", err)
	}
	if _, err := r.GetWorkspace(ctx, created.ID); !errors.Is(err, db.ErrNotFound) {
		t.Fatalf("expected ErrNotFound after delete, got %v", err)
	}
}

func TestMediaItemsAndEmbeddings(t *testing.T) {
	ctx := context.Background()
	_, r := newTestRepo(t)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("Media", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatalf("CreateWorkspace: %v", err)
	}

	// Verify high-bit uint64 perceptual hashes survive signed SQLite INTEGER roundtrips.
	phash := uint64(0xdeadbeefcafebabe)
	dhash := uint64(0x8000000000000001)
	w, h := 4000, 3000
	exifAt := time.Date(2025, 6, 15, 10, 30, 0, 0, time.UTC)

	items := []db.MediaItem{
		{
			ID:             "m1",
			WorkspaceID:    ws.ID,
			SourcePath:     "/src/a.jpg",
			Filename:       "a.jpg",
			Extension:      ".jpg",
			MediaType:      db.MediaTypeImage,
			SizeBytes:      123456,
			Width:          &w,
			Height:         &h,
			XXHash64:       "0123456789abcdef",
			PHash64:        &phash,
			DHash64:        &dhash,
			ExifTakenAt:    &exifAt,
			FileModifiedAt: exifAt,
		},
		{
			ID:             "m2",
			WorkspaceID:    ws.ID,
			SourcePath:     "/src/b.pdf",
			Filename:       "b.pdf",
			Extension:      ".pdf",
			MediaType:      db.MediaTypeDocument,
			SizeBytes:      2048,
			XXHash64:       "fedcba9876543210",
			FileModifiedAt: exifAt,
		},
	}
	if err := r.UpsertMediaItems(ctx, items); err != nil {
		t.Fatalf("UpsertMediaItems: %v", err)
	}

	got1, err := r.GetMediaItem(ctx, "m1")
	if err != nil {
		t.Fatalf("GetMediaItem: %v", err)
	}
	if got1.PHash64 == nil || *got1.PHash64 != phash || got1.DHash64 == nil || *got1.DHash64 != dhash {
		t.Fatalf("hash roundtrip mismatch: phash=%v dhash=%v", got1.PHash64, got1.DHash64)
	}

	// Re-upserting the same source_path must preserve the original row ID ('m1').
	items[0].ID = "different-id-should-not-overwrite"
	items[0].SizeBytes = 999999
	if err := r.UpsertMediaItems(ctx, items[:1]); err != nil {
		t.Fatalf("re-UpsertMediaItems: %v", err)
	}
	got1After, err := r.GetMediaItem(ctx, "m1")
	if err != nil || got1After.SizeBytes != 999999 {
		t.Fatalf("expected preserved ID 'm1' with updated size, got err=%v item=%+v", err, got1After)
	}

	vec := []float32{0.6, 0.8, -0.125}
	if err := r.UpsertMediaEmbeddings(ctx, []db.MediaEmbedding{
		{MediaID: "m1", ModelName: "ViT-B-32", Vector: vec},
		{MediaID: "m2", ModelName: "ViT-B-32", Vector: []float32{1, 0, 0}},
	}); err != nil {
		t.Fatalf("UpsertMediaEmbeddings: %v", err)
	}

	if err := r.UpdateMediaStatus(ctx, "m2", db.MediaStatusQuarantined); err != nil {
		t.Fatalf("UpdateMediaStatus: %v", err)
	}

	activeEmbs, err := r.ListWorkspaceEmbeddings(ctx, ws.ID)
	if err != nil {
		t.Fatalf("ListWorkspaceEmbeddings: %v", err)
	}
	if len(activeEmbs) != 1 || activeEmbs[0].MediaID != "m1" {
		t.Fatalf("expected only active m1 embedding, got %+v", activeEmbs)
	}
	for i := range vec {
		if math.Abs(float64(activeEmbs[0].Vector[i]-vec[i])) > 1e-6 {
			t.Fatalf("vector mismatch at %d: got %v want %v", i, activeEmbs[0].Vector[i], vec[i])
		}
	}

	// Relocating m1 clears any stale row sharing the target path and toggles is_destination_existing.
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{
			ID:                    "stale",
			WorkspaceID:           ws.ID,
			SourcePath:            "/dst/Travel/moved.jpg",
			Filename:              "moved.jpg",
			Extension:             ".jpg",
			MediaType:             db.MediaTypeImage,
			IsDestinationExisting: true,
			SizeBytes:             100,
			XXHash64:              "stalehash",
			FileModifiedAt:        exifAt,
		},
	}); err != nil {
		t.Fatalf("insert stale row: %v", err)
	}
	if err := r.RelocateMovedMedia(ctx, "m1", "/dst/Travel/moved.jpg", true); err != nil {
		t.Fatalf("RelocateMovedMedia: %v", err)
	}
	relocated, err := r.GetMediaItem(ctx, "m1")
	if err != nil || !relocated.IsDestinationExisting || relocated.SourcePath != "/dst/Travel/moved.jpg" || relocated.Filename != "moved.jpg" {
		t.Fatalf("unexpected relocated item: %+v err=%v", relocated, err)
	}
}
