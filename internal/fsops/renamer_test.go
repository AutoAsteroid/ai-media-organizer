package fsops_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
	"github.com/AutoAsteroid/ai-media-organizer/internal/fsops"
	"github.com/AutoAsteroid/ai-media-organizer/internal/scanner"
)

func TestSanitizeFilenameStem(t *testing.T) {
	if got := fsops.SanitizeFilenameStem(`my:bad*file?"<>|\name`, "_"); got != "mybadfilename" {
		t.Fatalf("expected stripped illegal chars 'mybadfilename', got %q", got)
	}
	if got := fsops.SanitizeFilenameStem("  sunset   at beach. ", "_"); got != "sunset_at_beach" {
		t.Fatalf("expected underscore spacing 'sunset_at_beach', got %q", got)
	}
	if got := fsops.SanitizeFilenameStem("sunset at beach", "-"); got != "sunset-at-beach" {
		t.Fatalf("expected hyphen spacing 'sunset-at-beach', got %q", got)
	}
	if got := fsops.SanitizeFilenameStem("sunset   at beach", "keep"); got != "sunset at beach" {
		t.Fatalf("expected single spaces kept 'sunset at beach', got %q", got)
	}
	if got := fsops.SanitizeFilenameStem("CON", "_"); got != "file_CON" {
		t.Fatalf("expected Windows reserved guard 'file_CON', got %q", got)
	}
	if got := fsops.SanitizeFilenameStem("///...", "_"); got != "file" {
		t.Fatalf("expected fallback 'file' for empty sanitized stem, got %q", got)
	}
}

func TestPlanBatchRenameTokensDateFallbackAndCollisions(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	dir := t.TempDir()
	dst := t.TempDir()
	p1 := filepath.Join(dir, "IMG_EXIF.JPG")
	p2 := filepath.Join(dir, "bad:name*.png")
	p2Alt := filepath.Join(dir, "plain_moddate.png")
	p3 := filepath.Join(dir, "review_item.jpg")
	pExternal := filepath.Join(dir, "2024-06-01_Travel.jpg") // external disk file outside batch
	_ = p2

	for _, p := range []string{p1, p2Alt, p3, pExternal} {
		if err := os.WriteFile(p, []byte("data-"+filepath.Base(p)), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("RenamePlan", []string{dir}, dst))
	if err != nil {
		t.Fatal(err)
	}
	travel, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Travel"})
	if err != nil {
		t.Fatal(err)
	}
	revFolder, err := r.EnsureReviewFolder(ctx, ws.ID)
	if err != nil {
		t.Fatal(err)
	}

	exifTime := time.Date(2024, 6, 1, 9, 15, 30, 0, time.UTC)
	modTime := time.Date(2025, 2, 10, 18, 45, 0, 0, time.UTC)
	reviewMod := time.Date(2025, 3, 5, 12, 0, 0, 0, time.UTC)

	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{
			ID: "m1", WorkspaceID: ws.ID, SourcePath: p1, Filename: "IMG_EXIF.JPG",
			Extension: ".JPG", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "h1",
			ExifTakenAt: &exifTime, FileModifiedAt: modTime, Status: db.MediaStatusActive,
		},
		{
			ID: "m2", WorkspaceID: ws.ID, SourcePath: p2Alt, Filename: "plain:mod*?.png",
			Extension: ".PNG", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "h2",
			ExifTakenAt: nil, FileModifiedAt: modTime, Status: db.MediaStatusActive,
		},
		{
			ID: "m3", WorkspaceID: ws.ID, SourcePath: p3, Filename: "review_item.jpg",
			Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: "h3",
			ExifTakenAt: &exifTime, FileModifiedAt: reviewMod, Status: db.MediaStatusActive,
		},
	}); err != nil {
		t.Fatal(err)
	}

	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "m1", WorkspaceID: ws.ID, FolderID: &travel.ID, Source: db.SourceAI, ProposedRelPath: "Travel/IMG_EXIF.JPG", UpdatedAt: modTime},
		{MediaID: "m3", WorkspaceID: ws.ID, FolderID: &revFolder.ID, Source: db.SourceReview, ProposedRelPath: "Review/review_item.jpg", UpdatedAt: modTime},
	}, false); err != nil {
		t.Fatal(err)
	}

	// Token expansion + missing-EXIF fallback + Review->Unsorted + {seq} chronological ordering.
	prev, err := fsops.PlanBatchRename(ctx, r, ws, fsops.RenamePatternRequest{
		Pattern:       "{datetime}_{category}_{tag}_{orig}_{seq}",
		SpaceReplacer: "_",
		Scope:         "all",
		SortOrder:     "date",
	}, fsops.PlanRenameOptions{
		TagByMedia: map[string]string{"m1": "outdoor sunset"},
	})
	if err != nil {
		t.Fatalf("PlanBatchRename: %v", err)
	}
	if prev.TotalFiles != 3 || prev.RenameCount != 3 || prev.CollisionCount != 0 {
		t.Fatalf("unexpected preview summary: %+v", prev)
	}
	// Chronological order: m1 (2024-06-01), m3 (2024-06-01, review_item < plain), m2 (2025-02-10).
	if prev.Rows[0].MediaID != "m1" || prev.Rows[0].NewName != "2024-06-01_09-15-30_Travel_outdoor_sunset_IMG_EXIF_001.jpg" {
		t.Fatalf("unexpected row[0]: %+v", prev.Rows[0])
	}
	if prev.Rows[1].MediaID != "m3" || prev.Rows[1].Category != "Unsorted" || prev.Rows[1].NewName != "2024-06-01_09-15-30_Unsorted_Untagged_review_item_002.jpg" {
		t.Fatalf("unexpected row[1] (Review must map to Unsorted): %+v", prev.Rows[1])
	}
	if prev.Rows[2].MediaID != "m2" || prev.Rows[2].NewName != "2025-02-10_18-45-00_Unsorted_Untagged_plainmod_003.png" {
		t.Fatalf("unexpected row[2] (fallback moddate + sanitized orig + lower ext): %+v", prev.Rows[2])
	}

	// Collision test: pattern {date}_{category} causes m1 to collide with external 2024-06-01_Travel.jpg -> _1!
	collPrev, err := fsops.PlanBatchRename(ctx, r, ws, fsops.RenamePatternRequest{
		Pattern: "{date}_{category}",
		Scope:   "folder",
		FolderID: travel.ID,
	}, fsops.PlanRenameOptions{})
	if err != nil {
		t.Fatalf("collision PlanBatchRename: %v", err)
	}
	if collPrev.TotalFiles != 1 || collPrev.CollisionCount != 1 {
		t.Fatalf("expected 1 scoped collision, got %+v", collPrev)
	}
	if collPrev.Rows[0].NewName != "2024-06-01_Travel_1.jpg" || !collPrev.Rows[0].Collision || collPrev.Rows[0].Status != "collision_resolved" {
		t.Fatalf("expected _1 collision auto-numbering, got %+v", collPrev.Rows[0])
	}
}

func TestExecuteBatchRenameCompanionsSwapsAndFullUndo(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	dir := t.TempDir()
	dst := t.TempDir()

	// Create a swap collision scenario + .xmp and .aae companion files.
	p1 := filepath.Join(dir, "002_photo.jpg")
	p1XMP := filepath.Join(dir, "002_photo.xmp")
	p2 := filepath.Join(dir, "001_photo.jpg")
	p2AAE := filepath.Join(dir, "001_photo.jpg.aae")

	for p, body := range map[string]string{
		p1:    "body-one",
		p1XMP: "<xmp/>",
		p2:    "body-two",
		p2AAE: "<aae/>",
	} {
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	h1, _ := scanner.ComputeXXHash64(p1)
	h2, _ := scanner.ComputeXXHash64(p2)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("ExecRename", []string{dir}, dst))
	if err != nil {
		t.Fatal(err)
	}
	folder, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Events"})
	if err != nil {
		t.Fatal(err)
	}

	tEarly := time.Date(2024, 1, 1, 10, 0, 0, 0, time.UTC)
	tLate := time.Date(2024, 1, 2, 10, 0, 0, 0, time.UTC)

	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{
			ID: "r1", WorkspaceID: ws.ID, SourcePath: p1, Filename: "002_photo.jpg",
			Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 8, XXHash64: h1,
			ExifTakenAt: &tEarly, FileModifiedAt: tEarly, Status: db.MediaStatusActive,
		},
		{
			ID: "r2", WorkspaceID: ws.ID, SourcePath: p2, Filename: "001_photo.jpg",
			Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 8, XXHash64: h2,
			ExifTakenAt: &tLate, FileModifiedAt: tLate, Status: db.MediaStatusActive,
		},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "r1", WorkspaceID: ws.ID, FolderID: &folder.ID, Source: db.SourceManual, ProposedRelPath: "Events/002_photo.jpg", UpdatedAt: tEarly},
		{MediaID: "r2", WorkspaceID: ws.ID, FolderID: &folder.ID, Source: db.SourceManual, ProposedRelPath: "Events/001_photo.jpg", UpdatedAt: tLate},
	}, false); err != nil {
		t.Fatal(err)
	}

	// Use {seq}_photo so chronological sorting swaps/renames overlapping filenames cleanly:
	// r1 (002_photo.jpg) -> 001_photo.jpg; r2 (001_photo.jpg) -> 002_photo.jpg.
	req := fsops.RenamePatternRequest{
		Pattern:   "{seq}_photo",
		Scope:     "all",
		SortOrder: "date",
	}
	res, err := fsops.ExecuteBatchRename(ctx, r, ws, req, fsops.PlanRenameOptions{}, nil)
	if err != nil {
		t.Fatalf("ExecuteBatchRename: %v", err)
	}
	if res.Failed != 0 || res.Succeeded != 4 {
		t.Fatalf("expected 4 succeeded ops (2 parents + 2 companions) and 0 failed, got %+v", res)
	}

	// Verify swapped targets + companion sidecars on disk.
	got1, err := os.ReadFile(p2) // 001_photo.jpg should now hold body-one
	if err != nil || string(got1) != "body-one" {
		t.Fatalf("expected 001_photo.jpg=body-one, got %q err=%v", string(got1), err)
	}
	if _, err := os.Stat(filepath.Join(dir, "001_photo.xmp")); err != nil {
		t.Fatalf("expected co-renamed 001_photo.xmp: %v", err)
	}
	got2, err := os.ReadFile(p1) // 002_photo.jpg should now hold body-two
	if err != nil || string(got2) != "body-two" {
		t.Fatalf("expected 002_photo.jpg=body-two, got %q err=%v", string(got2), err)
	}
	if _, err := os.Stat(filepath.Join(dir, "002_photo.jpg.aae")); err != nil {
		t.Fatalf("expected co-renamed 002_photo.jpg.aae: %v", err)
	}

	// Verify SQLite media_items & assignments synced.
	dbR1, err := r.GetMediaItem(ctx, "r1")
	if err != nil || dbR1.Filename != "001_photo.jpg" || dbR1.IsDestinationExisting {
		t.Fatalf("expected db r1 updated to 001_photo.jpg source item, got %+v err=%v", dbR1, err)
	}
	a1, err := r.GetAssignment(ctx, "r1")
	if err != nil || a1.ProposedRelPath != "Events/001_photo.jpg" {
		t.Fatalf("expected assignment r1 updated to Events/001_photo.jpg, got %+v err=%v", a1, err)
	}

	// Full batch undo via existing UndoBatch engine!
	undoSum, err := fsops.UndoBatch(ctx, r, res.Batch.ID, nil)
	if err != nil {
		t.Fatalf("UndoBatch: %v", err)
	}
	if undoSum.Status != db.BatchStatusUndone || undoSum.UndoneOps != 4 || undoSum.FailedOps != 0 {
		t.Fatalf("expected clean full undo of 4 ops, got %+v", undoSum)
	}

	restored1, err := os.ReadFile(p1)
	if err != nil || string(restored1) != "body-one" {
		t.Fatalf("expected restored 002_photo.jpg=body-one, got %q err=%v", string(restored1), err)
	}
	if _, err := os.Stat(p1XMP); err != nil {
		t.Fatalf("expected restored 002_photo.xmp: %v", err)
	}
	if _, err := os.Stat(p2AAE); err != nil {
		t.Fatalf("expected restored 001_photo.jpg.aae: %v", err)
	}
	restoredDB1, _ := r.GetMediaItem(ctx, "r1")
	if restoredDB1.Filename != "002_photo.jpg" {
		t.Fatalf("expected db filename reverted to 002_photo.jpg, got %q", restoredDB1.Filename)
	}
}
