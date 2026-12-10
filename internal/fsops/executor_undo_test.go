package fsops_test

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
	"github.com/AutoAsteroid/ai-media-organizer/internal/fsops"
	"github.com/AutoAsteroid/ai-media-organizer/internal/scanner"
)

func TestExecuteApplyMoveCopyCompanionsAndUndo(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	root := t.TempDir()
	src := filepath.Join(root, "src")
	dst := filepath.Join(root, "dst")
	if err := os.MkdirAll(src, 0o755); err != nil {
		t.Fatal(err)
	}

	p1 := filepath.Join(src, "IMG_001.jpg")
	p1XMP := filepath.Join(src, "IMG_001.xmp")
	p2 := filepath.Join(src, "IMG_002.jpg")
	for p, body := range map[string]string{
		p1:    "jpeg-one",
		p1XMP: "<x:xmpmeta/>",
		p2:    "jpeg-two",
	} {
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	// Set a distinct historical mtime on p1 to verify mtime preservation across Move + Undo.
	origMod := time.Date(2022, 4, 10, 15, 30, 0, 0, time.UTC)
	if err := os.Chtimes(p1, origMod, origMod); err != nil {
		t.Fatal(err)
	}

	h1, _ := scanner.ComputeXXHash64(p1)
	h2, _ := scanner.ComputeXXHash64(p2)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("ApplyTest", []string{src}, dst))
	if err != nil {
		t.Fatal(err)
	}
	travel, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Travel"})
	if err != nil {
		t.Fatal(err)
	}
	sub, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, ParentID: &travel.ID, Name: "2022"})
	if err != nil {
		t.Fatal(err)
	}

	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "m1", WorkspaceID: ws.ID, SourcePath: p1, Filename: "IMG_001.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 8, XXHash64: h1, FileModifiedAt: origMod},
		{ID: "m2", WorkspaceID: ws.ID, SourcePath: p2, Filename: "IMG_002.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 8, XXHash64: h2, FileModifiedAt: origMod},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "m1", WorkspaceID: ws.ID, FolderID: &sub.ID, Source: db.SourceAI, ProposedRelPath: "Travel/2022/IMG_001.jpg"},
		{MediaID: "m2", WorkspaceID: ws.ID, FolderID: &sub.ID, Source: db.SourceAI, ProposedRelPath: "Travel/2022/IMG_002.jpg"},
	}, false); err != nil {
		t.Fatal(err)
	}

	// 1. Copy mode keeps originals intact, copies companion .xmp, and Undo removes copies + empty dirs.
	copyPlan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{Mode: db.ApplyModeCopy})
	if err != nil {
		t.Fatalf("PlanApply copy: %v", err)
	}
	copyRes, err := fsops.ExecuteApply(ctx, r, copyPlan, nil)
	if err != nil || copyRes.Failed != 0 || copyRes.Succeeded != 3 {
		t.Fatalf("ExecuteApply copy: %+v err=%v", copyRes, err)
	}
	dst1 := filepath.Join(dst, "Travel", "2022", "IMG_001.jpg")
	dst1XMP := filepath.Join(dst, "Travel", "2022", "IMG_001.xmp")
	if _, err := os.Stat(p1); err != nil {
		t.Fatal("Copy mode must preserve original source file")
	}
	if _, err := os.Stat(dst1XMP); err != nil {
		t.Fatal("Copy mode must copy companion .xmp file")
	}

	undoCopy, err := fsops.UndoBatch(ctx, r, copyRes.Batch.ID, nil)
	if err != nil || undoCopy.Status != db.BatchStatusUndone {
		t.Fatalf("UndoBatch copy: %+v err=%v", undoCopy, err)
	}
	if _, err := os.Stat(dst1); !os.IsNotExist(err) {
		t.Fatal("expected copied destination file removed on Undo")
	}
	if _, err := os.Stat(filepath.Join(dst, "Travel")); !os.IsNotExist(err) {
		t.Fatal("expected empty created Travel directory removed on Undo")
	}

	// 2. Move mode moves files + companions, preserves mtime, and Undo safely skips externally altered files.
	movePlan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{Mode: db.ApplyModeMove})
	if err != nil {
		t.Fatalf("PlanApply move: %v", err)
	}
	moveRes, err := fsops.ExecuteApply(ctx, r, movePlan, nil)
	if err != nil || moveRes.Failed != 0 || moveRes.Succeeded != 3 {
		t.Fatalf("ExecuteApply move: %+v err=%v", moveRes, err)
	}

	infoDst1, err := os.Stat(dst1)
	if err != nil {
		t.Fatal(err)
	}
	if !infoDst1.ModTime().UTC().Truncate(time.Second).Equal(origMod) {
		t.Fatalf("expected preserved mtime %v, got %v", origMod, infoDst1.ModTime().UTC())
	}

	// Moved media items must be marked relocated/destination-existing so a subsequent
	// Dry-Run queues 0 pending operations and 0 fake filename collisions.
	afterMovePlan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{Mode: db.ApplyModeMove})
	if err != nil {
		t.Fatalf("PlanApply after move: %v", err)
	}
	if afterMovePlan.TotalFiles != 0 || len(afterMovePlan.Collisions) != 0 {
		t.Fatalf("expected 0 pending files and 0 collisions after Move, got files=%d collisions=%d", afterMovePlan.TotalFiles, len(afterMovePlan.Collisions))
	}

	// Externally modify IMG_002.jpg at destination before Undo!
	dst2 := filepath.Join(dst, "Travel", "2022", "IMG_002.jpg")
	if err := os.WriteFile(dst2, []byte("externally-edited-content"), 0o644); err != nil {
		t.Fatal(err)
	}

	undoMove, err := fsops.UndoBatch(ctx, r, moveRes.Batch.ID, nil)
	if err != nil {
		t.Fatalf("UndoBatch move: %v", err)
	}
	if undoMove.Status != db.BatchStatusPartial || undoMove.SkippedModified != 1 {
		t.Fatalf("expected partial undo with 1 SkippedModified, got %+v", undoMove)
	}
	// p1 and p1XMP should be restored to src (and pending again); dst2 must remain untouched.
	m1Item, err := r.GetMediaItem(ctx, "m1")
	if err != nil || m1Item.IsDestinationExisting || m1Item.SourcePath != p1 {
		t.Fatalf("expected m1 reverted to source path %q and IsDestinationExisting=false, got %+v err=%v", p1, m1Item, err)
	}
	if _, err := os.Stat(p1); err != nil {
		t.Fatal("expected IMG_001.jpg restored to source")
	}
	if _, err := os.Stat(p1XMP); err != nil {
		t.Fatal("expected IMG_001.xmp restored to source")
	}
	if _, err := os.Stat(dst2); err != nil {
		t.Fatal("externally modified IMG_002.jpg must NOT be overwritten or deleted during Undo")
	}

	// Verify failed batch operations populate Batch.TopErrors immediately and in ListBatches.
	_ = os.Remove(p1) // remove p1 on disk between plan and apply so applySingleFile fails
	failPlan := fsops.DryRunPlan{
		WorkspaceID: ws.ID,
		Mode:        db.ApplyModeMove,
		Operations: []fsops.PlannedOp{
			{MediaID: "m1", SrcPath: p1, DstPath: filepath.Join(dst, "Travel", "2022", "IMG_001.jpg"), ExpectedXXHash: h1},
		},
	}
	failRes, err := fsops.ExecuteApply(ctx, r, failPlan, nil)
	if err != nil {
		t.Fatalf("ExecuteApply missing source: %v", err)
	}
	if failRes.Failed != 1 || len(failRes.Batch.TopErrors) != 1 || failRes.Batch.TopErrors[0].Count != 1 {
		t.Fatalf("expected 1 failed op and 1 TopError, got %+v", failRes)
	}
	listedBatches, err := r.ListBatches(ctx, ws.ID)
	if err != nil || len(listedBatches) == 0 || len(listedBatches[0].TopErrors) == 0 {
		t.Fatalf("expected TopErrors persisted in ListBatches, got %+v err=%v", listedBatches, err)
	}
}

func TestCopyApplyRenameRelocatesTrackedOutputAndUndoRestoresBothSteps(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	root := t.TempDir()
	srcDir := filepath.Join(root, "source")
	dstDir := filepath.Join(root, "output")
	if err := os.MkdirAll(srcDir, 0o755); err != nil {
		t.Fatal(err)
	}
	source := filepath.Join(srcDir, "original.jpg")
	sourceSidecar := filepath.Join(srcDir, "original.xmp")
	if err := os.WriteFile(source, []byte("camera-original"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(sourceSidecar, []byte("metadata"), 0o644); err != nil {
		t.Fatal(err)
	}
	hash, err := scanner.ComputeXXHash64(source)
	if err != nil {
		t.Fatal(err)
	}
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("TrackedCopy", []string{srcDir}, dstDir))
	if err != nil {
		t.Fatal(err)
	}
	folder, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Photos"})
	if err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{{
		ID: "tracked-copy", WorkspaceID: ws.ID, SourcePath: source, Filename: "original.jpg",
		Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: int64(len("camera-original")),
		XXHash64: hash, FileModifiedAt: time.Now().UTC(),
	}}); err != nil {
		t.Fatal(err)
	}
	assignment := db.Assignment{
		MediaID: "tracked-copy", WorkspaceID: ws.ID, FolderID: &folder.ID,
		Source: db.SourceManual, ProposedRelPath: "Photos/original.jpg",
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{assignment}, false); err != nil {
		t.Fatal(err)
	}

	firstPlan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{Mode: db.ApplyModeCopy})
	if err != nil || firstPlan.CopyCount != 1 {
		t.Fatalf("first PlanApply: plan=%+v err=%v", firstPlan, err)
	}
	first, err := fsops.ExecuteApply(ctx, r, firstPlan, nil)
	if err != nil || first.Failed != 0 {
		t.Fatalf("first ExecuteApply: result=%+v err=%v", first, err)
	}
	firstOutput := filepath.Join(dstDir, "Photos", "original.jpg")
	firstSidecar := filepath.Join(dstDir, "Photos", "original.xmp")
	stored, err := r.GetAssignment(ctx, "tracked-copy")
	if err != nil || stored.AppliedOutputPath != firstOutput {
		t.Fatalf("first applied output path = %q, want %q (err=%v)", stored.AppliedOutputPath, firstOutput, err)
	}
	if _, err := os.Stat(firstSidecar); err != nil {
		t.Fatalf("first copied sidecar missing: %v", err)
	}

	assignment.ProposedRelPath = "Photos/renamed.jpg"
	if err := r.UpsertAssignments(ctx, []db.Assignment{assignment}, false); err != nil {
		t.Fatal(err)
	}
	if err := r.SetMediaTargetFilename(ctx, "tracked-copy", "renamed.jpg"); err != nil {
		t.Fatal(err)
	}
	// Re-applying in Move mode must relocate the prior output, even though the
	// original source remains available from the first Copy.
	secondPlan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{Mode: db.ApplyModeMove})
	if err != nil || len(secondPlan.Operations) != 1 {
		t.Fatalf("second PlanApply: plan=%+v err=%v", secondPlan, err)
	}
	planned := secondPlan.Operations[0]
	secondOutput := filepath.Join(dstDir, "Photos", "renamed.jpg")
	if planned.OpType != db.OpMove || !planned.IsOutputRelocation || planned.SrcPath != firstOutput || planned.DstPath != secondOutput {
		t.Fatalf("expected output relocation %q -> %q, got %+v", firstOutput, secondOutput, planned)
	}
	if len(planned.Companions) != 1 || planned.Companions[0].SrcPath != firstSidecar {
		t.Fatalf("expected sidecar to move from prior output path, got %+v", planned.Companions)
	}
	second, err := fsops.ExecuteApply(ctx, r, secondPlan, nil)
	if err != nil || second.Failed != 0 || second.Batch.ApplyMode != string(db.ApplyModeMove) {
		t.Fatalf("second ExecuteApply: result=%+v err=%v", second, err)
	}
	if _, err := os.Stat(firstOutput); !os.IsNotExist(err) {
		t.Fatalf("old output remained after relocation: err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(dstDir, "Photos", "renamed.xmp")); err != nil {
		t.Fatalf("renamed sidecar missing: %v", err)
	}
	if _, err := os.Stat(source); err != nil {
		t.Fatalf("Copy mode changed original source: %v", err)
	}
	logs, err := r.ListBatchOperations(ctx, second.Batch.ID, false)
	if err != nil {
		t.Fatal(err)
	}
	var sawRelocation bool
	for _, log := range logs {
		if log.MediaID != nil && *log.MediaID == "tracked-copy" && !log.IsCompanion {
			sawRelocation = log.OpType == db.OpMove && log.SrcPath == firstOutput && log.IsOutputRelocation
		}
	}
	if !sawRelocation {
		t.Fatalf("operations_log did not retain actual prior output source: %+v", logs)
	}

	undoSecond, err := fsops.UndoBatch(ctx, r, second.Batch.ID, nil)
	if err != nil || undoSecond.Status != db.BatchStatusUndone {
		t.Fatalf("undo second Apply: summary=%+v err=%v", undoSecond, err)
	}
	stored, err = r.GetAssignment(ctx, "tracked-copy")
	if err != nil || stored.AppliedOutputPath != firstOutput {
		t.Fatalf("Undo did not restore tracked output path %q: assignment=%+v err=%v", firstOutput, stored, err)
	}
	if _, err := os.Stat(firstOutput); err != nil {
		t.Fatalf("Undo did not restore first output file: %v", err)
	}

	undoFirst, err := fsops.UndoBatch(ctx, r, first.Batch.ID, nil)
	if err != nil || undoFirst.Status != db.BatchStatusUndone {
		t.Fatalf("undo first Apply: summary=%+v err=%v", undoFirst, err)
	}
	stored, err = r.GetAssignment(ctx, "tracked-copy")
	if err != nil || stored.AppliedOutputPath != "" {
		t.Fatalf("Undo did not clear tracked output path: assignment=%+v err=%v", stored, err)
	}
	if _, err := os.Stat(firstOutput); !os.IsNotExist(err) {
		t.Fatalf("first output remains after undoing both batches: err=%v", err)
	}
	if _, err := os.Stat(source); err != nil {
		t.Fatalf("source missing after both undos: %v", err)
	}
}

func TestInPlaceRenameInCopyModeCopiesContentsAndPreservesSource(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	root := t.TempDir()
	source := filepath.Join(root, "original.jpg")
	contents := []byte("in-place copy content")
	if err := os.WriteFile(source, contents, 0o644); err != nil {
		t.Fatal(err)
	}
	hash, err := scanner.ComputeXXHash64(source)
	if err != nil {
		t.Fatal(err)
	}
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("InPlaceCopy", []string{root}, filepath.Join(root, "output")))
	if err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{{
		ID: "in-place", WorkspaceID: ws.ID, SourcePath: source, Filename: "original.jpg",
		Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: int64(len(contents)),
		XXHash64: hash, FileModifiedAt: time.Now().UTC(),
	}}); err != nil {
		t.Fatal(err)
	}
	if err := r.SetMediaTargetFilename(ctx, "in-place", "renamed.jpg"); err != nil {
		t.Fatal(err)
	}

	plan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{Mode: db.ApplyModeCopy})
	if err != nil || plan.CopyCount != 1 || plan.MoveCount != 0 || len(plan.Operations) != 1 {
		t.Fatalf("In Place Copy plan should contain one copy: plan=%+v err=%v", plan, err)
	}
	op := plan.Operations[0]
	copyPath := filepath.Join(root, "renamed.jpg")
	if op.OpType != db.OpCopy || op.SrcPath != source || op.DstPath != copyPath {
		t.Fatalf("unexpected In Place Copy operation: %+v", op)
	}

	result, err := fsops.ExecuteApply(ctx, r, plan, nil)
	if err != nil || result.Failed != 0 || result.Batch.ApplyMode != string(db.ApplyModeCopy) {
		t.Fatalf("ExecuteApply: result=%+v err=%v", result, err)
	}
	for _, filename := range []string{source, copyPath} {
		got, err := os.ReadFile(filename)
		if err != nil || string(got) != string(contents) {
			t.Fatalf("expected file %q to contain original bytes %q; got %q err=%v", filename, contents, got, err)
		}
	}

	undo, err := fsops.UndoBatch(ctx, r, result.Batch.ID, nil)
	if err != nil || undo.Status != db.BatchStatusUndone {
		t.Fatalf("UndoBatch: summary=%+v err=%v", undo, err)
	}
	if _, err := os.Stat(copyPath); !os.IsNotExist(err) {
		t.Fatalf("Undo should remove the copied In Place file: err=%v", err)
	}
	got, err := os.ReadFile(source)
	if err != nil || string(got) != string(contents) {
		t.Fatalf("Undo should preserve original source contents: got=%q err=%v", got, err)
	}
}

func TestExecuteApplyStagesInPlaceRenameMoveSwapWithSidecarsAndUndo(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	src := t.TempDir()
	dst := t.TempDir()
	p1 := filepath.Join(src, "002_photo.jpg")
	p1XMP := filepath.Join(src, "002_photo.xmp")
	p2 := filepath.Join(src, "001_photo.jpg")
	p2AAE := filepath.Join(src, "001_photo.jpg.aae")
	contents := map[string]string{p1: "image-one", p1XMP: "xmp-one", p2: "image-two", p2AAE: "aae-two"}
	for path, content := range contents {
		if err := os.WriteFile(path, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	h1, _ := scanner.ComputeXXHash64(p1)
	h2, _ := scanner.ComputeXXHash64(p2)
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("StagedSwap", []string{src}, dst))
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "m1", WorkspaceID: ws.ID, SourcePath: p1, Filename: filepath.Base(p1), Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 9, XXHash64: h1, FileModifiedAt: now},
		{ID: "m2", WorkspaceID: ws.ID, SourcePath: p2, Filename: filepath.Base(p2), Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 9, XXHash64: h2, FileModifiedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.ReplaceStagedRenames(ctx, ws.ID, map[string]string{"m1": "001_photo.jpg", "m2": "002_photo.jpg"}); err != nil {
		t.Fatal(err)
	}

	plan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{Mode: db.ApplyModeMove})
	if err != nil {
		t.Fatalf("PlanApply: %v", err)
	}
	if plan.TotalFiles != 2 || plan.RenameCount != 2 || len(plan.Operations) != 2 {
		t.Fatalf("expected two virtual in-place renames, got %+v", plan)
	}
	before, _ := os.ReadFile(p1)
	if string(before) != "image-one" {
		t.Fatalf("planning must not change files on disk, got %q", before)
	}

	result, err := fsops.ExecuteApply(ctx, r, plan, nil)
	if err != nil || result.Failed != 0 || result.PrimarySucceeded != 2 || result.SidecarSucceeded != 2 {
		t.Fatalf("ExecuteApply: result=%+v err=%v", result, err)
	}
	gotP1, err := os.ReadFile(p2)
	if err != nil || string(gotP1) != "image-one" {
		t.Fatalf("expected 001_photo.jpg to contain image one after swap, got %q err=%v", gotP1, err)
	}
	gotP2, err := os.ReadFile(p1)
	if err != nil || string(gotP2) != "image-two" {
		t.Fatalf("expected 002_photo.jpg to contain image two after swap, got %q err=%v", gotP2, err)
	}
	if _, err := os.Stat(filepath.Join(src, "001_photo.xmp")); err != nil {
		t.Fatalf("expected renamed XMP sidecar: %v", err)
	}
	if _, err := os.Stat(filepath.Join(src, "002_photo.jpg.aae")); err != nil {
		t.Fatalf("expected renamed AAE sidecar: %v", err)
	}

	undo, err := fsops.UndoBatch(ctx, r, result.Batch.ID, nil)
	if err != nil || undo.FailedOps != 0 || undo.UndoneOps != 4 {
		t.Fatalf("UndoBatch: result=%+v err=%v", undo, err)
	}
	for path, want := range contents {
		got, err := os.ReadFile(path)
		if err != nil || string(got) != want {
			t.Fatalf("expected restored %s=%q, got %q err=%v", path, want, got, err)
		}
	}
}

func TestQuarantineUndoAndPurge(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	root := t.TempDir()
	src := filepath.Join(root, "src")
	dst := filepath.Join(root, "dst")
	if err := os.MkdirAll(src, 0o755); err != nil {
		t.Fatal(err)
	}

	dupPath := filepath.Join(src, "dup.jpg")
	dupAAE := filepath.Join(src, "dup.aae")
	if err := os.WriteFile(dupPath, []byte("dup-bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dupAAE, []byte("aae-bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	hd, _ := scanner.ComputeXXHash64(dupPath)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("QuarTest", []string{src}, dst))
	if err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "d1", WorkspaceID: ws.ID, SourcePath: dupPath, Filename: "dup.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 9, XXHash64: hd, FileModifiedAt: time.Now().UTC()},
	}); err != nil {
		t.Fatal(err)
	}

	qPlan, err := fsops.PlanQuarantine(ctx, r, ws, []string{"d1"}, nil)
	if err != nil || qPlan.TotalFiles != 1 || qPlan.TotalCompanions != 1 {
		t.Fatalf("PlanQuarantine: %+v err=%v", qPlan, err)
	}
	qRes, err := fsops.ExecuteQuarantine(ctx, r, qPlan, nil)
	if err != nil || qRes.Succeeded != 2 {
		t.Fatalf("ExecuteQuarantine: %+v err=%v", qRes, err)
	}

	qItem, _ := r.GetMediaItem(ctx, "d1")
	if qItem.Status != db.MediaStatusQuarantined {
		t.Fatalf("expected status=quarantined, got %s", qItem.Status)
	}
	if _, err := os.Stat(filepath.Join(dst, "Quarantined", "dup.aae")); err != nil {
		t.Fatal("expected companion dup.aae quarantined alongside dup.jpg in Quarantined/")
	}

	// Undo restores both dup.jpg and dup.aae and sets status back to active.
	uRes, err := fsops.UndoBatch(ctx, r, qRes.Batch.ID, nil)
	if err != nil || uRes.Status != db.BatchStatusUndone {
		t.Fatalf("UndoBatch quarantine: %+v err=%v", uRes, err)
	}
	restored, _ := r.GetMediaItem(ctx, "d1")
	if restored.Status != db.MediaStatusActive {
		t.Fatalf("expected status=active after quarantine undo, got %s", restored.Status)
	}
	if _, err := os.Stat(dupPath); err != nil {
		t.Fatal("expected dup.jpg restored to source")
	}

	// Re-quarantine and Purge (must fail without confirmed=true, succeed with confirmed=true).
	qPlan2, _ := fsops.PlanQuarantine(ctx, r, ws, []string{"d1"}, nil)
	_, err = fsops.ExecuteQuarantine(ctx, r, qPlan2, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := fsops.PurgeQuarantine(ctx, r, ws, false); err == nil {
		t.Fatal("expected PurgeQuarantine without confirmation to fail")
	}
	purgeRes, err := fsops.PurgeQuarantine(ctx, r, ws, true)
	if err != nil || purgeRes.PurgedFiles != 2 || purgeRes.FreedBytes == 0 {
		t.Fatalf("PurgeQuarantine: %+v err=%v", purgeRes, err)
	}
	purgedItem, _ := r.GetMediaItem(ctx, "d1")
	if purgedItem.Status != db.MediaStatusPurged {
		t.Fatalf("expected status=purged, got %s", purgedItem.Status)
	}
	// Purge batch cannot be undone.
	if _, err := fsops.UndoBatch(ctx, r, purgeRes.Batch.ID, nil); err == nil {
		t.Fatal("expected UndoBatch on purge batch to fail")
	}
}

func TestUndoSkipsMissingAndSourceConflict(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	root := t.TempDir()
	src := filepath.Join(root, "src")
	dst := filepath.Join(root, "dst")
	if err := os.MkdirAll(src, 0o755); err != nil {
		t.Fatal(err)
	}

	p1 := filepath.Join(src, "missing.jpg")
	p2 := filepath.Join(src, "conflict.jpg")
	if err := os.WriteFile(p1, []byte("one"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(p2, []byte("two"), 0o644); err != nil {
		t.Fatal(err)
	}
	h1, _ := scanner.ComputeXXHash64(p1)
	h2, _ := scanner.ComputeXXHash64(p2)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("SkipTest", []string{src}, dst))
	if err != nil {
		t.Fatal(err)
	}
	f, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Sorted"})
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "m1", WorkspaceID: ws.ID, SourcePath: p1, Filename: "missing.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 3, XXHash64: h1, FileModifiedAt: now},
		{ID: "m2", WorkspaceID: ws.ID, SourcePath: p2, Filename: "conflict.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 3, XXHash64: h2, FileModifiedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "m1", WorkspaceID: ws.ID, FolderID: &f.ID, Source: db.SourceAI, ProposedRelPath: "Sorted/missing.jpg"},
		{MediaID: "m2", WorkspaceID: ws.ID, FolderID: &f.ID, Source: db.SourceAI, ProposedRelPath: "Sorted/conflict.jpg"},
	}, false); err != nil {
		t.Fatal(err)
	}

	plan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{Mode: db.ApplyModeMove})
	if err != nil {
		t.Fatal(err)
	}
	res, err := fsops.ExecuteApply(ctx, r, plan, nil)
	if err != nil {
		t.Fatal(err)
	}

	// Delete dst/Sorted/missing.jpg externally and occupy src/conflict.jpg externally.
	_ = os.Remove(filepath.Join(dst, "Sorted", "missing.jpg"))
	if err := os.WriteFile(p2, []byte("new-file-occupying-src"), 0o644); err != nil {
		t.Fatal(err)
	}

	undoRes, err := fsops.UndoBatch(ctx, r, res.Batch.ID, nil)
	if err != nil {
		t.Fatalf("UndoBatch should report preflight skips cleanly: %v", err)
	}
	if undoRes.Status != db.BatchStatusPartial || undoRes.SkippedMissing != 1 || undoRes.SkippedConflict != 1 {
		t.Fatalf("expected preflight to report 1 missing and 1 conflicting operation, got %+v", undoRes)
	}
	// Verify occupied source file was not overwritten.
	data, _ := os.ReadFile(p2)
	if string(data) != "new-file-occupying-src" {
		t.Fatalf("expected occupying source file untouched, got %q", string(data))
	}
}

func TestUndoRequiresNewestActiveBatch(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("UndoOrder", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}
	created := time.Now().UTC()
	var older db.ApplyBatch
	for i := 0; i < 2; i++ {
		b := createLoggedUndoBatch(t, r, ws.ID, db.BatchTypeApply, created.Add(time.Duration(i)*time.Second), []db.OperationLog{
			{ID: fmt.Sprintf("order-%d", i), SeqNo: 1, OpType: db.OpMove, SrcPath: fmt.Sprintf("/src/%d.jpg", i), DstPath: fmt.Sprintf("/dst/%d.jpg", i)},
		})
		if i == 0 {
			older = b
		}
	}
	if _, err := fsops.UndoBatch(ctx, r, older.ID, nil); err == nil || !strings.Contains(err.Error(), "out of order") {
		t.Fatalf("expected LIFO rejection for older batch, got %v", err)
	}
}

func TestUndoPreflightModifiedSwapLeavesCycleUntouched(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	root := t.TempDir()
	pathA, pathB := filepath.Join(root, "a.jpg"), filepath.Join(root, "b.jpg")
	if err := os.WriteFile(pathA, []byte("bravo"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pathB, []byte("alpha"), 0o644); err != nil {
		t.Fatal(err)
	}
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("SwapPreflight", []string{root}, filepath.Join(root, "out")))
	if err != nil {
		t.Fatal(err)
	}
	hAlpha, _ := scanner.ComputeXXHash64(pathB)
	hBravo, _ := scanner.ComputeXXHash64(pathA)
	if err := os.WriteFile(pathA, []byte("externally modified"), 0o644); err != nil {
		t.Fatal(err)
	}
	batch := createLoggedUndoBatch(t, r, ws.ID, db.BatchTypeApply, time.Now().UTC(), []db.OperationLog{
		{ID: "swap-a-b", SeqNo: 1, OpType: db.OpMove, SrcPath: pathA, DstPath: pathB, ExpectedXXHash: hAlpha},
		{ID: "swap-b-a", SeqNo: 2, OpType: db.OpMove, SrcPath: pathB, DstPath: pathA, ExpectedXXHash: hBravo},
	})
	summary, err := fsops.UndoBatch(ctx, r, batch.ID, nil)
	if err != nil || summary.SkippedModified != 1 {
		t.Fatalf("UndoBatch summary=%+v err=%v", summary, err)
	}
	if data, _ := os.ReadFile(pathA); string(data) != "externally modified" {
		t.Fatalf("modified cycle path changed: %q", data)
	}
	if data, _ := os.ReadFile(pathB); string(data) != "alpha" {
		t.Fatalf("other cycle path changed: %q", data)
	}
	entries, err := os.ReadDir(root)
	if err != nil {
		t.Fatal(err)
	}
	for _, entry := range entries {
		if strings.HasPrefix(entry.Name(), ".undo-stage-") {
			t.Fatalf("undo stranded staged path %q", entry.Name())
		}
	}
}

func TestUndoEarlierApplyAfterPurgeBatch(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	root := t.TempDir()
	src, dst := filepath.Join(root, "source.jpg"), filepath.Join(root, "output.jpg")
	if err := os.WriteFile(src, []byte("copy contents"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dst, []byte("copy contents"), 0o644); err != nil {
		t.Fatal(err)
	}
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("PurgeOrder", []string{root}, filepath.Join(root, "out")))
	if err != nil {
		t.Fatal(err)
	}
	hash, _ := scanner.ComputeXXHash64(dst)
	apply := createLoggedUndoBatch(t, r, ws.ID, db.BatchTypeApply, time.Now().UTC(), []db.OperationLog{
		{ID: "apply-copy", SeqNo: 1, OpType: db.OpCopy, SrcPath: src, DstPath: dst, ExpectedXXHash: hash},
	})
	if _, err := r.CreateBatch(ctx, db.ApplyBatch{
		WorkspaceID: ws.ID, BatchType: db.BatchTypePurge, ApplyMode: "purge", Status: db.BatchStatusApplied,
		CreatedAt: time.Now().UTC().Add(time.Second),
	}); err != nil {
		t.Fatal(err)
	}
	if _, err := fsops.UndoBatch(ctx, r, apply.ID, nil); err != nil {
		t.Fatalf("older apply should undo after purge: %v", err)
	}
	if _, err := os.Stat(dst); !os.IsNotExist(err) {
		t.Fatalf("expected apply output removed by undo, stat err=%v", err)
	}
}

func TestUndoEarlierBatchAfterNewestPartialWithMissingFile(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	root := t.TempDir()
	src := filepath.Join(root, "source.jpg")
	olderDst, newerDst := filepath.Join(root, "older.jpg"), filepath.Join(root, "newer.jpg")
	if err := os.WriteFile(src, []byte("contents"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(olderDst, []byte("contents"), 0o644); err != nil {
		t.Fatal(err)
	}
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("PartialOrder", []string{root}, filepath.Join(root, "out")))
	if err != nil {
		t.Fatal(err)
	}
	hash, _ := scanner.ComputeXXHash64(olderDst)
	created := time.Now().UTC()
	older := createLoggedUndoBatch(t, r, ws.ID, db.BatchTypeApply, created, []db.OperationLog{
		{ID: "older-copy", SeqNo: 1, OpType: db.OpCopy, SrcPath: src, DstPath: olderDst, ExpectedXXHash: hash},
	})
	newer := createLoggedUndoBatch(t, r, ws.ID, db.BatchTypeApply, created.Add(time.Second), []db.OperationLog{
		{ID: "newer-copy", SeqNo: 1, OpType: db.OpCopy, SrcPath: src, DstPath: newerDst, ExpectedXXHash: hash},
		{ID: "newer-mkdir", SeqNo: 2, OpType: db.OpMkdir, DstPath: filepath.Join(root, "created-folder")},
	})
	summary, err := fsops.UndoBatch(ctx, r, newer.ID, nil)
	if err != nil || summary.Status != db.BatchStatusPartial || summary.SkippedMissing != 1 {
		t.Fatalf("newest UndoBatch summary=%+v err=%v", summary, err)
	}
	if _, err := fsops.UndoBatch(ctx, r, older.ID, nil); err != nil {
		t.Fatalf("older batch should be undoable after newest has no applied operations: %v", err)
	}
	if _, err := os.Stat(olderDst); !os.IsNotExist(err) {
		t.Fatalf("expected older output removed by undo, stat err=%v", err)
	}
}

func createLoggedUndoBatch(t *testing.T, r *repo.Repo, workspaceID string, batchType db.BatchType, createdAt time.Time, ops []db.OperationLog) db.ApplyBatch {
	t.Helper()
	b, err := r.CreateBatch(context.Background(), db.ApplyBatch{
		WorkspaceID: workspaceID, BatchType: batchType, ApplyMode: "move", Status: db.BatchStatusApplied,
		TotalOps: len(ops), SucceededOps: len(ops), CreatedAt: createdAt,
	})
	if err != nil {
		t.Fatal(err)
	}
	for i := range ops {
		ops[i].BatchID = b.ID
		ops[i].WorkspaceID = workspaceID
		if ops[i].Status == "" {
			ops[i].Status = db.OpStatusApplied
		}
	}
	if err := r.AppendOperations(context.Background(), ops); err != nil {
		t.Fatal(err)
	}
	return b
}
