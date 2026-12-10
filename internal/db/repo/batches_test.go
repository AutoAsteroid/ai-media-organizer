package repo_test

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

func TestBatchesAndCompanionOperationLogs(t *testing.T) {
	ctx := context.Background()
	_, r := newTestRepo(t)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("BatchTest", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatalf("CreateWorkspace: %v", err)
	}
	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "m1", WorkspaceID: ws.ID, SourcePath: "/src/1.jpg", Filename: "1.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 500, XXHash64: "samehash", FileModifiedAt: now},
	}); err != nil {
		t.Fatalf("UpsertMediaItems: %v", err)
	}

	batch, err := r.CreateBatch(ctx, db.ApplyBatch{
		WorkspaceID:    ws.ID,
		BatchType:      db.BatchTypeApply,
		ApplyMode:      "move",
		OperationLabel: "rename",
		TotalOps:       2,
	})
	if err != nil {
		t.Fatalf("CreateBatch: %v", err)
	}

	mid := "m1"
	if err := r.AppendOperations(ctx, []db.OperationLog{
		{ID: "op1", BatchID: batch.ID, WorkspaceID: ws.ID, MediaID: &mid, SeqNo: 1, OpType: db.OpMove, SrcPath: "/src/1.jpg", DstPath: "/dst/Travel/1.jpg", ExpectedXXHash: "samehash"},
		{ID: "op2", BatchID: batch.ID, WorkspaceID: ws.ID, MediaID: &mid, SeqNo: 2, OpType: db.OpMove, IsCompanion: true, SrcPath: "/src/1.xmp", DstPath: "/dst/Travel/1.xmp", ExpectedXXHash: "xmphash"},
	}); err != nil {
		t.Fatalf("AppendOperations: %v", err)
	}

	fwdOps, err := r.ListBatchOperations(ctx, batch.ID, false)
	if err != nil || len(fwdOps) != 2 || fwdOps[0].SeqNo != 1 {
		t.Fatalf("unexpected forward operations: %+v err=%v", fwdOps, err)
	}

	revOps, err := r.ListBatchOperations(ctx, batch.ID, true)
	if err != nil || len(revOps) != 2 || revOps[0].SeqNo != 2 || !revOps[0].IsCompanion {
		t.Fatalf("unexpected reverse operations: %+v err=%v", revOps, err)
	}

	undoneAt := time.Now().UTC()
	if err := r.UpdateOperationStatus(ctx, "op2", db.OpStatusSkippedMissing, "companion missing", &undoneAt); err != nil {
		t.Fatalf("UpdateOperationStatus: %v", err)
	}
	if err := r.UpdateBatchStatus(ctx, batch.ID, db.BatchStatusPartial, 2, 1, 1, &undoneAt); err != nil {
		t.Fatalf("UpdateBatchStatus: %v", err)
	}

	gotBatch, err := r.GetBatch(ctx, batch.ID)
	if err != nil || gotBatch.Status != db.BatchStatusPartial || gotBatch.UndoneAt == nil || gotBatch.OperationLabel != "rename" {
		t.Fatalf("unexpected batch after update: %+v err=%v", gotBatch, err)
	}
	if len(gotBatch.TopErrors) != 1 || gotBatch.TopErrors[0].Message != "companion missing" || gotBatch.TopErrors[0].Count != 1 {
		t.Fatalf("expected TopErrors populated on GetBatch, got %+v", gotBatch.TopErrors)
	}

	batches, err := r.ListBatches(ctx, ws.ID)
	if err != nil || len(batches) != 1 || len(batches[0].TopErrors) != 1 || batches[0].OperationLabel != "rename" {
		t.Fatalf("unexpected ListBatches: %+v err=%v", batches, err)
	}
}

func TestPruneBatchesKeepsNewestTenAndCascadesOperations(t *testing.T) {
	ctx := context.Background()
	store, r := newTestRepo(t)
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("Retention", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}
	base := time.Now().UTC()
	var ids []string
	for i := 0; i < 12; i++ {
		b, err := r.CreateBatch(ctx, db.ApplyBatch{
			WorkspaceID: ws.ID, BatchType: db.BatchTypeApply, ApplyMode: "copy",
			Status: db.BatchStatusApplied, CreatedAt: base.Add(time.Duration(i) * time.Second),
		})
		if err != nil {
			t.Fatal(err)
		}
		ids = append(ids, b.ID)
		if err := r.AppendOperations(ctx, []db.OperationLog{{
			ID: fmt.Sprintf("op-%02d", i), BatchID: b.ID, WorkspaceID: ws.ID,
			SeqNo: 1, OpType: db.OpCopy, SrcPath: fmt.Sprintf("src-%d", i), DstPath: fmt.Sprintf("dst-%d", i),
		}}); err != nil {
			t.Fatal(err)
		}
	}
	if err := r.PruneBatches(ctx, ws.ID, 10); err != nil {
		t.Fatal(err)
	}
	batches, err := r.ListBatches(ctx, ws.ID)
	if err != nil || len(batches) != 10 {
		t.Fatalf("expected 10 retained batches, got %d err=%v", len(batches), err)
	}
	for _, b := range batches {
		if b.ID == ids[0] || b.ID == ids[1] {
			t.Fatalf("old batch %q was retained", b.ID)
		}
	}
	var logCount int
	if err := store.SQL().QueryRowContext(ctx, `SELECT COUNT(*) FROM operations_log`).Scan(&logCount); err != nil || logCount != 10 {
		t.Fatalf("expected 10 cascaded operation rows, got %d err=%v", logCount, err)
	}
}
