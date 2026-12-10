package fsops

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
	"github.com/AutoAsteroid/ai-media-organizer/internal/scanner"
)

// UndoItemReport describes the outcome of reverting one logged operation.
type UndoItemReport struct {
	OpID        string      `json:"op_id"`
	OpType      db.OpType   `json:"op_type"`
	IsCompanion bool        `json:"is_companion"`
	SrcPath     string      `json:"src_path"`
	DstPath     string      `json:"dst_path"`
	Status      db.OpStatus `json:"status"`
	Reason      string      `json:"reason,omitempty"`
}

// UndoSummary reports all reverted, skipped, and failed operations for a batch Undo.
type UndoSummary struct {
	BatchID         string           `json:"batch_id"`
	BatchType       db.BatchType     `json:"batch_type"`
	Status          db.BatchStatus   `json:"status"`
	TotalOps        int              `json:"total_ops"`
	UndoneOps       int              `json:"undone_ops"`
	SkippedMissing  int              `json:"skipped_missing"`
	SkippedModified int              `json:"skipped_modified"`
	SkippedConflict int              `json:"skipped_conflict"`
	FailedOps       int              `json:"failed_ops"`
	Items           []UndoItemReport `json:"items,omitempty"`
}

// UndoBatch reverts an Apply or Quarantine batch by replaying its operations_log
// in reverse seq_no order. Before reverting each file, it verifies dst_path exists,
// matches expected_xxhash, and src_path is unoccupied—safely skipping and reporting
// any files modified, moved, or deleted externally.
func UndoBatch(
	ctx context.Context,
	r *repo.Repo,
	batchID string,
	progressFn func(ExecProgress),
) (UndoSummary, error) {
	batch, err := r.GetBatch(ctx, batchID)
	if err != nil {
		return UndoSummary{}, fmt.Errorf("fsops: lookup batch %q: %w", batchID, err)
	}
	if batch.BatchType == db.BatchTypePurge {
		return UndoSummary{}, fmt.Errorf("fsops: purge batch %q cannot be undone", batchID)
	}
	if batch.Status == db.BatchStatusUndone {
		return UndoSummary{}, fmt.Errorf("fsops: batch %q is already undone", batchID)
	}
	if batch.SucceededOps == 0 || batch.UndoableOps == 0 {
		return UndoSummary{}, fmt.Errorf("fsops: batch %q has no applied operations left to undo", batchID)
	}
	batches, err := r.ListBatches(ctx, batch.WorkspaceID)
	if err != nil {
		return UndoSummary{}, fmt.Errorf("fsops: list batches for undo order: %w", err)
	}
	for _, newer := range batches {
		if newer.BatchType == db.BatchTypePurge || newer.SucceededOps == 0 || newer.UndoableOps == 0 || newer.Status == db.BatchStatusUndone {
			continue
		}
		if newer.ID != batchID {
			return UndoSummary{}, fmt.Errorf("fsops: batch %q cannot be undone out of order; undo newest active batch %q first", batchID, newer.ID)
		}
		break
	}

	ops, err := r.ListBatchOperations(ctx, batchID, true) // Reverse seq_no order
	if err != nil {
		return UndoSummary{}, fmt.Errorf("fsops: list operations for undo: %w", err)
	}
	preflightIssues := preflightUndoOperations(ops)

	summary := UndoSummary{
		BatchID:   batchID,
		BatchType: batch.BatchType,
	}
	now := time.Now().UTC()

	// Stage any OpMove/OpQuarantineDup targets that overlap another operation's
	// SrcPath in the same batch (swaps/cycles or Windows case-only renames).
	srcKeysInBatch := make(map[string]struct{}, len(ops))
	for _, op := range ops {
		if op.Status == db.OpStatusApplied && (op.OpType == db.OpMove || op.OpType == db.OpQuarantineDup) && op.SrcPath != "" {
			srcKeysInBatch[canonicalPathKey(op.SrcPath)] = struct{}{}
		}
	}
	blockedCycles := undoCyclesWithPreflightIssues(ops, preflightIssues)
	stagedUndoPaths := make(map[string]string)
	for _, op := range ops {
		if op.Status != db.OpStatusApplied || (op.OpType != db.OpMove && op.OpType != db.OpQuarantineDup) {
			continue
		}
		if _, unsafe := preflightIssues[op.ID]; unsafe || blockedCycles[op.ID] {
			continue
		}
		if _, overlaps := srcKeysInBatch[canonicalPathKey(op.DstPath)]; !overlaps {
			continue
		}
		if _, err := os.Stat(op.DstPath); err != nil {
			continue
		}
		if op.ExpectedXXHash != "" {
			actual, err := scanner.ComputeXXHash64(op.DstPath)
			if err != nil || actual != op.ExpectedXXHash {
				continue
			}
		}
		tmpPath := tempRenameStagePath(op.DstPath)
		if err := moveFilePreserveMtime(op.DstPath, tmpPath, op.ExpectedXXHash); err == nil {
			stagedUndoPaths[op.ID] = tmpPath
			if op.MediaID != nil && !op.IsCompanion && !op.IsOutputRelocation {
				_ = r.RelocateMovedMedia(ctx, *op.MediaID, tmpPath, false)
			}
		}
	}

	for idx, op := range ops {
		if err := ctx.Err(); err != nil {
			break
		}
		if op.Status != db.OpStatusApplied {
			continue
		}
		if op.OpType == db.OpMkdir {
			// Remove empty directories created by this batch quietly without inflating
			// file-level Undo summary counters.
			status, reason := revertSingleOp(ctx, r, op)
			_ = r.UpdateOperationStatus(ctx, op.ID, status, reason, &now)
			continue
		}

		summary.TotalOps++
		if issue, unsafe := preflightIssues[op.ID]; unsafe {
			_ = r.UpdateOperationStatus(ctx, op.ID, issue.status, issue.reason, &now)
			switch issue.status {
			case db.OpStatusSkippedMissing:
				summary.SkippedMissing++
			case db.OpStatusSkippedModified:
				summary.SkippedModified++
			case db.OpStatusFailed:
				summary.FailedOps++
			}
			summary.Items = append(summary.Items, UndoItemReport{
				OpID: op.ID, OpType: op.OpType, IsCompanion: op.IsCompanion,
				SrcPath: op.SrcPath, DstPath: op.DstPath, Status: issue.status, Reason: issue.reason,
			})
			continue
		}
		if progressFn != nil {
			progressFn(ExecProgress{
				Phase:     "undo",
				Processed: idx,
				Total:     len(ops),
				Current:   filepath.Base(op.DstPath),
			})
		}

		status, reason := revertSingleOpWithSource(ctx, r, op, stagedUndoPaths[op.ID])
		if status == db.OpStatusUndone && op.MediaID != nil && !op.IsCompanion && batch.BatchType == db.BatchTypeApply {
			if op.OpType == db.OpCopy {
				if batch.ApplyMode == string(db.ApplyModeCopy) {
					if err := r.ClearAssignmentAppliedOutputPath(ctx, *op.MediaID, op.DstPath); err != nil {
						status, reason = db.OpStatusFailed, err.Error()
					}
				}
			} else if op.OpType == db.OpMove && op.IsOutputRelocation {
				if err := r.SetAssignmentAppliedOutputPath(ctx, *op.MediaID, op.SrcPath); err != nil {
					status, reason = db.OpStatusFailed, err.Error()
				}
			}
		}
		_ = r.UpdateOperationStatus(ctx, op.ID, status, reason, &now)

		switch status {
		case db.OpStatusUndone:
			summary.UndoneOps++
		case db.OpStatusSkippedMissing:
			summary.SkippedMissing++
		case db.OpStatusSkippedModified:
			summary.SkippedModified++
		case db.OpStatusSkippedConflict:
			summary.SkippedConflict++
		case db.OpStatusFailed:
			summary.FailedOps++
		}

		summary.Items = append(summary.Items, UndoItemReport{
			OpID:        op.ID,
			OpType:      op.OpType,
			IsCompanion: op.IsCompanion,
			SrcPath:     op.SrcPath,
			DstPath:     op.DstPath,
			Status:      status,
			Reason:      reason,
		})
	}

	finalBatchStatus := db.BatchStatusUndone
	if summary.SkippedMissing > 0 || summary.SkippedModified > 0 || summary.SkippedConflict > 0 || summary.FailedOps > 0 {
		finalBatchStatus = db.BatchStatusPartial
	}
	summary.Status = finalBatchStatus

	if err := r.UpdateBatchStatus(ctx, batchID, finalBatchStatus, batch.TotalOps, summary.UndoneOps, summary.FailedOps, &now); err != nil {
		return summary, fmt.Errorf("fsops: update batch undo status: %w", err)
	}

	if progressFn != nil {
		progressFn(ExecProgress{Phase: "done", Processed: len(ops), Total: len(ops)})
	}
	return summary, nil
}

// undoCyclesWithPreflightIssues blocks staging for an entire connected move
// cycle when any member failed preflight. This keeps the cycle's paths intact.
func undoCyclesWithPreflightIssues(ops []db.OperationLog, issues map[string]undoPreflightIssue) map[string]bool {
	var moves []db.OperationLog
	for _, op := range ops {
		if op.Status == db.OpStatusApplied && (op.OpType == db.OpMove || op.OpType == db.OpQuarantineDup) {
			moves = append(moves, op)
		}
	}
	parent := make([]int, len(moves))
	for i := range parent {
		parent[i] = i
	}
	var find func(int) int
	find = func(i int) int {
		if parent[i] != i {
			parent[i] = find(parent[i])
		}
		return parent[i]
	}
	union := func(a, b int) {
		ra, rb := find(a), find(b)
		if ra != rb {
			parent[rb] = ra
		}
	}
	bySource := make(map[string]int, len(moves))
	byDestination := make(map[string]int, len(moves))
	for i, op := range moves {
		bySource[canonicalPathKey(op.SrcPath)] = i
		byDestination[canonicalPathKey(op.DstPath)] = i
	}
	for i, op := range moves {
		if j, ok := bySource[canonicalPathKey(op.DstPath)]; ok {
			union(i, j)
		}
		if j, ok := byDestination[canonicalPathKey(op.SrcPath)]; ok {
			union(i, j)
		}
	}
	blockedRoots := make(map[int]bool)
	for i, op := range moves {
		if _, bad := issues[op.ID]; bad {
			blockedRoots[find(i)] = true
		}
	}
	blocked := make(map[string]bool)
	for i, op := range moves {
		if blockedRoots[find(i)] {
			blocked[op.ID] = true
		}
	}
	return blocked
}

// preflightUndoOperations validates every currently terminal file target before
// undo starts moving anything. Intermediate destinations consumed by a later
// operation in the same batch are validated through that later operation instead.
type undoPreflightIssue struct {
	status db.OpStatus
	reason string
}

func preflightUndoOperations(ops []db.OperationLog) map[string]undoPreflightIssue {
	newerSources := make(map[string]int, len(ops))
	for _, op := range ops {
		if op.Status == db.OpStatusApplied && op.SrcPath != "" {
			key := canonicalPathKey(op.SrcPath)
			if op.SeqNo > newerSources[key] {
				newerSources[key] = op.SeqNo
			}
		}
	}
	issues := make(map[string]undoPreflightIssue)
	for _, op := range ops {
		if op.Status != db.OpStatusApplied || op.OpType == db.OpMkdir || op.OpType == db.OpPurge {
			continue
		}
		if newerSources[canonicalPathKey(op.DstPath)] > op.SeqNo {
			continue
		}
		if _, err := os.Stat(op.DstPath); err != nil {
			if os.IsNotExist(err) {
				issues[op.ID] = undoPreflightIssue{status: db.OpStatusSkippedMissing, reason: "file missing from destination (moved or deleted externally)"}
			} else {
				issues[op.ID] = undoPreflightIssue{status: db.OpStatusFailed, reason: fmt.Sprintf("cannot access destination: %v", err)}
			}
			continue
		}
		if op.ExpectedXXHash != "" {
			actual, err := scanner.ComputeXXHash64(op.DstPath)
			if err != nil || actual != op.ExpectedXXHash {
				issues[op.ID] = undoPreflightIssue{status: db.OpStatusSkippedModified, reason: "file hash changed externally since Apply"}
			}
		}
	}
	return issues
}

func revertSingleOp(ctx context.Context, r *repo.Repo, op db.OperationLog) (db.OpStatus, string) {
	return revertSingleOpWithSource(ctx, r, op, "")
}

func revertSingleOpWithSource(ctx context.Context, r *repo.Repo, op db.OperationLog, stagedDst string) (db.OpStatus, string) {
	switch op.OpType {
	case db.OpMkdir:
		err := os.Remove(op.DstPath)
		if err == nil || os.IsNotExist(err) {
			return db.OpStatusUndone, ""
		}
		// Keep directory intact if user or skipped files remain inside it.
		return db.OpStatusSkippedConflict, "directory not empty"

	case db.OpCopy:
		if _, err := os.Stat(op.DstPath); os.IsNotExist(err) {
			return db.OpStatusSkippedMissing, "copied file no longer exists at destination"
		}
		if op.ExpectedXXHash != "" {
			actual, err := scanner.ComputeXXHash64(op.DstPath)
			if err != nil || actual != op.ExpectedXXHash {
				return db.OpStatusSkippedModified, "copied destination file was modified externally"
			}
		}
		if err := os.Remove(op.DstPath); err != nil {
			return db.OpStatusFailed, err.Error()
		}
		return db.OpStatusUndone, ""

	case db.OpMove, db.OpQuarantineDup:
		currentDst := op.DstPath
		if stagedDst != "" {
			currentDst = stagedDst
		}
		if _, err := os.Stat(currentDst); os.IsNotExist(err) {
			return db.OpStatusSkippedMissing, "file missing from destination (moved or deleted externally)"
		}
		if op.ExpectedXXHash != "" {
			actual, err := scanner.ComputeXXHash64(currentDst)
			if err != nil || actual != op.ExpectedXXHash {
				return db.OpStatusSkippedModified, "file hash changed externally since Apply"
			}
		}
		if _, err := os.Stat(op.SrcPath); err == nil {
			if canonicalPathKey(op.SrcPath) != canonicalPathKey(currentDst) {
				return db.OpStatusSkippedConflict, "original source path is already occupied"
			}
		}
		if err := moveFilePreserveMtime(currentDst, op.SrcPath, op.ExpectedXXHash); err != nil {
			return db.OpStatusFailed, err.Error()
		}
		if op.MediaID != nil && !op.IsCompanion {
			switch op.OpType {
			case db.OpQuarantineDup:
				_ = r.RelocateMediaWithStatus(ctx, *op.MediaID, op.SrcPath, false, db.MediaStatusActive)
			case db.OpMove:
				if !op.IsOutputRelocation {
					_ = r.RelocateMovedMedia(ctx, *op.MediaID, op.SrcPath, false)
					updateAssignmentFilename(ctx, r, *op.MediaID, filepath.Base(op.SrcPath))
				}
			}
		}
		return db.OpStatusUndone, ""

	default:
		return db.OpStatusFailed, fmt.Sprintf("unsupported undo op type %q", op.OpType)
	}
}
