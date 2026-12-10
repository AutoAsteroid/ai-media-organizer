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

	ops, err := r.ListBatchOperations(ctx, batchID, true) // Reverse seq_no order
	if err != nil {
		return UndoSummary{}, fmt.Errorf("fsops: list operations for undo: %w", err)
	}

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
	stagedUndoPaths := make(map[string]string)
	for _, op := range ops {
		if op.Status != db.OpStatusApplied || (op.OpType != db.OpMove && op.OpType != db.OpQuarantineDup) {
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
