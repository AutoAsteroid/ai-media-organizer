package fsops

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"sort"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
	"github.com/AutoAsteroid/ai-media-organizer/internal/scanner"
)

// ExecProgress reports real-time Apply, Quarantine, or Undo progress to UI listeners.
type ExecProgress struct {
	Phase     string `json:"phase"`
	Processed int    `json:"processed"`
	Total     int    `json:"total"`
	Current   string `json:"current"`
}

// OpError records a single non-fatal file operation failure inside a batch.
type OpError struct {
	Path  string `json:"path"`
	Error string `json:"error"`
}

// BatchResult summarizes a completed Apply or Quarantine execution.
type BatchResult struct {
	Batch            db.ApplyBatch `json:"batch"`
	Succeeded        int           `json:"succeeded"`
	PrimarySucceeded int           `json:"primary_succeeded"`
	SidecarSucceeded int           `json:"sidecar_succeeded"`
	Failed           int           `json:"failed"`
	Errors           []OpError     `json:"errors,omitempty"`
}

// PurgeResult summarizes a permanent quarantine purge batch.
type PurgeResult struct {
	Batch       db.ApplyBatch `json:"batch"`
	PurgedFiles int           `json:"purged_files"`
	FreedBytes  int64         `json:"freed_bytes"`
	Failed      int           `json:"failed"`
	Errors      []OpError     `json:"errors,omitempty"`
}

// ExecuteApply executes a DryRunPlan (Move or Copy), co-moves/copies companion
// sidecars (.xmp/.aae), preserves original modification times, and journals every
// step in apply_batches and operations_log.
func ExecuteApply(
	ctx context.Context,
	r *repo.Repo,
	plan DryRunPlan,
	progressFn func(ExecProgress),
) (BatchResult, error) {
	batchApplyMode := string(plan.Mode)
	hasOutputRelocation := false
	for _, op := range plan.Operations {
		if op.IsOutputRelocation {
			hasOutputRelocation = true
			break
		}
	}
	if plan.MoveCount > 0 && plan.CopyCount == 0 && !hasOutputRelocation {
		batchApplyMode = string(db.ApplyModeMove)
	} else if batchApplyMode == "" {
		batchApplyMode = string(db.ApplyModeCopy)
	}
	operationLabel := ""
	if plan.RenameCount > 0 {
		operationLabel = "rename"
		if plan.RenameCount < plan.TotalFiles {
			operationLabel = "apply + rename"
		}
	}
	return executePlannedOps(ctx, r, plan.WorkspaceID, db.BatchTypeApply, batchApplyMode, operationLabel, plan.Operations, progressFn)
}

// ExecuteQuarantine moves duplicate media items and their companion sidecars into
// <destination>/Quarantined/ as an undoable batch and updates media status to 'quarantined'.
func ExecuteQuarantine(
	ctx context.Context,
	r *repo.Repo,
	plan QuarantinePlan,
	progressFn func(ExecProgress),
) (BatchResult, error) {
	return executePlannedOps(ctx, r, plan.WorkspaceID, db.BatchTypeQuarantine, "quarantine", "", plan.Operations, progressFn)
}

func executePlannedOps(
	ctx context.Context,
	r *repo.Repo,
	workspaceID string,
	batchType db.BatchType,
	applyMode string,
	operationLabel string,
	ops []PlannedOp,
	progressFn func(ExecProgress),
) (BatchResult, error) {
	// The preview can become stale while the user reviews it. Re-resolve every
	// destination in source-path order immediately before execution so new files
	// cannot be overwritten and the executed names remain deterministic.
	sort.SliceStable(ops, func(i, j int) bool {
		sourceI, sourceJ := ops[i].sortSourcePath, ops[j].sortSourcePath
		if sourceI == "" {
			sourceI = ops[i].SrcPath
		}
		if sourceJ == "" {
			sourceJ = ops[j].SrcPath
		}
		return sourceI < sourceJ
	})
	applySources := make(map[string]struct{}, len(ops)*2)
	for _, op := range ops {
		if op.OpType == db.OpCopy {
			continue
		}
		applySources[canonicalPathKey(op.SrcPath)] = struct{}{}
		for _, companion := range op.Companions {
			applySources[canonicalPathKey(companion.SrcPath)] = struct{}{}
		}
	}
	reserved := make(map[string]struct{}, len(ops)*2)
	companions := newCompanionIndex()
	for i := range ops {
		op := &ops[i]
		previousDst := op.DstPath
		rawDst := op.DstPath
		if op.CollidedFromPath != "" {
			rawDst = op.CollidedFromPath
		}
		resolved, collided := resolveApplyPath(rawDst, reserved, applySources)
		op.DstPath = resolved
		if collided && op.CollidedFromPath == "" {
			op.CollidedFromPath = rawDst
		} else if !collided {
			op.CollidedFromPath = ""
		}
		sourceCompanions := companions.FindCompanions(op.SrcPath, nil)
		for j := range op.Companions {
			comp := &op.Companions[j]
			rawComp := comp.DstPath
			for _, sourceComp := range sourceCompanions {
				if canonicalPathKey(sourceComp.SrcPath) == canonicalPathKey(comp.SrcPath) {
					rawComp = companionDstPath(resolved, sourceComp)
					break
				}
			}
			if comp.CollidedFromPath != "" {
				// A planned collision path is based on the preview's parent name;
				// derive its matching name from the final primary destination.
				if previousDst == resolved {
					rawComp = comp.CollidedFromPath
				}
			}
			resolvedComp, compCollided := resolveApplyPath(rawComp, reserved, applySources)
			comp.DstPath = resolvedComp
			if compCollided {
				comp.CollidedFromPath = rawComp
			} else if !compCollided {
				comp.CollidedFromPath = ""
			}
		}
	}
	batch, err := r.CreateBatch(ctx, db.ApplyBatch{
		WorkspaceID:    workspaceID,
		BatchType:      batchType,
		ApplyMode:      applyMode,
		OperationLabel: operationLabel,
		Status:         db.BatchStatusInProgress,
		TotalOps:       len(ops),
	})
	if err != nil {
		return BatchResult{}, fmt.Errorf("fsops: create batch: %w", err)
	}

	res := BatchResult{Batch: batch}
	var logs []db.OperationLog
	createdDirs := make(map[string]struct{})
	seq := 0
	now := time.Now().UTC()

	defaultFileOpType := db.OpMove
	if batchType == db.BatchTypeQuarantine {
		defaultFileOpType = db.OpQuarantineDup
	} else if applyMode == string(db.ApplyModeCopy) {
		defaultFileOpType = db.OpCopy
	}

	// Stage move sources whose paths are also targets in this batch. This makes
	// filename swaps and case-only renames safe while the journal continues to
	// record the original source and final destination paths.
	targets := make(map[string]struct{}, len(ops)*2)
	for _, op := range ops {
		if op.OpType != db.OpCopy {
			targets[canonicalPathKey(op.DstPath)] = struct{}{}
			for _, companion := range op.Companions {
				targets[canonicalPathKey(companion.DstPath)] = struct{}{}
			}
		}
	}
	stagedSources := make(map[string]string)
	stagedMediaIDs := make(map[string]string)
	stageSources := func(srcPath, expectedHash, mediaID string, relocateMedia bool) error {
		if _, ok := targets[canonicalPathKey(srcPath)]; !ok {
			return nil
		}
		if _, ok := stagedSources[srcPath]; ok {
			return nil
		}
		tmpPath := tempRenameStagePath(srcPath)
		if err := moveFilePreserveMtime(srcPath, tmpPath, expectedHash); err != nil {
			return err
		}
		stagedSources[srcPath] = tmpPath
		if mediaID != "" && relocateMedia {
			stagedMediaIDs[srcPath] = mediaID
			if err := r.RelocateMovedMedia(ctx, mediaID, tmpPath, false); err != nil {
				_ = moveFilePreserveMtime(tmpPath, srcPath, expectedHash)
				delete(stagedSources, srcPath)
				delete(stagedMediaIDs, srcPath)
				return err
			}
		}
		return nil
	}
	restoreStagedSources := func() {
		for original, temp := range stagedSources {
			if _, statErr := os.Stat(temp); statErr != nil {
				continue
			}
			if _, originalErr := os.Stat(original); !os.IsNotExist(originalErr) {
				continue
			}
			if err := moveFilePreserveMtime(temp, original, ""); err == nil {
				if mediaID := stagedMediaIDs[original]; mediaID != "" {
					_ = r.RelocateMovedMedia(ctx, mediaID, original, false)
				}
			}
		}
	}
	for _, op := range ops {
		if op.OpType == db.OpCopy {
			continue
		}
		if err := stageSources(op.SrcPath, op.ExpectedXXHash, op.MediaID, !op.IsOutputRelocation); err != nil {
			restoreStagedSources()
			res.Failed++
			res.Errors = append(res.Errors, OpError{Path: op.SrcPath, Error: err.Error()})
			_ = r.UpdateBatchStatus(ctx, batch.ID, db.BatchStatusPartial, 1, 0, 1, nil)
			return BatchResult{}, fmt.Errorf("fsops: stage source for apply: %w", err)
		}
		for _, companion := range op.Companions {
			if err := stageSources(companion.SrcPath, "", "", false); err != nil {
				restoreStagedSources()
				res.Failed++
				res.Errors = append(res.Errors, OpError{Path: companion.SrcPath, Error: err.Error()})
				_ = r.UpdateBatchStatus(ctx, batch.ID, db.BatchStatusPartial, 1, 0, 1, nil)
				return BatchResult{}, fmt.Errorf("fsops: stage companion for apply: %w", err)
			}
		}
	}

	for idx, op := range ops {
		if err := ctx.Err(); err != nil {
			break
		}
		fileOpType := defaultFileOpType
		if batchType == db.BatchTypeApply && op.OpType != "" {
			fileOpType = op.OpType
		}
		if progressFn != nil {
			progressFn(ExecProgress{
				Phase:     string(batchType),
				Processed: idx,
				Total:     len(ops),
				Current:   filepath.Base(op.SrcPath),
			})
		}

		if err := ensureDirsLogged(filepath.Dir(op.DstPath), batch.ID, workspaceID, &seq, createdDirs, &logs, now); err != nil {
			res.Failed++
			res.Errors = append(res.Errors, OpError{Path: op.SrcPath, Error: err.Error()})
			continue
		}

		actualSrc := op.SrcPath
		if staged, ok := stagedSources[op.SrcPath]; ok {
			actualSrc = staged
		}
		hash, opErr := applySingleFile(fileOpType, actualSrc, op.DstPath, op.ExpectedXXHash)
		seq++
		mid := op.MediaID
		logEntry := db.OperationLog{
			ID:                 db.NewID(),
			BatchID:            batch.ID,
			WorkspaceID:        workspaceID,
			MediaID:            &mid,
			SeqNo:              seq,
			OpType:             fileOpType,
			IsCompanion:        false,
			IsOutputRelocation: op.IsOutputRelocation,
			SrcPath:            op.SrcPath,
			DstPath:            op.DstPath,
			ExpectedXXHash:     hash,
			CollidedFromPath:   op.CollidedFromPath,
			CreatedAt:          now,
		}
		if opErr != nil {
			logEntry.Status = db.OpStatusFailed
			logEntry.ErrorMessage = opErr.Error()
			logs = append(logs, logEntry)
			res.Failed++
			res.Errors = append(res.Errors, OpError{Path: op.SrcPath, Error: opErr.Error()})
			continue
		}
		logEntry.Status = db.OpStatusApplied
		logs = append(logs, logEntry)
		res.Succeeded++
		res.PrimarySucceeded++
		delete(stagedSources, op.SrcPath)
		delete(stagedMediaIDs, op.SrcPath)

		if batchType == db.BatchTypeQuarantine {
			_ = r.RelocateMediaWithStatus(ctx, op.MediaID, op.DstPath, false, db.MediaStatusQuarantined)
		} else if batchType == db.BatchTypeApply && fileOpType == db.OpMove && !op.IsOutputRelocation {
			// Update moved item's path and mark it as destination-existing so it
			// leaves the pending Apply queue while staying indexed for dedup & Undo.
			_ = r.RelocateMovedMedia(ctx, op.MediaID, op.DstPath, true)
			if op.IsRename {
				_ = r.SetMediaTargetFilename(ctx, op.MediaID, filepath.Base(op.DstPath))
				updateAssignmentFilename(ctx, r, op.MediaID, filepath.Base(op.DstPath))
			}
		}
		if batchType == db.BatchTypeApply && !logEntry.IsCompanion {
			if fileOpType == db.OpCopy || op.IsOutputRelocation {
				if err := r.SetAssignmentAppliedOutputPath(ctx, op.MediaID, op.DstPath); err != nil {
					res.Errors = append(res.Errors, OpError{Path: op.DstPath, Error: err.Error()})
					res.Failed++
				}
			}
		}

		// Move or copy companion sidecar files (.xmp, .aae) right after their parent.
		for _, comp := range op.Companions {
			if err := ensureDirsLogged(filepath.Dir(comp.DstPath), batch.ID, workspaceID, &seq, createdDirs, &logs, now); err != nil {
				res.Failed++
				res.Errors = append(res.Errors, OpError{Path: comp.SrcPath, Error: err.Error()})
				continue
			}
			compSrc := comp.SrcPath
			if staged, ok := stagedSources[comp.SrcPath]; ok {
				compSrc = staged
			}
			compHash, compErr := applySingleFile(fileOpType, compSrc, comp.DstPath, "")
			seq++
			compLog := db.OperationLog{
				ID:               db.NewID(),
				BatchID:          batch.ID,
				WorkspaceID:      workspaceID,
				MediaID:          &mid,
				SeqNo:            seq,
				OpType:           fileOpType,
				IsCompanion:      true,
				SrcPath:          comp.SrcPath,
				DstPath:          comp.DstPath,
				ExpectedXXHash:   compHash,
				CollidedFromPath: comp.CollidedFromPath,
				CreatedAt:        now,
			}
			if compErr != nil {
				compLog.Status = db.OpStatusFailed
				compLog.ErrorMessage = compErr.Error()
				res.Failed++
				res.Errors = append(res.Errors, OpError{Path: comp.SrcPath, Error: compErr.Error()})
			} else {
				compLog.Status = db.OpStatusApplied
				res.Succeeded++
				res.SidecarSucceeded++
				delete(stagedSources, comp.SrcPath)
				delete(stagedMediaIDs, comp.SrcPath)
			}
			logs = append(logs, compLog)
		}
	}
	// If Apply was cancelled, put any sources that were staged but not consumed
	// back in place. Successful operations have removed their temporary entries.
	restoreStagedSources()

	if err := r.AppendOperations(ctx, logs); err != nil {
		return res, fmt.Errorf("fsops: persist operations_log: %w", err)
	}

	finalStatus := db.BatchStatusApplied
	if res.Failed > 0 {
		finalStatus = db.BatchStatusPartial
	}
	totalLogged := res.Succeeded + res.Failed
	if err := r.UpdateBatchStatus(ctx, batch.ID, finalStatus, totalLogged, res.Succeeded, res.Failed, nil); err != nil {
		return res, fmt.Errorf("fsops: update batch status: %w", err)
	}
	if err := r.PruneBatches(ctx, batch.WorkspaceID, 10); err != nil {
		return res, err
	}
	batch.Status = finalStatus
	batch.TotalOps = totalLogged
	batch.SucceededOps = res.Succeeded
	batch.FailedOps = res.Failed
	batch.TopErrors = summarizeTopErrors(logs, 5)
	res.Batch = batch

	if progressFn != nil {
		progressFn(ExecProgress{Phase: "done", Processed: len(ops), Total: len(ops)})
	}
	return res, nil
}

func summarizeTopErrors(logs []db.OperationLog, limit int) []db.BatchErrorSummary {
	counts := make(map[string]int)
	for _, l := range logs {
		if l.ErrorMessage == "" {
			continue
		}
		counts[l.ErrorMessage]++
	}
	if len(counts) == 0 {
		return nil
	}
	out := make([]db.BatchErrorSummary, 0, len(counts))
	for msg, cnt := range counts {
		out = append(out, db.BatchErrorSummary{Message: msg, Count: cnt})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Count != out[j].Count {
			return out[i].Count > out[j].Count
		}
		return out[i].Message < out[j].Message
	})
	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}
	return out
}

// PurgeQuarantine permanently deletes files previously moved into Quarantined/
// across active quarantine batches. Requires confirmed=true as an explicit safety guard.
func PurgeQuarantine(
	ctx context.Context,
	r *repo.Repo,
	ws db.Workspace,
	confirmed bool,
) (PurgeResult, error) {
	if !confirmed {
		return PurgeResult{}, errors.New("fsops: explicit user confirmation is required to purge quarantine")
	}

	batches, err := r.ListBatches(ctx, ws.ID)
	if err != nil {
		return PurgeResult{}, fmt.Errorf("fsops: list batches: %w", err)
	}

	type target struct {
		op db.OperationLog
	}
	var targets []target
	for _, b := range batches {
		if b.BatchType != db.BatchTypeQuarantine {
			continue
		}
		if b.Status != db.BatchStatusApplied && b.Status != db.BatchStatusPartial {
			continue
		}
		ops, err := r.ListBatchOperations(ctx, b.ID, false)
		if err != nil {
			return PurgeResult{}, fmt.Errorf("fsops: list quarantine ops: %w", err)
		}
		for _, op := range ops {
			if op.OpType == db.OpQuarantineDup && op.Status == db.OpStatusApplied {
				targets = append(targets, target{op: op})
			}
		}
	}

	purgeBatch, err := r.CreateBatch(ctx, db.ApplyBatch{
		WorkspaceID: ws.ID,
		BatchType:   db.BatchTypePurge,
		ApplyMode:   "purge",
		Status:      db.BatchStatusInProgress,
		TotalOps:    len(targets),
	})
	if err != nil {
		return PurgeResult{}, fmt.Errorf("fsops: create purge batch: %w", err)
	}

	res := PurgeResult{Batch: purgeBatch}
	var logs []db.OperationLog
	now := time.Now().UTC()
	dirsToClean := make(map[string]struct{})
	seq := 0

	for _, t := range targets {
		if err := ctx.Err(); err != nil {
			break
		}
		info, statErr := os.Stat(t.op.DstPath)
		if os.IsNotExist(statErr) {
			// File was already purged or removed from quarantine earlier.
			if t.op.MediaID != nil && !t.op.IsCompanion {
				_ = r.UpdateMediaStatus(ctx, *t.op.MediaID, db.MediaStatusPurged)
			}
			continue
		}
		var fileSize int64
		if statErr == nil {
			fileSize = info.Size()
		}

		rmErr := os.Remove(t.op.DstPath)
		dirsToClean[filepath.Dir(t.op.DstPath)] = struct{}{}
		seq++

		logEntry := db.OperationLog{
			ID:             db.NewID(),
			BatchID:        purgeBatch.ID,
			WorkspaceID:    ws.ID,
			MediaID:        t.op.MediaID,
			SeqNo:          seq,
			OpType:         db.OpPurge,
			IsCompanion:    t.op.IsCompanion,
			SrcPath:        t.op.DstPath,
			DstPath:        "",
			ExpectedXXHash: t.op.ExpectedXXHash,
			CreatedAt:      now,
		}
		if rmErr != nil {
			logEntry.Status = db.OpStatusFailed
			logEntry.ErrorMessage = rmErr.Error()
			res.Failed++
			res.Errors = append(res.Errors, OpError{Path: t.op.DstPath, Error: rmErr.Error()})
		} else {
			logEntry.Status = db.OpStatusApplied
			res.PurgedFiles++
			res.FreedBytes += fileSize
			if t.op.MediaID != nil && !t.op.IsCompanion {
				_ = r.UpdateMediaStatus(ctx, *t.op.MediaID, db.MediaStatusPurged)
			}
		}
		logs = append(logs, logEntry)
	}

	// Best-effort cleanup of empty Quarantined directory if all files were purged.
	var sortedDirs []string
	for d := range dirsToClean {
		sortedDirs = append(sortedDirs, d)
	}
	sort.Slice(sortedDirs, func(i, j int) bool { return len(sortedDirs[i]) > len(sortedDirs[j]) })
	for _, d := range sortedDirs {
		_ = os.Remove(d)
	}

	if err := r.AppendOperations(ctx, logs); err != nil {
		return res, fmt.Errorf("fsops: persist purge logs: %w", err)
	}

	finalStatus := db.BatchStatusApplied
	if res.Failed > 0 {
		finalStatus = db.BatchStatusPartial
	}
	if err := r.UpdateBatchStatus(ctx, purgeBatch.ID, finalStatus, len(logs), res.PurgedFiles, res.Failed, nil); err != nil {
		return res, err
	}
	if err := r.PruneBatches(ctx, purgeBatch.WorkspaceID, 10); err != nil {
		return res, err
	}
	purgeBatch.Status = finalStatus
	purgeBatch.TotalOps = len(logs)
	purgeBatch.SucceededOps = res.PurgedFiles
	purgeBatch.FailedOps = res.Failed
	res.Batch = purgeBatch
	return res, nil
}

func applySingleFile(opType db.OpType, srcPath, dstPath, expectedHash string) (string, error) {
	if expectedHash == "" {
		h, err := scanner.ComputeXXHash64(srcPath)
		if err != nil {
			return "", err
		}
		expectedHash = h
	}

	switch opType {
	case db.OpCopy:
		srcInfo, err := os.Stat(srcPath)
		if err != nil {
			return expectedHash, err
		}
		return expectedHash, copyFileVerifyHash(srcPath, dstPath, expectedHash, srcInfo)
	case db.OpMove, db.OpQuarantineDup:
		return expectedHash, moveFilePreserveMtime(srcPath, dstPath, expectedHash)
	default:
		return expectedHash, fmt.Errorf("fsops: unsupported file op type %q", opType)
	}
}

// moveFilePreserveMtime attempts an atomic os.Rename first and falls back to
// copy + xxHash-64 verification + mtime preservation + source removal on cross-volume moves.
func moveFilePreserveMtime(src, dst, expectedHash string) error {
	srcInfo, err := os.Stat(src)
	if err != nil {
		return err
	}
	if expectedHash == "" {
		if expectedHash, err = scanner.ComputeXXHash64(src); err != nil {
			return err
		}
	}
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}

	if err := os.Rename(src, dst); err == nil {
		_ = os.Chtimes(dst, srcInfo.ModTime(), srcInfo.ModTime())
		return nil
	}

	if err := copyFileVerifyHash(src, dst, expectedHash, srcInfo); err != nil {
		return err
	}
	if err := os.Remove(src); err != nil {
		// If source deletion fails after verified copy, avoid leaving duplicate copies
		// silently; remove dst and report error so Undo/state stays consistent.
		_ = os.Remove(dst)
		return fmt.Errorf("fsops: remove source after cross-volume copy: %w", err)
	}
	return nil
}

func copyFileVerifyHash(src, dst, expectedHash string, srcInfo os.FileInfo) error {
	if err := os.MkdirAll(filepath.Dir(dst), 0o755); err != nil {
		return err
	}
	in, err := os.Open(src)
	if err != nil {
		return err
	}
	defer in.Close()

	tmp, err := os.CreateTemp(filepath.Dir(dst), ".fsops_copy_*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()

	buf := make([]byte, 128*1024)
	if _, err := io.CopyBuffer(tmp, in, buf); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		_ = os.Remove(tmpName)
		return err
	}
	if err := tmp.Close(); err != nil {
		_ = os.Remove(tmpName)
		return err
	}

	actualHash, err := scanner.ComputeXXHash64(tmpName)
	if err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	if expectedHash != "" && actualHash != expectedHash {
		_ = os.Remove(tmpName)
		return fmt.Errorf("fsops: hash verification failed on copy %q (got %s want %s)", dst, actualHash, expectedHash)
	}

	_ = os.Chmod(tmpName, srcInfo.Mode())
	_ = os.Chtimes(tmpName, srcInfo.ModTime(), srcInfo.ModTime())
	if err := os.Rename(tmpName, dst); err != nil {
		_ = os.Remove(tmpName)
		return err
	}
	return nil
}

// ensureDirsLogged creates dir and any missing parents top-down, logging one
// OpMkdir entry per newly created directory so Undo only cleans up directories
// created by this batch.
func ensureDirsLogged(
	dir, batchID, workspaceID string,
	seq *int,
	createdDirs map[string]struct{},
	logs *[]db.OperationLog,
	now time.Time,
) error {
	var missing []string
	cur := filepath.Clean(dir)
	for {
		if _, err := os.Stat(cur); err == nil {
			break
		}
		missing = append(missing, cur)
		parent := filepath.Dir(cur)
		if parent == cur {
			break
		}
		cur = parent
	}

	// Create top-down (from highest missing ancestor to leaf dir).
	for i := len(missing) - 1; i >= 0; i-- {
		d := missing[i]
		if err := os.Mkdir(d, 0o755); err != nil && !os.IsExist(err) {
			return fmt.Errorf("fsops: mkdir %q: %w", d, err)
		}
		key := canonicalPathKey(d)
		if _, alreadyLogged := createdDirs[key]; !alreadyLogged {
			createdDirs[key] = struct{}{}
			*seq++
			*logs = append(*logs, db.OperationLog{
				ID:          db.NewID(),
				BatchID:     batchID,
				WorkspaceID: workspaceID,
				SeqNo:       *seq,
				OpType:      db.OpMkdir,
				SrcPath:     "",
				DstPath:     d,
				Status:      db.OpStatusApplied,
				CreatedAt:   now,
			})
		}
	}
	return nil
}
