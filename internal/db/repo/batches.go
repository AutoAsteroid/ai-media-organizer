package repo

import (
	"context"
	"database/sql"
	"fmt"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

// CreateBatch records a new Apply, Quarantine, or Purge execution batch.
func (r *Repo) CreateBatch(ctx context.Context, b db.ApplyBatch) (db.ApplyBatch, error) {
	if b.ID == "" {
		b.ID = db.NewID()
	}
	if b.Status == "" {
		b.Status = db.BatchStatusInProgress
	}
	if b.CreatedAt.IsZero() {
		b.CreatedAt = time.Now().UTC()
	}

	_, err := r.sql.ExecContext(ctx, `
		INSERT INTO apply_batches (
			id, workspace_id, batch_type, apply_mode, operation_label, status,
			total_ops, succeeded_ops, failed_ops, created_at, undone_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		b.ID, b.WorkspaceID, string(b.BatchType), b.ApplyMode, b.OperationLabel, string(b.Status),
		b.TotalOps, b.SucceededOps, b.FailedOps, formatTime(b.CreatedAt), formatTimePtr(b.UndoneAt),
	)
	if err != nil {
		return db.ApplyBatch{}, fmt.Errorf("repo: insert apply_batch: %w", err)
	}
	return b, nil
}

// GetBatch fetches a single apply batch by ID, including its top distinct error summaries.
func (r *Repo) GetBatch(ctx context.Context, batchID string) (db.ApplyBatch, error) {
	row := r.sql.QueryRowContext(ctx, `
		SELECT id, workspace_id, batch_type, apply_mode, operation_label, status,
		       total_ops, succeeded_ops, failed_ops, created_at, undone_at,
		       (SELECT COUNT(*) FROM operations_log o WHERE o.batch_id = apply_batches.id
		        AND o.status = 'applied' AND o.op_type NOT IN ('purge', 'mkdir'))
		FROM apply_batches WHERE id = ?`, batchID)
	b, err := scanBatch(row)
	if err != nil {
		return db.ApplyBatch{}, err
	}
	errsByBatch, err := r.listTopErrors(ctx, "batch_id", batchID)
	if err != nil {
		return db.ApplyBatch{}, err
	}
	b.TopErrors = errsByBatch[b.ID]
	return b, nil
}

// ListBatches returns all batches for a workspace ordered newest first so the UI
// can display a multi-batch Undo stack alongside top distinct operation errors.
func (r *Repo) ListBatches(ctx context.Context, workspaceID string) ([]db.ApplyBatch, error) {
	rows, err := r.sql.QueryContext(ctx, `
		SELECT id, workspace_id, batch_type, apply_mode, operation_label, status,
		       total_ops, succeeded_ops, failed_ops, created_at, undone_at,
		       (SELECT COUNT(*) FROM operations_log o WHERE o.batch_id = apply_batches.id
	        AND o.status = 'applied' AND o.op_type NOT IN ('purge', 'mkdir'))
		FROM apply_batches
		WHERE workspace_id = ?
		ORDER BY created_at DESC, id DESC`, workspaceID)
	if err != nil {
		return nil, fmt.Errorf("repo: list apply_batches: %w", err)
	}
	defer rows.Close()

	var out []db.ApplyBatch
	for rows.Next() {
		b, err := scanBatch(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, b)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	errsByBatch, err := r.listTopErrors(ctx, "workspace_id", workspaceID)
	if err != nil {
		return nil, err
	}
	for i := range out {
		out[i].TopErrors = errsByBatch[out[i].ID]
	}
	return out, nil
}

// PruneBatches retains the newest limit batches in a workspace. operations_log
// rows are removed through the apply_batches foreign-key cascade.
func (r *Repo) PruneBatches(ctx context.Context, workspaceID string, limit int) error {
	if limit < 0 {
		return fmt.Errorf("repo: invalid batch retention limit %d", limit)
	}
	_, err := r.sql.ExecContext(ctx, `
		DELETE FROM apply_batches
		WHERE workspace_id = ? AND id NOT IN (
			SELECT id FROM apply_batches
			WHERE workspace_id = ?
			ORDER BY created_at DESC, id DESC
			LIMIT ?
		)`, workspaceID, workspaceID, limit)
	if err != nil {
		return fmt.Errorf("repo: prune apply_batches: %w", err)
	}
	return nil
}

const maxTopBatchErrors = 5

func (r *Repo) listTopErrors(ctx context.Context, filterCol, filterVal string) (map[string][]db.BatchErrorSummary, error) {
	rows, err := r.sql.QueryContext(ctx, fmt.Sprintf(`
		SELECT batch_id, error_message, COUNT(*) AS cnt
		FROM operations_log
		WHERE %s = ?
		  AND status IN ('failed', 'skipped_missing', 'skipped_modified', 'skipped_conflict')
		  AND error_message IS NOT NULL
		  AND error_message != ''
		GROUP BY batch_id, error_message
		ORDER BY cnt DESC, error_message ASC`, filterCol), filterVal)
	if err != nil {
		return nil, fmt.Errorf("repo: summarize batch errors: %w", err)
	}
	defer rows.Close()

	out := make(map[string][]db.BatchErrorSummary)
	for rows.Next() {
		var batchID, msg string
		var cnt int
		if err := rows.Scan(&batchID, &msg, &cnt); err != nil {
			return nil, err
		}
		if len(out[batchID]) < maxTopBatchErrors {
			out[batchID] = append(out[batchID], db.BatchErrorSummary{Message: msg, Count: cnt})
		}
	}
	return out, rows.Err()
}

// UpdateBatchStatus updates batch completion counts, status, and optional undone_at timestamp.
func (r *Repo) UpdateBatchStatus(
	ctx context.Context,
	batchID string,
	status db.BatchStatus,
	totalOps, succeededOps, failedOps int,
	undoneAt *time.Time,
) error {
	res, err := r.sql.ExecContext(ctx, `
		UPDATE apply_batches SET
			status = ?, total_ops = ?, succeeded_ops = ?, failed_ops = ?, undone_at = ?
		WHERE id = ?`,
		string(status), totalOps, succeededOps, failedOps, formatTimePtr(undoneAt), batchID,
	)
	if err != nil {
		return fmt.Errorf("repo: update apply_batch: %w", err)
	}
	return requireOneRow(res)
}

// AppendOperations journals filesystem operations (including companion .xmp/.aae
// sidecars) inside a single transaction.
func (r *Repo) AppendOperations(ctx context.Context, ops []db.OperationLog) error {
	if len(ops) == 0 {
		return nil
	}
	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		stmt, err := tx.PrepareContext(ctx, `
			INSERT INTO operations_log (
				id, batch_id, workspace_id, media_id, seq_no, op_type, is_companion, is_output_relocation,
				src_path, dst_path, expected_xxhash, collided_from_path,
				status, error_message, created_at, undone_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`)
		if err != nil {
			return fmt.Errorf("repo: prepare insert operations_log: %w", err)
		}
		defer stmt.Close()

		now := time.Now().UTC()
		for _, op := range ops {
			if op.ID == "" {
				op.ID = db.NewID()
			}
			if op.Status == "" {
				op.Status = db.OpStatusApplied
			}
			if op.CreatedAt.IsZero() {
				op.CreatedAt = now
			}
			if _, err := stmt.ExecContext(ctx,
				op.ID, op.BatchID, op.WorkspaceID, nullStringFromPtr(op.MediaID),
				op.SeqNo, string(op.OpType), boolToInt(op.IsCompanion), boolToInt(op.IsOutputRelocation),
				op.SrcPath, op.DstPath, nullStringFromStr(op.ExpectedXXHash),
				nullStringFromStr(op.CollidedFromPath), string(op.Status),
				nullStringFromStr(op.ErrorMessage), formatTime(op.CreatedAt), formatTimePtr(op.UndoneAt),
			); err != nil {
				return fmt.Errorf("repo: insert operation log seq %d: %w", op.SeqNo, err)
			}
		}
		return nil
	})
}

// ListBatchOperations returns all logged operations for a batch ordered by seq_no.
// Pass reverse=true when executing Undo so file moves revert before directory cleanups.
func (r *Repo) ListBatchOperations(ctx context.Context, batchID string, reverse bool) ([]db.OperationLog, error) {
	order := "ASC"
	if reverse {
		order = "DESC"
	}
	rows, err := r.sql.QueryContext(ctx, fmt.Sprintf(`
		SELECT id, batch_id, workspace_id, media_id, seq_no, op_type, is_companion, is_output_relocation,
		       src_path, dst_path, expected_xxhash, collided_from_path,
		       status, error_message, created_at, undone_at
		FROM operations_log
		WHERE batch_id = ?
		ORDER BY seq_no %s`, order), batchID)
	if err != nil {
		return nil, fmt.Errorf("repo: list batch operations: %w", err)
	}
	defer rows.Close()

	var out []db.OperationLog
	for rows.Next() {
		op, err := scanOperationLog(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, op)
	}
	return out, rows.Err()
}

// UpdateOperationStatus updates an individual operation's status after Undo or failure.
func (r *Repo) UpdateOperationStatus(
	ctx context.Context,
	opID string,
	status db.OpStatus,
	errorMsg string,
	undoneAt *time.Time,
) error {
	res, err := r.sql.ExecContext(ctx, `
		UPDATE operations_log SET status = ?, error_message = ?, undone_at = ? WHERE id = ?`,
		string(status), nullStringFromStr(errorMsg), formatTimePtr(undoneAt), opID,
	)
	if err != nil {
		return fmt.Errorf("repo: update operation status: %w", err)
	}
	return requireOneRow(res)
}

func scanBatch(r rowScanner) (db.ApplyBatch, error) {
	var b db.ApplyBatch
	var batchType, status, createdStr string
	var undoneAt sql.NullString

	err := r.Scan(
		&b.ID, &b.WorkspaceID, &batchType, &b.ApplyMode, &b.OperationLabel, &status,
		&b.TotalOps, &b.SucceededOps, &b.FailedOps, &createdStr, &undoneAt, &b.UndoableOps,
	)
	if err != nil {
		return db.ApplyBatch{}, mapErrNotFound(err)
	}
	b.BatchType = db.BatchType(batchType)
	b.Status = db.BatchStatus(status)
	if b.CreatedAt, err = parseTime(createdStr); err != nil {
		return db.ApplyBatch{}, fmt.Errorf("repo: parse batch created_at: %w", err)
	}
	if b.UndoneAt, err = parseTimePtr(undoneAt); err != nil {
		return db.ApplyBatch{}, fmt.Errorf("repo: parse batch undone_at: %w", err)
	}
	return b, nil
}

func scanOperationLog(r rowScanner) (db.OperationLog, error) {
	var op db.OperationLog
	var mediaID, expHash, collidedFrom, errMsg, undoneAt sql.NullString
	var opType, status, createdStr string
	var isComp, isOutputRelocation int

	err := r.Scan(
		&op.ID, &op.BatchID, &op.WorkspaceID, &mediaID, &op.SeqNo, &opType, &isComp, &isOutputRelocation,
		&op.SrcPath, &op.DstPath, &expHash, &collidedFrom,
		&status, &errMsg, &createdStr, &undoneAt,
	)
	if err != nil {
		return db.OperationLog{}, mapErrNotFound(err)
	}
	if mediaID.Valid {
		m := mediaID.String
		op.MediaID = &m
	}
	op.OpType = db.OpType(opType)
	op.IsCompanion = isComp != 0
	op.IsOutputRelocation = isOutputRelocation != 0
	op.ExpectedXXHash = expHash.String
	op.CollidedFromPath = collidedFrom.String
	op.Status = db.OpStatus(status)
	op.ErrorMessage = errMsg.String

	if op.CreatedAt, err = parseTime(createdStr); err != nil {
		return db.OperationLog{}, fmt.Errorf("repo: parse operation created_at: %w", err)
	}
	if op.UndoneAt, err = parseTimePtr(undoneAt); err != nil {
		return db.OperationLog{}, fmt.Errorf("repo: parse operation undone_at: %w", err)
	}
	return op, nil
}
