package repo

import (
	"context"
	"database/sql"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

// UpsertMediaItems batch-inserts or updates scanned media items inside a single
// transaction. Updates omit the primary key so existing foreign-key references
// (embeddings, duplicate members, assignments) remain intact across re-scans.
func (r *Repo) UpsertMediaItems(ctx context.Context, items []db.MediaItem) error {
	if len(items) == 0 {
		return nil
	}
	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		stmt, err := tx.PrepareContext(ctx, `
			INSERT INTO media_items (
				id, workspace_id, source_path, filename, extension, media_type,
				is_destination_existing, size_bytes, width, height, duration_ms,
				xxhash64, phash64, dhash64, exif_taken_at, file_created_at,
				file_modified_at, thumb_path, status, scan_error,
				skip_on_apply, duplicate_of_media_id, duplicate_of_filename,
				duplicate_similarity_pct, duplicate_group_type, created_at, updated_at
			) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
			ON CONFLICT (workspace_id, source_path) DO UPDATE SET
				filename                = excluded.filename,
				extension               = excluded.extension,
				media_type              = excluded.media_type,
				is_destination_existing = excluded.is_destination_existing,
				size_bytes              = excluded.size_bytes,
				width                   = excluded.width,
				height                  = excluded.height,
				duration_ms             = excluded.duration_ms,
				xxhash64                = excluded.xxhash64,
				phash64                 = excluded.phash64,
				dhash64                 = excluded.dhash64,
				exif_taken_at           = excluded.exif_taken_at,
				file_created_at         = excluded.file_created_at,
				file_modified_at        = excluded.file_modified_at,
				thumb_path              = excluded.thumb_path,
				status                  = excluded.status,
				scan_error              = excluded.scan_error,
				updated_at              = excluded.updated_at`)
		if err != nil {
			return fmt.Errorf("repo: prepare upsert media_items: %w", err)
		}
		defer stmt.Close()

		now := time.Now().UTC()
		for _, it := range items {
			if it.ID == "" {
				it.ID = db.NewID()
			}
			if it.Status == "" {
				it.Status = db.MediaStatusActive
			}
			if it.CreatedAt.IsZero() {
				it.CreatedAt = now
			}
			if it.UpdatedAt.IsZero() {
				it.UpdatedAt = now
			}
			_, err := stmt.ExecContext(ctx,
				it.ID, it.WorkspaceID, it.SourcePath, it.Filename, it.Extension, string(it.MediaType),
				boolToInt(it.IsDestinationExisting), it.SizeBytes,
				nullInt64FromIntPtr(it.Width), nullInt64FromIntPtr(it.Height), nullInt64FromIntPtr(it.DurationMs),
				it.XXHash64, nullInt64FromUint64Ptr(it.PHash64), nullInt64FromUint64Ptr(it.DHash64),
				formatTimePtr(it.ExifTakenAt), formatTimePtr(it.FileCreatedAt),
				formatTime(it.FileModifiedAt), nullStringFromStr(it.ThumbPath),
				string(it.Status), nullStringFromStr(it.ScanError),
				boolToInt(it.SkipOnApply), nullStringFromPtr(it.DuplicateOfMediaID),
				it.DuplicateOfFilename, it.DuplicateSimilarityPct, it.DuplicateGroupType,
				formatTime(it.CreatedAt), formatTime(it.UpdatedAt),
			)
			if err != nil {
				return fmt.Errorf("repo: upsert media item %q: %w", it.SourcePath, err)
			}
		}
		return nil
	})
}

// GetMediaItem fetches a single media item by ID.
func (r *Repo) GetMediaItem(ctx context.Context, id string) (db.MediaItem, error) {
	row := r.sql.QueryRowContext(ctx, `
		SELECT id, workspace_id, source_path, filename, target_filename, extension, media_type,
		       is_destination_existing, size_bytes, width, height, duration_ms,
		       xxhash64, phash64, dhash64, exif_taken_at, file_created_at,
		       file_modified_at, thumb_path, status, scan_error,
		       skip_on_apply, duplicate_of_media_id, duplicate_of_filename,
		       duplicate_similarity_pct, duplicate_group_type, created_at, updated_at
		FROM media_items WHERE id = ?`, id)
	return scanMediaItem(row)
}

// ListMediaItems queries media items matching filter, ordered deterministically by source_path.
func (r *Repo) ListMediaItems(ctx context.Context, filter db.MediaFilter) ([]db.MediaItem, error) {
	var where []string
	var args []any

	if filter.WorkspaceID != "" {
		where = append(where, "workspace_id = ?")
		args = append(args, filter.WorkspaceID)
	}
	if filter.MediaType != "" {
		where = append(where, "media_type = ?")
		args = append(args, string(filter.MediaType))
	}
	if filter.Status != "" {
		where = append(where, "status = ?")
		args = append(args, string(filter.Status))
	}
	if filter.IsDestinationExisting != nil {
		where = append(where, "is_destination_existing = ?")
		args = append(args, boolToInt(*filter.IsDestinationExisting))
	}

	query := `
		SELECT id, workspace_id, source_path, filename, target_filename, extension, media_type,
		       is_destination_existing, size_bytes, width, height, duration_ms,
		       xxhash64, phash64, dhash64, exif_taken_at, file_created_at,
		       file_modified_at, thumb_path, status, scan_error,
		       skip_on_apply, duplicate_of_media_id, duplicate_of_filename,
		       duplicate_similarity_pct, duplicate_group_type, created_at, updated_at
		FROM media_items`
	if len(where) > 0 {
		query += " WHERE " + strings.Join(where, " AND ")
	}
	query += " ORDER BY source_path ASC"
	if filter.Limit > 0 {
		query += fmt.Sprintf(" LIMIT %d", filter.Limit)
		if filter.Offset > 0 {
			query += fmt.Sprintf(" OFFSET %d", filter.Offset)
		}
	}

	rows, err := r.sql.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("repo: list media items: %w", err)
	}
	defer rows.Close()

	var out []db.MediaItem
	for rows.Next() {
		it, err := scanMediaItem(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, it)
	}
	return out, rows.Err()
}

// ReplaceStagedRenames atomically replaces the workspace's virtual rename plan.
// It only updates SQLite metadata and never touches files on disk.
func (r *Repo) ReplaceStagedRenames(ctx context.Context, workspaceID string, names map[string]string) error {
	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		now := formatTime(time.Now().UTC())
		if _, err := tx.ExecContext(ctx, `UPDATE media_items SET target_filename = '', updated_at = ? WHERE workspace_id = ?`, now, workspaceID); err != nil {
			return fmt.Errorf("repo: clear staged rename plan: %w", err)
		}
		stmt, err := tx.PrepareContext(ctx, `UPDATE media_items SET target_filename = ?, updated_at = ? WHERE workspace_id = ? AND id = ? AND status = 'active'`)
		if err != nil {
			return fmt.Errorf("repo: prepare staged rename update: %w", err)
		}
		defer stmt.Close()
		for mediaID, filename := range names {
			if filename == "" || filepath.Base(filename) != filename || filename == "." || filename == ".." {
				return fmt.Errorf("repo: invalid staged filename %q", filename)
			}
			res, err := stmt.ExecContext(ctx, filename, now, workspaceID, mediaID)
			if err != nil {
				return fmt.Errorf("repo: stage rename for media %q: %w", mediaID, err)
			}
			if err := requireOneRow(res); err != nil {
				return err
			}
		}
		return nil
	})
}

// ClearStagedRenames removes the workspace's virtual rename plan without disk changes.
func (r *Repo) ClearStagedRenames(ctx context.Context, workspaceID string) error {
	_, err := r.sql.ExecContext(ctx, `UPDATE media_items SET target_filename = '', updated_at = ? WHERE workspace_id = ? AND target_filename != ''`, formatTime(time.Now().UTC()), workspaceID)
	if err != nil {
		return fmt.Errorf("repo: clear staged renames: %w", err)
	}
	return nil
}

// CountStagedRenames returns the number of active items with a virtual target filename.
func (r *Repo) CountStagedRenames(ctx context.Context, workspaceID string) (int, error) {
	var count int
	err := r.sql.QueryRowContext(ctx, `SELECT COUNT(*) FROM media_items WHERE workspace_id = ? AND status = 'active' AND target_filename != '' AND target_filename != filename`, workspaceID).Scan(&count)
	if err != nil {
		return 0, fmt.Errorf("repo: count staged renames: %w", err)
	}
	return count, nil
}

// SetMediaTargetFilename records the final applied virtual target for undo/reapply.
func (r *Repo) SetMediaTargetFilename(ctx context.Context, mediaID, filename string) error {
	res, err := r.sql.ExecContext(ctx, `UPDATE media_items SET target_filename = ?, updated_at = ? WHERE id = ?`, filename, formatTime(time.Now().UTC()), mediaID)
	if err != nil {
		return fmt.Errorf("repo: update target filename: %w", err)
	}
	return requireOneRow(res)
}

// UpdateMediaStatus updates the lifecycle status of a media item.
func (r *Repo) UpdateMediaStatus(ctx context.Context, id string, status db.MediaStatus) error {
	res, err := r.sql.ExecContext(ctx, `
		UPDATE media_items SET status = ?, updated_at = ? WHERE id = ?`,
		string(status), formatTime(time.Now().UTC()), id,
	)
	if err != nil {
		return fmt.Errorf("repo: update media status: %w", err)
	}
	return requireOneRow(res)
}

// RelocateMovedMedia updates source_path, filename, and is_destination_existing
// after a disk Move (or Undo of a Move) so moved files leave the pending Apply queue
// while remaining tracked as destination library items.
func (r *Repo) RelocateMovedMedia(ctx context.Context, mediaID, newPath string, isDestExisting bool) error {
	return r.RelocateMediaWithStatus(ctx, mediaID, newPath, isDestExisting, db.MediaStatusActive)
}

// RelocateMediaWithStatus atomically updates a media item's path, destination flag,
// and lifecycle status (e.g. moving duplicates into Duplicates/ or reverting on Undo).
func (r *Repo) RelocateMediaWithStatus(ctx context.Context, mediaID, newPath string, isDestExisting bool, status db.MediaStatus) error {
	now := formatTime(time.Now().UTC())
	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		var wsID string
		if err := tx.QueryRowContext(ctx, `SELECT workspace_id FROM media_items WHERE id = ?`, mediaID).Scan(&wsID); err != nil {
			return mapErrNotFound(err)
		}
		// Remove any stale row at the target path so the path update cannot fail
		// on UNIQUE(workspace_id, source_path).
		if _, err := tx.ExecContext(ctx, `
			DELETE FROM media_items WHERE workspace_id = ? AND source_path = ? AND id != ?`,
			wsID, newPath, mediaID,
		); err != nil {
			return fmt.Errorf("repo: clear stale media at target path: %w", err)
		}
		res, err := tx.ExecContext(ctx, `
			UPDATE media_items
			SET source_path = ?,
			    filename = ?,
			    is_destination_existing = ?,
			    status = ?,
			    skip_on_apply = CASE WHEN ? = 'quarantined' THEN 0 ELSE skip_on_apply END,
			    updated_at = ?
			WHERE id = ?`,
			newPath, filepath.Base(newPath), boolToInt(isDestExisting), string(status), string(status), now, mediaID,
		)
		if err != nil {
			return fmt.Errorf("repo: relocate media item: %w", err)
		}
		return requireOneRow(res)
	})
}

// SetMediaSkipOnApply toggles the virtual skip_on_apply flag on a media item
// and keeps non-keeper duplicate_members decisions synchronized cleanly.
func (r *Repo) SetMediaSkipOnApply(ctx context.Context, mediaID string, skip bool) error {
	now := formatTime(time.Now().UTC())
	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		res, err := tx.ExecContext(ctx,
			`UPDATE media_items SET skip_on_apply = ?, updated_at = ? WHERE id = ?`,
			boolToInt(skip), now, mediaID,
		)
		if err != nil {
			return fmt.Errorf("repo: set skip_on_apply: %w", err)
		}
		if err := requireOneRow(res); err != nil {
			return err
		}
		if skip {
			if _, err := tx.ExecContext(ctx, `
			UPDATE duplicate_members
			SET decision = ?
			WHERE media_id = ?
			  AND group_id IN (
				SELECT id FROM duplicate_groups WHERE COALESCE(keeper_media_id, '') != ?
			  )`,
				string(db.DecisionSkipOnApply), mediaID, mediaID,
			); err != nil {
				return fmt.Errorf("repo: sync duplicate_members for skip_on_apply: %w", err)
			}
		}
		return nil
	})
}

// DeleteMediaItem removes a media item and cascades to embeddings, duplicates, and assignments.
func (r *Repo) DeleteMediaItem(ctx context.Context, id string) error {
	res, err := r.sql.ExecContext(ctx, `DELETE FROM media_items WHERE id = ?`, id)
	if err != nil {
		return fmt.Errorf("repo: delete media item: %w", err)
	}
	return requireOneRow(res)
}

// UpsertMediaEmbeddings persists L2-normalized float32 embeddings in a single transaction.
func (r *Repo) UpsertMediaEmbeddings(ctx context.Context, embeddings []db.MediaEmbedding) error {
	if len(embeddings) == 0 {
		return nil
	}
	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		stmt, err := tx.PrepareContext(ctx, `
			INSERT INTO media_embeddings (media_id, model_name, dim, vector, created_at)
			VALUES (?, ?, ?, ?, ?)
			ON CONFLICT (media_id) DO UPDATE SET
				model_name = excluded.model_name,
				dim        = excluded.dim,
				vector     = excluded.vector,
				created_at = excluded.created_at`)
		if err != nil {
			return fmt.Errorf("repo: prepare upsert media_embeddings: %w", err)
		}
		defer stmt.Close()

		now := time.Now().UTC()
		for _, emb := range embeddings {
			if emb.Dim == 0 {
				emb.Dim = len(emb.Vector)
			}
			if emb.CreatedAt.IsZero() {
				emb.CreatedAt = now
			}
			if _, err := stmt.ExecContext(ctx,
				emb.MediaID, emb.ModelName, emb.Dim, db.EncodeVector(emb.Vector), formatTime(emb.CreatedAt),
			); err != nil {
				return fmt.Errorf("repo: upsert embedding for %s: %w", emb.MediaID, err)
			}
		}
		return nil
	})
}

// GetMediaEmbedding fetches the embedding vector for a single media item.
func (r *Repo) GetMediaEmbedding(ctx context.Context, mediaID string) (db.MediaEmbedding, error) {
	row := r.sql.QueryRowContext(ctx, `
		SELECT media_id, model_name, dim, vector, created_at
		FROM media_embeddings WHERE media_id = ?`, mediaID)
	return scanMediaEmbedding(row)
}

// ListWorkspaceEmbeddings loads embeddings for all active media items in a workspace
// so the classifier can score them in memory in milliseconds.
func (r *Repo) ListWorkspaceEmbeddings(ctx context.Context, workspaceID string) ([]db.MediaEmbedding, error) {
	rows, err := r.sql.QueryContext(ctx, `
		SELECT e.media_id, e.model_name, e.dim, e.vector, e.created_at
		FROM media_embeddings e
		INNER JOIN media_items m ON m.id = e.media_id
		WHERE m.workspace_id = ? AND m.status = 'active'`, workspaceID)
	if err != nil {
		return nil, fmt.Errorf("repo: list workspace embeddings: %w", err)
	}
	defer rows.Close()

	var out []db.MediaEmbedding
	for rows.Next() {
		emb, err := scanMediaEmbedding(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, emb)
	}
	return out, rows.Err()
}

// WorkspaceEmbeddingRevision returns a cheap revision fingerprint without decoding vectors.
// Search caches use it to detect embedding inserts, re-embeds, and deletes.
func (r *Repo) WorkspaceEmbeddingRevision(ctx context.Context, workspaceID string) (int, string, error) {
	var count int
	var latest sql.NullString
	err := r.sql.QueryRowContext(ctx, `
		SELECT COUNT(*), MAX(e.created_at)
		FROM media_embeddings e
		INNER JOIN media_items m ON m.id = e.media_id
		WHERE m.workspace_id = ? AND m.status = 'active'`, workspaceID).Scan(&count, &latest)
	if err != nil {
		return 0, "", fmt.Errorf("repo: get workspace embedding revision: %w", err)
	}
	return count, latest.String, nil
}

func scanMediaItem(r rowScanner) (db.MediaItem, error) {
	var it db.MediaItem
	var mediaType, status, fileModStr, createdStr, updatedStr string
	var isDest, skipOnApply int
	var width, height, durationMs, phash, dhash sql.NullInt64
	var exifAt, fileCreatedAt, thumbPath, scanErr, dupOfID sql.NullString

	err := r.Scan(
		&it.ID, &it.WorkspaceID, &it.SourcePath, &it.Filename, &it.TargetFilename, &it.Extension, &mediaType,
		&isDest, &it.SizeBytes, &width, &height, &durationMs,
		&it.XXHash64, &phash, &dhash, &exifAt, &fileCreatedAt,
		&fileModStr, &thumbPath, &status, &scanErr,
		&skipOnApply, &dupOfID, &it.DuplicateOfFilename,
		&it.DuplicateSimilarityPct, &it.DuplicateGroupType, &createdStr, &updatedStr,
	)
	if err != nil {
		return db.MediaItem{}, mapErrNotFound(err)
	}

	it.MediaType = db.MediaType(mediaType)
	it.Status = db.MediaStatus(status)
	it.IsDestinationExisting = isDest != 0
	it.SkipOnApply = skipOnApply != 0
	it.Width = intPtrFromNullInt64(width)
	it.Height = intPtrFromNullInt64(height)
	it.DurationMs = intPtrFromNullInt64(durationMs)
	it.PHash64 = uint64PtrFromNullInt64(phash)
	it.DHash64 = uint64PtrFromNullInt64(dhash)
	it.ThumbPath = thumbPath.String
	it.ScanError = scanErr.String
	if dupOfID.Valid && dupOfID.String != "" {
		v := dupOfID.String
		it.DuplicateOfMediaID = &v
	}

	if it.ExifTakenAt, err = parseTimePtr(exifAt); err != nil {
		return db.MediaItem{}, fmt.Errorf("repo: parse exif_taken_at: %w", err)
	}
	if it.FileCreatedAt, err = parseTimePtr(fileCreatedAt); err != nil {
		return db.MediaItem{}, fmt.Errorf("repo: parse file_created_at: %w", err)
	}
	if it.FileModifiedAt, err = parseTime(fileModStr); err != nil {
		return db.MediaItem{}, fmt.Errorf("repo: parse file_modified_at: %w", err)
	}
	if it.CreatedAt, err = parseTime(createdStr); err != nil {
		return db.MediaItem{}, fmt.Errorf("repo: parse created_at: %w", err)
	}
	if it.UpdatedAt, err = parseTime(updatedStr); err != nil {
		return db.MediaItem{}, fmt.Errorf("repo: parse updated_at: %w", err)
	}
	return it, nil
}

func scanMediaEmbedding(r rowScanner) (db.MediaEmbedding, error) {
	var emb db.MediaEmbedding
	var raw []byte
	var createdStr string

	err := r.Scan(&emb.MediaID, &emb.ModelName, &emb.Dim, &raw, &createdStr)
	if err != nil {
		return db.MediaEmbedding{}, mapErrNotFound(err)
	}
	emb.Vector, err = db.DecodeVector(raw)
	if err != nil {
		return db.MediaEmbedding{}, err
	}
	if emb.CreatedAt, err = parseTime(createdStr); err != nil {
		return db.MediaEmbedding{}, fmt.Errorf("repo: parse embedding created_at: %w", err)
	}
	return emb, nil
}
