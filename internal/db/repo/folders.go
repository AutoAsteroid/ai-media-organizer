package repo

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

// CreateFolder inserts a folder node in the virtual category tree. When ParentID
// is non-nil and Depth is 0, Depth is automatically derived from the parent's depth.
func (r *Repo) CreateFolder(ctx context.Context, f db.Folder) (db.Folder, error) {
	if f.ID == "" {
		f.ID = db.NewID()
	}
	if f.ParentID == nil {
		f.Depth = 0
	} else if f.Depth == 0 {
		parent, err := r.GetFolder(ctx, *f.ParentID)
		if err != nil {
			return db.Folder{}, fmt.Errorf("repo: lookup parent folder: %w", err)
		}
		f.Depth = parent.Depth + 1
	}

	now := time.Now().UTC()
	if f.CreatedAt.IsZero() {
		f.CreatedAt = now
	}
	if f.UpdatedAt.IsZero() {
		f.UpdatedAt = f.CreatedAt
	}

	_, err := r.sql.ExecContext(ctx, `
		INSERT INTO folders (
			id, workspace_id, parent_id, name, description, depth, sort_order, is_system,
			text_vector, text_vector_model, image_centroid, seed_count, centroid_updated_at,
			created_at, updated_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		f.ID, f.WorkspaceID, nullStringFromPtr(f.ParentID), f.Name, f.Description,
		f.Depth, f.SortOrder, boolToInt(f.IsSystem),
		db.EncodeVector(f.TextVector), nullStringFromStr(f.TextVectorModel),
		db.EncodeVector(f.ImageCentroid), f.SeedCount, formatTimePtr(f.CentroidUpdatedAt),
		formatTime(f.CreatedAt), formatTime(f.UpdatedAt),
	)
	if err != nil {
		return db.Folder{}, fmt.Errorf("repo: insert folder: %w", err)
	}
	return f, nil
}

// GetFolder retrieves a folder node by ID.
func (r *Repo) GetFolder(ctx context.Context, id string) (db.Folder, error) {
	row := r.sql.QueryRowContext(ctx, `
		SELECT id, workspace_id, parent_id, name, description, depth, sort_order, is_system,
		       text_vector, text_vector_model, image_centroid, seed_count, centroid_updated_at,
		       created_at, updated_at
		FROM folders WHERE id = ?`, id)
	return scanFolder(row)
}

// ListFolders returns all folders in a workspace ordered breadth-first (depth, sort_order, name).
func (r *Repo) ListFolders(ctx context.Context, workspaceID string) ([]db.Folder, error) {
	rows, err := r.sql.QueryContext(ctx, `
		SELECT id, workspace_id, parent_id, name, description, depth, sort_order, is_system,
		       text_vector, text_vector_model, image_centroid, seed_count, centroid_updated_at,
		       created_at, updated_at
		FROM folders
		WHERE workspace_id = ?
		ORDER BY depth ASC, sort_order ASC, name ASC`, workspaceID)
	if err != nil {
		return nil, fmt.Errorf("repo: list folders: %w", err)
	}
	defer rows.Close()

	var out []db.Folder
	for rows.Next() {
		f, err := scanFolder(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, f)
	}
	return out, rows.Err()
}

// UpdateFolder updates a folder's metadata, parent placement, and cached vectors.
func (r *Repo) UpdateFolder(ctx context.Context, f db.Folder) error {
	f.UpdatedAt = time.Now().UTC()
	res, err := r.sql.ExecContext(ctx, `
		UPDATE folders SET
			parent_id = ?, name = ?, description = ?, depth = ?, sort_order = ?,
			text_vector = ?, text_vector_model = ?, image_centroid = ?,
			seed_count = ?, centroid_updated_at = ?, updated_at = ?
		WHERE id = ?`,
		nullStringFromPtr(f.ParentID), f.Name, f.Description, f.Depth, f.SortOrder,
		db.EncodeVector(f.TextVector), nullStringFromStr(f.TextVectorModel),
		db.EncodeVector(f.ImageCentroid), f.SeedCount, formatTimePtr(f.CentroidUpdatedAt),
		formatTime(f.UpdatedAt), f.ID,
	)
	if err != nil {
		return fmt.Errorf("repo: update folder: %w", err)
	}
	return requireOneRow(res)
}

// UpdateFolderVectors updates a folder's Mode A text vector and/or Mode B image centroid.
func (r *Repo) UpdateFolderVectors(
	ctx context.Context,
	folderID string,
	textVector []float32,
	textModel string,
	imageCentroid []float32,
	seedCount int,
) error {
	now := time.Now().UTC()
	var centroidAt *time.Time
	if len(imageCentroid) > 0 || seedCount == 0 {
		centroidAt = &now
	}
	res, err := r.sql.ExecContext(ctx, `
		UPDATE folders SET
			text_vector = ?, text_vector_model = ?, image_centroid = ?,
			seed_count = ?, centroid_updated_at = ?, updated_at = ?
		WHERE id = ?`,
		db.EncodeVector(textVector), nullStringFromStr(textModel), db.EncodeVector(imageCentroid),
		seedCount, formatTimePtr(centroidAt), formatTime(now), folderID,
	)
	if err != nil {
		return fmt.Errorf("repo: update folder vectors: %w", err)
	}
	return requireOneRow(res)
}

// FolderDeleteResult contains the deleted subtree IDs and the Review destination.
type FolderDeleteResult struct {
	DeletedFolderIDs []string
	ReviewFolderID   string
}

// DeleteFolder removes a non-system folder subtree and reassigns only its media
// assignments to Review, all within one transaction.
func (r *Repo) DeleteFolderSubtree(ctx context.Context, workspaceID, id string) (FolderDeleteResult, error) {
	f, err := r.GetFolder(ctx, id)
	if err != nil {
		return FolderDeleteResult{}, err
	}
	if f.WorkspaceID != workspaceID {
		return FolderDeleteResult{}, errors.New("repo: folder does not belong to workspace")
	}
	if f.IsSystem {
		return FolderDeleteResult{}, errors.New("repo: cannot delete system folder")
	}
	reviewFolder, err := r.EnsureReviewFolder(ctx, f.WorkspaceID)
	if err != nil {
		return FolderDeleteResult{}, fmt.Errorf("repo: ensure review folder before delete: %w", err)
	}

	now := formatTime(time.Now().UTC())
	result := FolderDeleteResult{ReviewFolderID: reviewFolder.ID}
	err = r.store.WithTx(ctx, func(tx *sql.Tx) error {
		rows, err := tx.QueryContext(ctx, `
			WITH RECURSIVE subtree(id) AS (
				SELECT id FROM folders WHERE id = ? AND workspace_id = ?
				UNION ALL
				SELECT child.id FROM folders child
				JOIN subtree parent ON child.parent_id = parent.id
				WHERE child.workspace_id = ?
			)
			SELECT id FROM subtree`, id, workspaceID, workspaceID)
		if err != nil {
			return fmt.Errorf("repo: collect folder subtree: %w", err)
		}
		for rows.Next() {
			var deletedID string
			if err := rows.Scan(&deletedID); err != nil {
				_ = rows.Close()
				return fmt.Errorf("repo: scan folder subtree: %w", err)
			}
			result.DeletedFolderIDs = append(result.DeletedFolderIDs, deletedID)
		}
		if err := rows.Err(); err != nil {
			_ = rows.Close()
			return fmt.Errorf("repo: read folder subtree: %w", err)
		}
		if err := rows.Close(); err != nil {
			return fmt.Errorf("repo: close folder subtree rows: %w", err)
		}
		if len(result.DeletedFolderIDs) == 0 {
			return db.ErrNotFound
		}

		_, err = tx.ExecContext(ctx, `
			WITH RECURSIVE subtree(id) AS (
				SELECT id FROM folders WHERE id = ? AND workspace_id = ?
				UNION ALL
				SELECT child.id FROM folders child
				JOIN subtree parent ON child.parent_id = parent.id
				WHERE child.workspace_id = ?
			)
			UPDATE assignments
			SET folder_id = ?,
			    source = 'review',
			    confidence = 0,
			    margin = 0,
			    matched_rule_id = NULL,
			    is_seed = 0,
			    is_locked = 0,
			    proposed_rel_path = 'Review/' || COALESCE((SELECT filename FROM media_items WHERE media_items.id = assignments.media_id), ''),
			    updated_at = ?
			WHERE workspace_id = ? AND folder_id IN (SELECT id FROM subtree)`,
			id, workspaceID, workspaceID, reviewFolder.ID, now, workspaceID)
		if err != nil {
			return fmt.Errorf("repo: reassign deleted subtree items to Review: %w", err)
		}

		res, err := tx.ExecContext(ctx, `DELETE FROM folders WHERE id = ?`, id)
		if err != nil {
			return fmt.Errorf("repo: delete folder: %w", err)
		}
		if err := requireOneRow(res); err != nil {
			return err
		}
		return nil
	})
	if err != nil {
		return FolderDeleteResult{}, err
	}
	return result, nil
}

// DeleteFolder preserves the legacy error-only API for repository callers.
func (r *Repo) DeleteFolder(ctx context.Context, id string) error {
	f, err := r.GetFolder(ctx, id)
	if err != nil {
		return err
	}
	_, err = r.DeleteFolderSubtree(ctx, f.WorkspaceID, id)
	return err
}

// ReassignNullFoldersToReview moves any workspace assignments whose folder_id
// is NULL back into reviewFolderID as unlocked Review items.
func (r *Repo) ReassignNullFoldersToReview(ctx context.Context, workspaceID, reviewFolderID string) error {
	if reviewFolderID == "" {
		return nil
	}
	now := formatTime(time.Now().UTC())
	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		return reassignOrphanedToReviewTx(ctx, tx, workspaceID, reviewFolderID, now)
	})
}

func reassignOrphanedToReviewTx(ctx context.Context, tx *sql.Tx, workspaceID, reviewFolderID, now string) error {
	if _, err := tx.ExecContext(ctx, `
		UPDATE assignments
		SET folder_id = ?,
		    source = 'review',
		    confidence = 0,
		    margin = 0,
		    matched_rule_id = NULL,
		    is_seed = 0,
		    is_locked = 0,
		    proposed_rel_path = 'Review/' || COALESCE((SELECT filename FROM media_items WHERE media_items.id = assignments.media_id), ''),
		    updated_at = ?
		WHERE workspace_id = ? AND folder_id IS NULL`,
		reviewFolderID, now, workspaceID,
	); err != nil {
		return fmt.Errorf("repo: reassign orphaned assignments to Review: %w", err)
	}
	return nil
}

// EnsureReviewFolder idempotently retrieves or creates the top-level 'Review'
// system bucket used for root-level low-confidence or tied items.
func (r *Repo) EnsureReviewFolder(ctx context.Context, workspaceID string) (db.Folder, error) {
	return r.ensureSystemFolder(
		ctx,
		workspaceID,
		"Review",
		"Low-confidence or unmatched media pending manual review",
		999998,
	)
}

// EnsureQuarantinedFolder retrieves or creates the top-level Quarantined virtual bucket.
func (r *Repo) EnsureQuarantinedFolder(ctx context.Context, workspaceID string) (db.Folder, error) {
	return r.ensureSystemFolder(ctx, workspaceID, "Quarantined", "Items queued for quarantine during Review & Apply", 999999)
}

// EnsureSkippedFolder retrieves or creates the top-level Skipped virtual-only bucket.
func (r *Repo) EnsureSkippedFolder(ctx context.Context, workspaceID string) (db.Folder, error) {
	return r.ensureSystemFolder(ctx, workspaceID, "Skipped", "Virtual-only items excluded from Review & Apply", 1000000)
}

func (r *Repo) ensureSystemFolder(
	ctx context.Context,
	workspaceID, canonicalName, description string,
	sortOrder int,
) (db.Folder, error) {
	row := r.sql.QueryRowContext(ctx, `
		SELECT id, workspace_id, parent_id, name, description, depth, sort_order, is_system,
		       text_vector, text_vector_model, image_centroid, seed_count, centroid_updated_at,
		       created_at, updated_at
		FROM folders
		WHERE workspace_id = ? AND parent_id IS NULL AND is_system = 1 AND name = ?
		LIMIT 1`, workspaceID, canonicalName)
	f, err := scanFolder(row)
	if err == nil {
		return f, nil
	}
	if !errors.Is(err, db.ErrNotFound) {
		return db.Folder{}, err
	}
	return r.CreateFolder(ctx, db.Folder{
		WorkspaceID: workspaceID,
		Name:        canonicalName,
		Description: description,
		SortOrder:   sortOrder,
		IsSystem:    true,
	})
}

// CreateRule attaches a deterministic routing rule to a folder.
func (r *Repo) CreateRule(ctx context.Context, rule db.FolderRule) (db.FolderRule, error) {
	if rule.ID == "" {
		rule.ID = db.NewID()
	}
	if rule.CreatedAt.IsZero() {
		rule.CreatedAt = time.Now().UTC()
	}
	var extJSON sql.NullString
	if len(rule.Extensions) > 0 {
		raw, err := json.Marshal(rule.Extensions)
		if err != nil {
			return db.FolderRule{}, fmt.Errorf("repo: marshal extensions: %w", err)
		}
		extJSON = sql.NullString{String: string(raw), Valid: true}
	}

	_, err := r.sql.ExecContext(ctx, `
		INSERT INTO folder_rules (
			id, folder_id, workspace_id, priority, enabled, extensions_json,
			filename_regex, min_width, max_width, min_height, max_height,
			aspect_ratio_min, aspect_ratio_max, date_after, date_before,
			date_subfolder_fmt, created_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		rule.ID, rule.FolderID, rule.WorkspaceID, rule.Priority, boolToInt(rule.Enabled), extJSON,
		nullStringFromStr(rule.FilenameRegex),
		nullInt64FromIntPtr(rule.MinWidth), nullInt64FromIntPtr(rule.MaxWidth),
		nullInt64FromIntPtr(rule.MinHeight), nullInt64FromIntPtr(rule.MaxHeight),
		nullFloat64FromPtr(rule.AspectRatioMin), nullFloat64FromPtr(rule.AspectRatioMax),
		formatTimePtr(rule.DateAfter), formatTimePtr(rule.DateBefore),
		nullStringFromStr(rule.DateSubfolderFmt), formatTime(rule.CreatedAt),
	)
	if err != nil {
		return db.FolderRule{}, fmt.Errorf("repo: insert rule: %w", err)
	}
	return rule, nil
}

// GetRule retrieves a deterministic rule by ID.
func (r *Repo) GetRule(ctx context.Context, id string) (db.FolderRule, error) {
	row := r.sql.QueryRowContext(ctx, `
		SELECT id, folder_id, workspace_id, priority, enabled, extensions_json,
		       filename_regex, min_width, max_width, min_height, max_height,
		       aspect_ratio_min, aspect_ratio_max, date_after, date_before,
		       date_subfolder_fmt, created_at
		FROM folder_rules WHERE id = ?`, id)
	return scanRule(row)
}

// ListRules returns rules for a workspace (or a single folder when folderID is non-empty)
// ordered by ascending priority.
func (r *Repo) ListRules(ctx context.Context, workspaceID, folderID string) ([]db.FolderRule, error) {
	query := `
		SELECT id, folder_id, workspace_id, priority, enabled, extensions_json,
		       filename_regex, min_width, max_width, min_height, max_height,
		       aspect_ratio_min, aspect_ratio_max, date_after, date_before,
		       date_subfolder_fmt, created_at
		FROM folder_rules
		WHERE workspace_id = ?`
	args := []any{workspaceID}
	if folderID != "" {
		query += " AND folder_id = ?"
		args = append(args, folderID)
	}
	query += " ORDER BY priority ASC, created_at ASC"

	rows, err := r.sql.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("repo: list rules: %w", err)
	}
	defer rows.Close()

	var out []db.FolderRule
	for rows.Next() {
		rule, err := scanRule(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, rule)
	}
	return out, rows.Err()
}

// UpdateRule modifies an existing deterministic folder rule.
func (r *Repo) UpdateRule(ctx context.Context, rule db.FolderRule) error {
	var extJSON sql.NullString
	if len(rule.Extensions) > 0 {
		raw, err := json.Marshal(rule.Extensions)
		if err != nil {
			return fmt.Errorf("repo: marshal extensions: %w", err)
		}
		extJSON = sql.NullString{String: string(raw), Valid: true}
	}

	res, err := r.sql.ExecContext(ctx, `
		UPDATE folder_rules SET
			folder_id = ?, priority = ?, enabled = ?, extensions_json = ?,
			filename_regex = ?, min_width = ?, max_width = ?, min_height = ?, max_height = ?,
			aspect_ratio_min = ?, aspect_ratio_max = ?, date_after = ?, date_before = ?,
			date_subfolder_fmt = ?
		WHERE id = ?`,
		rule.FolderID, rule.Priority, boolToInt(rule.Enabled), extJSON,
		nullStringFromStr(rule.FilenameRegex),
		nullInt64FromIntPtr(rule.MinWidth), nullInt64FromIntPtr(rule.MaxWidth),
		nullInt64FromIntPtr(rule.MinHeight), nullInt64FromIntPtr(rule.MaxHeight),
		nullFloat64FromPtr(rule.AspectRatioMin), nullFloat64FromPtr(rule.AspectRatioMax),
		formatTimePtr(rule.DateAfter), formatTimePtr(rule.DateBefore),
		nullStringFromStr(rule.DateSubfolderFmt), rule.ID,
	)
	if err != nil {
		return fmt.Errorf("repo: update rule: %w", err)
	}
	return requireOneRow(res)
}

// DeleteRule removes a deterministic folder rule.
func (r *Repo) DeleteRule(ctx context.Context, id string) error {
	res, err := r.sql.ExecContext(ctx, `DELETE FROM folder_rules WHERE id = ?`, id)
	if err != nil {
		return fmt.Errorf("repo: delete rule: %w", err)
	}
	return requireOneRow(res)
}

// UpsertAssignments writes virtual preview assignments in a single transaction.
// Passing respectLocked=true ensures automated slider re-scoring never overwrites
// manually locked drag-and-drop assignments.
func (r *Repo) UpsertAssignments(ctx context.Context, items []db.Assignment, respectLocked bool) error {
	if len(items) == 0 {
		return nil
	}
	query := `
		INSERT INTO assignments (
			media_id, workspace_id, folder_id, source, confidence, margin,
			matched_rule_id, is_seed, is_locked, proposed_rel_path, updated_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		ON CONFLICT (media_id) DO UPDATE SET
			folder_id         = excluded.folder_id,
			source            = excluded.source,
			confidence        = excluded.confidence,
			margin            = excluded.margin,
			matched_rule_id   = excluded.matched_rule_id,
			is_seed           = excluded.is_seed,
			is_locked         = excluded.is_locked,
			proposed_rel_path = excluded.proposed_rel_path,
			updated_at        = excluded.updated_at`
	if respectLocked {
		query += " WHERE assignments.is_locked = 0"
	}

	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		stmt, err := tx.PrepareContext(ctx, query)
		if err != nil {
			return fmt.Errorf("repo: prepare upsert assignments: %w", err)
		}
		defer stmt.Close()

		now := time.Now().UTC()
		for _, a := range items {
			if a.UpdatedAt.IsZero() {
				a.UpdatedAt = now
			}
			if _, err := stmt.ExecContext(ctx,
				a.MediaID, a.WorkspaceID, nullStringFromPtr(a.FolderID), string(a.Source),
				a.Confidence, a.Margin, nullStringFromPtr(a.MatchedRuleID),
				boolToInt(a.IsSeed), boolToInt(a.IsLocked),
				nullStringFromStr(a.ProposedRelPath), formatTime(a.UpdatedAt),
			); err != nil {
				return fmt.Errorf("repo: upsert assignment %s: %w", a.MediaID, err)
			}
		}
		return nil
	})
}

// GetAssignment fetches a media item's virtual assignment.
func (r *Repo) GetAssignment(ctx context.Context, mediaID string) (db.Assignment, error) {
	row := r.sql.QueryRowContext(ctx, `
		SELECT media_id, workspace_id, folder_id, source, confidence, margin,
		       matched_rule_id, is_seed, is_locked, proposed_rel_path, applied_output_path, updated_at
		FROM assignments WHERE media_id = ?`, mediaID)
	return scanAssignment(row)
}

// ListAssignments returns virtual assignments matching filter.
func (r *Repo) ListAssignments(ctx context.Context, filter db.AssignmentFilter) ([]db.Assignment, error) {
	var where []string
	var args []any

	if filter.WorkspaceID != "" {
		where = append(where, "workspace_id = ?")
		args = append(args, filter.WorkspaceID)
	}
	if filter.FolderID != nil {
		where = append(where, "folder_id = ?")
		args = append(args, *filter.FolderID)
	}
	if filter.Source != "" {
		where = append(where, "source = ?")
		args = append(args, string(filter.Source))
	}
	if filter.OnlySeeds {
		where = append(where, "is_seed = 1")
	}

	query := `
		SELECT media_id, workspace_id, folder_id, source, confidence, margin,
		       matched_rule_id, is_seed, is_locked, proposed_rel_path, applied_output_path, updated_at
		FROM assignments`
	if len(where) > 0 {
		query += " WHERE " + strings.Join(where, " AND ")
	}
	query += " ORDER BY updated_at DESC, media_id ASC"

	rows, err := r.sql.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("repo: list assignments: %w", err)
	}
	defer rows.Close()

	var out []db.Assignment
	for rows.Next() {
		a, err := scanAssignment(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, a)
	}
	return out, rows.Err()
}

// DeleteAssignment removes a virtual assignment by media_id.
func (r *Repo) DeleteAssignment(ctx context.Context, mediaID string) error {
	res, err := r.sql.ExecContext(ctx, `DELETE FROM assignments WHERE media_id = ?`, mediaID)
	if err != nil {
		return fmt.Errorf("repo: delete assignment: %w", err)
	}
	return requireOneRow(res)
}

// ClearAssignment removes a virtual assignment when present and is idempotent.
func (r *Repo) ClearAssignment(ctx context.Context, mediaID string) error {
	if _, err := r.sql.ExecContext(ctx, `DELETE FROM assignments WHERE media_id = ?`, mediaID); err != nil {
		return fmt.Errorf("repo: clear assignment: %w", err)
	}
	return nil
}

// ClearAssignments removes virtual assignments for a batch in one transaction.
func (r *Repo) ClearAssignments(ctx context.Context, mediaIDs []string) error {
	if len(mediaIDs) == 0 {
		return nil
	}
	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		stmt, err := tx.PrepareContext(ctx, `DELETE FROM assignments WHERE media_id = ?`)
		if err != nil {
			return err
		}
		defer stmt.Close()
		for _, id := range mediaIDs {
			if _, err := stmt.ExecContext(ctx, id); err != nil {
				return err
			}
		}
		return nil
	})
}

func scanFolder(r rowScanner) (db.Folder, error) {
	var f db.Folder
	var parentID, textModel, centroidAt sql.NullString
	var textVecRaw, centroidRaw []byte
	var isSystem int
	var createdStr, updatedStr string

	err := r.Scan(
		&f.ID, &f.WorkspaceID, &parentID, &f.Name, &f.Description,
		&f.Depth, &f.SortOrder, &isSystem,
		&textVecRaw, &textModel, &centroidRaw, &f.SeedCount, &centroidAt,
		&createdStr, &updatedStr,
	)
	if err != nil {
		return db.Folder{}, mapErrNotFound(err)
	}
	if parentID.Valid {
		p := parentID.String
		f.ParentID = &p
	}
	f.IsSystem = isSystem != 0
	f.TextVectorModel = textModel.String
	if f.TextVector, err = db.DecodeVector(textVecRaw); err != nil {
		return db.Folder{}, err
	}
	if f.ImageCentroid, err = db.DecodeVector(centroidRaw); err != nil {
		return db.Folder{}, err
	}
	if f.CentroidUpdatedAt, err = parseTimePtr(centroidAt); err != nil {
		return db.Folder{}, fmt.Errorf("repo: parse centroid_updated_at: %w", err)
	}
	if f.CreatedAt, err = parseTime(createdStr); err != nil {
		return db.Folder{}, fmt.Errorf("repo: parse folder created_at: %w", err)
	}
	if f.UpdatedAt, err = parseTime(updatedStr); err != nil {
		return db.Folder{}, fmt.Errorf("repo: parse folder updated_at: %w", err)
	}
	return f, nil
}

func scanRule(r rowScanner) (db.FolderRule, error) {
	var rule db.FolderRule
	var enabled int
	var extJSON, regex, dateAfter, dateBefore, dateFmt sql.NullString
	var minW, maxW, minH, maxH sql.NullInt64
	var arMin, arMax sql.NullFloat64
	var createdStr string

	err := r.Scan(
		&rule.ID, &rule.FolderID, &rule.WorkspaceID, &rule.Priority, &enabled, &extJSON,
		&regex, &minW, &maxW, &minH, &maxH,
		&arMin, &arMax, &dateAfter, &dateBefore, &dateFmt, &createdStr,
	)
	if err != nil {
		return db.FolderRule{}, mapErrNotFound(err)
	}
	rule.Enabled = enabled != 0
	rule.FilenameRegex = regex.String
	rule.DateSubfolderFmt = dateFmt.String
	rule.MinWidth = intPtrFromNullInt64(minW)
	rule.MaxWidth = intPtrFromNullInt64(maxW)
	rule.MinHeight = intPtrFromNullInt64(minH)
	rule.MaxHeight = intPtrFromNullInt64(maxH)
	rule.AspectRatioMin = float64PtrFromNull(arMin)
	rule.AspectRatioMax = float64PtrFromNull(arMax)

	if extJSON.Valid && extJSON.String != "" {
		if err := json.Unmarshal([]byte(extJSON.String), &rule.Extensions); err != nil {
			return db.FolderRule{}, fmt.Errorf("repo: unmarshal extensions_json: %w", err)
		}
	}
	if rule.DateAfter, err = parseTimePtr(dateAfter); err != nil {
		return db.FolderRule{}, fmt.Errorf("repo: parse date_after: %w", err)
	}
	if rule.DateBefore, err = parseTimePtr(dateBefore); err != nil {
		return db.FolderRule{}, fmt.Errorf("repo: parse date_before: %w", err)
	}
	if rule.CreatedAt, err = parseTime(createdStr); err != nil {
		return db.FolderRule{}, fmt.Errorf("repo: parse rule created_at: %w", err)
	}
	return rule, nil
}

func scanAssignment(r rowScanner) (db.Assignment, error) {
	var a db.Assignment
	var folderID, ruleID, relPath, appliedOutputPath sql.NullString
	var source, updatedStr string
	var isSeed, isLocked int

	err := r.Scan(
		&a.MediaID, &a.WorkspaceID, &folderID, &source, &a.Confidence, &a.Margin,
		&ruleID, &isSeed, &isLocked, &relPath, &appliedOutputPath, &updatedStr,
	)
	if err != nil {
		return db.Assignment{}, mapErrNotFound(err)
	}
	if folderID.Valid {
		f := folderID.String
		a.FolderID = &f
	}
	if ruleID.Valid {
		id := ruleID.String
		a.MatchedRuleID = &id
	}
	a.Source = db.AssignmentSource(source)
	a.IsSeed = isSeed != 0
	a.IsLocked = isLocked != 0
	a.ProposedRelPath = relPath.String
	a.AppliedOutputPath = appliedOutputPath.String
	if a.UpdatedAt, err = parseTime(updatedStr); err != nil {
		return db.Assignment{}, fmt.Errorf("repo: parse assignment updated_at: %w", err)
	}
	return a, nil
}

// SetAssignmentAppliedOutputPath tracks the current Copy-mode output for an item.
func (r *Repo) SetAssignmentAppliedOutputPath(ctx context.Context, mediaID, outputPath string) error {
	_, err := r.sql.ExecContext(ctx, `UPDATE assignments SET applied_output_path = ?, updated_at = ? WHERE media_id = ?`,
		nullStringFromStr(outputPath), formatTime(time.Now().UTC()), mediaID)
	if err != nil {
		return fmt.Errorf("repo: update assignment applied output path: %w", err)
	}
	return nil
}

// ClearAssignmentAppliedOutputPath clears the tracked output only when it still
// points at the path being undone, preserving any later Apply state.
func (r *Repo) ClearAssignmentAppliedOutputPath(ctx context.Context, mediaID, expectedPath string) error {
	_, err := r.sql.ExecContext(ctx, `UPDATE assignments SET applied_output_path = NULL, updated_at = ? WHERE media_id = ? AND applied_output_path = ?`,
		formatTime(time.Now().UTC()), mediaID, expectedPath)
	if err != nil {
		return fmt.Errorf("repo: clear assignment applied output path: %w", err)
	}
	return nil
}
