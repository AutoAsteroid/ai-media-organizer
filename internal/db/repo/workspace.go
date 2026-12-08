package repo

import (
	"context"
	"database/sql"
	"encoding/json"
	"fmt"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

// DefaultWorkspace returns a Workspace initialized with recommended safety
// and hierarchical scoring defaults.
func DefaultWorkspace(name string, sourcePaths []string, destinationPath string) db.Workspace {
	return db.Workspace{
		Name:                name,
		SourcePaths:         sourcePaths,
		DestinationPath:     destinationPath,
		IndexExistingDest:   true,
		ApplyMode:           db.ApplyModeMove,
		MaxDepth:            4,
		WImg:                0.5,
		WText:               0.5,
		MinConfidence:       0.20,
		MinMargin:           0.02,
		PerceptualThreshold: 6,
		AIModel:             "ViT-B-32",
		VLMEnabled:          false,
		VLMEndpoint:         "http://127.0.0.1:11434",
	}
}

// CreateWorkspace persists a new workspace configuration and returns it with
// generated ID and timestamps populated.
func (r *Repo) CreateWorkspace(ctx context.Context, w db.Workspace) (db.Workspace, error) {
	if w.ID == "" {
		w.ID = db.NewID()
	}
	if w.ApplyMode == "" {
		w.ApplyMode = db.ApplyModeMove
	}
	if w.MaxDepth <= 0 {
		w.MaxDepth = 4
	}
	if w.AIModel == "" {
		w.AIModel = "ViT-B-32"
	}
	if w.VLMEndpoint == "" {
		w.VLMEndpoint = "http://127.0.0.1:11434"
	}
	if w.SourcePaths == nil {
		w.SourcePaths = []string{}
	}

	now := time.Now().UTC()
	if w.CreatedAt.IsZero() {
		w.CreatedAt = now
	}
	if w.UpdatedAt.IsZero() {
		w.UpdatedAt = w.CreatedAt
	}

	srcJSON, err := json.Marshal(w.SourcePaths)
	if err != nil {
		return db.Workspace{}, fmt.Errorf("repo: marshal source paths: %w", err)
	}

	_, err = r.sql.ExecContext(ctx, `
		INSERT INTO workspaces (
			id, name, source_paths_json, destination_path, index_existing_dest,
			apply_mode, max_depth, w_img, w_text, min_confidence, min_margin,
			perceptual_threshold, ai_model, vlm_enabled, vlm_endpoint, vlm_model,
			last_scanned_at, created_at, updated_at
		) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
		w.ID, w.Name, string(srcJSON), w.DestinationPath, boolToInt(w.IndexExistingDest),
		string(w.ApplyMode), w.MaxDepth, w.WImg, w.WText, w.MinConfidence, w.MinMargin,
		w.PerceptualThreshold, w.AIModel, boolToInt(w.VLMEnabled), w.VLMEndpoint, w.VLMModel,
		formatTimePtr(w.LastScannedAt), formatTime(w.CreatedAt), formatTime(w.UpdatedAt),
	)
	if err != nil {
		return db.Workspace{}, fmt.Errorf("repo: insert workspace: %w", err)
	}
	return w, nil
}

// GetWorkspace fetches a workspace by ID, returning db.ErrNotFound if absent.
func (r *Repo) GetWorkspace(ctx context.Context, id string) (db.Workspace, error) {
	row := r.sql.QueryRowContext(ctx, `
		SELECT id, name, source_paths_json, destination_path, index_existing_dest,
		       apply_mode, max_depth, w_img, w_text, min_confidence, min_margin,
		       perceptual_threshold, ai_model, vlm_enabled, vlm_endpoint, vlm_model,
		       last_scanned_at, created_at, updated_at
		FROM workspaces WHERE id = ?`, id)
	return scanWorkspace(row)
}

// ListWorkspaces returns all workspaces ordered newest first.
func (r *Repo) ListWorkspaces(ctx context.Context) ([]db.Workspace, error) {
	rows, err := r.sql.QueryContext(ctx, `
		SELECT id, name, source_paths_json, destination_path, index_existing_dest,
		       apply_mode, max_depth, w_img, w_text, min_confidence, min_margin,
		       perceptual_threshold, ai_model, vlm_enabled, vlm_endpoint, vlm_model,
		       last_scanned_at, created_at, updated_at
		FROM workspaces ORDER BY created_at DESC`)
	if err != nil {
		return nil, fmt.Errorf("repo: list workspaces: %w", err)
	}
	defer rows.Close()

	var out []db.Workspace
	for rows.Next() {
		w, err := scanWorkspace(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, w)
	}
	return out, rows.Err()
}

// UpdateWorkspace persists changes to an existing workspace's paths and thresholds.
func (r *Repo) UpdateWorkspace(ctx context.Context, w db.Workspace) error {
	if w.SourcePaths == nil {
		w.SourcePaths = []string{}
	}
	srcJSON, err := json.Marshal(w.SourcePaths)
	if err != nil {
		return fmt.Errorf("repo: marshal source paths: %w", err)
	}
	w.UpdatedAt = time.Now().UTC()

	res, err := r.sql.ExecContext(ctx, `
		UPDATE workspaces SET
			name = ?, source_paths_json = ?, destination_path = ?, index_existing_dest = ?,
			apply_mode = ?, max_depth = ?, w_img = ?, w_text = ?, min_confidence = ?,
			min_margin = ?, perceptual_threshold = ?, ai_model = ?, vlm_enabled = ?,
			vlm_endpoint = ?, vlm_model = ?, updated_at = ?
		WHERE id = ?`,
		w.Name, string(srcJSON), w.DestinationPath, boolToInt(w.IndexExistingDest),
		string(w.ApplyMode), w.MaxDepth, w.WImg, w.WText, w.MinConfidence,
		w.MinMargin, w.PerceptualThreshold, w.AIModel, boolToInt(w.VLMEnabled),
		w.VLMEndpoint, w.VLMModel, formatTime(w.UpdatedAt), w.ID,
	)
	if err != nil {
		return fmt.Errorf("repo: update workspace: %w", err)
	}
	return requireOneRow(res)
}

// MarkWorkspaceScanned records when a workspace completed its most recent scan.
func (r *Repo) MarkWorkspaceScanned(ctx context.Context, id string, at time.Time) error {
	res, err := r.sql.ExecContext(ctx, `
		UPDATE workspaces SET last_scanned_at = ?, updated_at = ?
		WHERE id = ?`,
		formatTime(at.UTC()), formatTime(time.Now().UTC()), id,
	)
	if err != nil {
		return fmt.Errorf("repo: mark workspace scanned: %w", err)
	}
	return requireOneRow(res)
}

// DeleteWorkspace removes a workspace and cascades to all child entities.
func (r *Repo) DeleteWorkspace(ctx context.Context, id string) error {
	res, err := r.sql.ExecContext(ctx, `DELETE FROM workspaces WHERE id = ?`, id)
	if err != nil {
		return fmt.Errorf("repo: delete workspace: %w", err)
	}
	return requireOneRow(res)
}

func scanWorkspace(r rowScanner) (db.Workspace, error) {
	var w db.Workspace
	var srcJSON, applyMode, createdStr, updatedStr string
	var lastScannedNS sql.NullString
	var indexDest, vlmEnabled int

	err := r.Scan(
		&w.ID, &w.Name, &srcJSON, &w.DestinationPath, &indexDest,
		&applyMode, &w.MaxDepth, &w.WImg, &w.WText, &w.MinConfidence, &w.MinMargin,
		&w.PerceptualThreshold, &w.AIModel, &vlmEnabled, &w.VLMEndpoint, &w.VLMModel,
		&lastScannedNS, &createdStr, &updatedStr,
	)
	if err != nil {
		return db.Workspace{}, mapErrNotFound(err)
	}
	if err := json.Unmarshal([]byte(srcJSON), &w.SourcePaths); err != nil {
		return db.Workspace{}, fmt.Errorf("repo: unmarshal source_paths_json: %w", err)
	}
	w.IndexExistingDest = indexDest != 0
	w.VLMEnabled = vlmEnabled != 0
	w.ApplyMode = db.ApplyMode(applyMode)

	if w.LastScannedAt, err = parseTimePtr(lastScannedNS); err != nil {
		return db.Workspace{}, fmt.Errorf("repo: parse workspace last_scanned_at: %w", err)
	}
	if w.CreatedAt, err = parseTime(createdStr); err != nil {
		return db.Workspace{}, fmt.Errorf("repo: parse workspace created_at: %w", err)
	}
	if w.UpdatedAt, err = parseTime(updatedStr); err != nil {
		return db.Workspace{}, fmt.Errorf("repo: parse workspace updated_at: %w", err)
	}
	return w, nil
}
