package repo

import (
	"context"
	"database/sql"
	"fmt"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

// ReplaceDuplicateGroups atomically replaces all duplicate clusters of groupType
// within a workspace (e.g., after a re-scan or perceptual Hamming slider update).
func (r *Repo) ReplaceDuplicateGroups(
	ctx context.Context,
	workspaceID string,
	groupType db.DuplicateGroupType,
	groups []db.DuplicateGroupInput,
) error {
	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		if _, err := tx.ExecContext(ctx,
			`DELETE FROM duplicate_groups WHERE workspace_id = ? AND group_type = ?`,
			workspaceID, string(groupType),
		); err != nil {
			return fmt.Errorf("repo: clear duplicate_groups: %w", err)
		}
		if len(groups) == 0 {
			return nil
		}

		groupStmt, err := tx.PrepareContext(ctx, `
			INSERT INTO duplicate_groups (
				id, workspace_id, group_type, signature_key, keeper_media_id, resolved, created_at
			) VALUES (?, ?, ?, ?, ?, ?, ?)`)
		if err != nil {
			return fmt.Errorf("repo: prepare insert duplicate_groups: %w", err)
		}
		defer groupStmt.Close()

		memberStmt, err := tx.PrepareContext(ctx, `
			INSERT INTO duplicate_members (group_id, media_id, distance_to_keeper, decision)
			VALUES (?, ?, ?, ?)`)
		if err != nil {
			return fmt.Errorf("repo: prepare insert duplicate_members: %w", err)
		}
		defer memberStmt.Close()

		now := time.Now().UTC()
		for _, in := range groups {
			g := in.Group
			if g.ID == "" {
				g.ID = db.NewID()
			}
			if g.WorkspaceID == "" {
				g.WorkspaceID = workspaceID
			}
			if g.GroupType == "" {
				g.GroupType = groupType
			}
			if g.CreatedAt.IsZero() {
				g.CreatedAt = now
			}
			if _, err := groupStmt.ExecContext(ctx,
				g.ID, g.WorkspaceID, string(g.GroupType), g.SignatureKey,
				nullStringFromPtr(g.KeeperMediaID), boolToInt(g.Resolved), formatTime(g.CreatedAt),
			); err != nil {
				return fmt.Errorf("repo: insert duplicate group %s: %w", g.ID, err)
			}

			for _, m := range in.Members {
				if m.Decision == "" {
					m.Decision = db.DecisionUndecided
				}
				if _, err := memberStmt.ExecContext(ctx,
					g.ID, m.MediaID, m.DistanceToKeeper, string(m.Decision),
				); err != nil {
					return fmt.Errorf("repo: insert duplicate member (%s, %s): %w", g.ID, m.MediaID, err)
				}
			}
		}
		return nil
	})
}

// ListDuplicateGroups returns duplicate groups along with their member rows.
// Pass an empty groupType to retrieve both exact and perceptual groups.
func (r *Repo) ListDuplicateGroups(
	ctx context.Context,
	workspaceID string,
	groupType db.DuplicateGroupType,
	onlyUnresolved bool,
) ([]db.DuplicateGroupWithMembers, error) {
	query := `
		SELECT id, workspace_id, group_type, signature_key, keeper_media_id, resolved, created_at
		FROM duplicate_groups
		WHERE workspace_id = ?`
	args := []any{workspaceID}
	if groupType != "" {
		query += " AND group_type = ?"
		args = append(args, string(groupType))
	}
	if onlyUnresolved {
		query += " AND resolved = 0"
	}
	query += " ORDER BY created_at ASC, id ASC"

	rows, err := r.sql.QueryContext(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("repo: list duplicate groups: %w", err)
	}

	var groups []db.DuplicateGroupWithMembers
	indexByID := make(map[string]int)
	for rows.Next() {
		var g db.DuplicateGroup
		var gType, createdStr string
		var keeper sql.NullString
		var resolved int
		if err := rows.Scan(
			&g.ID, &g.WorkspaceID, &gType, &g.SignatureKey, &keeper, &resolved, &createdStr,
		); err != nil {
			rows.Close()
			return nil, fmt.Errorf("repo: scan duplicate group: %w", err)
		}
		g.GroupType = db.DuplicateGroupType(gType)
		g.Resolved = resolved != 0
		if keeper.Valid {
			k := keeper.String
			g.KeeperMediaID = &k
		}
		if g.CreatedAt, err = parseTime(createdStr); err != nil {
			rows.Close()
			return nil, fmt.Errorf("repo: parse duplicate group created_at: %w", err)
		}
		indexByID[g.ID] = len(groups)
		groups = append(groups, db.DuplicateGroupWithMembers{Group: g})
	}
	if err := rows.Err(); err != nil {
		rows.Close()
		return nil, err
	}
	// Close the first cursor before opening the member query because MaxOpenConns(1)
	// serializes database connections on SQLite.
	rows.Close()

	if len(groups) == 0 {
		return groups, nil
	}

	memberRows, err := r.sql.QueryContext(ctx, `
		SELECT m.group_id, m.media_id, m.distance_to_keeper, m.decision
		FROM duplicate_members m
		INNER JOIN duplicate_groups g ON g.id = m.group_id
		WHERE g.workspace_id = ?
		ORDER BY m.distance_to_keeper ASC, m.media_id ASC`, workspaceID)
	if err != nil {
		return nil, fmt.Errorf("repo: list duplicate members: %w", err)
	}
	defer memberRows.Close()

	for memberRows.Next() {
		var mem db.DuplicateMember
		var decision string
		if err := memberRows.Scan(&mem.GroupID, &mem.MediaID, &mem.DistanceToKeeper, &decision); err != nil {
			return nil, fmt.Errorf("repo: scan duplicate member: %w", err)
		}
		mem.Decision = db.DuplicateDecision(decision)
		if idx, ok := indexByID[mem.GroupID]; ok {
			groups[idx].Members = append(groups[idx].Members, mem)
		}
	}
	return groups, memberRows.Err()
}

// SetDuplicateMemberDecision updates a member's keep/quarantine/undecided decision.
func (r *Repo) SetDuplicateMemberDecision(
	ctx context.Context,
	groupID, mediaID string,
	decision db.DuplicateDecision,
) error {
	res, err := r.sql.ExecContext(ctx, `
		UPDATE duplicate_members SET decision = ? WHERE group_id = ? AND media_id = ?`,
		string(decision), groupID, mediaID,
	)
	if err != nil {
		return fmt.Errorf("repo: set duplicate member decision: %w", err)
	}
	return requireOneRow(res)
}

// SetDuplicateGroupResolved updates a group's chosen keeper and resolved state.
func (r *Repo) SetDuplicateGroupResolved(
	ctx context.Context,
	groupID string,
	keeperMediaID *string,
	resolved bool,
) error {
	res, err := r.sql.ExecContext(ctx, `
		UPDATE duplicate_groups SET keeper_media_id = ?, resolved = ? WHERE id = ?`,
		nullStringFromPtr(keeperMediaID), boolToInt(resolved), groupID,
	)
	if err != nil {
		return fmt.Errorf("repo: resolve duplicate group: %w", err)
	}
	return requireOneRow(res)
}
