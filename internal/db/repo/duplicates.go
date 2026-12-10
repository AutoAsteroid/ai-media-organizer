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
		priorDecisions := map[string]db.DuplicateDecision{}
		priorKeeperByMember := map[string]string{}
		priorRows, err := tx.QueryContext(ctx, `SELECT m.media_id, m.decision FROM duplicate_members m JOIN duplicate_groups g ON g.id = m.group_id WHERE g.workspace_id = ?`, workspaceID)
		if err != nil {
			return err
		}
		for priorRows.Next() {
			var mediaID, decision string
			if err := priorRows.Scan(&mediaID, &decision); err != nil {
				priorRows.Close()
				return err
			}
			priorDecisions[mediaID] = db.DuplicateDecision(decision)
		}
		if err := priorRows.Close(); err != nil {
			return err
		}
		keeperRows, err := tx.QueryContext(ctx, `SELECT m.media_id, g.keeper_media_id FROM duplicate_members m JOIN duplicate_groups g ON g.id = m.group_id WHERE g.workspace_id = ? AND g.group_type = ? AND g.keeper_media_id IS NOT NULL`, workspaceID, string(groupType))
		if err != nil {
			return err
		}
		for keeperRows.Next() {
			var memberID, keeperID string
			if err := keeperRows.Scan(&memberID, &keeperID); err != nil {
				keeperRows.Close()
				return err
			}
			priorKeeperByMember[memberID] = keeperID
		}
		if err := keeperRows.Close(); err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx,
			`DELETE FROM duplicate_groups WHERE workspace_id = ? AND group_type = ?`,
			workspaceID, string(groupType),
		); err != nil {
			return fmt.Errorf("repo: clear duplicate_groups: %w", err)
		}
		if _, err := tx.ExecContext(ctx, `UPDATE media_items SET duplicate_of_media_id = NULL, duplicate_of_filename = '', duplicate_similarity_pct = 0, duplicate_group_type = '' WHERE workspace_id = ? AND duplicate_group_type = ?`, workspaceID, string(groupType)); err != nil {
			return err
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
			memberIDs := make(map[string]bool, len(in.Members))
			for _, m := range in.Members {
				memberIDs[m.MediaID] = true
			}
			for _, m := range in.Members {
				if keeperID := priorKeeperByMember[m.MediaID]; keeperID != "" && memberIDs[keeperID] {
					keeper := keeperID
					g.KeeperMediaID = &keeper
					break
				}
			}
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
				if prior := priorDecisions[m.MediaID]; prior != "" {
					m.Decision = prior
				}
				if m.Decision == "" {
					m.Decision = db.DecisionUndecided
				}
				if _, err := memberStmt.ExecContext(ctx,
					g.ID, m.MediaID, m.DistanceToKeeper, string(m.Decision),
				); err != nil {
					return fmt.Errorf("repo: insert duplicate member (%s, %s): %w", g.ID, m.MediaID, err)
				}
				if g.KeeperMediaID != nil && m.MediaID != *g.KeeperMediaID {
					var keeperName string
					if err := tx.QueryRowContext(ctx, `SELECT filename FROM media_items WHERE id = ?`, *g.KeeperMediaID).Scan(&keeperName); err != nil {
						return err
					}
					pct := 100
					if g.GroupType == db.DuplicateGroupPerceptual {
						pct = 100 - m.DistanceToKeeper*100/64
					}
					if _, err := tx.ExecContext(ctx, `UPDATE media_items SET duplicate_of_media_id = ?, duplicate_of_filename = ?, duplicate_similarity_pct = ?, duplicate_group_type = ? WHERE id = ?`, *g.KeeperMediaID, keeperName, pct, string(g.GroupType), m.MediaID); err != nil {
						return err
					}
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
		UPDATE duplicate_members SET decision = ? WHERE media_id = ? AND EXISTS (SELECT 1 FROM duplicate_members selected WHERE selected.group_id = ? AND selected.media_id = ?)`,
		string(decision), mediaID, groupID, mediaID,
	)
	if err != nil {
		return fmt.Errorf("repo: set duplicate member decision: %w", err)
	}
	return requireOneRow(res)
}

// MarkDuplicateMemberKeptByMediaID clears triage state for every duplicate
// membership of a manually reassigned media item. The item remains in its
// duplicate cluster for lineage, but no longer appears as a triage candidate.
func (r *Repo) MarkDuplicateMemberKeptByMediaID(ctx context.Context, mediaID string) error {
	return r.SetDuplicateMemberDecisionByMediaID(ctx, mediaID, db.DecisionKeep)
}

// SetDuplicateMemberDecisionByMediaID sets a triage state across every
// duplicate group containing the item. Items without a duplicate membership
// are allowed for keep/undecided, which makes manual unassignment safe.
func (r *Repo) SetDuplicateMemberDecisionByMediaID(ctx context.Context, mediaID string, decision db.DuplicateDecision) error {
	if decision != db.DecisionKeep && decision != db.DecisionSkipOnApply && decision != db.DecisionQuarantine && decision != db.DecisionUndecided {
		return fmt.Errorf("repo: invalid duplicate decision %q", decision)
	}
	if decision != db.DecisionKeep {
		var isSelfLinked bool
		if err := r.sql.QueryRowContext(ctx, `
			SELECT EXISTS(SELECT 1 FROM media_items WHERE id = ? AND duplicate_of_media_id = ?)
		`, mediaID, mediaID).Scan(&isSelfLinked); err != nil {
			return fmt.Errorf("repo: check duplicate lineage: %w", err)
		}
		if isSelfLinked {
			if decision == db.DecisionUndecided {
				decision = db.DecisionKeep
			} else {
				return fmt.Errorf("repo: cannot triage an item linked as a duplicate of itself")
			}
		}
	}
	_, err := r.sql.ExecContext(ctx, `UPDATE duplicate_members SET decision = ? WHERE media_id = ?`, string(decision), mediaID)
	if err != nil {
		return fmt.Errorf("repo: set duplicate member decision by media: %w", err)
	}
	return r.SetMediaSkipOnApply(ctx, mediaID, decision == db.DecisionSkipOnApply)
}

// SetDuplicateMemberDecisionForMediaIDs applies one virtual decision to a
// batch while keeping duplicate_members and media_items.skip_on_apply aligned.
func (r *Repo) SetDuplicateMemberDecisionForMediaIDs(ctx context.Context, mediaIDs []string, decision db.DuplicateDecision) error {
	if decision != db.DecisionKeep && decision != db.DecisionSkipOnApply && decision != db.DecisionQuarantine && decision != db.DecisionUndecided {
		return fmt.Errorf("repo: invalid duplicate decision %q", decision)
	}
	if len(mediaIDs) == 0 {
		return nil
	}
	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		members, err := tx.PrepareContext(ctx, `UPDATE duplicate_members SET decision = CASE WHEN ? = 'undecided' AND EXISTS (SELECT 1 FROM media_items WHERE id = ? AND duplicate_of_media_id = ?) THEN 'keep' ELSE ? END WHERE media_id = ?`)
		if err != nil {
			return err
		}
		defer members.Close()
		skip, err := tx.PrepareContext(ctx, `UPDATE media_items SET skip_on_apply = ? WHERE id = ?`)
		if err != nil {
			return err
		}
		defer skip.Close()
		for _, id := range mediaIDs {
			if _, err := members.ExecContext(ctx, string(decision), id, id, string(decision), id); err != nil {
				return err
			}
			if _, err := skip.ExecContext(ctx, boolToInt(decision == db.DecisionSkipOnApply), id); err != nil {
				return err
			}
		}
		return nil
	})
}

// HasDuplicateMembership reports whether a media item currently belongs to a
// persisted duplicate group.
func (r *Repo) HasDuplicateMembership(ctx context.Context, mediaID string) (bool, error) {
	var exists bool
	if err := r.sql.QueryRowContext(ctx, `SELECT EXISTS(SELECT 1 FROM duplicate_members WHERE media_id = ?)`, mediaID).Scan(&exists); err != nil {
		return false, fmt.Errorf("repo: check duplicate membership: %w", err)
	}
	return exists, nil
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

// SetDuplicateGroupKeeper updates a cluster's suggested keeper and the
// automatic KEEP/duplicate decisions while preserving items already triaged.
func (r *Repo) SetDuplicateGroupKeeper(ctx context.Context, groupID, keeperID string) error {
	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		var exists int
		if err := tx.QueryRowContext(ctx, `SELECT COUNT(*) FROM duplicate_members WHERE group_id = ? AND media_id = ?`, groupID, keeperID).Scan(&exists); err != nil {
			return err
		}
		if exists == 0 {
			return fmt.Errorf("repo: keeper %q is not in duplicate group %q", keeperID, groupID)
		}
		if _, err := tx.ExecContext(ctx, `UPDATE duplicate_groups SET keeper_media_id = ? WHERE id = ?`, keeperID, groupID); err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx, `UPDATE duplicate_members SET decision = CASE WHEN media_id = ? THEN 'keep' ELSE 'undecided' END WHERE group_id = ? AND decision NOT IN ('skip_on_apply', 'quarantine')`, keeperID, groupID); err != nil {
			return err
		}
		var keeperName string
		if err := tx.QueryRowContext(ctx, `SELECT filename FROM media_items WHERE id = ?`, keeperID).Scan(&keeperName); err != nil {
			return err
		}
		if _, err := tx.ExecContext(ctx, `UPDATE media_items SET duplicate_of_media_id = ?, duplicate_of_filename = ?, duplicate_similarity_pct = 100 WHERE id = ?`, keeperID, keeperName, keeperID); err != nil {
			return err
		}
		_, err := tx.ExecContext(ctx, `UPDATE media_items SET duplicate_of_media_id = ?, duplicate_of_filename = ?, duplicate_similarity_pct = CASE WHEN duplicate_group_type = 'perceptual' THEN duplicate_similarity_pct ELSE 100 END WHERE id IN (SELECT media_id FROM duplicate_members WHERE group_id = ? AND media_id != ?)`, keeperID, keeperName, groupID, keeperID)
		return err
	})
}

// DuplicateKeeperSelection updates keeper decisions for many groups in one
// transaction. Large workspaces commonly have many small duplicate groups, so
// avoiding one transaction and validation round-trip per group keeps review
// initialization responsive.
type DuplicateKeeperSelection struct {
	GroupID    string
	KeeperID   string
	KeeperName string
}

func (r *Repo) SetDuplicateGroupKeepers(ctx context.Context, selections []DuplicateKeeperSelection) error {
	if len(selections) == 0 {
		return nil
	}
	return r.store.WithTx(ctx, func(tx *sql.Tx) error {
		groupStmt, err := tx.PrepareContext(ctx, `UPDATE duplicate_groups SET keeper_media_id = ? WHERE id = ?`)
		if err != nil {
			return err
		}
		defer groupStmt.Close()
		memberStmt, err := tx.PrepareContext(ctx, `UPDATE duplicate_members SET decision = CASE WHEN media_id = ? THEN 'keep' ELSE 'undecided' END WHERE group_id = ? AND decision NOT IN ('skip_on_apply', 'quarantine')`)
		if err != nil {
			return err
		}
		defer memberStmt.Close()
		keeperStmt, err := tx.PrepareContext(ctx, `UPDATE media_items SET duplicate_of_media_id = ?, duplicate_of_filename = ?, duplicate_similarity_pct = 100 WHERE id = ?`)
		if err != nil {
			return err
		}
		defer keeperStmt.Close()
		othersStmt, err := tx.PrepareContext(ctx, `UPDATE media_items SET duplicate_of_media_id = ?, duplicate_of_filename = ?, duplicate_similarity_pct = CASE WHEN duplicate_group_type = 'perceptual' THEN duplicate_similarity_pct ELSE 100 END WHERE id IN (SELECT media_id FROM duplicate_members WHERE group_id = ? AND media_id != ?)`)
		if err != nil {
			return err
		}
		defer othersStmt.Close()
		for _, selection := range selections {
			if _, err := groupStmt.ExecContext(ctx, selection.KeeperID, selection.GroupID); err != nil {
				return err
			}
			if _, err := memberStmt.ExecContext(ctx, selection.KeeperID, selection.GroupID); err != nil {
				return err
			}
			if _, err := keeperStmt.ExecContext(ctx, selection.KeeperID, selection.KeeperName, selection.KeeperID); err != nil {
				return err
			}
			if _, err := othersStmt.ExecContext(ctx, selection.KeeperID, selection.KeeperName, selection.GroupID, selection.KeeperID); err != nil {
				return err
			}
		}
		return nil
	})
}
