package repo_test

import (
	"context"
	"errors"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

func TestFolderUniqueConstraintsRulesAssignmentsAndCascades(t *testing.T) {
	ctx := context.Background()
	_, r := newTestRepo(t)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("Tree", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatalf("CreateWorkspace: %v", err)
	}

	// Root folder uniqueness must hold even though parent_id is NULL.
	root1, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Travel"})
	if err != nil {
		t.Fatalf("CreateFolder root1: %v", err)
	}
	if _, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Travel"}); err == nil {
		t.Fatal("expected error for duplicate root folder name with NULL parent_id")
	}

	root2, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Work"})
	if err != nil {
		t.Fatalf("CreateFolder root2: %v", err)
	}

	// Same child name allowed under different parents, disallowed under the same parent.
	child1, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, ParentID: &root1.ID, Name: "2026"})
	if err != nil {
		t.Fatalf("CreateFolder child1: %v", err)
	}
	if child1.Depth != 1 {
		t.Fatalf("expected auto-computed depth=1, got %d", child1.Depth)
	}
	if _, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, ParentID: &root1.ID, Name: "2026"}); err == nil {
		t.Fatal("expected error for duplicate child folder name under same parent")
	}
	if _, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, ParentID: &root2.ID, Name: "2026"}); err != nil {
		t.Fatalf("expected same child name under different parent to succeed: %v", err)
	}

	// EnsureReviewFolder and EnsureQuarantinedFolder are idempotent.
	rev1, err := r.EnsureReviewFolder(ctx, ws.ID)
	if err != nil || rev1.Name != "Review" || !rev1.IsSystem {
		t.Fatalf("EnsureReviewFolder 1: %+v err=%v", rev1, err)
	}
	rev2, err := r.EnsureReviewFolder(ctx, ws.ID)
	if err != nil || rev1.ID != rev2.ID || !rev1.IsSystem {
		t.Fatalf("EnsureReviewFolder mismatch: rev1=%+v rev2=%+v err=%v", rev1, rev2, err)
	}
	dups, err := r.EnsureQuarantinedFolder(ctx, ws.ID)
	if err != nil || dups.Name != "Quarantined" || !dups.IsSystem {
		t.Fatalf("EnsureQuarantinedFolder: %+v err=%v", dups, err)
	}
	skipped, err := r.EnsureSkippedFolder(ctx, ws.ID)
	if err != nil || skipped.Name != "Skipped" || !skipped.IsSystem {
		t.Fatalf("EnsureSkippedFolder: %+v err=%v", skipped, err)
	}

	if err := r.UpdateFolderVectors(ctx, child1.ID, []float32{0.1, 0.2}, "ViT-B-32", []float32{0.3, 0.4}, 5); err != nil {
		t.Fatalf("UpdateFolderVectors: %v", err)
	}
	updatedChild, err := r.GetFolder(ctx, child1.ID)
	if err != nil || updatedChild.SeedCount != 5 || len(updatedChild.ImageCentroid) != 2 {
		t.Fatalf("unexpected updated folder vectors: %+v err=%v", updatedChild, err)
	}

	rule, err := r.CreateRule(ctx, db.FolderRule{
		FolderID:         child1.ID,
		WorkspaceID:      ws.ID,
		Priority:         10,
		Enabled:          true,
		Extensions:       []string{".jpg", ".png"},
		DateSubfolderFmt: "YYYY/MM",
	})
	if err != nil {
		t.Fatalf("CreateRule: %v", err)
	}
	rules, err := r.ListRules(ctx, ws.ID, child1.ID)
	if err != nil || len(rules) != 1 || len(rules[0].Extensions) != 2 {
		t.Fatalf("ListRules mismatch: %+v err=%v", rules, err)
	}

	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "img1", WorkspaceID: ws.ID, SourcePath: "/src/1.jpg", Filename: "1.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "aaaa", FileModifiedAt: now},
		{ID: "img2", WorkspaceID: ws.ID, SourcePath: "/src/2.jpg", Filename: "2.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 100, XXHash64: "bbbb", FileModifiedAt: now},
	}); err != nil {
		t.Fatalf("UpsertMediaItems: %v", err)
	}

	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "img1", WorkspaceID: ws.ID, FolderID: &child1.ID, Source: db.SourceManual, Confidence: 1.0, IsSeed: true, IsLocked: true},
		{MediaID: "img2", WorkspaceID: ws.ID, FolderID: &root1.ID, Source: db.SourceAI, Confidence: 0.6, IsLocked: false},
	}, false); err != nil {
		t.Fatalf("UpsertAssignments initial: %v", err)
	}

	// Re-scoring with respectLocked=true must preserve img1 and update img2.
	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "img1", WorkspaceID: ws.ID, FolderID: &rev1.ID, Source: db.SourceReview, Confidence: 0.1},
		{MediaID: "img2", WorkspaceID: ws.ID, FolderID: &child1.ID, Source: db.SourceRule, MatchedRuleID: &rule.ID, Confidence: 1.0},
	}, true); err != nil {
		t.Fatalf("UpsertAssignments respectLocked: %v", err)
	}

	a1, _ := r.GetAssignment(ctx, "img1")
	a2, _ := r.GetAssignment(ctx, "img2")
	if *a1.FolderID != child1.ID || a1.Source != db.SourceManual || !a1.IsLocked {
		t.Fatalf("locked assignment was overwritten: %+v", a1)
	}
	if *a2.FolderID != child1.ID || a2.Source != db.SourceRule {
		t.Fatalf("unlocked assignment was not updated: %+v", a2)
	}

	// Deleting parent root1 cascades to child1 and its rule, and moves affected assignments back to Review.
	if err := r.DeleteFolder(ctx, root1.ID); err != nil {
		t.Fatalf("DeleteFolder root1: %v", err)
	}
	if _, err := r.GetFolder(ctx, child1.ID); !errors.Is(err, db.ErrNotFound) {
		t.Fatalf("expected child1 cascaded, got %v", err)
	}
	if _, err := r.GetRule(ctx, rule.ID); !errors.Is(err, db.ErrNotFound) {
		t.Fatalf("expected rule cascaded, got %v", err)
	}
	a1After, err := r.GetAssignment(ctx, "img1")
	if err != nil || a1After.FolderID == nil || *a1After.FolderID != rev1.ID ||
		a1After.Source != db.SourceReview || a1After.IsLocked || a1After.IsSeed ||
		a1After.ProposedRelPath != "Review/1.jpg" {
		t.Fatalf("expected img1 moved back to Review on folder delete, got %+v err=%v", a1After, err)
	}
	a2After, err := r.GetAssignment(ctx, "img2")
	if err != nil || a2After.FolderID == nil || *a2After.FolderID != rev1.ID || a2After.Source != db.SourceReview {
		t.Fatalf("expected img2 moved back to Review on folder delete, got %+v err=%v", a2After, err)
	}

	// Deleting workspace cascades remaining media items.
	if err := r.DeleteWorkspace(ctx, ws.ID); err != nil {
		t.Fatalf("DeleteWorkspace: %v", err)
	}
	remainingMedia, err := r.ListMediaItems(ctx, db.MediaFilter{WorkspaceID: ws.ID})
	if err != nil || len(remainingMedia) != 0 {
		t.Fatalf("expected media cascaded on workspace delete, got %d err=%v", len(remainingMedia), err)
	}
}

func TestDeleteFolderSubtreeReassignsOnlyDescendantItems(t *testing.T) {
	ctx := context.Background()
	_, r := newTestRepo(t)
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("DeleteSubtree", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatal(err)
	}
	target, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Target"})
	if err != nil {
		t.Fatal(err)
	}
	descendant, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, ParentID: &target.ID, Name: "Child"})
	if err != nil {
		t.Fatal(err)
	}
	unrelated, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Unrelated"})
	if err != nil {
		t.Fatal(err)
	}
	review, err := r.EnsureReviewFolder(ctx, ws.ID)
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "target-item", WorkspaceID: ws.ID, SourcePath: "/src/target.jpg", Filename: "target.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 1, XXHash64: "target", FileModifiedAt: now},
		{ID: "child-item", WorkspaceID: ws.ID, SourcePath: "/src/child.jpg", Filename: "child.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 1, XXHash64: "child", FileModifiedAt: now},
		{ID: "unrelated-item", WorkspaceID: ws.ID, SourcePath: "/src/unrelated.jpg", Filename: "unrelated.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 1, XXHash64: "unrelated", FileModifiedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "target-item", WorkspaceID: ws.ID, FolderID: &target.ID, Source: db.SourceManual, Confidence: 0.9, Margin: 0.4, IsSeed: true, IsLocked: true, ProposedRelPath: "Target/target.jpg"},
		{MediaID: "child-item", WorkspaceID: ws.ID, FolderID: &descendant.ID, Source: db.SourceAI, Confidence: 0.8, Margin: 0.3, ProposedRelPath: "Target/Child/child.jpg"},
		{MediaID: "unrelated-item", WorkspaceID: ws.ID, FolderID: &unrelated.ID, Source: db.SourceRule, Confidence: 1, Margin: 1, ProposedRelPath: "Unrelated/unrelated.jpg"},
	}, false); err != nil {
		t.Fatal(err)
	}

	result, err := r.DeleteFolderSubtree(ctx, ws.ID, target.ID)
	if err != nil {
		t.Fatalf("DeleteFolderSubtree: %v", err)
	}
	deleted := map[string]bool{}
	for _, id := range result.DeletedFolderIDs {
		deleted[id] = true
	}
	if len(deleted) != 2 || !deleted[target.ID] || !deleted[descendant.ID] || result.ReviewFolderID != review.ID {
		t.Fatalf("unexpected subtree result: %+v", result)
	}
	wantPaths := map[string]string{"target-item": "Review/target.jpg", "child-item": "Review/child.jpg"}
	for id, wantPath := range wantPaths {
		a, err := r.GetAssignment(ctx, id)
		if err != nil || a.FolderID == nil || *a.FolderID != review.ID || a.Source != db.SourceReview ||
			a.Confidence != 0 || a.Margin != 0 || a.IsSeed || a.IsLocked || a.ProposedRelPath != wantPath {
			t.Fatalf("expected %s reassigned with Review metadata, got %+v err=%v", id, a, err)
		}
	}
	kept, err := r.GetAssignment(ctx, "unrelated-item")
	if err != nil || kept.FolderID == nil || *kept.FolderID != unrelated.ID || kept.Source != db.SourceRule || kept.ProposedRelPath != "Unrelated/unrelated.jpg" {
		t.Fatalf("unrelated assignment was modified: %+v err=%v", kept, err)
	}
}

func TestDuplicateGroups(t *testing.T) {
	ctx := context.Background()
	_, r := newTestRepo(t)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("DupTest", []string{"/src"}, "/dst"))
	if err != nil {
		t.Fatalf("CreateWorkspace: %v", err)
	}
	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "d1", WorkspaceID: ws.ID, SourcePath: "/src/1.jpg", Filename: "1.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 500, XXHash64: "samehash", FileModifiedAt: now},
		{ID: "d2", WorkspaceID: ws.ID, SourcePath: "/src/2.jpg", Filename: "2.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 500, XXHash64: "samehash", FileModifiedAt: now},
	}); err != nil {
		t.Fatalf("UpsertMediaItems: %v", err)
	}

	keeper := "d1"
	if err := r.ReplaceDuplicateGroups(ctx, ws.ID, db.DuplicateGroupExact, []db.DuplicateGroupInput{
		{
			Group: db.DuplicateGroup{ID: "g1", SignatureKey: "samehash", KeeperMediaID: &keeper},
			Members: []db.DuplicateMember{
				{MediaID: "d1", DistanceToKeeper: 0, Decision: db.DecisionKeep},
				{MediaID: "d2", DistanceToKeeper: 0, Decision: db.DecisionQuarantine},
			},
		},
	}); err != nil {
		t.Fatalf("ReplaceDuplicateGroups: %v", err)
	}

	groups, err := r.ListDuplicateGroups(ctx, ws.ID, db.DuplicateGroupExact, true)
	if err != nil || len(groups) != 1 || len(groups[0].Members) != 2 {
		t.Fatalf("unexpected duplicate groups: %+v err=%v", groups, err)
	}
	if err := r.SetDuplicateGroupKeepers(ctx, []repo.DuplicateKeeperSelection{{GroupID: "g1", KeeperID: "d1", KeeperName: "1.jpg"}}); err != nil {
		t.Fatalf("SetDuplicateGroupKeepers: %v", err)
	}
	if err := r.SetDuplicateMemberDecision(ctx, "g1", "d1", db.DecisionQuarantine); err != nil {
		t.Fatalf("designated keeper should remain directly toggleable: %v", err)
	}
	if err := r.SetDuplicateMemberDecision(ctx, "g1", "d1", db.DecisionKeep); err != nil {
		t.Fatalf("restore designated keeper: %v", err)
	}

	if err := r.SetDuplicateMemberDecision(ctx, "g1", "d2", db.DecisionKeep); err != nil {
		t.Fatalf("SetDuplicateMemberDecision: %v", err)
	}
	if err := r.SetDuplicateGroupResolved(ctx, "g1", &keeper, true); err != nil {
		t.Fatalf("SetDuplicateGroupResolved: %v", err)
	}
	unresolved, err := r.ListDuplicateGroups(ctx, ws.ID, db.DuplicateGroupExact, true)
	if err != nil || len(unresolved) != 0 {
		t.Fatalf("expected 0 unresolved groups, got %d err=%v", len(unresolved), err)
	}
	if err := r.ReplaceDuplicateGroups(ctx, ws.ID, db.DuplicateGroupExact, []db.DuplicateGroupInput{{
		Group:   db.DuplicateGroup{ID: "g2", SignatureKey: "samehash", KeeperMediaID: &keeper},
		Members: []db.DuplicateMember{{MediaID: "d1", Decision: db.DecisionKeep}, {MediaID: "d2", Decision: db.DecisionUndecided}},
	}}); err != nil {
		t.Fatalf("replace duplicate group preserving multiple keepers: %v", err)
	}
	groups, err = r.ListDuplicateGroups(ctx, ws.ID, db.DuplicateGroupExact, false)
	if err != nil || len(groups) != 1 {
		t.Fatalf("reloaded duplicate groups: %+v err=%v", groups, err)
	}
	for _, member := range groups[0].Members {
		if member.Decision != db.DecisionKeep {
			t.Fatalf("KEEP decision must persist across rescans; member=%+v", member)
		}
	}

	selfID := "d3"
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{{
		ID: selfID, WorkspaceID: ws.ID, SourcePath: "/src/3.jpg", Filename: "3.jpg", Extension: ".jpg",
		MediaType: db.MediaTypeImage, SizeBytes: 500, XXHash64: "samehash", FileModifiedAt: now,
		DuplicateOfMediaID: &selfID,
	}}); err != nil {
		t.Fatalf("insert self-linked item: %v", err)
	}
	if err := r.ReplaceDuplicateGroups(ctx, ws.ID, db.DuplicateGroupExact, nil); err != nil {
		t.Fatalf("clear prior group before self-link check: %v", err)
	}
	if err := r.ReplaceDuplicateGroups(ctx, ws.ID, db.DuplicateGroupExact, []db.DuplicateGroupInput{{
		Group:   db.DuplicateGroup{ID: "g3", SignatureKey: "samehash", KeeperMediaID: &selfID},
		Members: []db.DuplicateMember{{MediaID: selfID, Decision: db.DecisionKeep}, {MediaID: "d1", Decision: db.DecisionUndecided}},
	}}); err != nil {
		t.Fatalf("insert group with self-linked member: %v", err)
	}
	if err := r.SetDuplicateMemberDecision(ctx, "g3", selfID, db.DecisionUndecided); err != nil {
		t.Fatalf("suggested keeper must remain editable in review: %v", err)
	}
	groups, err = r.ListDuplicateGroups(ctx, ws.ID, db.DuplicateGroupExact, false)
	if err != nil || len(groups) != 1 {
		t.Fatalf("read group after changing keeper decision: %+v err=%v", groups, err)
	}
	for _, member := range groups[0].Members {
		if member.MediaID == selfID && member.Decision != db.DecisionUndecided {
			t.Fatalf("expected keeper's virtual decision to be editable, got %+v", member)
		}
	}
}
