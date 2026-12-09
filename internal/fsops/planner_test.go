package fsops_test

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
	"github.com/AutoAsteroid/ai-media-organizer/internal/fsops"
	"github.com/AutoAsteroid/ai-media-organizer/internal/scanner"
)

func TestPlanApplyCollisionsAndCompanions(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	root := t.TempDir()
	srcA := filepath.Join(root, "srcA")
	srcB := filepath.Join(root, "srcB")
	dst := filepath.Join(root, "dst")
	for _, d := range []string{srcA, srcB, filepath.Join(dst, "Travel")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	// Pre-existing file on disk in dst/Travel/photo.jpg -> triggers collision (1).
	if err := os.WriteFile(filepath.Join(dst, "Travel", "photo.jpg"), []byte("existing"), 0o644); err != nil {
		t.Fatal(err)
	}

	// Two queued source files also named photo.jpg (one with .xmp companion, one with .aae).
	p1 := filepath.Join(srcA, "photo.jpg")
	p1XMP := filepath.Join(srcA, "photo.xmp")
	p2 := filepath.Join(srcB, "photo.jpg")
	p2AAE := filepath.Join(srcB, "photo.aae")
	for p, body := range map[string]string{
		p1:    "img1",
		p1XMP: "<xmp1/>",
		p2:    "img2-longer",
		p2AAE: "<aae2/>",
	} {
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	h1, _ := scanner.ComputeXXHash64(p1)
	h2, _ := scanner.ComputeXXHash64(p2)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("PlanTest", []string{srcA, srcB}, dst))
	if err != nil {
		t.Fatal(err)
	}
	travel, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Travel"})
	if err != nil {
		t.Fatal(err)
	}

	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "m1", WorkspaceID: ws.ID, SourcePath: p1, Filename: "photo.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 4, XXHash64: h1, FileModifiedAt: now},
		{ID: "m2", WorkspaceID: ws.ID, SourcePath: p2, Filename: "photo.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 11, XXHash64: h2, FileModifiedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "m1", WorkspaceID: ws.ID, FolderID: &travel.ID, Source: db.SourceAI, ProposedRelPath: "Travel/photo.jpg"},
		{MediaID: "m2", WorkspaceID: ws.ID, FolderID: &travel.ID, Source: db.SourceAI, ProposedRelPath: "Travel/photo.jpg"},
	}, false); err != nil {
		t.Fatal(err)
	}

	plan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{})
	if err != nil {
		t.Fatalf("PlanApply: %v", err)
	}
	if plan.TotalFiles != 2 || plan.TotalCompanions != 2 || len(plan.Collisions) != 2 {
		t.Fatalf("unexpected plan counts: files=%d companions=%d collisions=%d (%+v)",
			plan.TotalFiles, plan.TotalCompanions, len(plan.Collisions), plan.Collisions)
	}

	// Verify m1 became "photo (1).jpg" + "photo (1).xmp" and m2 became "photo (2).jpg" + "photo (2).aae".
	if filepath.Base(plan.Operations[0].DstPath) != "photo (1).jpg" {
		t.Fatalf("expected photo (1).jpg, got %s", plan.Operations[0].DstPath)
	}
	if filepath.Base(plan.Operations[0].Companions[0].DstPath) != "photo (1).xmp" {
		t.Fatalf("expected companion photo (1).xmp, got %s", plan.Operations[0].Companions[0].DstPath)
	}
	if filepath.Base(plan.Operations[1].DstPath) != "photo (2).jpg" {
		t.Fatalf("expected photo (2).jpg, got %s", plan.Operations[1].DstPath)
	}
	if filepath.Base(plan.Operations[1].Companions[0].DstPath) != "photo (2).aae" {
		t.Fatalf("expected companion photo (2).aae, got %s", plan.Operations[1].Companions[0].DstPath)
	}
}

func TestDuplicateVirtualTriageAndApplyUndo(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	root := t.TempDir()
	src := filepath.Join(root, "src")
	dst := filepath.Join(root, "dst")
	_ = os.MkdirAll(src, 0o755)
	for name, body := range map[string]string{"keep.jpg": "keeper", "skip.jpg": "skipped", "quarantine.jpg": "quarantine"} {
		if err := os.WriteFile(filepath.Join(src, name), []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("Triage", []string{src}, dst))
	if err != nil {
		t.Fatal(err)
	}
	f, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Photos"})
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	items := []db.MediaItem{}
	for id, name := range map[string]string{"k": "keep.jpg", "s": "skip.jpg", "q": "quarantine.jpg"} {
		p := filepath.Join(src, name)
		h, _ := scanner.ComputeXXHash64(p)
		items = append(items, db.MediaItem{ID: id, WorkspaceID: ws.ID, SourcePath: p, Filename: name, Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 9, XXHash64: h, FileModifiedAt: now, SkipOnApply: id == "s"})
	}
	if err := r.UpsertMediaItems(ctx, items); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{{MediaID: "k", WorkspaceID: ws.ID, FolderID: &f.ID, Source: db.SourceAI, ProposedRelPath: "Photos/keep.jpg"}, {MediaID: "s", WorkspaceID: ws.ID, FolderID: &f.ID, Source: db.SourceAI, ProposedRelPath: "Photos/skip.jpg"}, {MediaID: "q", WorkspaceID: ws.ID, FolderID: &f.ID, Source: db.SourceAI, ProposedRelPath: "Photos/quarantine.jpg"}}, false); err != nil {
		t.Fatal(err)
	}
	keeper := "k"
	if err := r.ReplaceDuplicateGroups(ctx, ws.ID, db.DuplicateGroupExact, []db.DuplicateGroupInput{{Group: db.DuplicateGroup{ID: "g", WorkspaceID: ws.ID, GroupType: db.DuplicateGroupExact, SignatureKey: "sig", KeeperMediaID: &keeper}, Members: []db.DuplicateMember{{MediaID: "k", Decision: db.DecisionKeep}, {MediaID: "s", Decision: db.DecisionSkipOnApply}, {MediaID: "q", Decision: db.DecisionQuarantine}}}}); err != nil {
		t.Fatal(err)
	}
	plan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if plan.TotalFiles != 2 {
		t.Fatalf("skip_on_apply must leave one file out of Apply, got %d", plan.TotalFiles)
	}
	if plan.SkippedCount != 1 || plan.QuarantineCount != 1 {
		t.Fatalf("expected apply summary to count one skipped and one quarantined duplicate, got skipped=%d quarantine=%d", plan.SkippedCount, plan.QuarantineCount)
	}
	var quarantineOp *fsops.PlannedOp
	for i := range plan.Operations {
		if plan.Operations[i].MediaID == "q" {
			quarantineOp = &plan.Operations[i]
		}
	}
	if quarantineOp == nil || filepath.Base(filepath.Dir(quarantineOp.DstPath)) != "Quarantined" {
		t.Fatalf("quarantine decision must target Quarantined/: %+v", quarantineOp)
	}
	res, err := fsops.ExecuteApply(ctx, r, plan, nil)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dst, "Quarantined", "quarantine.jpg")); err != nil {
		t.Fatalf("quarantine-on-apply was not executed: %v", err)
	}
	if _, err := os.Stat(filepath.Join(src, "skip.jpg")); err != nil {
		t.Fatalf("skipped source must remain untouched: %v", err)
	}
	ops, err := r.ListBatchOperations(ctx, res.Batch.ID, false)
	if err != nil || len(ops) == 0 {
		t.Fatalf("expected operations_log records: %d %v", len(ops), err)
	}
	undo, err := fsops.UndoBatch(ctx, r, res.Batch.ID, nil)
	if err != nil || undo.Status != db.BatchStatusUndone {
		t.Fatalf("undo quarantine Apply: %+v %v", undo, err)
	}
	if _, err := os.Stat(filepath.Join(src, "quarantine.jpg")); err != nil {
		t.Fatalf("Undo did not restore quarantined source: %v", err)
	}
	if err := r.SetDuplicateMemberDecision(ctx, "g", "s", db.DecisionUndecided); err != nil {
		t.Fatal(err)
	}
	if err := r.SetMediaSkipOnApply(ctx, "s", false); err != nil {
		t.Fatal(err)
	}
	restored, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{})
	if err != nil || restored.TotalFiles != 3 {
		t.Fatalf("restored duplicate should return to Apply queue: files=%d err=%v", restored.TotalFiles, err)
	}
	if err := r.SetDuplicateMemberDecision(ctx, "g", "k", db.DecisionQuarantine); err != nil {
		t.Fatalf("designated keeper should be toggleable into quarantine: %v", err)
	}
	keeperQuarantinePlan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{})
	if err != nil || keeperQuarantinePlan.QuarantineCount != 2 {
		t.Fatalf("Apply should include quarantined primary keeper and duplicate: quarantine=%d err=%v", keeperQuarantinePlan.QuarantineCount, err)
	}
	keeperQuarantined := false
	for _, op := range keeperQuarantinePlan.Operations {
		if op.MediaID == "k" && filepath.Base(filepath.Dir(op.DstPath)) == "Quarantined" {
			keeperQuarantined = true
		}
	}
	if !keeperQuarantined {
		t.Fatal("primary keeper marked for quarantine must be planned into Quarantined/")
	}
}

func TestPlanApplyFlagsMissingSourcesAndAllReviewGuardrail(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	root := t.TempDir()
	src := filepath.Join(root, "src")
	dst := filepath.Join(root, "dst")
	if err := os.MkdirAll(src, 0o755); err != nil {
		t.Fatal(err)
	}

	presentPath := filepath.Join(src, "present.jpg")
	missingPath := filepath.Join(src, "missing.jpg")
	if err := os.WriteFile(presentPath, []byte("present-bytes"), 0o644); err != nil {
		t.Fatal(err)
	}

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("PlanGuardrail", []string{src}, dst))
	if err != nil {
		t.Fatal(err)
	}
	review, err := r.EnsureReviewFolder(ctx, ws.ID)
	if err != nil {
		t.Fatal(err)
	}

	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "p1", WorkspaceID: ws.ID, SourcePath: presentPath, Filename: "present.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 13, XXHash64: "h1", FileModifiedAt: now},
		{ID: "m1", WorkspaceID: ws.ID, SourcePath: missingPath, Filename: "missing.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 13, XXHash64: "h2", FileModifiedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "p1", WorkspaceID: ws.ID, FolderID: &review.ID, Source: db.SourceReview, ProposedRelPath: "Review/present.jpg"},
		{MediaID: "m1", WorkspaceID: ws.ID, FolderID: &review.ID, Source: db.SourceReview, ProposedRelPath: "Review/missing.jpg"},
	}, false); err != nil {
		t.Fatal(err)
	}

	plan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{Mode: db.ApplyModeMove})
	if err != nil {
		t.Fatalf("PlanApply: %v", err)
	}
	if plan.TotalFiles != 1 || len(plan.Operations) != 1 || plan.Operations[0].MediaID != "p1" {
		t.Fatalf("expected only existing present.jpg planned, got %+v", plan.Operations)
	}
	if len(plan.MissingSources) != 1 || plan.MissingSources[0].MediaID != "m1" {
		t.Fatalf("expected 1 MissingSources entry for missing.jpg, got %+v", plan.MissingSources)
	}
	if !plan.AllReviewUnclassified || plan.ReviewCount != 1 || plan.EmbeddedCount != 0 {
		t.Fatalf("expected AllReviewUnclassified=true with 0 embeddings, got %+v", plan)
	}
}

func TestDefaultCopyAndDestToDestAlwaysMove(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	root := t.TempDir()
	extSrc := filepath.Join(root, "ext_src")
	dst := filepath.Join(root, "dst")
	dstSub := filepath.Join(dst, "Inbox")
	if err := os.MkdirAll(extSrc, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dstSub, 0o755); err != nil {
		t.Fatal(err)
	}

	extFile := filepath.Join(extSrc, "ext.jpg")
	dstFile := filepath.Join(dstSub, "internal.jpg")
	if err := os.WriteFile(extFile, []byte("external-bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dstFile, []byte("dest-bytes"), 0o644); err != nil {
		t.Fatal(err)
	}
	hExt, _ := scanner.ComputeXXHash64(extFile)
	hDst, _ := scanner.ComputeXXHash64(dstFile)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("MixedApply", []string{extSrc, dstSub}, dst))
	if err != nil {
		t.Fatal(err)
	}
	if ws.ApplyMode != db.ApplyModeCopy {
		t.Fatalf("expected DefaultWorkspace ApplyMode=copy, got %q", ws.ApplyMode)
	}
	sorted, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Sorted"})
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "ext1", WorkspaceID: ws.ID, SourcePath: extFile, Filename: "ext.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 14, XXHash64: hExt, FileModifiedAt: now},
		{ID: "dst1", WorkspaceID: ws.ID, SourcePath: dstFile, Filename: "internal.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: 10, XXHash64: hDst, FileModifiedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "ext1", WorkspaceID: ws.ID, FolderID: &sorted.ID, Source: db.SourceAI, ProposedRelPath: "Sorted/ext.jpg"},
		{MediaID: "dst1", WorkspaceID: ws.ID, FolderID: &sorted.ID, Source: db.SourceAI, ProposedRelPath: "Sorted/internal.jpg"},
	}, false); err != nil {
		t.Fatal(err)
	}

	// Empty ApplyOptions defaults to Copy for external sources, while Dest -> Dest forces Move.
	plan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{})
	if err != nil {
		t.Fatalf("PlanApply: %v", err)
	}
	if plan.Mode != db.ApplyModeCopy || plan.CopyCount != 1 || plan.MoveCount != 1 || plan.DestToDestMoveCount != 1 {
		t.Fatalf("unexpected mixed plan summary: %+v", plan)
	}
	opByID := make(map[string]fsops.PlannedOp, len(plan.Operations))
	for _, op := range plan.Operations {
		opByID[op.MediaID] = op
	}
	if opByID["ext1"].OpType != db.OpCopy || opByID["dst1"].OpType != db.OpMove {
		t.Fatalf("expected ext1=copy and dst1=move, got ext1=%s dst1=%s", opByID["ext1"].OpType, opByID["dst1"].OpType)
	}

	res, err := fsops.ExecuteApply(ctx, r, plan, nil)
	if err != nil || res.Failed != 0 || res.Succeeded != 2 {
		t.Fatalf("ExecuteApply mixed: %+v err=%v", res, err)
	}
	if res.Batch.ApplyMode != "copy" {
		t.Fatalf("expected batch ApplyMode=copy, got %q", res.Batch.ApplyMode)
	}
	logs, err := r.ListBatchOperations(ctx, res.Batch.ID, false)
	if err != nil {
		t.Fatalf("ListBatchOperations: %v", err)
	}
	opLogByMedia := make(map[string]db.OpType)
	for _, l := range logs {
		if l.MediaID != nil && !l.IsCompanion {
			opLogByMedia[*l.MediaID] = l.OpType
		}
	}
	if opLogByMedia["ext1"] != db.OpCopy || opLogByMedia["dst1"] != db.OpMove {
		t.Fatalf("expected operations_log ext1=copy and dst1=move, got %+v", opLogByMedia)
	}

	sortedExt := filepath.Join(dst, "Sorted", "ext.jpg")
	sortedDst := filepath.Join(dst, "Sorted", "internal.jpg")
	if _, err := os.Stat(extFile); err != nil {
		t.Fatal("expected external source ext.jpg preserved in copy mode")
	}
	if _, err := os.Stat(sortedExt); err != nil {
		t.Fatal("expected copied Sorted/ext.jpg on disk")
	}
	if _, err := os.Stat(dstFile); !os.IsNotExist(err) {
		t.Fatal("expected dest-to-dest source Inbox/internal.jpg moved away")
	}
	if _, err := os.Stat(sortedDst); err != nil {
		t.Fatal("expected moved Sorted/internal.jpg on disk")
	}

	// Re-planning immediately in default Copy mode must recognize ext1 is already synced
	// and report 0 pending files & 0 collisions instead of creating "ext (1).jpg".
	replan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{})
	if err != nil {
		t.Fatalf("replan after apply: %v", err)
	}
	if replan.TotalFiles != 0 || len(replan.Collisions) != 0 || replan.AlreadySyncedCount != 1 {
		t.Fatalf("expected TotalFiles=0 Collisions=0 AlreadySyncedCount=1 on replan, got %+v", replan)
	}

	undoRes, err := fsops.UndoBatch(ctx, r, res.Batch.ID, nil)
	if err != nil || undoRes.Status != db.BatchStatusUndone {
		t.Fatalf("UndoBatch mixed: %+v err=%v", undoRes, err)
	}
	if _, err := os.Stat(sortedExt); !os.IsNotExist(err) {
		t.Fatal("expected copied Sorted/ext.jpg removed on Undo")
	}
	if _, err := os.Stat(dstFile); err != nil {
		t.Fatal("expected dest-to-dest Inbox/internal.jpg restored on Undo")
	}
}

func TestPlanApplyReplanSkipsAutoRenamedCopies(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)

	root := t.TempDir()
	srcA := filepath.Join(root, "srcA")
	srcB := filepath.Join(root, "srcB")
	srcC := filepath.Join(root, "srcC")
	dst := filepath.Join(root, "dst")
	for _, d := range []string{srcA, srcB, srcC, dst} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}

	pA := filepath.Join(srcA, "022.jpg")
	pB := filepath.Join(srcB, "022.jpg")
	pBXMP := filepath.Join(srcB, "022.xmp")
	pC := filepath.Join(srcC, "022.jpg")
	for p, body := range map[string]string{
		pA:    "first-022",
		pB:    "second-022-different",
		pBXMP: "<x:xmpmeta/>",
		pC:    "third-022-brand-new",
	} {
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	hA, _ := scanner.ComputeXXHash64(pA)
	hB, _ := scanner.ComputeXXHash64(pB)
	hC, _ := scanner.ComputeXXHash64(pC)

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("CollisionReplan", []string{srcA, srcB, srcC}, dst))
	if err != nil {
		t.Fatal(err)
	}
	other, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Other"})
	if err != nil {
		t.Fatal(err)
	}
	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "mA", WorkspaceID: ws.ID, SourcePath: pA, Filename: "022.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: int64(len("first-022")), XXHash64: hA, FileModifiedAt: now},
		{ID: "mB", WorkspaceID: ws.ID, SourcePath: pB, Filename: "022.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: int64(len("second-022-different")), XXHash64: hB, FileModifiedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "mA", WorkspaceID: ws.ID, FolderID: &other.ID, Source: db.SourceAI, ProposedRelPath: "Other/022.jpg"},
		{MediaID: "mB", WorkspaceID: ws.ID, FolderID: &other.ID, Source: db.SourceAI, ProposedRelPath: "Other/022.jpg"},
	}, false); err != nil {
		t.Fatal(err)
	}

	plan1, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{})
	if err != nil {
		t.Fatalf("PlanApply initial: %v", err)
	}
	if plan1.TotalFiles != 2 || len(plan1.Collisions) != 1 {
		t.Fatalf("expected 2 initial ops & 1 collision entry, got files=%d col=%d", plan1.TotalFiles, len(plan1.Collisions))
	}
	if res1, err := fsops.ExecuteApply(ctx, r, plan1, nil); err != nil || res1.Failed != 0 || res1.Succeeded != 3 {
		t.Fatalf("ExecuteApply initial: %+v err=%v", res1, err)
	}

	// Re-plan immediately: both 022.jpg and auto-renamed 022 (1).jpg + 022 (1).xmp must be recognized as synced.
	replan, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{})
	if err != nil {
		t.Fatalf("PlanApply after collision copy: %v", err)
	}
	if replan.TotalFiles != 0 || len(replan.Collisions) != 0 || replan.AlreadySyncedCount != 2 {
		t.Fatalf("expected TotalFiles=0 Collisions=0 AlreadySyncedCount=2, got %+v", replan)
	}

	// Adding a third distinct 022.jpg still collides cleanly into 022 (2).jpg without duplicating mA or mB.
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "mC", WorkspaceID: ws.ID, SourcePath: pC, Filename: "022.jpg", Extension: ".jpg", MediaType: db.MediaTypeImage, SizeBytes: int64(len("third-022-brand-new")), XXHash64: hC, FileModifiedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{
		{MediaID: "mC", WorkspaceID: ws.ID, FolderID: &other.ID, Source: db.SourceAI, ProposedRelPath: "Other/022.jpg"},
	}, false); err != nil {
		t.Fatal(err)
	}

	plan3, err := fsops.PlanApply(ctx, r, ws, fsops.ApplyOptions{})
	if err != nil {
		t.Fatalf("PlanApply with 3rd file: %v", err)
	}
	if plan3.TotalFiles != 1 || plan3.AlreadySyncedCount != 2 || len(plan3.Operations) != 1 || filepath.Base(plan3.Operations[0].DstPath) != "022 (2).jpg" {
		t.Fatalf("expected only 022 (2).jpg planned with 2 already synced, got %+v", plan3)
	}
}
