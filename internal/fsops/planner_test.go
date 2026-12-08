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
		{MediaID: "p1", WorkspaceID: ws.ID, FolderID: &review.ID, Source: db.SourceReview, ProposedRelPath: "_Review/present.jpg"},
		{MediaID: "m1", WorkspaceID: ws.ID, FolderID: &review.ID, Source: db.SourceReview, ProposedRelPath: "_Review/missing.jpg"},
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
