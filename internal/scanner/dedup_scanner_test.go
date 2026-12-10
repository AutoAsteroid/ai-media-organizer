package scanner_test

import (
	"context"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
	"github.com/AutoAsteroid/ai-media-organizer/internal/scanner"
)

func TestSelectKeeperTieBreakerAndCustomPriority(t *testing.T) {
	wSmall, hSmall := 800, 600
	wBig, hBig := 1920, 1080
	tOld := time.Date(2020, 1, 1, 0, 0, 0, 0, time.UTC)
	tNew := time.Date(2024, 1, 1, 0, 0, 0, 0, time.UTC)

	candidates := []db.MediaItem{
		{ID: "lowres", SourcePath: "/src/a.jpg", SizeBytes: 5000, Width: &wSmall, Height: &hSmall, FileModifiedAt: tOld},
		{ID: "hires", SourcePath: "/src/very/long/path/b.jpg", SizeBytes: 2000, Width: &wBig, Height: &hBig, FileModifiedAt: tNew},
		{ID: "dest", SourcePath: "/dst/c.jpg", IsDestinationExisting: true, SizeBytes: 1000, Width: &wSmall, Height: &hSmall, FileModifiedAt: tNew},
	}

	// Default priority prefers existing destination file first.
	keeper := scanner.SelectKeeper(candidates, nil)
	if keeper.ID != "dest" {
		t.Fatalf("expected existing destination item 'dest' to win, got %q", keeper.ID)
	}

	// Custom priority: largest byte size -> shortest path.
	customKeeper := scanner.SelectKeeper(candidates, []scanner.TieBreakerCriterion{
		scanner.TieLargestSize,
		scanner.TieShortestPath,
	})
	if customKeeper.ID != "lowres" {
		t.Fatalf("expected largest size item 'lowres' to win under custom priority, got %q", customKeeper.ID)
	}
}

func TestPerceptualClusteringExcludeExactAndSliderRecompute(t *testing.T) {
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatalf("OpenMemory: %v", err)
	}
	defer store.Close()
	r := repo.New(store)
	ctx := context.Background()

	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("ScanTest", nil, ""))
	if err != nil {
		t.Fatalf("CreateWorkspace: %v", err)
	}

	tmp := t.TempDir()
	src := filepath.Join(tmp, "src")
	dst := filepath.Join(tmp, "dst")
	if err := os.MkdirAll(src, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dst, 0o755); err != nil {
		t.Fatal(err)
	}
	ws.SourcePaths = []string{src}
	ws.DestinationPath = dst
	ws.IndexExistingDest = true
	if err := r.UpdateWorkspace(ctx, ws); err != nil {
		t.Fatal(err)
	}

	// Write two exact byte-identical PNGs + one perceptually similar resized PNG + one distinct PNG + one PDF.
	imgBig := makeGradient(256, 256, false)
	imgResized := makeGradient(128, 128, false)
	imgDifferent := makeCheckerboard(256, 256, color.RGBA{R: 10, G: 20, B: 30, A: 255})

	p1 := filepath.Join(src, "photo.png")
	p2 := filepath.Join(dst, "photo_already_sorted.png")
	p3 := filepath.Join(src, "photo_small.png")
	p4 := filepath.Join(src, "distinct.png")
	p5 := filepath.Join(src, "invoice.pdf")

	for path, im := range map[string]image.Image{p1: imgBig, p2: imgBig, p3: imgResized, p4: imgDifferent} {
		f, err := os.Create(path)
		if err != nil {
			t.Fatal(err)
		}
		if err := png.Encode(f, im); err != nil {
			_ = f.Close()
			t.Fatal(err)
		}
		_ = f.Close()
	}
	if err := os.WriteFile(p5, []byte("%PDF-1.4"), 0o644); err != nil {
		t.Fatal(err)
	}

	cfg := scanner.DefaultConfig(ws.ID)
	cfg.ThumbnailDir = filepath.Join(tmp, "thumbs")
	var phases []string
	cfg.ProgressFn = func(p scanner.ScanProgress) {
		if len(phases) == 0 || phases[len(phases)-1] != p.Phase {
			phases = append(phases, p.Phase)
		}
	}

	sc := scanner.New(r, cfg)
	res, err := sc.ScanWorkspace(ctx, ws)
	if err != nil {
		t.Fatalf("ScanWorkspace: %v", err)
	}
	if len(res.Errors) != 0 {
		t.Fatalf("unexpected scan errors: %+v", res.Errors)
	}
	if res.TotalDiscovered != 5 || res.ProcessedCount != 5 {
		t.Fatalf("expected 5 discovered & processed, got %+v", res)
	}
	if res.ExactGroups != 1 {
		t.Fatalf("expected 1 exact duplicate group, got %d", res.ExactGroups)
	}
	if res.PerceptualGroups != 1 {
		t.Fatalf("expected 1 perceptual duplicate group, got %d", res.PerceptualGroups)
	}

	// Verify exact group chose destination-existing p2 as keeper.
	exactGroups, err := r.ListDuplicateGroups(ctx, ws.ID, db.DuplicateGroupExact, false)
	if err != nil || len(exactGroups) != 1 {
		t.Fatalf("ListDuplicateGroups exact: %+v err=%v", exactGroups, err)
	}
	keeperItem, err := r.GetMediaItem(ctx, *exactGroups[0].Group.KeeperMediaID)
	if err != nil || !keeperItem.IsDestinationExisting {
		t.Fatalf("expected destination item as exact keeper, got %+v err=%v", keeperItem, err)
	}

	// Re-scan must preserve existing MediaItem IDs.
	res2, err := sc.ScanWorkspace(ctx, ws)
	if err != nil || res2.ProcessedCount != 5 {
		t.Fatalf("re-ScanWorkspace: %+v err=%v", res2, err)
	}

	// Dragging similarity slider to 100% (MaxHamming=0) may split resized from full-size;
	// dragging to 50% (loose) should keep them grouped.
	strictPct := 100
	strictGroups, err := sc.RecomputePerceptualDuplicates(ctx, ws.ID, scanner.PerceptualConfig{
		SimilarityPercent:      &strictPct,
		Mode:                   scanner.MatchBothAverage,
		ExcludeExactDuplicates: true,
	})
	if err != nil {
		t.Fatalf("RecomputePerceptualDuplicates strict: %v", err)
	}
	_ = strictGroups

	loosePct := 75
	looseGroups, err := sc.RecomputePerceptualDuplicates(ctx, ws.ID, scanner.PerceptualConfig{
		SimilarityPercent:      &loosePct,
		Mode:                   scanner.MatchBothAverage,
		ExcludeExactDuplicates: true,
	})
	if err != nil || len(looseGroups) != 1 {
		t.Fatalf("expected 1 perceptual group at 75%% similarity, got %d err=%v", len(looseGroups), err)
	}

	// Items residing inside <dst>/Quarantined/ must be excluded from perceptual hashing even if marked active,
	// and deleting p3 on disk + re-scanning must clear the perceptual group cleanly.
	if err := os.Remove(p3); err != nil {
		t.Fatal(err)
	}
	dupDir := filepath.Join(dst, "Quarantined")
	if err := os.MkdirAll(dupDir, 0o755); err != nil {
		t.Fatal(err)
	}
	dupCopy := filepath.Join(dupDir, "quarantined_copy.png")
	fDup, err := os.Create(dupCopy)
	if err != nil {
		t.Fatal(err)
	}
	_ = png.Encode(fDup, imgBig)
	_ = fDup.Close()
	ph := scanner.ComputePHash64(imgBig)
	dh := scanner.ComputeDHash64(imgBig)
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{{
		ID:             "dup_dir_item",
		WorkspaceID:    ws.ID,
		SourcePath:     dupCopy,
		Filename:       "quarantined_copy.png",
		Extension:      ".png",
		MediaType:      db.MediaTypeImage,
		SizeBytes:      100,
		XXHash64:       "distincthash",
		PHash64:        &ph,
		DHash64:        &dh,
		FileModifiedAt: time.Now().UTC(),
	}}); err != nil {
		t.Fatal(err)
	}
	res3, err := sc.ScanWorkspace(ctx, ws)
	if err != nil {
		t.Fatalf("ScanWorkspace after delete: %v", err)
	}
	if res3.PerceptualGroups != 0 {
		t.Fatalf("expected 0 perceptual groups when p3 is deleted and only Quarantined/ has copy, got %d", res3.PerceptualGroups)
	}
	afterRecompute, err := sc.RecomputePerceptualDuplicates(ctx, ws.ID, scanner.PerceptualConfig{
		SimilarityPercent:      &loosePct,
		Mode:                   scanner.MatchBothAverage,
		ExcludeExactDuplicates: true,
	})
	if err != nil || len(afterRecompute) != 0 {
		t.Fatalf("expected RecomputePerceptualDuplicates to exclude Quarantined/, got %+v err=%v", afterRecompute, err)
	}
}

func TestScanWorkspacePrunesMissingItemsAndPreservesVirtualEdits(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	root := t.TempDir()
	src := filepath.Join(root, "source")
	dst := filepath.Join(root, "output")
	if err := os.MkdirAll(src, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(dst, 0o755); err != nil {
		t.Fatal(err)
	}
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("Rescan", []string{src}, dst))
	if err != nil {
		t.Fatal(err)
	}
	keptPath := filepath.Join(src, "kept.pdf")
	if err := os.WriteFile(keptPath, []byte("%PDF-1.4"), 0o644); err != nil {
		t.Fatal(err)
	}
	missingPath := filepath.Join(src, "moved.pdf")
	now := time.Now().UTC()
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{
		{ID: "kept", WorkspaceID: ws.ID, SourcePath: keptPath, Filename: "kept.pdf", Extension: ".pdf", MediaType: db.MediaTypeDocument, SizeBytes: 8, XXHash64: "oldhash", FileModifiedAt: now},
		{ID: "missing", WorkspaceID: ws.ID, SourcePath: missingPath, Filename: "moved.pdf", Extension: ".pdf", MediaType: db.MediaTypeDocument, SizeBytes: 8, XXHash64: "oldhash", FileModifiedAt: now},
	}); err != nil {
		t.Fatal(err)
	}
	if err := r.SetMediaTargetFilename(ctx, "kept", "virtual-name.pdf"); err != nil {
		t.Fatal(err)
	}
	folder, err := r.CreateFolder(ctx, db.Folder{WorkspaceID: ws.ID, Name: "Edited Category"})
	if err != nil {
		t.Fatal(err)
	}
	if err := r.UpsertAssignments(ctx, []db.Assignment{{
		MediaID: "kept", WorkspaceID: ws.ID, FolderID: &folder.ID,
		Source: db.SourceManual, ProposedRelPath: "Edited Category/virtual-name.pdf", IsLocked: true,
	}}, false); err != nil {
		t.Fatal(err)
	}

	cfg := scanner.DefaultConfig(ws.ID)
	cfg.ExtractVideoKeyframes = false
	if _, err := scanner.New(r, cfg).ScanWorkspace(ctx, ws); err != nil {
		t.Fatalf("ScanWorkspace: %v", err)
	}
	items, err := r.ListMediaItems(ctx, db.MediaFilter{WorkspaceID: ws.ID})
	if err != nil || len(items) != 1 || items[0].ID != "kept" {
		t.Fatalf("expected only the surviving source item, got items=%+v err=%v", items, err)
	}
	if items[0].TargetFilename != "virtual-name.pdf" {
		t.Fatalf("rescan cleared virtual target filename: %+v", items[0])
	}
	assignment, err := r.GetAssignment(ctx, "kept")
	if err != nil || assignment.FolderID == nil || *assignment.FolderID != folder.ID || assignment.Source != db.SourceManual || !assignment.IsLocked {
		t.Fatalf("rescan changed virtual category assignment: %+v err=%v", assignment, err)
	}
}

func TestScanWorkspacePrunesDeletedDestinationReferences(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	root := t.TempDir()
	src := filepath.Join(root, "source")
	dst := filepath.Join(root, "output")
	for _, dir := range []string{src, dst} {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("DeletedReference", []string{src}, dst))
	if err != nil {
		t.Fatal(err)
	}
	ws.IndexExistingDest = true
	if err := r.UpdateWorkspace(ctx, ws); err != nil {
		t.Fatal(err)
	}
	missingPath := filepath.Join(dst, "deleted.pdf")
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{{
		ID: "deleted-reference", WorkspaceID: ws.ID, SourcePath: missingPath,
		Filename: "deleted.pdf", Extension: ".pdf", MediaType: db.MediaTypeDocument,
		SizeBytes: 8, XXHash64: "oldhash", IsDestinationExisting: true, FileModifiedAt: time.Now().UTC(),
	}}); err != nil {
		t.Fatal(err)
	}
	cfg := scanner.DefaultConfig(ws.ID)
	cfg.ExtractVideoKeyframes = false
	if _, err := scanner.New(r, cfg).ScanWorkspace(ctx, ws); err != nil {
		t.Fatalf("ScanWorkspace: %v", err)
	}
	items, err := r.ListMediaItems(ctx, db.MediaFilter{WorkspaceID: ws.ID})
	if err != nil || len(items) != 0 {
		t.Fatalf("expected deleted destination reference to be pruned, got items=%+v err=%v", items, err)
	}
}

func TestScanWorkspacePreservesReferencesWhenDestinationRootUnavailable(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	root := t.TempDir()
	src := filepath.Join(root, "source")
	dst := filepath.Join(root, "unmounted-output")
	if err := os.MkdirAll(src, 0o755); err != nil {
		t.Fatal(err)
	}
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("UnavailableDestination", []string{src}, dst))
	if err != nil {
		t.Fatal(err)
	}
	ws.IndexExistingDest = true
	if err := r.UpdateWorkspace(ctx, ws); err != nil {
		t.Fatal(err)
	}
	missingPath := filepath.Join(dst, "not-visible.pdf")
	if err := r.UpsertMediaItems(ctx, []db.MediaItem{{
		ID: "unavailable-reference", WorkspaceID: ws.ID, SourcePath: missingPath,
		Filename: "not-visible.pdf", Extension: ".pdf", MediaType: db.MediaTypeDocument,
		SizeBytes: 8, XXHash64: "oldhash", IsDestinationExisting: true, FileModifiedAt: time.Now().UTC(),
	}}); err != nil {
		t.Fatal(err)
	}
	cfg := scanner.DefaultConfig(ws.ID)
	cfg.ExtractVideoKeyframes = false
	if _, err := scanner.New(r, cfg).ScanWorkspace(ctx, ws); err != nil {
		t.Fatalf("ScanWorkspace: %v", err)
	}
	if _, err := r.GetMediaItem(ctx, "unavailable-reference"); err != nil {
		t.Fatalf("unavailable destination root caused reference pruning: %v", err)
	}
}

func TestScanWorkspaceKeepsInPlaceItemsAsSourceItems(t *testing.T) {
	ctx := context.Background()
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()
	r := repo.New(store)
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "in-place.pdf"), []byte("%PDF-1.4"), 0o644); err != nil {
		t.Fatal(err)
	}
	ws, err := r.CreateWorkspace(ctx, repo.DefaultWorkspace("InPlace", []string{root}, root))
	if err != nil {
		t.Fatal(err)
	}
	ws.IndexExistingDest = true
	if err := r.UpdateWorkspace(ctx, ws); err != nil {
		t.Fatal(err)
	}
	cfg := scanner.DefaultConfig(ws.ID)
	cfg.ExtractVideoKeyframes = false
	if _, err := scanner.New(r, cfg).ScanWorkspace(ctx, ws); err != nil {
		t.Fatalf("ScanWorkspace: %v", err)
	}
	items, err := r.ListMediaItems(ctx, db.MediaFilter{WorkspaceID: ws.ID})
	if err != nil || len(items) != 1 || items[0].IsDestinationExisting {
		t.Fatalf("expected in-place scanned file to remain a source item, got items=%+v err=%v", items, err)
	}
}
