package fsops

import (
	"context"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"runtime"
	"sort"
	"strings"

	"github.com/AutoAsteroid/ai-media-organizer/internal/classifier"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
	"github.com/AutoAsteroid/ai-media-organizer/internal/scanner"
)

// ApplyOptions configures dry-run planning and execution.
type ApplyOptions struct {
	Mode                db.ApplyMode // Source -> destination mode: "copy" (default) or "move"; destination -> destination always uses "move"
	CompanionExtensions []string     // Defaults to [".xmp", ".aae"]
	SkipReview          bool         // When true, items routed to Review are left untouched at source
}

// CollisionInfo highlights a filename collision resolved via auto-renaming.
type CollisionInfo struct {
	MediaID     string `json:"media_id"`
	OriginalDst string `json:"original_dst"`
	ResolvedDst string `json:"resolved_dst"`
	IsCompanion bool   `json:"is_companion"`
	SourcePath  string `json:"source_path"`
}

// FolderPlanSummary aggregates planned file counts and bytes per destination folder.
type FolderPlanSummary struct {
	RelFolder  string `json:"rel_folder"`
	FileCount  int    `json:"file_count"`
	TotalBytes int64  `json:"total_bytes"`
}

// PlannedCompanion represents a companion sidecar file scheduled alongside its parent media item.
type PlannedCompanion struct {
	MediaID          string `json:"media_id"`
	SrcPath          string `json:"src_path"`
	DstPath          string `json:"dst_path"`
	CollidedFromPath string `json:"collided_from_path,omitempty"`
}

// PlannedOp represents a single media file operation computed by PlanApply.
type PlannedOp struct {
	MediaID            string             `json:"media_id"`
	OpType             db.OpType          `json:"op_type,omitempty"`
	IsRename           bool               `json:"is_rename"`
	IsOutputRelocation bool               `json:"is_output_relocation,omitempty"`
	SrcPath            string             `json:"src_path"`
	DstPath            string             `json:"dst_path"`
	RelFolder          string             `json:"rel_folder"`
	SizeBytes          int64              `json:"size_bytes"`
	ExpectedXXHash     string             `json:"expected_xxhash"`
	CollidedFromPath   string             `json:"collided_from_path,omitempty"`
	CrossVolume        bool               `json:"cross_volume"`
	Companions         []PlannedCompanion `json:"companions,omitempty"`
}

// MissingSourceInfo records a pending source item whose file no longer exists
// or cannot be accessed on disk during Dry-Run planning.
type MissingSourceInfo struct {
	MediaID    string `json:"media_id"`
	Filename   string `json:"filename"`
	SourcePath string `json:"source_path"`
	Error      string `json:"error"`
}

// DryRunPlan previews all disk changes, collisions, and folder summaries before Apply.
type DryRunPlan struct {
	WorkspaceID           string                       `json:"workspace_id"`
	Mode                  db.ApplyMode                 `json:"mode"`
	DestinationPath       string                       `json:"destination_path"`
	TotalFiles            int                          `json:"total_files"`
	RenameCount           int                          `json:"rename_count"`
	TotalCompanions       int                          `json:"total_companions"`
	TotalBytes            int64                        `json:"total_bytes"`
	CopyCount             int                          `json:"copy_count"`
	MoveCount             int                          `json:"move_count"`
	DestToDestMoveCount   int                          `json:"dest_to_dest_move_count"`
	AlreadySyncedCount    int                          `json:"already_synced_count"`
	CrossVolumeCount      int                          `json:"cross_volume_count"`
	ReviewCount           int                          `json:"review_count"`
	SkippedCount          int                          `json:"skipped_count"`
	QuarantineCount       int                          `json:"quarantine_count"`
	EmbeddedCount         int                          `json:"embedded_count"`
	AllReviewUnclassified bool                         `json:"all_review_unclassified"`
	ByFolder              map[string]FolderPlanSummary `json:"by_folder"`
	Collisions            []CollisionInfo              `json:"collisions,omitempty"`
	MissingSources        []MissingSourceInfo          `json:"missing_sources,omitempty"`
	Operations            []PlannedOp                  `json:"operations"`
}

// QuarantinePlan previews duplicate files scheduled to move into Quarantined/.
type QuarantinePlan struct {
	WorkspaceID     string          `json:"workspace_id"`
	QuarantineDir   string          `json:"quarantine_dir"`
	TotalFiles      int             `json:"total_files"`
	TotalCompanions int             `json:"total_companions"`
	TotalBytes      int64           `json:"total_bytes"`
	Operations      []PlannedOp     `json:"operations"`
	Collisions      []CollisionInfo `json:"collisions,omitempty"`
}

// PlanApply computes a collision-free dry-run plan for all active source items
// in ws based on their virtual assignments in SQLite.
func PlanApply(
	ctx context.Context,
	r *repo.Repo,
	ws db.Workspace,
	opts ApplyOptions,
) (DryRunPlan, error) {
	if strings.TrimSpace(ws.DestinationPath) == "" {
		return DryRunPlan{}, fmt.Errorf("fsops: workspace destination_path is empty")
	}
	absDest, err := filepath.Abs(ws.DestinationPath)
	if err != nil {
		absDest = filepath.Clean(ws.DestinationPath)
	}

	mode := opts.Mode
	if mode == "" {
		mode = ws.ApplyMode
	}
	if mode == "" {
		mode = db.ApplyModeCopy
	}
	compExts := opts.CompanionExtensions
	if len(compExts) == 0 {
		compExts = DefaultCompanionExtensions
	}

	folders, err := r.ListFolders(ctx, ws.ID)
	if err != nil {
		return DryRunPlan{}, fmt.Errorf("fsops: list folders: %w", err)
	}
	folderPaths := classifier.BuildFolderPaths(folders)
	folderByID := make(map[string]db.Folder, len(folders))
	hasNonSystemFolders := false
	for _, f := range folders {
		folderByID[f.ID] = f
		if !f.IsSystem {
			hasNonSystemFolders = true
		}
	}

	isDest := false
	items, err := r.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID:           ws.ID,
		Status:                db.MediaStatusActive,
		IsDestinationExisting: &isDest,
	})
	if err != nil {
		return DryRunPlan{}, fmt.Errorf("fsops: list active media: %w", err)
	}

	embs, err := r.ListWorkspaceEmbeddings(ctx, ws.ID)
	if err != nil {
		return DryRunPlan{}, fmt.Errorf("fsops: list workspace embeddings: %w", err)
	}
	hasEmb := make(map[string]bool, len(embs))
	for _, e := range embs {
		hasEmb[e.MediaID] = true
	}
	embeddedPendingCount := 0
	for _, it := range items {
		if hasEmb[it.ID] {
			embeddedPendingCount++
		}
	}

	assigns, err := r.ListAssignments(ctx, db.AssignmentFilter{WorkspaceID: ws.ID})
	if err != nil {
		return DryRunPlan{}, fmt.Errorf("fsops: list assignments: %w", err)
	}
	assignByMedia := make(map[string]db.Assignment, len(assigns))
	for _, a := range assigns {
		assignByMedia[a.MediaID] = a
	}
	duplicateGroups, err := r.ListDuplicateGroups(ctx, ws.ID, "", false)
	if err != nil {
		return DryRunPlan{}, fmt.Errorf("fsops: list duplicate triage: %w", err)
	}
	quarantineOnApply := make(map[string]bool)
	for _, g := range duplicateGroups {
		if len(g.Members) < 2 {
			continue
		}
		for _, m := range g.Members {
			if m.Decision == db.DecisionQuarantine {
				quarantineOnApply[m.MediaID] = true
			}
		}
	}
	for mediaID, assignment := range assignByMedia {
		if assignment.FolderID == nil {
			continue
		}
		folder, ok := folderByID[*assignment.FolderID]
		if ok && folder.IsSystem && strings.EqualFold(strings.TrimSpace(folder.Name), "Quarantined") {
			quarantineOnApply[mediaID] = true
		}
	}
	// Sort deterministically so collision numbering is repeatable across runs.
	sort.Slice(items, func(i, j int) bool {
		return items[i].SourcePath < items[j].SourcePath
	})

	// Existing source paths can be used as targets when their owners are also
	// part of this Apply plan; the executor stages those files before applying
	// the final moves, which supports swaps and case-only renames.
	applySources := make(map[string]struct{}, len(items)*2)
	for _, it := range items {
		if it.SkipOnApply {
			continue
		}
		a, assigned := assignByMedia[it.ID]
		if quarantineOnApply[it.ID] {
			assigned = true
		}
		if opts.SkipReview && a.Source == db.SourceReview && !quarantineOnApply[it.ID] {
			continue
		}
		if !assigned && strings.TrimSpace(it.TargetFilename) == "" {
			continue
		}
		applySource := it.SourcePath
		usingAppliedOutput := false
		if mode == db.ApplyModeCopy {
			if outputPath, ok := validAppliedOutputPath(it, a); ok {
				applySource = outputPath
				usingAppliedOutput = true
			}
		}
		if _, err := os.Stat(applySource); err != nil {
			continue
		}
		willMove := usingAppliedOutput || mode == db.ApplyModeMove || isUnderDir(applySource, absDest) || (!assigned && strings.TrimSpace(it.TargetFilename) != "" && strings.TrimSpace(it.TargetFilename) != it.Filename)
		if !willMove {
			continue
		}
		applySources[canonicalPathKey(applySource)] = struct{}{}
		for _, comp := range FindCompanions(applySource, compExts) {
			applySources[canonicalPathKey(comp.SrcPath)] = struct{}{}
		}
	}

	plan := DryRunPlan{
		WorkspaceID:     ws.ID,
		Mode:            mode,
		DestinationPath: absDest,
		EmbeddedCount:   embeddedPendingCount,
		ByFolder:        make(map[string]FolderPlanSummary),
	}
	reserved := make(map[string]struct{})

	for _, it := range items {
		if it.SkipOnApply {
			plan.SkippedCount++
			continue
		}
		a, ok := assignByMedia[it.ID]
		if quarantineOnApply[it.ID] {
			ok = true
		}
		if strings.TrimSpace(it.TargetFilename) != "" {
			ok = true
		}
		if !ok {
			continue
		}
		if opts.SkipReview && a.Source == db.SourceReview && !quarantineOnApply[it.ID] {
			continue
		}

		targetFilename := strings.TrimSpace(it.TargetFilename)
		if targetFilename == "" {
			targetFilename = it.Filename
		}
		isRename := targetFilename != it.Filename
		relPath := strings.TrimSpace(a.ProposedRelPath)
		if quarantineOnApply[it.ID] {
			relPath = path.Join("Quarantined", targetFilename)
		}
		if relPath == "" && a.FolderID != nil {
			if fp, ok := folderPaths[*a.FolderID]; ok {
				relPath = path.Join(fp, targetFilename)
			}
		}
		inPlaceRename := false
		if relPath == "" && isRename {
			inPlaceRename = true
		} else if relPath == "" {
			continue
		} else if isRename {
			relPath = path.Join(path.Dir(filepath.ToSlash(relPath)), targetFilename)
		}

		// Verify src_path exists on disk during Dry-Run so moved or externally
		// deleted files are flagged cleanly instead of causing fake collisions or
		// batch failures on Apply.
		applySource := it.SourcePath
		usingAppliedOutput := false
		if mode == db.ApplyModeCopy {
			if outputPath, valid := validAppliedOutputPath(it, a); valid {
				applySource = outputPath
				usingAppliedOutput = true
			}
		}
		if _, statErr := os.Stat(applySource); statErr != nil {
			plan.MissingSources = append(plan.MissingSources, MissingSourceInfo{
				MediaID:    it.ID,
				Filename:   it.Filename,
				SourcePath: applySource,
				Error:      statErr.Error(),
			})
			continue
		}

		cleanRel := filepath.FromSlash(strings.TrimPrefix(relPath, "/"))
		rawDst := filepath.Join(absDest, cleanRel)
		if inPlaceRename {
			inPlaceDir := filepath.Dir(it.SourcePath)
			if usingAppliedOutput {
				inPlaceDir = filepath.Dir(applySource)
			}
			rawDst = filepath.Join(inPlaceDir, targetFilename)
			cleanRel = filepath.Base(inPlaceDir)
		}

		// Skip no-op if source and resolved destination are identical.
		if canonicalPathKey(applySource) == canonicalPathKey(rawDst) && !usingAppliedOutput {
			reserved[canonicalPathKey(rawDst)] = struct{}{}
			continue
		}

		isOutputRelocation := usingAppliedOutput && filepath.Clean(applySource) != filepath.Clean(rawDst)
		isDestToDest := isUnderDir(applySource, absDest)
		opType := db.OpCopy
		if isOutputRelocation || inPlaceRename || isDestToDest || mode == db.ApplyModeMove {
			opType = db.OpMove
		}
		if usingAppliedOutput && canonicalPathKey(applySource) == canonicalPathKey(rawDst) {
			reserved[canonicalPathKey(rawDst)] = struct{}{}
			plan.AlreadySyncedCount++
			continue
		}

		// In Copy mode, skip items (and companions) whose exact content already exists
		// at the target destination path instead of creating duplicate "(1)" copies.
		if opType == db.OpCopy {
			if synced, keys := isAlreadySyncedCopyTarget(it, rawDst, compExts, reserved); synced {
				for _, k := range keys {
					reserved[k] = struct{}{}
				}
				plan.AlreadySyncedCount++
				continue
			}
		}

		resolvedDst, collided := resolveApplyPath(rawDst, reserved, applySources)
		if canonicalPathKey(applySource) == canonicalPathKey(resolvedDst) {
			reserved[canonicalPathKey(resolvedDst)] = struct{}{}
			plan.AlreadySyncedCount++
			continue
		}
		if collided {
			plan.Collisions = append(plan.Collisions, CollisionInfo{
				MediaID:     it.ID,
				OriginalDst: rawDst,
				ResolvedDst: resolvedDst,
				SourcePath:  applySource,
			})
		}
		if opType == db.OpMove {
			plan.MoveCount++
			if isDestToDest {
				plan.DestToDestMoveCount++
			}
		} else {
			plan.CopyCount++
		}

		crossVol := isCrossVolume(applySource, resolvedDst)
		if opType == db.OpMove && crossVol {
			plan.CrossVolumeCount++
		}

		relFolder := filepath.ToSlash(filepath.Dir(cleanRel))
		if inPlaceRename {
			relFolder = "In Place"
		}
		if a.FolderID != nil {
			if f, ok := folderByID[*a.FolderID]; ok && relFolder == "." {
				relFolder = f.Name
			}
		}

		op := PlannedOp{
			MediaID:            it.ID,
			OpType:             opType,
			IsRename:           isRename,
			SrcPath:            applySource,
			DstPath:            resolvedDst,
			RelFolder:          relFolder,
			SizeBytes:          it.SizeBytes,
			ExpectedXXHash:     it.XXHash64,
			CrossVolume:        crossVol,
			IsOutputRelocation: isOutputRelocation,
		}
		if collided {
			op.CollidedFromPath = rawDst
		}

		for _, comp := range FindCompanions(applySource, compExts) {
			rawCompDst := companionDstPath(resolvedDst, comp)
			if canonicalPathKey(comp.SrcPath) == canonicalPathKey(rawCompDst) {
				reserved[canonicalPathKey(rawCompDst)] = struct{}{}
				continue
			}
			resCompDst, compCollided := resolveApplyPath(rawCompDst, reserved, applySources)
			pc := PlannedCompanion{
				MediaID: it.ID,
				SrcPath: comp.SrcPath,
				DstPath: resCompDst,
			}
			if compCollided {
				pc.CollidedFromPath = rawCompDst
				plan.Collisions = append(plan.Collisions, CollisionInfo{
					MediaID:     it.ID,
					OriginalDst: rawCompDst,
					ResolvedDst: resCompDst,
					IsCompanion: true,
					SourcePath:  comp.SrcPath,
				})
			}
			op.Companions = append(op.Companions, pc)
			plan.TotalCompanions++
		}

		plan.Operations = append(plan.Operations, op)
		if quarantineOnApply[it.ID] {
			plan.QuarantineCount++
		}
		plan.TotalFiles++
		if isRename {
			plan.RenameCount++
		}
		plan.TotalBytes += it.SizeBytes
		if a.Source == db.SourceReview && !quarantineOnApply[it.ID] {
			plan.ReviewCount++
		}

		fsSummary := plan.ByFolder[relFolder]
		fsSummary.RelFolder = relFolder
		fsSummary.FileCount++
		fsSummary.TotalBytes += it.SizeBytes
		plan.ByFolder[relFolder] = fsSummary
	}

	if plan.TotalFiles > 0 && plan.ReviewCount == plan.TotalFiles && (plan.EmbeddedCount == 0 || !hasNonSystemFolders) {
		plan.AllReviewUnclassified = true
	}

	return plan, nil
}

// PlanQuarantine builds a collision-free plan to move selected non-keeper
// duplicate media items (and their companion sidecars) into <destination>/Quarantined/.
func PlanQuarantine(
	ctx context.Context,
	r *repo.Repo,
	ws db.Workspace,
	mediaIDs []string,
	companionExts []string,
) (QuarantinePlan, error) {
	if strings.TrimSpace(ws.DestinationPath) == "" {
		return QuarantinePlan{}, fmt.Errorf("fsops: workspace destination_path is empty")
	}
	absDest, err := filepath.Abs(ws.DestinationPath)
	if err != nil {
		absDest = filepath.Clean(ws.DestinationPath)
	}
	if len(companionExts) == 0 {
		companionExts = DefaultCompanionExtensions
	}

	quarantineDir := filepath.Join(absDest, "Quarantined")
	plan := QuarantinePlan{
		WorkspaceID:   ws.ID,
		QuarantineDir: quarantineDir,
	}

	reserved := make(map[string]struct{})
	seenMedia := make(map[string]struct{}, len(mediaIDs))
	for _, mid := range mediaIDs {
		if _, dup := seenMedia[mid]; dup {
			continue
		}
		seenMedia[mid] = struct{}{}

		it, err := r.GetMediaItem(ctx, mid)
		if err != nil {
			return QuarantinePlan{}, fmt.Errorf("fsops: lookup quarantine media %q: %w", mid, err)
		}
		if it.IsDestinationExisting || it.Status != db.MediaStatusActive {
			// Never quarantine read-only organized destination files or already-quarantined items.
			continue
		}

		rawDst := filepath.Join(quarantineDir, it.Filename)
		resolvedDst, collided := resolveUniquePath(rawDst, reserved)
		if collided {
			plan.Collisions = append(plan.Collisions, CollisionInfo{
				MediaID:     it.ID,
				OriginalDst: rawDst,
				ResolvedDst: resolvedDst,
				SourcePath:  it.SourcePath,
			})
		}

		op := PlannedOp{
			MediaID:        it.ID,
			SrcPath:        it.SourcePath,
			DstPath:        resolvedDst,
			RelFolder:      "Quarantined",
			SizeBytes:      it.SizeBytes,
			ExpectedXXHash: it.XXHash64,
			CrossVolume:    isCrossVolume(it.SourcePath, resolvedDst),
		}
		if collided {
			op.CollidedFromPath = rawDst
		}

		for _, comp := range FindCompanions(it.SourcePath, companionExts) {
			rawCompDst := companionDstPath(resolvedDst, comp)
			resCompDst, compCollided := resolveUniquePath(rawCompDst, reserved)
			pc := PlannedCompanion{
				MediaID: it.ID,
				SrcPath: comp.SrcPath,
				DstPath: resCompDst,
			}
			if compCollided {
				pc.CollidedFromPath = rawCompDst
				plan.Collisions = append(plan.Collisions, CollisionInfo{
					MediaID:     it.ID,
					OriginalDst: rawCompDst,
					ResolvedDst: resCompDst,
					IsCompanion: true,
					SourcePath:  comp.SrcPath,
				})
			}
			op.Companions = append(op.Companions, pc)
			plan.TotalCompanions++
		}

		plan.Operations = append(plan.Operations, op)
		plan.TotalFiles++
		plan.TotalBytes += it.SizeBytes
	}

	return plan, nil
}

// resolveUniquePath checks both existing files on disk and the in-memory reserved
// set, returning candidate (or "stem (1).ext", "stem (2).ext", ...) and whether
// a collision occurred.
func resolveUniquePath(dstPath string, reserved map[string]struct{}) (string, bool) {
	dir := filepath.Dir(dstPath)
	base := filepath.Base(dstPath)
	ext := filepath.Ext(base)
	stem := strings.TrimSuffix(base, ext)

	cand := dstPath
	collided := false
	for idx := 1; ; idx++ {
		key := canonicalPathKey(cand)
		_, inPlan := reserved[key]
		_, onDiskErr := os.Stat(cand)
		onDisk := onDiskErr == nil
		if !inPlan && !onDisk {
			reserved[key] = struct{}{}
			return cand, collided
		}
		collided = true
		cand = filepath.Join(dir, fmt.Sprintf("%s (%d)%s", stem, idx, ext))
	}
}

func resolveApplyPath(dstPath string, reserved, sourcesBeingApplied map[string]struct{}) (string, bool) {
	dir := filepath.Dir(dstPath)
	base := filepath.Base(dstPath)
	ext := filepath.Ext(base)
	stem := strings.TrimSuffix(base, ext)

	candidate := dstPath
	collided := false
	for idx := 1; ; idx++ {
		key := canonicalPathKey(candidate)
		_, inPlan := reserved[key]
		_, onDiskErr := os.Stat(candidate)
		onDisk := onDiskErr == nil
		_, sourceVacates := sourcesBeingApplied[key]
		if !inPlan && (!onDisk || sourceVacates) {
			reserved[key] = struct{}{}
			return candidate, collided
		}
		collided = true
		candidate = filepath.Join(dir, fmt.Sprintf("%s (%d)%s", stem, idx, ext))
	}
}

func canonicalPathKey(p string) string {
	clean := filepath.Clean(p)
	if runtime.GOOS == "windows" {
		return strings.ToLower(clean)
	}
	return clean
}

func validAppliedOutputPath(item db.MediaItem, assignment db.Assignment) (string, bool) {
	outputPath := strings.TrimSpace(assignment.AppliedOutputPath)
	if outputPath == "" || item.XXHash64 == "" {
		return "", false
	}
	if _, err := os.Stat(outputPath); err != nil {
		return "", false
	}
	hash, err := scanner.ComputeXXHash64(outputPath)
	if err != nil || hash != item.XXHash64 {
		return "", false
	}
	return outputPath, true
}

func isAlreadySyncedCopyTarget(
	it db.MediaItem,
	rawDst string,
	compExts []string,
	reserved map[string]struct{},
) (bool, []string) {
	if it.XXHash64 == "" {
		return false, nil
	}
	dir := filepath.Dir(rawDst)
	base := filepath.Base(rawDst)
	ext := filepath.Ext(base)
	stem := strings.TrimSuffix(base, ext)
	companions := FindCompanions(it.SourcePath, compExts)

	// Walk both the primary destination name and any prior auto-renamed "(1)", "(2)"
	// slots on disk so re-planning after a Copy batch recognizes files that collided
	// on their first Apply instead of creating another "(2)" copy.
	for idx := 0; ; idx++ {
		cand := rawDst
		if idx > 0 {
			cand = filepath.Join(dir, fmt.Sprintf("%s (%d)%s", stem, idx, ext))
		}
		candKey := canonicalPathKey(cand)
		_, inPlan := reserved[candKey]
		dstInfo, err := os.Stat(cand)
		if err != nil {
			if os.IsNotExist(err) && !inPlan {
				return false, nil
			}
			continue
		}
		if inPlan || dstInfo.IsDir() || dstInfo.Size() != it.SizeBytes {
			continue
		}
		if matched, keys := matchesSyncedCopyCandidate(it, cand, candKey, companions, reserved); matched {
			return true, keys
		}
	}
}

func matchesSyncedCopyCandidate(
	it db.MediaItem,
	cand string,
	candKey string,
	companions []CompanionFile,
	reserved map[string]struct{},
) (bool, []string) {
	dstHash, err := scanner.ComputeXXHash64(cand)
	if err != nil || dstHash != it.XXHash64 {
		return false, nil
	}

	keysToReserve := []string{candKey}
	for _, comp := range companions {
		rawCompDst := companionDstPath(cand, comp)
		compKey := canonicalPathKey(rawCompDst)
		if _, inPlan := reserved[compKey]; inPlan {
			return false, nil
		}
		srcCompInfo, err := os.Stat(comp.SrcPath)
		if err != nil {
			return false, nil
		}
		dstCompInfo, err := os.Stat(rawCompDst)
		if err != nil || dstCompInfo.IsDir() || dstCompInfo.Size() != srcCompInfo.Size() {
			return false, nil
		}
		srcCompHash, err := scanner.ComputeXXHash64(comp.SrcPath)
		if err != nil {
			return false, nil
		}
		dstCompHash, err := scanner.ComputeXXHash64(rawCompDst)
		if err != nil || dstCompHash != srcCompHash {
			return false, nil
		}
		keysToReserve = append(keysToReserve, compKey)
	}
	return true, keysToReserve
}

func isUnderDir(filePath, dirPath string) bool {
	if strings.TrimSpace(dirPath) == "" || strings.TrimSpace(filePath) == "" {
		return false
	}
	absDir, err := filepath.Abs(dirPath)
	if err != nil {
		absDir = filepath.Clean(dirPath)
	}
	absFile, err := filepath.Abs(filePath)
	if err != nil {
		absFile = filepath.Clean(filePath)
	}
	fKey := canonicalPathKey(absFile)
	dKey := canonicalPathKey(absDir)
	return fKey == dKey || strings.HasPrefix(fKey, dKey+string(filepath.Separator))
}

func isCrossVolume(src, dst string) bool {
	if runtime.GOOS == "windows" {
		v1 := strings.ToLower(filepath.VolumeName(src))
		v2 := strings.ToLower(filepath.VolumeName(dst))
		return v1 != "" && v2 != "" && v1 != v2
	}
	return isCrossDevicePosix(src, dst)
}
