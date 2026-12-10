package fsops

import (
	"context"
	"fmt"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

const (
	// DefaultRenamePattern is the default Date + Category + Counter template.
	DefaultRenamePattern = "{date}_{category}_{seq}"
	defaultSeqPadWidth   = 3
)

// RenamePatternRequest configures live preview and execution for Smart Renamer.
type RenamePatternRequest struct {
	Pattern       string `json:"pattern"`
	SpaceReplacer string `json:"space_replacer"` // "_", "-", or "keep"
	Scope         string `json:"scope"`          // "all", "assigned", or "folder"
	FolderID      string `json:"folder_id"`
	SortOrder     string `json:"sort_order"` // "date" (default) or "filename"
	SeqStart      int    `json:"seq_start"`
	SeqPadWidth   int    `json:"seq_pad_width"`
}

// RenamePreviewRow describes the planned before-and-after rename state for one file.
type RenamePreviewRow struct {
	MediaID        string   `json:"media_id"`
	ThumbURL       string   `json:"thumb_url"`
	MediaURL       string   `json:"media_url"`
	MediaType      string   `json:"media_type"`
	Width          int      `json:"width"`
	Height         int      `json:"height"`
	SizeBytes      int64    `json:"size_bytes"`
	SrcPath        string   `json:"src_path"`
	CurrentName    string   `json:"current_name"`
	NewName        string   `json:"new_name"`
	DstPath        string   `json:"dst_path"`
	Category       string   `json:"category"`
	AITag          string   `json:"ai_tag"`
	DateTakenISO   string   `json:"date_taken_iso"`
	CompanionCount int      `json:"companion_count"`
	CompanionExts  []string `json:"companion_exts,omitempty"`
	Status         string   `json:"status"` // "ready", "collision_resolved", "unchanged", "missing_source", "error"
	Collision      bool     `json:"collision"`
	CollidedFrom   string   `json:"collided_from,omitempty"`
	StatusNote     string   `json:"status_note,omitempty"`
}

// BatchRenamePreview summarizes an in-memory batch rename preview.
type BatchRenamePreview struct {
	WorkspaceID    string             `json:"workspace_id"`
	Pattern        string             `json:"pattern"`
	TotalFiles     int                `json:"total_files"`
	RenameCount    int                `json:"rename_count"`
	UnchangedCount int                `json:"unchanged_count"`
	CollisionCount int                `json:"collision_count"`
	MissingCount   int                `json:"missing_count"`
	CompanionCount int                `json:"companion_count"`
	Rows           []RenamePreviewRow `json:"rows"`
}

// PlanRenameOptions provides optional resolved metadata for Smart Renamer planning.
type PlanRenameOptions struct {
	CompanionExtensions []string
	TagByMedia          map[string]string
}

type plannedRenameCompanion struct {
	CompanionFile
	DstPath      string
	CollidedFrom string
}

type plannedRenameItem struct {
	Item                  db.MediaItem
	Row                   RenamePreviewRow
	Companions            []plannedRenameCompanion
	IsDestinationExisting bool
}

var windowsReservedNames = map[string]struct{}{
	"CON": {}, "PRN": {}, "AUX": {}, "NUL": {},
	"COM1": {}, "COM2": {}, "COM3": {}, "COM4": {}, "COM5": {}, "COM6": {}, "COM7": {}, "COM8": {}, "COM9": {},
	"LPT1": {}, "LPT2": {}, "LPT3": {}, "LPT4": {}, "LPT5": {}, "LPT6": {}, "LPT7": {}, "LPT8": {}, "LPT9": {},
}

// SanitizeFilenameStem removes characters disallowed on Windows/macOS filesystems
// (/ : * ? " < > | \ and control characters), applies space replacement, and guards
// reserved device names and trailing dots/spaces.
func SanitizeFilenameStem(raw, spaceReplacer string) string {
	useSpace := spaceReplacer == "keep" || spaceReplacer == " "
	spaceChar := '_'
	switch {
	case useSpace:
		spaceChar = ' '
	case spaceReplacer == "-":
		spaceChar = '-'
	}

	var b strings.Builder
	b.Grow(len(raw))
	lastWasSep := false
	for _, r := range raw {
		if r < 32 || r == 127 {
			continue
		}
		switch r {
		case '/', '\\', ':', '*', '?', '"', '<', '>', '|':
			continue
		}
		if unicode.IsSpace(r) {
			if b.Len() > 0 && !lastWasSep {
				b.WriteRune(spaceChar)
				lastWasSep = true
			}
			continue
		}
		if r == spaceChar && (spaceChar == '_' || spaceChar == '-') {
			if lastWasSep {
				continue
			}
			lastWasSep = true
		} else {
			lastWasSep = false
		}
		b.WriteRune(r)
	}

	cleaned := strings.Trim(b.String(), " ._-")
	if cleaned == "" {
		return "file"
	}
	if _, reserved := windowsReservedNames[strings.ToUpper(cleaned)]; reserved {
		cleaned = "file_" + cleaned
	}
	return cleaned
}

func isReviewSystemName(name string) bool {
	lower := strings.ToLower(strings.TrimSpace(name))
	return lower == "review" || lower == "quarantined" || lower == "skipped"
}

func effectiveItemTime(it db.MediaItem) time.Time {
	if it.ExifTakenAt != nil && !it.ExifTakenAt.IsZero() {
		return *it.ExifTakenAt
	}
	if !it.FileModifiedAt.IsZero() {
		return it.FileModifiedAt
	}
	if !it.CreatedAt.IsZero() {
		return it.CreatedAt
	}
	return time.Now().UTC()
}

// PlanBatchRename computes an in-memory, collision-safe preview for all workspace items
// matching req.Scope without modifying any files on disk.
func PlanBatchRename(
	ctx context.Context,
	r *repo.Repo,
	ws db.Workspace,
	req RenamePatternRequest,
	opts PlanRenameOptions,
) (BatchRenamePreview, error) {
	items, planned, err := buildRenamePlan(ctx, r, ws, req, opts)
	if err != nil {
		return BatchRenamePreview{}, err
	}
	_ = items

	pattern := strings.TrimSpace(req.Pattern)
	if pattern == "" {
		pattern = DefaultRenamePattern
	}

	preview := BatchRenamePreview{
		WorkspaceID: ws.ID,
		Pattern:     pattern,
		TotalFiles:  len(planned),
		Rows:        make([]RenamePreviewRow, 0, len(planned)),
	}
	for _, p := range planned {
		preview.Rows = append(preview.Rows, p.Row)
		preview.CompanionCount += p.Row.CompanionCount
		switch p.Row.Status {
		case "ready":
			preview.RenameCount++
		case "collision_resolved":
			preview.RenameCount++
			preview.CollisionCount++
		case "unchanged":
			preview.UnchangedCount++
		case "missing_source":
			preview.MissingCount++
		}
	}
	return preview, nil
}

// ExecuteBatchRename performs planned in-place renames (including two-phase staging for
// swaps or Windows case-only renames), renames companion .xmp/.aae sidecars alongside
// their parent, updates SQLite media_items and assignments paths, and logs every move to
// apply_batches + operations_log so Batch Undo History reverts everything cleanly.
func ExecuteBatchRename(
	ctx context.Context,
	r *repo.Repo,
	ws db.Workspace,
	req RenamePatternRequest,
	opts PlanRenameOptions,
	progressFn func(ExecProgress),
) (BatchResult, error) {
	_, planned, err := buildRenamePlan(ctx, r, ws, req, opts)
	if err != nil {
		return BatchResult{}, err
	}

	var actionable []plannedRenameItem
	for _, p := range planned {
		if p.Row.Status == "ready" || p.Row.Status == "collision_resolved" {
			actionable = append(actionable, p)
		}
	}

	batch, err := r.CreateBatch(ctx, db.ApplyBatch{
		WorkspaceID:    ws.ID,
		BatchType:      db.BatchTypeApply,
		ApplyMode:      string(db.ApplyModeMove),
		OperationLabel: "rename",
		Status:         db.BatchStatusInProgress,
		TotalOps:       len(actionable),
	})
	if err != nil {
		return BatchResult{}, fmt.Errorf("fsops: create rename batch: %w", err)
	}

	res := BatchResult{Batch: batch}
	var logs []db.OperationLog
	seq := 0
	now := time.Now().UTC()

	// Precompute source/target overlap to safely stage swaps (e.g. a->b, b->a) or
	// Windows case-only renames (e.g. IMG_1.JPG -> img_1.jpg) via unique temp paths.
	targetKeys := make(map[string]struct{}, len(actionable)*2)
	for _, p := range actionable {
		targetKeys[canonicalPathKey(p.Row.DstPath)] = struct{}{}
		for _, comp := range p.Companions {
			targetKeys[canonicalPathKey(comp.DstPath)] = struct{}{}
		}
	}

	stagedParent := make(map[string]string, len(actionable))
	stagedComp := make(map[string]string)
	for _, p := range actionable {
		srcKey := canonicalPathKey(p.Row.SrcPath)
		if _, overlaps := targetKeys[srcKey]; overlaps {
			tmpPath := tempRenameStagePath(p.Row.SrcPath)
			if err := moveFilePreserveMtime(p.Row.SrcPath, tmpPath, p.Item.XXHash64); err != nil {
				res.Failed++
				res.Errors = append(res.Errors, OpError{Path: p.Row.SrcPath, Error: err.Error()})
				continue
			}
			stagedParent[p.Item.ID] = tmpPath
			// Vacate original source_path in SQLite so relocating swap partners never deletes sibling rows.
			_ = r.RelocateMovedMedia(ctx, p.Item.ID, tmpPath, p.IsDestinationExisting)
		}
		for _, comp := range p.Companions {
			compKey := canonicalPathKey(comp.SrcPath)
			if _, overlaps := targetKeys[compKey]; overlaps {
				tmpComp := tempRenameStagePath(comp.SrcPath)
				if err := moveFilePreserveMtime(comp.SrcPath, tmpComp, ""); err != nil {
					res.Failed++
					res.Errors = append(res.Errors, OpError{Path: comp.SrcPath, Error: err.Error()})
					continue
				}
				stagedComp[comp.SrcPath] = tmpComp
			}
		}
	}

	for idx, p := range actionable {
		if err := ctx.Err(); err != nil {
			break
		}
		if progressFn != nil {
			progressFn(ExecProgress{
				Phase:     "apply",
				Processed: idx,
				Total:     len(actionable),
				Current:   p.Row.NewName,
			})
		}

		actualSrc := p.Row.SrcPath
		if tmp, ok := stagedParent[p.Item.ID]; ok {
			actualSrc = tmp
		}

		hash, opErr := applySingleFile(db.OpMove, actualSrc, p.Row.DstPath, p.Item.XXHash64)
		seq++
		mid := p.Item.ID
		logEntry := db.OperationLog{
			ID:               db.NewID(),
			BatchID:          batch.ID,
			WorkspaceID:      ws.ID,
			MediaID:          &mid,
			SeqNo:            seq,
			OpType:           db.OpMove,
			IsCompanion:      false,
			SrcPath:          p.Row.SrcPath,
			DstPath:          p.Row.DstPath,
			ExpectedXXHash:   hash,
			CollidedFromPath: p.Row.CollidedFrom,
			CreatedAt:        now,
		}
		if opErr != nil {
			logEntry.Status = db.OpStatusFailed
			logEntry.ErrorMessage = opErr.Error()
			logs = append(logs, logEntry)
			res.Failed++
			res.Errors = append(res.Errors, OpError{Path: p.Row.SrcPath, Error: opErr.Error()})
			continue
		}
		logEntry.Status = db.OpStatusApplied
		logs = append(logs, logEntry)
		res.Succeeded++

		_ = r.RelocateMovedMedia(ctx, p.Item.ID, p.Row.DstPath, p.IsDestinationExisting)
		updateAssignmentFilename(ctx, r, p.Item.ID, p.Row.NewName)

		for _, comp := range p.Companions {
			compActualSrc := comp.SrcPath
			if tmp, ok := stagedComp[comp.SrcPath]; ok {
				compActualSrc = tmp
			}
			compHash, compErr := applySingleFile(db.OpMove, compActualSrc, comp.DstPath, "")
			seq++
			compLog := db.OperationLog{
				ID:               db.NewID(),
				BatchID:          batch.ID,
				WorkspaceID:      ws.ID,
				MediaID:          &mid,
				SeqNo:            seq,
				OpType:           db.OpMove,
				IsCompanion:      true,
				SrcPath:          comp.SrcPath,
				DstPath:          comp.DstPath,
				ExpectedXXHash:   compHash,
				CollidedFromPath: comp.CollidedFrom,
				CreatedAt:        now,
			}
			if compErr != nil {
				compLog.Status = db.OpStatusFailed
				compLog.ErrorMessage = compErr.Error()
				res.Failed++
				res.Errors = append(res.Errors, OpError{Path: comp.SrcPath, Error: compErr.Error()})
			} else {
				compLog.Status = db.OpStatusApplied
				res.Succeeded++
			}
			logs = append(logs, compLog)
		}
	}

	if err := r.AppendOperations(ctx, logs); err != nil {
		return res, fmt.Errorf("fsops: persist rename operations_log: %w", err)
	}

	finalStatus := db.BatchStatusApplied
	if res.Failed > 0 {
		finalStatus = db.BatchStatusPartial
	}
	totalLogged := res.Succeeded + res.Failed
	if err := r.UpdateBatchStatus(ctx, batch.ID, finalStatus, totalLogged, res.Succeeded, res.Failed, nil); err != nil {
		return res, fmt.Errorf("fsops: update rename batch status: %w", err)
	}
	if err := r.PruneBatches(ctx, batch.WorkspaceID, 10); err != nil {
		return res, err
	}
	batch.Status = finalStatus
	batch.TotalOps = totalLogged
	batch.SucceededOps = res.Succeeded
	batch.FailedOps = res.Failed
	batch.TopErrors = summarizeTopErrors(logs, 5)
	res.Batch = batch

	if progressFn != nil {
		progressFn(ExecProgress{Phase: "done", Processed: len(actionable), Total: len(actionable)})
	}
	return res, nil
}

func tempRenameStagePath(srcPath string) string {
	dir := filepath.Dir(srcPath)
	base := filepath.Base(srcPath)
	return filepath.Join(dir, fmt.Sprintf(".renametmp_%s_%s", db.NewID()[:8], base))
}

func updateAssignmentFilename(ctx context.Context, r *repo.Repo, mediaID, newFilename string) {
	a, err := r.GetAssignment(ctx, mediaID)
	if err != nil {
		return
	}
	relDir := path.Dir(strings.ReplaceAll(a.ProposedRelPath, "\\", "/"))
	if relDir == "" || relDir == "." {
		a.ProposedRelPath = newFilename
	} else {
		a.ProposedRelPath = path.Join(relDir, newFilename)
	}
	a.UpdatedAt = time.Now().UTC()
	_ = r.UpsertAssignments(ctx, []db.Assignment{a}, false)
}

func buildRenamePlan(
	ctx context.Context,
	r *repo.Repo,
	ws db.Workspace,
	req RenamePatternRequest,
	opts PlanRenameOptions,
) ([]db.MediaItem, []plannedRenameItem, error) {
	pattern := strings.TrimSpace(req.Pattern)
	if pattern == "" {
		pattern = DefaultRenamePattern
	}
	spaceRepl := strings.TrimSpace(req.SpaceReplacer)
	if spaceRepl == "" && req.SpaceReplacer == "" {
		spaceRepl = "_"
	}
	seqStart := req.SeqStart
	if seqStart <= 0 {
		seqStart = 1
	}
	seqPad := req.SeqPadWidth
	if seqPad <= 0 {
		seqPad = defaultSeqPadWidth
	}
	compExts := opts.CompanionExtensions
	if len(compExts) == 0 {
		compExts = DefaultCompanionExtensions
	}
	companionDirs := newCompanionIndex()

	isDest := false
	allItems, err := r.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID:           ws.ID,
		Status:                db.MediaStatusActive,
		IsDestinationExisting: &isDest,
	})
	if err != nil {
		return nil, nil, fmt.Errorf("fsops: list media for rename: %w", err)
	}

	folders, err := r.ListFolders(ctx, ws.ID)
	if err != nil {
		return nil, nil, fmt.Errorf("fsops: list folders for rename: %w", err)
	}
	folderByID := make(map[string]db.Folder, len(folders))
	childrenByPID := make(map[string][]string)
	for _, f := range folders {
		folderByID[f.ID] = f
		if f.ParentID != nil && *f.ParentID != "" {
			childrenByPID[*f.ParentID] = append(childrenByPID[*f.ParentID], f.ID)
		}
	}

	// Build folder subtree set when scope == "folder".
	targetFolderSet := make(map[string]bool)
	if req.Scope == "folder" && req.FolderID != "" {
		queue := []string{req.FolderID}
		for len(queue) > 0 {
			cur := queue[0]
			queue = queue[1:]
			if targetFolderSet[cur] {
				continue
			}
			targetFolderSet[cur] = true
			queue = append(queue, childrenByPID[cur]...)
		}
	}

	assigns, err := r.ListAssignments(ctx, db.AssignmentFilter{WorkspaceID: ws.ID})
	if err != nil {
		return nil, nil, fmt.Errorf("fsops: list assignments for rename: %w", err)
	}
	assignByMedia := make(map[string]db.Assignment, len(assigns))
	for _, a := range assigns {
		assignByMedia[a.MediaID] = a
	}

	var filtered []db.MediaItem
	categoryByMedia := make(map[string]string, len(allItems))
	for _, it := range allItems {
		cat := "Unsorted"
		isAssignedRealFolder := false
		var fid string
		if a, ok := assignByMedia[it.ID]; ok && a.FolderID != nil && *a.FolderID != "" {
			fid = *a.FolderID
			if f, fOK := folderByID[fid]; fOK && !f.IsSystem && !isReviewSystemName(f.Name) {
				isAssignedRealFolder = true
				cat = f.Name
			}
		}

		switch req.Scope {
		case "assigned":
			if !isAssignedRealFolder {
				continue
			}
		case "folder":
			if req.FolderID == "" || !targetFolderSet[fid] {
				continue
			}
		}
		categoryByMedia[it.ID] = SanitizeFilenameStem(cat, spaceRepl)
		filtered = append(filtered, it)
	}

	if req.SortOrder == "filename" {
		sort.Slice(filtered, func(i, j int) bool {
			li := strings.ToLower(filtered[i].Filename)
			lj := strings.ToLower(filtered[j].Filename)
			if li != lj {
				return li < lj
			}
			return filtered[i].ID < filtered[j].ID
		})
	} else {
		sort.Slice(filtered, func(i, j int) bool {
			ti := effectiveItemTime(filtered[i])
			tj := effectiveItemTime(filtered[j])
			if !ti.Equal(tj) {
				return ti.Before(tj)
			}
			li := strings.ToLower(filtered[i].Filename)
			lj := strings.ToLower(filtered[j].Filename)
			if li != lj {
				return li < lj
			}
			return filtered[i].ID < filtered[j].ID
		})
	}

	if digits := len(strconv.Itoa(seqStart + len(filtered))); digits > seqPad {
		seqPad = digits
	}

	type draftEntry struct {
		item       db.MediaItem
		row        RenamePreviewRow
		rawStem    string
		ext        string
		dir        string
		rawDst     string
		missing    bool
		exactSame  bool
		companions []CompanionFile
	}

	drafts := make([]draftEntry, 0, len(filtered))
	reserved := make(map[string]struct{}, len(filtered)*2)
	vacatingSources := make(map[string]struct{}, len(filtered)*2)

	for idx, it := range filtered {
		ts := effectiveItemTime(it)
		dateStr := ts.Format("2006-01-02")
		dateTimeStr := ts.Format("2006-01-02_15-04-05")
		cat := categoryByMedia[it.ID]
		aiTagRaw := "Untagged"
		if opts.TagByMedia != nil && strings.TrimSpace(opts.TagByMedia[it.ID]) != "" {
			aiTagRaw = opts.TagByMedia[it.ID]
		}
		aiTag := SanitizeFilenameStem(aiTagRaw, spaceRepl)
		origExt := filepath.Ext(it.Filename)
		origStem := SanitizeFilenameStem(strings.TrimSuffix(it.Filename, origExt), spaceRepl)
		seqStr := fmt.Sprintf("%0*d", seqPad, seqStart+idx)

		replacer := strings.NewReplacer(
			"{date}", dateStr,
			"{datetime}", dateTimeStr,
			"{category}", cat,
			"{tag}", aiTag,
			"{orig}", origStem,
			"{seq}", seqStr,
		)
		expandedStem := SanitizeFilenameStem(replacer.Replace(pattern), spaceRepl)
		ext := strings.ToLower(it.Extension)
		if ext == "" {
			ext = strings.ToLower(filepath.Ext(it.SourcePath))
		}
		rawName := expandedStem + ext
		dir := filepath.Dir(it.SourcePath)
		rawDst := filepath.Join(dir, rawName)

		row := RenamePreviewRow{
			MediaID:      it.ID,
			MediaType:    string(it.MediaType),
			SrcPath:      it.SourcePath,
			CurrentName:  it.Filename,
			NewName:      rawName,
			DstPath:      rawDst,
			Category:     cat,
			AITag:        aiTag,
			DateTakenISO: dateStr,
		}

		if _, statErr := os.Stat(it.SourcePath); statErr != nil {
			row.Status = "missing_source"
			row.StatusNote = "Source file missing on disk"
			drafts = append(drafts, draftEntry{item: it, row: row, missing: true})
			continue
		}

		itemCompanions := companionDirs.FindCompanions(it.SourcePath, compExts)
		row.CompanionCount = len(itemCompanions)
		for _, c := range itemCompanions {
			row.CompanionExts = append(row.CompanionExts, strings.ToLower(c.Ext))
		}

		if filepath.Base(it.SourcePath) == rawName {
			row.Status = "unchanged"
			row.StatusNote = "Filename unchanged"
			reserved[canonicalPathKey(it.SourcePath)] = struct{}{}
			for _, comp := range itemCompanions {
				reserved[canonicalPathKey(comp.SrcPath)] = struct{}{}
			}
			drafts = append(drafts, draftEntry{
				item:       it,
				row:        row,
				rawStem:    expandedStem,
				ext:        ext,
				dir:        dir,
				rawDst:     rawDst,
				exactSame:  true,
				companions: itemCompanions,
			})
			continue
		}

		vacatingSources[canonicalPathKey(it.SourcePath)] = struct{}{}
		for _, comp := range itemCompanions {
			vacatingSources[canonicalPathKey(comp.SrcPath)] = struct{}{}
		}
		drafts = append(drafts, draftEntry{
			item:       it,
			row:        row,
			rawStem:    expandedStem,
			ext:        ext,
			dir:        dir,
			rawDst:     rawDst,
			companions: itemCompanions,
		})
	}

	out := make([]plannedRenameItem, 0, len(drafts))
	for _, d := range drafts {
		if d.missing || d.exactSame {
			out = append(out, plannedRenameItem{
				Item:                  d.item,
				Row:                   d.row,
				IsDestinationExisting: d.item.IsDestinationExisting,
			})
			continue
		}

		resolvedDst, collided := resolveUniqueRenamePath(d.dir, d.rawStem, d.ext, d.item.SourcePath, reserved, vacatingSources)
		d.row.DstPath = resolvedDst
		d.row.NewName = filepath.Base(resolvedDst)
		if collided {
			d.row.Collision = true
			d.row.CollidedFrom = d.rawDst
			d.row.Status = "collision_resolved"
			d.row.StatusNote = fmt.Sprintf("Collision auto-numbered (%s -> %s)", filepath.Base(d.rawDst), d.row.NewName)
		} else {
			d.row.Status = "ready"
			if d.row.CompanionCount > 0 {
				d.row.StatusNote = fmt.Sprintf("Ready (+%d sidecar)", d.row.CompanionCount)
			} else {
				d.row.StatusNote = "Ready"
			}
		}

		var plannedComps []plannedRenameCompanion
		for _, comp := range d.companions {
			rawCompDst := companionDstPath(resolvedDst, comp)
			compExt := filepath.Ext(rawCompDst)
			compStem := strings.TrimSuffix(filepath.Base(rawCompDst), compExt)
			resolvedCompDst, compCollided := resolveUniqueRenamePath(
				filepath.Dir(rawCompDst), compStem, compExt, comp.SrcPath, reserved, vacatingSources,
			)
			pc := plannedRenameCompanion{
				CompanionFile: comp,
				DstPath:       resolvedCompDst,
			}
			if compCollided {
				pc.CollidedFrom = rawCompDst
			}
			plannedComps = append(plannedComps, pc)
		}

		out = append(out, plannedRenameItem{
			Item:                  d.item,
			Row:                   d.row,
			Companions:            plannedComps,
			IsDestinationExisting: d.item.IsDestinationExisting,
		})
	}

	return filtered, out, nil
}

// resolveUniqueRenamePath checks reserved targets and non-vacated disk files, auto-appending
// "_1", "_2", ... before ext cleanly whenever a target name already collides.
func resolveUniqueRenamePath(
	dir, stem, ext, selfSrc string,
	reserved map[string]struct{},
	vacatingSources map[string]struct{},
) (string, bool) {
	selfKey := canonicalPathKey(selfSrc)
	for idx := 0; ; idx++ {
		candName := stem + ext
		if idx > 0 {
			candName = fmt.Sprintf("%s_%d%s", stem, idx, ext)
		}
		candPath := filepath.Join(dir, candName)
		candKey := canonicalPathKey(candPath)

		if _, inPlan := reserved[candKey]; inPlan {
			continue
		}
		if _, onDiskErr := os.Stat(candPath); onDiskErr == nil {
			// A disk entry only blocks us if it is NOT being vacated by this batch
			// (and not a case-only rename of self on case-insensitive filesystems).
			_, isVacating := vacatingSources[candKey]
			if !isVacating && candKey != selfKey {
				continue
			}
		}
		reserved[candKey] = struct{}{}
		return candPath, idx > 0
	}
}
