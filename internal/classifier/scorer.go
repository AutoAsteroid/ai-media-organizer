package classifier

import (
	"context"
	"fmt"
	"path"
	"sort"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

// ClassifyOptions holds scoring weights, thresholds, and tree depth limits.
type ClassifyOptions struct {
	WImg          float64
	WText         float64
	MinConfidence float64
	MinMargin     float64
	MaxDepth      int
}

// OptionsFromWorkspace initializes ClassifyOptions from a Workspace's stored thresholds.
func OptionsFromWorkspace(ws db.Workspace) ClassifyOptions {
	maxDepth := ws.MaxDepth
	if maxDepth <= 0 {
		maxDepth = 4
	}
	return ClassifyOptions{
		WImg:          ws.WImg,
		WText:         ws.WText,
		MinConfidence: ws.MinConfidence,
		MinMargin:     ws.MinMargin,
		MaxDepth:      maxDepth,
	}
}

// ClassifyResult summarizes the outcome of a full virtual classification pass.
type ClassifyResult struct {
	TotalItems  int                         `json:"total_items"`
	BySource    map[db.AssignmentSource]int `json:"by_source"`
	ByFolder    map[string]int              `json:"by_folder"`
	Assignments []db.Assignment             `json:"assignments"`
}

// ScoreFolder computes the unified similarity score for mediaVec against folder f:
//   - Both vectors present: normalized w_img*cos(v, centroid) + w_text*cos(v, text_vector)
//   - Only text_vector (Mode A): effective w_text = 1.0
//   - Only image_centroid (Mode B): effective w_img = 1.0
//   - Neither vector: returns (0, false)
func ScoreFolder(mediaVec []float32, f db.Folder, wImg, wText float64) (float64, bool) {
	if len(mediaVec) == 0 {
		return 0, false
	}
	hasImg := len(f.ImageCentroid) == len(mediaVec)
	hasText := len(f.TextVector) == len(mediaVec)

	switch {
	case hasImg && hasText:
		wi := max(0.0, wImg)
		wt := max(0.0, wText)
		sum := wi + wt
		if sum <= 1e-12 {
			wi, wt = 0.5, 0.5
		} else {
			wi /= sum
			wt /= sum
		}
		imgSim := ai.CosineSimilarity(mediaVec, f.ImageCentroid)
		txtSim := ai.CosineSimilarity(mediaVec, f.TextVector)
		return wi*imgSim + wt*txtSim, true
	case hasText:
		return ai.CosineSimilarity(mediaVec, f.TextVector), true
	case hasImg:
		return ai.CosineSimilarity(mediaVec, f.ImageCentroid), true
	default:
		return 0, false
	}
}

// BuildFolderPaths resolves every folder ID to its slash-separated relative path
// from the destination root (e.g. "Travel/Japan/Tokyo").
func BuildFolderPaths(folders []db.Folder) map[string]string {
	byID := make(map[string]db.Folder, len(folders))
	for _, f := range folders {
		byID[f.ID] = f
	}
	cache := make(map[string]string, len(folders))
	visiting := make(map[string]bool)

	var resolve func(id string) string
	resolve = func(id string) string {
		if p, ok := cache[id]; ok {
			return p
		}
		f, ok := byID[id]
		if !ok || visiting[id] {
			return ""
		}
		visiting[id] = true
		defer delete(visiting, id)

		var rel string
		if f.ParentID == nil || *f.ParentID == "" {
			rel = f.Name
		} else {
			parentPath := resolve(*f.ParentID)
			if parentPath == "" {
				rel = f.Name
			} else {
				rel = path.Join(parentPath, f.Name)
			}
		}
		cache[id] = rel
		return rel
	}

	for _, f := range folders {
		resolve(f.ID)
	}
	return cache
}

// Session caches a workspace's folder tree, rules, active media, embeddings,
// and assignments in memory so threshold slider adjustments and live Mode B
// seed corrections re-score thousands of items in milliseconds.
type Session struct {
	repo         *repo.Repo
	workspace    db.Workspace
	reviewFolder db.Folder

	folders       []db.Folder
	folderByID    map[string]db.Folder
	folderPaths   map[string]string
	roots         []db.Folder
	childrenByPID map[string][]db.Folder

	rules       []CompiledRule
	items       []db.MediaItem
	embeddings  map[string][]float32
	assignments map[string]db.Assignment
}

// NewSession loads workspace state into memory and ensures a 'Review' folder exists.
func NewSession(ctx context.Context, r *repo.Repo, ws db.Workspace) (*Session, error) {
	reviewFolder, err := r.EnsureReviewFolder(ctx, ws.ID)
	if err != nil {
		return nil, fmt.Errorf("classifier: ensure Review folder: %w", err)
	}
	s := &Session{
		repo:         r,
		workspace:    ws,
		reviewFolder: reviewFolder,
	}
	if err := s.Reload(ctx); err != nil {
		return nil, err
	}
	return s, nil
}

// SetWorkspace updates the in-memory workspace configuration (such as live slider thresholds).
func (s *Session) SetWorkspace(ws db.Workspace) {
	s.workspace = ws
}

// Reload refreshes folders, rules, active media items, embeddings, and assignments from SQLite.
func (s *Session) Reload(ctx context.Context) error {
	folders, err := s.repo.ListFolders(ctx, s.workspace.ID)
	if err != nil {
		return fmt.Errorf("classifier: load folders: %w", err)
	}
	rawRules, err := s.repo.ListRules(ctx, s.workspace.ID, "")
	if err != nil {
		return fmt.Errorf("classifier: load rules: %w", err)
	}
	compiled, err := CompileRules(rawRules)
	if err != nil {
		return err
	}

	isDest := false
	items, err := s.repo.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID:           s.workspace.ID,
		Status:                db.MediaStatusActive,
		IsDestinationExisting: &isDest,
	})
	if err != nil {
		return fmt.Errorf("classifier: load active media: %w", err)
	}

	embs, err := s.repo.ListWorkspaceEmbeddings(ctx, s.workspace.ID)
	if err != nil {
		return fmt.Errorf("classifier: load embeddings: %w", err)
	}
	embMap := make(map[string][]float32, len(embs))
	for _, e := range embs {
		embMap[e.MediaID] = e.Vector
	}

	existingAssigns, err := s.repo.ListAssignments(ctx, db.AssignmentFilter{WorkspaceID: s.workspace.ID})
	if err != nil {
		return fmt.Errorf("classifier: load assignments: %w", err)
	}
	assignMap := make(map[string]db.Assignment, len(existingAssigns))
	for _, a := range existingAssigns {
		assignMap[a.MediaID] = a
	}

	s.setFolders(folders)
	s.rules = compiled
	s.items = items
	s.embeddings = embMap
	s.assignments = assignMap
	return nil
}

func (s *Session) setFolders(folders []db.Folder) {
	s.folders = folders
	s.folderByID = make(map[string]db.Folder, len(folders))
	s.roots = nil
	s.childrenByPID = make(map[string][]db.Folder)
	for _, f := range folders {
		s.folderByID[f.ID] = f
		if f.IsSystem {
			continue
		}
		if f.ParentID == nil || *f.ParentID == "" {
			s.roots = append(s.roots, f)
		} else {
			s.childrenByPID[*f.ParentID] = append(s.childrenByPID[*f.ParentID], f)
		}
	}
	s.folderPaths = BuildFolderPaths(folders)
}

// ClassifyAll evaluates deterministic rules and top-down AI routing across all
// active source media items, preserving locked manual assignments, and persists
// results to SQLite.
func (s *Session) ClassifyAll(ctx context.Context, opts ClassifyOptions) (ClassifyResult, error) {
	if opts.MaxDepth <= 0 {
		opts.MaxDepth = s.workspace.MaxDepth
		if opts.MaxDepth <= 0 {
			opts.MaxDepth = 4
		}
	}

	if err := s.syncManualCentroids(ctx); err != nil {
		return ClassifyResult{}, err
	}

	now := time.Now().UTC()
	res := ClassifyResult{
		TotalItems:  len(s.items),
		BySource:    make(map[db.AssignmentSource]int),
		ByFolder:    make(map[string]int),
		Assignments: make([]db.Assignment, 0, len(s.items)),
	}

	var toPersist []db.Assignment

	for _, it := range s.items {
		if existing, ok := s.assignments[it.ID]; ok && existing.IsLocked && existing.Source == db.SourceManual && existing.FolderID != nil {
			// Preserve manual locks, refreshing proposed_rel_path if the folder was renamed.
			if folderRel, ok := s.folderPaths[*existing.FolderID]; ok {
				existing.ProposedRelPath = path.Join(folderRel, it.Filename)
			}
			res.Assignments = append(res.Assignments, existing)
			res.BySource[existing.Source]++
			if existing.FolderID != nil {
				res.ByFolder[*existing.FolderID]++
			}
			continue
		}

		a := s.classifySingle(it, opts, now)
		s.assignments[it.ID] = a
		toPersist = append(toPersist, a)
		res.Assignments = append(res.Assignments, a)
		res.BySource[a.Source]++
		if a.FolderID != nil {
			res.ByFolder[*a.FolderID]++
		}
	}

	if err := s.repo.UpsertAssignments(ctx, toPersist, true); err != nil {
		return res, fmt.Errorf("classifier: persist assignments: %w", err)
	}
	return res, nil
}

func (s *Session) classifySingle(it db.MediaItem, opts ClassifyOptions, now time.Time) db.Assignment {
	// 1. Deterministic fast-path rules always execute before AI.
	if matched, ok := MatchFirstRule(it, s.rules); ok {
		fid := matched.Rule.FolderID
		rid := matched.Rule.ID
		relDir := s.folderPaths[fid]
		if sub := FormatDateSubfolder(it, matched.Rule.DateSubfolderFmt); sub != "" {
			relDir = path.Join(relDir, sub)
		}
		return db.Assignment{
			MediaID:         it.ID,
			WorkspaceID:     s.workspace.ID,
			FolderID:        &fid,
			Source:          db.SourceRule,
			Confidence:      1.0,
			Margin:          1.0,
			MatchedRuleID:   &rid,
			ProposedRelPath: path.Join(relDir, it.Filename),
			UpdatedAt:       now,
		}
	}

	// 2. Documents are strictly rule-routed in v1; unmatched documents go to Review.
	if it.MediaType == db.MediaTypeDocument || it.MediaType == db.MediaTypeOther {
		revID := s.reviewFolder.ID
		return db.Assignment{
			MediaID:         it.ID,
			WorkspaceID:     s.workspace.ID,
			FolderID:        &revID,
			Source:          db.SourceReview,
			ProposedRelPath: path.Join(s.folderPaths[revID], it.Filename),
			UpdatedAt:       now,
		}
	}

	// 3. Top-down hierarchical AI scoring.
	vec := s.embeddings[it.ID]
	if len(vec) == 0 {
		revID := s.reviewFolder.ID
		return db.Assignment{
			MediaID:         it.ID,
			WorkspaceID:     s.workspace.ID,
			FolderID:        &revID,
			Source:          db.SourceReview,
			ProposedRelPath: path.Join(s.folderPaths[revID], it.Filename),
			UpdatedAt:       now,
		}
	}

	folder, source, conf, margin := s.scoreTopDown(vec, opts)
	fid := folder.ID
	return db.Assignment{
		MediaID:         it.ID,
		WorkspaceID:     s.workspace.ID,
		FolderID:        &fid,
		Source:          source,
		Confidence:      conf,
		Margin:          margin,
		ProposedRelPath: path.Join(s.folderPaths[fid], it.Filename),
		UpdatedAt:       now,
	}
}

func (s *Session) scoreTopDown(
	mediaVec []float32,
	opts ClassifyOptions,
) (db.Folder, db.AssignmentSource, float64, float64) {
	candidates := s.roots
	var currentParent *db.Folder
	var bestConf, bestMargin float64

	for level := 0; level < opts.MaxDepth && len(candidates) > 0; level++ {
		type scoredFolder struct {
			folder db.Folder
			score  float64
		}
		var scored []scoredFolder
		for _, f := range candidates {
			if sc, ok := ScoreFolder(mediaVec, f, opts.WImg, opts.WText); ok {
				scored = append(scored, scoredFolder{folder: f, score: sc})
			}
		}
		if len(scored) == 0 {
			break
		}

		sort.SliceStable(scored, func(i, j int) bool {
			if scored[i].score != scored[j].score {
				return scored[i].score > scored[j].score
			}
			if scored[i].folder.SortOrder != scored[j].folder.SortOrder {
				return scored[i].folder.SortOrder < scored[j].folder.SortOrder
			}
			return scored[i].folder.Name < scored[j].folder.Name
		})

		top1 := scored[0]
		margin := top1.score
		if len(scored) >= 2 {
			margin = top1.score - scored[1].score
		}

		if top1.score < opts.MinConfidence || (len(scored) >= 2 && margin < opts.MinMargin) {
			if currentParent == nil {
				// Root-level low confidence or tie -> route to top-level Review.
				return s.reviewFolder, db.SourceReview, top1.score, margin
			}
			// Subfolder-level low confidence or tie -> keep in parent folder.
			return *currentParent, db.SourceAI, bestConf, bestMargin
		}

		chosen := top1.folder
		currentParent = &chosen
		bestConf = top1.score
		bestMargin = margin
		candidates = s.childrenByPID[chosen.ID]
	}

	if currentParent == nil {
		return s.reviewFolder, db.SourceReview, 0, 0
	}
	return *currentParent, db.SourceAI, bestConf, bestMargin
}

// AssignManual locks mediaID onto targetFolderID (e.g. drag-and-drop in the UI).
// When markAsSeed is true (Mode B), it recomputes affected folder image centroids
// from seed embeddings and immediately re-scores unlocked workspace items.
func (s *Session) AssignManual(
	ctx context.Context,
	mediaID, targetFolderID string,
	markAsSeed bool,
	opts ClassifyOptions,
) (ClassifyResult, error) {
	target, ok := s.folderByID[targetFolderID]
	if !ok {
		return ClassifyResult{}, fmt.Errorf("classifier: target folder %q not found", targetFolderID)
	}
	if target.IsSystem {
		markAsSeed = false
	}

	var itemFilename string
	for _, it := range s.items {
		if it.ID == mediaID {
			itemFilename = it.Filename
			break
		}
	}
	if itemFilename == "" {
		return ClassifyResult{}, fmt.Errorf("classifier: active media item %q not found", mediaID)
	}

	var prevSeedFolderID string
	if prev, ok := s.assignments[mediaID]; ok && prev.IsSeed && prev.FolderID != nil {
		prevSeedFolderID = *prev.FolderID
	}

	if err := s.syncManualCentroids(ctx); err != nil {
		return ClassifyResult{}, err
	}

	now := time.Now().UTC()
	source := db.SourceManual
	isLocked := !target.IsSystem
	if target.IsSystem {
		source = db.SourceReview
	}
	updated := db.Assignment{
		MediaID:         mediaID,
		WorkspaceID:     s.workspace.ID,
		FolderID:        &target.ID,
		Source:          source,
		Confidence:      1.0,
		Margin:          1.0,
		IsSeed:          markAsSeed,
		IsLocked:        isLocked,
		ProposedRelPath: path.Join(s.folderPaths[target.ID], itemFilename),
		UpdatedAt:       now,
	}
	if err := s.repo.UpsertAssignments(ctx, []db.Assignment{updated}, false); err != nil {
		return ClassifyResult{}, fmt.Errorf("classifier: save manual assignment: %w", err)
	}
	s.assignments[mediaID] = updated

	// Recompute centroids for both old seed folder (if moved) and new seed folder.
	affected := make(map[string]struct{})
	if prevSeedFolderID != "" && (prevSeedFolderID != target.ID || !markAsSeed) {
		affected[prevSeedFolderID] = struct{}{}
	}
	if markAsSeed {
		affected[target.ID] = struct{}{}
	}
	for fid := range affected {
		if err := s.recomputeFolderCentroid(ctx, fid); err != nil {
			return ClassifyResult{}, err
		}
	}

	// Only re-score unlocked workspace items when a Teach-by-Example seed centroid
	// actually changed; plain manual drags must never clobber existing folder assignments.
	if len(affected) == 0 {
		return s.currentClassifyResult(), nil
	}

	return s.ClassifyAll(ctx, opts)
}

func (s *Session) currentClassifyResult() ClassifyResult {
	res := ClassifyResult{
		TotalItems:  len(s.items),
		BySource:    make(map[db.AssignmentSource]int),
		ByFolder:    make(map[string]int),
		Assignments: make([]db.Assignment, 0, len(s.items)),
	}
	for _, it := range s.items {
		a, ok := s.assignments[it.ID]
		if !ok {
			continue
		}
		res.Assignments = append(res.Assignments, a)
		if a.Source != "" {
			res.BySource[a.Source]++
		}
		if a.FolderID != nil {
			res.ByFolder[*a.FolderID]++
		}
	}
	return res
}

// UnlockAssignment clears IsLocked/IsSeed on mediaID, updates the folder centroid
// if it was previously a seed, and re-runs classification.
func (s *Session) UnlockAssignment(ctx context.Context, mediaID string, opts ClassifyOptions) (ClassifyResult, error) {
	prev, ok := s.assignments[mediaID]
	if !ok {
		return s.ClassifyAll(ctx, opts)
	}
	var seedFolderID string
	if prev.IsSeed && prev.FolderID != nil {
		seedFolderID = *prev.FolderID
	}
	prev.IsLocked = false
	prev.IsSeed = false
	prev.UpdatedAt = time.Now().UTC()

	if err := s.repo.UpsertAssignments(ctx, []db.Assignment{prev}, false); err != nil {
		return ClassifyResult{}, fmt.Errorf("classifier: unlock assignment: %w", err)
	}
	s.assignments[mediaID] = prev

	if seedFolderID != "" {
		if err := s.recomputeFolderCentroid(ctx, seedFolderID); err != nil {
			return ClassifyResult{}, err
		}
	}
	return s.ClassifyAll(ctx, opts)
}

func (s *Session) syncManualCentroids(ctx context.Context) error {
	for _, f := range s.folders {
		if f.IsSystem {
			continue
		}
		hasManualOrSeed := false
		for _, a := range s.assignments {
			if a.FolderID != nil && *a.FolderID == f.ID && (a.IsSeed || a.Source == db.SourceManual) {
				hasManualOrSeed = true
				break
			}
		}
		if !hasManualOrSeed && f.SeedCount == 0 {
			continue
		}
		if err := s.recomputeFolderCentroid(ctx, f.ID); err != nil {
			return err
		}
	}
	return nil
}

func (s *Session) recomputeFolderCentroid(ctx context.Context, folderID string) error {
	f, ok := s.folderByID[folderID]
	if !ok || f.IsSystem {
		return nil
	}
	var seedVecs [][]float32
	for mid, a := range s.assignments {
		if (a.IsSeed || a.Source == db.SourceManual) && a.FolderID != nil && *a.FolderID == folderID {
			if vec := s.embeddings[mid]; len(vec) > 0 {
				seedVecs = append(seedVecs, vec)
			}
		}
	}

	centroid := ai.AverageVectors(seedVecs)
	seedCount := len(seedVecs)
	if err := s.repo.UpdateFolderVectors(ctx, folderID, f.TextVector, f.TextVectorModel, centroid, seedCount); err != nil {
		return fmt.Errorf("classifier: update centroid for folder %q: %w", f.Name, err)
	}

	f.ImageCentroid = centroid
	f.SeedCount = seedCount
	s.folderByID[folderID] = f
	for i := range s.folders {
		if s.folders[i].ID == folderID {
			s.folders[i] = f
		}
	}
	s.setFolders(s.folders)
	return nil
}
