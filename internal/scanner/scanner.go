package scanner

import (
	"context"
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

// FileScanError records a non-fatal error encountered on a single file during a scan.
type FileScanError struct {
	Path  string `json:"path"`
	Error string `json:"error"`
}

// ScanResult summarizes a completed workspace scan and duplicate detection pass.
type ScanResult struct {
	WorkspaceID      string               `json:"workspace_id"`
	TotalDiscovered  int                  `json:"total_discovered"`
	ProcessedCount   int                  `json:"processed_count"`
	ByType           map[db.MediaType]int `json:"by_type"`
	ExactGroups      int                  `json:"exact_groups"`
	PerceptualGroups int                  `json:"perceptual_groups"`
	FFmpeg           FFmpegStatus         `json:"ffmpeg"`
	VideoKeyframes   map[string][]string  `json:"video_keyframes,omitempty"`
	Errors           []FileScanError      `json:"errors,omitempty"`
}

// Scanner orchestrates file discovery, hashing, metadata/thumbnail extraction,
// SQLite persistence, and duplicate clustering for a workspace.
type Scanner struct {
	repo *repo.Repo
	cfg  Config
}

// New constructs a Scanner backed by repo and cfg.
func New(r *repo.Repo, cfg Config) *Scanner {
	return &Scanner{
		repo: r,
		cfg:  cfg.normalized(),
	}
}

// ScanWorkspace runs a full scan of ws's source (and optional destination) directories,
// persists media items in batches, and updates exact + perceptual duplicate groups.
func (s *Scanner) ScanWorkspace(ctx context.Context, ws db.Workspace) (ScanResult, error) {
	cfg := s.cfg.normalized()
	if cfg.ThumbnailDir == "" {
		cfg.ThumbnailDir = DefaultConfig(ws.ID).ThumbnailDir
	}

	ffmpegStatus := CheckFFmpeg(cfg.FFmpegPath, cfg.FFprobePath)
	res := ScanResult{
		WorkspaceID:    ws.ID,
		ByType:         make(map[db.MediaType]int),
		FFmpeg:         ffmpegStatus,
		VideoKeyframes: make(map[string][]string),
	}

	emitProgress(cfg, ScanProgress{Phase: "discover"})
	discovered, err := DiscoverFiles(ctx, ws, cfg)
	if err != nil {
		return res, err
	}
	res.TotalDiscovered = len(discovered)

	// Preload existing (source_path -> id) mappings so re-scans reuse the exact
	// primary key already referenced by embeddings, duplicate groups, and assignments.
	existingItems, err := s.repo.ListMediaItems(ctx, db.MediaFilter{WorkspaceID: ws.ID})
	if err != nil {
		return res, fmt.Errorf("scanner: preload existing media: %w", err)
	}
	existingIDByPath := make(map[string]string, len(existingItems))
	for _, it := range existingItems {
		existingIDByPath[canonicalPathKey(it.SourcePath)] = it.ID
	}

	type jobOutput struct {
		item      db.MediaItem
		keyframes []string
		errMsg    string
	}

	jobs := make(chan DiscoveredFile, len(discovered))
	outputs := make([]jobOutput, len(discovered))
	flushBatchSize := cfg.BatchSize
	if flushBatchSize <= 0 || flushBatchSize > 20 {
		flushBatchSize = 20
	}
	streamCh := make(chan db.MediaItem, flushBatchSize*2)
	var flushErr error
	var flushWg sync.WaitGroup
	flushWg.Add(1)
	go func() {
		defer flushWg.Done()
		ticker := time.NewTicker(250 * time.Millisecond)
		defer ticker.Stop()
		buf := make([]db.MediaItem, 0, flushBatchSize)
		flush := func() {
			if len(buf) == 0 || flushErr != nil {
				buf = buf[:0]
				return
			}
			if err := s.repo.UpsertMediaItems(ctx, buf); err != nil {
				flushErr = fmt.Errorf("scanner: persist media batch: %w", err)
			}
			buf = buf[:0]
		}
		for {
			select {
			case it, ok := <-streamCh:
				if !ok {
					flush()
					return
				}
				buf = append(buf, it)
				if len(buf) >= flushBatchSize {
					flush()
				}
			case <-ticker.C:
				flush()
			}
		}
	}()

	var nextIdx atomic.Int64
	var processedCount atomic.Int64
	var errCount atomic.Int64

	var wg sync.WaitGroup
	workerN := cfg.WorkerCount
	if len(discovered) < workerN {
		workerN = len(discovered)
	}
	if workerN < 1 {
		workerN = 1
	}

	for w := 0; w < workerN; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for f := range jobs {
				if ctx.Err() != nil {
					return
				}
				idx := int(nextIdx.Add(1) - 1)
				id := existingIDByPath[canonicalPathKey(f.Path)]
				if id == "" {
					id = db.NewID()
				}
				item, kfs, errMsg := processDiscoveredFile(ctx, ws.ID, id, f, ffmpegStatus, cfg)
				outputs[idx] = jobOutput{item: item, keyframes: kfs, errMsg: errMsg}
				if item.ID != "" {
					streamCh <- item
				}

				done := int(processedCount.Add(1))
				if errMsg != "" {
					errCount.Add(1)
				}
				emitProgress(cfg, ScanProgress{
					Phase:      "process",
					Processed:  done,
					Total:      len(discovered),
					Current:    f.Filename,
					ErrorCount: int(errCount.Load()),
				})
			}
		}()
	}

	for _, f := range discovered {
		jobs <- f
	}
	close(jobs)
	wg.Wait()
	close(streamCh)
	flushWg.Wait()

	if err := ctx.Err(); err != nil {
		return res, err
	}
	if flushErr != nil {
		return res, flushErr
	}

	for _, out := range outputs {
		if out.item.ID == "" {
			continue
		}
		res.ProcessedCount++
		res.ByType[out.item.MediaType]++
		if len(out.keyframes) > 0 {
			res.VideoKeyframes[out.item.ID] = out.keyframes
		}
		if out.errMsg != "" {
			res.Errors = append(res.Errors, FileScanError{Path: out.item.SourcePath, Error: out.errMsg})
		}
	}

	// Mark active items that no longer exist on disk or fall outside configured roots as 'missing'
	// so deleted/moved files or removed workspace source folders clear out of organizer views.
	seenPaths := make(map[string]struct{}, len(discovered))
	for _, f := range discovered {
		seenPaths[canonicalPathKey(f.Path)] = struct{}{}
	}
	for _, prev := range existingItems {
		if prev.Status != db.MediaStatusActive {
			continue
		}
		if _, ok := seenPaths[canonicalPathKey(prev.SourcePath)]; ok {
			continue
		}
		if _, statErr := os.Stat(prev.SourcePath); os.IsNotExist(statErr) {
			if !scanRootAvailableForPath(prev.SourcePath, ws) {
				continue
			}
			if err := s.repo.DeleteMediaItem(ctx, prev.ID); err != nil {
				return res, fmt.Errorf("scanner: prune missing media %q: %w", prev.SourcePath, err)
			}
			continue
		}
		if prev.IsDestinationExisting {
			continue
		}
		if !isUnderWorkspaceRoots(prev.SourcePath, ws) {
			_ = s.repo.UpdateMediaStatus(ctx, prev.ID, db.MediaStatusMissing)
		}
	}

	emitProgress(cfg, ScanProgress{Phase: "dedup", Processed: res.ProcessedCount, Total: res.ProcessedCount})

	exactCount, perceptualCount, err := s.RecomputeDuplicateGroups(ctx, ws)
	if err != nil {
		return res, err
	}
	res.ExactGroups = exactCount
	res.PerceptualGroups = perceptualCount

	emitProgress(cfg, ScanProgress{Phase: "done", Processed: res.ProcessedCount, Total: res.ProcessedCount, ErrorCount: len(res.Errors)})
	return res, nil
}

// RecomputeDuplicateGroups recalculates both exact and perceptual duplicate groups
// over active workspace items, automatically excluding quarantined/purged items and
// anything inside the Quarantined/ directory.
func (s *Scanner) RecomputeDuplicateGroups(ctx context.Context, ws db.Workspace) (int, int, error) {
	cfg := s.cfg.normalized()
	allActive, err := s.repo.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID: ws.ID,
		Status:      db.MediaStatusActive,
	})
	if err != nil {
		return 0, 0, fmt.Errorf("scanner: reload active media for dedup: %w", err)
	}
	eligible := filterActiveNonQuarantinePath(allActive, ws.DestinationPath)

	exactGroups := FindExactDuplicates(eligible, cfg.AutoKeepPriority)
	if err := s.repo.ReplaceDuplicateGroups(ctx, ws.ID, db.DuplicateGroupExact, exactGroups); err != nil {
		return 0, 0, fmt.Errorf("scanner: save exact duplicate groups: %w", err)
	}

	perceptualCfg := cfg.Perceptual
	if perceptualCfg.SimilarityPercent == nil && ws.PerceptualThreshold >= 0 {
		perceptualCfg.MaxHamming = ws.PerceptualThreshold
	}
	perceptualGroups := FindPerceptualDuplicates(eligible, perceptualCfg, cfg.AutoKeepPriority)
	if err := s.repo.ReplaceDuplicateGroups(ctx, ws.ID, db.DuplicateGroupPerceptual, perceptualGroups); err != nil {
		return 0, 0, fmt.Errorf("scanner: save perceptual duplicate groups: %w", err)
	}
	return len(exactGroups), len(perceptualGroups), nil
}

// RecomputePerceptualDuplicates re-clusters already-scanned active images and GIFs
// in SQLite using updated similarity settings—allowing instant UI slider updates
// while automatically excluding moved/purged items and the Quarantined directory.
func (s *Scanner) RecomputePerceptualDuplicates(
	ctx context.Context,
	workspaceID string,
	opts PerceptualConfig,
) ([]db.DuplicateGroupWithMembers, error) {
	ws, err := s.repo.GetWorkspace(ctx, workspaceID)
	if err != nil {
		return nil, fmt.Errorf("scanner: lookup workspace: %w", err)
	}
	active, err := s.repo.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID: workspaceID,
		Status:      db.MediaStatusActive,
	})
	if err != nil {
		return nil, fmt.Errorf("scanner: list active media: %w", err)
	}
	eligible := filterActiveNonQuarantinePath(active, ws.DestinationPath)
	groups := FindPerceptualDuplicates(eligible, opts, s.cfg.AutoKeepPriority)
	if err := s.repo.ReplaceDuplicateGroups(ctx, workspaceID, db.DuplicateGroupPerceptual, groups); err != nil {
		return nil, fmt.Errorf("scanner: replace perceptual groups: %w", err)
	}
	return s.repo.ListDuplicateGroups(ctx, workspaceID, db.DuplicateGroupPerceptual, false)
}

func filterActiveNonQuarantinePath(items []db.MediaItem, destPath string) []db.MediaItem {
	out := make([]db.MediaItem, 0, len(items))
	for _, it := range items {
		if it.Status != db.MediaStatusActive {
			continue
		}
		if IsInQuarantineDir(it.SourcePath, destPath) {
			continue
		}
		out = append(out, it)
	}
	return out
}

func processDiscoveredFile(
	ctx context.Context,
	workspaceID, id string,
	f DiscoveredFile,
	ffmpegStatus FFmpegStatus,
	cfg Config,
) (db.MediaItem, []string, string) {
	now := time.Now().UTC()
	item := db.MediaItem{
		ID:                    id,
		WorkspaceID:           workspaceID,
		SourcePath:            f.Path,
		Filename:              f.Filename,
		Extension:             f.Extension,
		MediaType:             f.MediaType,
		IsDestinationExisting: f.IsDestinationExisting,
		SizeBytes:             f.SizeBytes,
		FileModifiedAt:        f.ModifiedAt,
		Status:                db.MediaStatusActive,
		CreatedAt:             now,
		UpdatedAt:             now,
	}

	hash, err := ComputeXXHash64(f.Path)
	if err != nil {
		item.ScanError = err.Error()
		return item, nil, err.Error()
	}
	item.XXHash64 = hash

	switch f.MediaType {
	case db.MediaTypeImage, db.MediaTypeGIF:
		meta, err := ProcessImage(f.Path, hash, f.MediaType == db.MediaTypeGIF, cfg)
		if err != nil {
			item.ScanError = err.Error()
			return item, nil, err.Error()
		}
		item.Width = &meta.Width
		item.Height = &meta.Height
		item.PHash64 = &meta.PHash64
		item.DHash64 = &meta.DHash64
		item.ExifTakenAt = meta.ExifTakenAt
		item.ThumbPath = meta.ThumbPath
	case db.MediaTypeVideo:
		if cfg.ExtractVideoKeyframes && ffmpegStatus.Available {
			vmeta, err := ExtractVideoKeyframes(ctx, ffmpegStatus, f.Path, hash, cfg)
			if err != nil {
				item.ScanError = err.Error()
				return item, nil, err.Error()
			}
			item.Width = vmeta.Width
			item.Height = vmeta.Height
			item.DurationMs = vmeta.DurationMs
			item.ThumbPath = vmeta.ThumbPath
			return item, vmeta.KeyframePaths, ""
		}
	case db.MediaTypeDocument:
		// Documents are routed purely by deterministic rules in v1 (no image/CLIP processing).
	}

	return item, nil, ""
}

func emitProgress(cfg Config, p ScanProgress) {
	if cfg.ProgressFn != nil {
		cfg.ProgressFn(p)
	}
}

func isUnderWorkspaceRoots(filePath string, ws db.Workspace) bool {
	if isUnderDir(filePath, ws.DestinationPath) {
		return true
	}
	for _, src := range ws.SourcePaths {
		if isUnderDir(filePath, src) {
			return true
		}
	}
	return false
}

// scanRootAvailableForPath prevents missing-file pruning when its containing
// configured source or indexed destination root is unavailable (for example, an
// unmounted volume). A root must still exist as a directory before we infer that
// a child file was deleted.
func scanRootAvailableForPath(filePath string, ws db.Workspace) bool {
	roots := append([]string(nil), ws.SourcePaths...)
	if ws.IndexExistingDest && ws.DestinationPath != "" {
		roots = append(roots, ws.DestinationPath)
	}
	var bestRoot string
	for _, root := range roots {
		if isUnderDir(filePath, root) && len(root) > len(bestRoot) {
			bestRoot = root
		}
	}
	if bestRoot == "" {
		return false
	}
	info, err := os.Stat(bestRoot)
	return err == nil && info.IsDir()
}
