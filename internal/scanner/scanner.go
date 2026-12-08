package scanner

import (
	"context"
	"fmt"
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
	WorkspaceID      string              `json:"workspace_id"`
	TotalDiscovered  int                 `json:"total_discovered"`
	ProcessedCount   int                 `json:"processed_count"`
	ByType           map[db.MediaType]int `json:"by_type"`
	ExactGroups      int                 `json:"exact_groups"`
	PerceptualGroups int                 `json:"perceptual_groups"`
	FFmpeg           FFmpegStatus        `json:"ffmpeg"`
	VideoKeyframes   map[string][]string `json:"video_keyframes,omitempty"`
	Errors           []FileScanError     `json:"errors,omitempty"`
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

	if err := ctx.Err(); err != nil {
		return res, err
	}

	items := make([]db.MediaItem, 0, len(outputs))
	for _, out := range outputs {
		if out.item.ID == "" {
			continue
		}
		items = append(items, out.item)
		res.ByType[out.item.MediaType]++
		if len(out.keyframes) > 0 {
			res.VideoKeyframes[out.item.ID] = out.keyframes
		}
		if out.errMsg != "" {
			res.Errors = append(res.Errors, FileScanError{Path: out.item.SourcePath, Error: out.errMsg})
		}
	}
	res.ProcessedCount = len(items)

	// Persist scanned media items in batches.
	for start := 0; start < len(items); start += cfg.BatchSize {
		end := start + cfg.BatchSize
		if end > len(items) {
			end = len(items)
		}
		if err := s.repo.UpsertMediaItems(ctx, items[start:end]); err != nil {
			return res, fmt.Errorf("scanner: persist media batch: %w", err)
		}
	}

	emitProgress(cfg, ScanProgress{Phase: "dedup", Processed: len(items), Total: len(items)})

	allActive, err := s.repo.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID: ws.ID,
		Status:      db.MediaStatusActive,
	})
	if err != nil {
		return res, fmt.Errorf("scanner: reload active media for dedup: %w", err)
	}

	exactGroups := FindExactDuplicates(allActive, cfg.AutoKeepPriority)
	if err := s.repo.ReplaceDuplicateGroups(ctx, ws.ID, db.DuplicateGroupExact, exactGroups); err != nil {
		return res, fmt.Errorf("scanner: save exact duplicate groups: %w", err)
	}
	res.ExactGroups = len(exactGroups)

	perceptualCfg := cfg.Perceptual
	if perceptualCfg.SimilarityPercent == nil && ws.PerceptualThreshold >= 0 {
		perceptualCfg.MaxHamming = ws.PerceptualThreshold
	}
	perceptualGroups := FindPerceptualDuplicates(allActive, perceptualCfg, cfg.AutoKeepPriority)
	if err := s.repo.ReplaceDuplicateGroups(ctx, ws.ID, db.DuplicateGroupPerceptual, perceptualGroups); err != nil {
		return res, fmt.Errorf("scanner: save perceptual duplicate groups: %w", err)
	}
	res.PerceptualGroups = len(perceptualGroups)

	emitProgress(cfg, ScanProgress{Phase: "done", Processed: len(items), Total: len(items), ErrorCount: len(res.Errors)})
	return res, nil
}

// RecomputePerceptualDuplicates re-clusters already-scanned active images and GIFs
// in SQLite using updated similarity settings—allowing instant UI slider updates
// without touching disk.
func (s *Scanner) RecomputePerceptualDuplicates(
	ctx context.Context,
	workspaceID string,
	opts PerceptualConfig,
) ([]db.DuplicateGroupWithMembers, error) {
	active, err := s.repo.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID: workspaceID,
		Status:      db.MediaStatusActive,
	})
	if err != nil {
		return nil, fmt.Errorf("scanner: list active media: %w", err)
	}
	groups := FindPerceptualDuplicates(active, opts, s.cfg.AutoKeepPriority)
	if err := s.repo.ReplaceDuplicateGroups(ctx, workspaceID, db.DuplicateGroupPerceptual, groups); err != nil {
		return nil, fmt.Errorf("scanner: replace perceptual groups: %w", err)
	}
	return s.repo.ListDuplicateGroups(ctx, workspaceID, db.DuplicateGroupPerceptual, false)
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
