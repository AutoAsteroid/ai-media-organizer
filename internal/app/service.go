// Package app provides the Wails-bound backend service orchestrating workspaces,
// scanning, consent-gated AI sidecar management, virtual classification, and disk fsops.
package app

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/classifier"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
	"github.com/AutoAsteroid/ai-media-organizer/internal/fsops"
	"github.com/AutoAsteroid/ai-media-organizer/internal/scanner"
)

// EventEmitter delivers background progress events (e.g., Wails runtime EventsEmit).
type EventEmitter func(event string, data any)

// DirPickerFn opens a native OS folder selection dialog.
type DirPickerFn func(ctx context.Context, title string) (string, error)

// Service exposes all desktop application capabilities for Wails IPC and tests.
type Service struct {
	ctx            context.Context
	store          *db.Store
	repo           *repo.Repo
	thumbBaseDir   string
	sidecarCfg     ai.SidecarConfig
	sidecarMgr     *ai.SidecarManager
	ollamaEndpoint string
	ollamaClient   *http.Client
	emit           EventEmitter
	pickDir        DirPickerFn

	mu                 sync.Mutex
	updateMu           sync.Mutex
	appVersion         string
	updateChecked      bool
	updateResult       UpdateCheckResult
	ffmpegDownloadMu   sync.Mutex
	rankingMu          sync.Mutex
	visualQualityCache map[string]cachedVisualQuality
	timelineGPSCache   map[string]cachedTimelineGPS
	embedder           ai.Embedder
	modelManager       ai.ModelManager
	clusterLabeler     ai.ClusterLabeler
	setupCancel        context.CancelFunc
	sidecarErr         string
	sessions           map[string]*classifier.Session
	videoKeyframes     map[string]map[string][]string
	queryVecCache      *classifier.QueryVectorCache
	searchEmbeddings   *classifier.EmbeddingCache
}

// ServiceConfig configures Service dependencies.
type ServiceConfig struct {
	Store            *db.Store
	ThumbBaseDir     string
	SidecarCfg       ai.SidecarConfig
	OllamaEndpoint   string
	OllamaHTTPClient *http.Client
	Emitter          EventEmitter
	DirPicker        DirPickerFn
	Embedder         ai.Embedder       // Optional override for testing
	ModelManager     ai.ModelManager   // Optional override for testing
	ClusterLabeler   ai.ClusterLabeler // Optional override for testing
}

// NewService constructs a Service backed by cfg.Store.
func NewService(cfg ServiceConfig) *Service {
	thumbDir := cfg.ThumbBaseDir
	if thumbDir == "" {
		thumbDir = DefaultThumbBaseDir()
	}
	scCfg := cfg.SidecarCfg
	if scCfg.SidecarDir == "" {
		scCfg = ai.DefaultSidecarConfig("")
	}
	ollamaEp := strings.TrimSpace(cfg.OllamaEndpoint)
	if ollamaEp == "" {
		ollamaEp = defaultOllamaEndpoint
	}
	emit := cfg.Emitter
	if emit == nil {
		emit = func(string, any) {}
	}
	s := &Service{
		store:            cfg.Store,
		appVersion:       "",
		repo:             repo.New(cfg.Store),
		thumbBaseDir:     thumbDir,
		sidecarCfg:       scCfg,
		sidecarMgr:       ai.NewSidecarManager(scCfg),
		ollamaEndpoint:   ollamaEp,
		ollamaClient:     cfg.OllamaHTTPClient,
		emit:             emit,
		pickDir:          cfg.DirPicker,
		embedder:         cfg.Embedder,
		modelManager:     cfg.ModelManager,
		clusterLabeler:   cfg.ClusterLabeler,
		sessions:         make(map[string]*classifier.Session),
		videoKeyframes:   make(map[string]map[string][]string),
		queryVecCache:    classifier.NewQueryVectorCache(0),
		searchEmbeddings: classifier.NewEmbeddingCache(),
	}
	return s
}

// Startup records the Wails lifecycle context and probes the Python sidecar
// non-fatally so missing Python deps surface as a helpful UI banner.
func (s *Service) Startup(ctx context.Context) {
	s.ctx = ctx
	go func() {
		_, _ = s.EnsureSidecarStarted()
	}()
}

// Shutdown cleanly terminates the managed Python sidecar and closes SQLite.
func (s *Service) Shutdown(ctx context.Context) {
	if s.sidecarMgr != nil {
		_ = s.sidecarMgr.Stop(ctx)
	}
	if s.store != nil {
		_ = s.store.Close()
	}
}

func (s *Service) bgCtx() context.Context {
	if s.ctx != nil {
		return s.ctx
	}
	return context.Background()
}

// PickDirectory opens the OS directory picker dialog if configured.
func (s *Service) PickDirectory(title string) (string, error) {
	if s.pickDir == nil {
		return "", errors.New("app: directory picker unavailable")
	}
	return s.pickDir(s.bgCtx(), title)
}

// EnsureSidecarStarted starts the managed Python FastAPI sidecar if not already running.
func (s *Service) EnsureSidecarStarted() (ai.SidecarStatus, error) {
	s.mu.Lock()
	emb := s.embedder
	s.mu.Unlock()

	if emb != nil {
		st, err := emb.Health(s.bgCtx())
		if err == nil {
			s.mu.Lock()
			s.sidecarErr = ""
			s.mu.Unlock()
			return st, nil
		}
	}

	client, err := s.sidecarMgr.Start(s.bgCtx())
	if err != nil {
		s.mu.Lock()
		s.sidecarErr = err.Error()
		s.mu.Unlock()
		return ai.SidecarStatus{}, err
	}

	st, err := client.Health(s.bgCtx())
	s.mu.Lock()
	if err != nil {
		s.sidecarErr = err.Error()
	} else {
		s.embedder = client
		s.modelManager = client
		s.clusterLabeler = client
		s.sidecarErr = ""
	}
	s.mu.Unlock()
	s.emit("sidecar:status", st)
	return st, err
}

// BootstrapSidecar provisions the standalone uv + Python AI runtime after
// explicit user consent (allowInstall=true) and starts the FastAPI sidecar.
func (s *Service) BootstrapSidecar(allowInstall bool) (ai.SidecarStatus, error) {
	ctx, done := s.beginSetupContext()
	defer done()
	return s.bootstrapSidecarWithCtx(ctx, allowInstall)
}

func (s *Service) bootstrapSidecarWithCtx(ctx context.Context, allowInstall bool) (ai.SidecarStatus, error) {
	if allowInstall && s.sidecarMgr != nil {
		// Stop any running sidecar before uv upgrades wheels inside .venv so Windows
		// does not hold file locks on torch DLLs.
		_ = s.sidecarMgr.Stop(ctx)
		s.mu.Lock()
		s.embedder = nil
		s.modelManager = nil
		s.clusterLabeler = nil
		s.mu.Unlock()
	}
	if _, err := ai.BootstrapSidecar(ctx, s.sidecarCfg, allowInstall, func(p ai.ModelDownloadProgress) {
		s.emit("model:download", p)
	}); err != nil {
		return ai.SidecarStatus{}, err
	}
	return s.EnsureSidecarStarted()
}

// CancelModelSetup aborts any active uv sidecar bootstrap or model download.
func (s *Service) CancelModelSetup() error {
	s.mu.Lock()
	cancel := s.setupCancel
	s.setupCancel = nil
	s.mu.Unlock()
	if cancel != nil {
		cancel()
		s.emit("model:download", ai.ModelDownloadProgress{
			Phase:   "cancelled",
			Message: "AI setup cancelled by user",
		})
	}
	return nil
}

func (s *Service) beginSetupContext() (context.Context, func()) {
	ctx, cancel := context.WithCancel(s.bgCtx())
	s.mu.Lock()
	if s.setupCancel != nil {
		s.setupCancel()
	}
	s.setupCancel = cancel
	s.mu.Unlock()
	return ctx, func() {
		cancel()
		s.mu.Lock()
		s.setupCancel = nil
		s.mu.Unlock()
	}
}

// GetSystemHealth returns ffmpeg availability, sidecar/GPU device status, and
// the public AI model catalog with local cache flags.
func (s *Service) GetSystemHealth() SystemHealth {
	ff := scanner.CheckFFmpeg("", "")
	health := SystemHealth{
		FFmpeg:     ff,
		SetupGuide: ai.SetupInstructions(ai.DefaultSidecarConfig("").SidecarDir),
		Catalog:    ai.CatalogModelsWithCache(s.sidecarCfg.ModelCacheDir),
	}

	s.mu.Lock()
	emb := s.embedder
	mgr := s.modelManager
	errMsg := s.sidecarErr
	s.mu.Unlock()

	if emb != nil {
		if st, err := emb.Health(s.bgCtx()); err == nil {
			health.SidecarAvailable = true
			health.SidecarStatus = st
			if mgr != nil {
				if models, err := mgr.ListModels(s.bgCtx()); err == nil && len(models) > 0 {
					health.Catalog = models
				}
			}
			return health
		} else {
			errMsg = err.Error()
		}
	}
	health.SidecarError = errMsg
	return health
}

// DownloadFFmpeg installs a per-user static FFmpeg binary and returns its detected status.
func (s *Service) DownloadFFmpeg() (scanner.FFmpegStatus, error) {
	s.ffmpegDownloadMu.Lock()
	defer s.ffmpegDownloadMu.Unlock()
	err := scanner.DownloadFFmpeg(s.bgCtx(), func(p scanner.FFmpegDownloadProgress) {
		s.emit("ffmpeg:download", p)
	})
	if err != nil {
		s.emit("ffmpeg:download", scanner.FFmpegDownloadProgress{Phase: "error", Message: "FFmpeg download failed", Error: err.Error()})
		return scanner.FFmpegStatus{}, err
	}
	status := scanner.CheckFFmpeg("", "")
	if !status.Available {
		err := fmt.Errorf("FFmpeg was downloaded but could not be detected: %s", status.Error)
		s.emit("ffmpeg:download", scanner.FFmpegDownloadProgress{Phase: "error", Message: "FFmpeg installation could not be verified", Error: err.Error()})
		return status, err
	}
	return status, nil
}

// EnsureModel loads modelID, returning ai.ErrConsentRequired if weights (or the
// AI sidecar runtime) are not installed locally and allowDownload is false. When
// allowDownload is true, it automatically bootstraps the uv Python runtime if
// needed and streams live progress events on "model:download".
func (s *Service) EnsureModel(modelID string, allowDownload bool) error {
	ctx, done := s.beginSetupContext()
	defer done()

	s.mu.Lock()
	mgr := s.modelManager
	emb := s.embedder
	s.mu.Unlock()
	if mgr != nil {
		// Never send model requests through a stale client. A sidecar can exit
		// after startup (or lose its runtime during repair); verify it is alive
		// before calling /models/load or /models/download.
		if emb == nil {
			if s.sidecarMgr != nil {
				_ = s.sidecarMgr.Stop(ctx)
			}
			s.mu.Lock()
			s.modelManager = nil
			s.clusterLabeler = nil
			s.mu.Unlock()
			mgr = nil
		} else if _, healthErr := emb.Health(ctx); healthErr != nil {
			if s.sidecarMgr != nil {
				_ = s.sidecarMgr.Stop(ctx)
			}
			s.mu.Lock()
			if s.embedder == emb {
				s.embedder = nil
				s.modelManager = nil
				s.clusterLabeler = nil
				s.sidecarErr = ""
			}
			s.mu.Unlock()
			mgr = nil
		}
	}
	if mgr == nil {
		if _, err := s.EnsureSidecarStarted(); err != nil {
			if errors.Is(err, ai.ErrSidecarDepsMissing) && allowDownload {
				if _, bErr := s.bootstrapSidecarWithCtx(ctx, true); bErr != nil {
					return bErr
				}
			} else if errors.Is(err, ai.ErrSidecarDepsMissing) && !allowDownload {
				return fmt.Errorf("%w: AI sidecar runtime needs one-click setup", ai.ErrConsentRequired)
			} else {
				return err
			}
		}
		s.mu.Lock()
		mgr = s.modelManager
		s.mu.Unlock()
	}
	if mgr == nil {
		return ai.ErrSidecarDepsMissing
	}

	err := mgr.EnsureModel(ctx, modelID, allowDownload, func(p ai.ModelDownloadProgress) {
		s.emit("model:download", p)
	})
	if errors.Is(err, ai.ErrSidecarDepsMissing) && allowDownload {
		if _, bErr := s.bootstrapSidecarWithCtx(ctx, true); bErr != nil {
			return bErr
		}
		s.mu.Lock()
		mgr = s.modelManager
		s.mu.Unlock()
		if mgr == nil {
			return ai.ErrSidecarDepsMissing
		}
		return mgr.EnsureModel(ctx, modelID, allowDownload, func(p ai.ModelDownloadProgress) {
			s.emit("model:download", p)
		})
	}
	return err
}

// GetModelDownloadStatus returns the latest non-blocking download/load progress.
func (s *Service) GetModelDownloadStatus() (ai.ModelDownloadProgress, error) {
	s.mu.Lock()
	mgr := s.modelManager
	s.mu.Unlock()
	if mgr == nil {
		return ai.ModelDownloadProgress{Phase: "idle"}, nil
	}
	return mgr.DownloadStatus(s.bgCtx())
}

// ListWorkspaces returns all saved workspaces.
func (s *Service) ListWorkspaces() ([]WorkspaceDTO, error) {
	list, err := s.repo.ListWorkspaces(s.bgCtx())
	if err != nil {
		return nil, err
	}
	out := make([]WorkspaceDTO, 0, len(list))
	for _, w := range list {
		out = append(out, workspaceToDTO(w))
	}
	return out, nil
}

// CreateWorkspace creates and persists a new organizing workspace.
func (s *Service) CreateWorkspace(req CreateWorkspaceRequest) (WorkspaceDTO, error) {
	name := strings.TrimSpace(req.Name)
	if name == "" {
		return WorkspaceDTO{}, errors.New("app: workspace name is required")
	}
	sources := normalizePaths(req.SourcePaths)
	if len(sources) == 0 {
		return WorkspaceDTO{}, errors.New("app: at least one source folder is required")
	}
	destPath := strings.TrimSpace(req.DestinationPath)
	if destPath == "" {
		return WorkspaceDTO{}, errors.New("app: destination folder is required")
	}
	ws := repo.DefaultWorkspace(name, sources, destPath)
	ws.IndexExistingDest = req.IndexExistingDest
	if req.ApplyMode != "" {
		ws.ApplyMode = db.ApplyMode(req.ApplyMode)
	}
	if req.MaxDepth > 0 {
		ws.MaxDepth = req.MaxDepth
	}
	if req.AIModel != "" {
		ws.AIModel = req.AIModel
	}
	created, err := s.repo.CreateWorkspace(s.bgCtx(), ws)
	if err != nil {
		return WorkspaceDTO{}, err
	}
	_, _ = s.repo.EnsureReviewFolder(s.bgCtx(), created.ID)
	_, _ = s.repo.EnsureQuarantinedFolder(s.bgCtx(), created.ID)
	return workspaceToDTO(created), nil
}

func normalizePaths(paths []string) []string {
	out := make([]string, 0, len(paths))
	seen := make(map[string]struct{}, len(paths))
	for _, p := range paths {
		trimmed := strings.TrimSpace(p)
		if trimmed == "" {
			continue
		}
		if _, dup := seen[trimmed]; dup {
			continue
		}
		seen[trimmed] = struct{}{}
		out = append(out, trimmed)
	}
	return out
}

// RenameWorkspace updates a workspace's display name cleanly without altering paths or thresholds.
func (s *Service) RenameWorkspace(workspaceID, name string) (WorkspaceDTO, error) {
	trimmed := strings.TrimSpace(name)
	if trimmed == "" {
		return WorkspaceDTO{}, errors.New("app: workspace name is required")
	}
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return WorkspaceDTO{}, err
	}
	ws.Name = trimmed
	if err := s.repo.UpdateWorkspace(s.bgCtx(), ws); err != nil {
		return WorkspaceDTO{}, err
	}
	s.invalidateSession(ws.ID)
	return workspaceToDTO(ws), nil
}

// UpdateWorkspace saves updated paths, weights, and thresholds.
func (s *Service) UpdateWorkspace(dto WorkspaceDTO) (WorkspaceDTO, error) {
	name := strings.TrimSpace(dto.Name)
	if name == "" {
		return WorkspaceDTO{}, errors.New("app: workspace name is required")
	}
	destPath := strings.TrimSpace(dto.DestinationPath)
	if destPath == "" {
		return WorkspaceDTO{}, errors.New("app: destination folder is required")
	}
	sources := normalizePaths(dto.SourcePaths)
	if len(sources) == 0 {
		return WorkspaceDTO{}, errors.New("app: at least one source folder is required")
	}
	ws, err := s.repo.GetWorkspace(s.bgCtx(), dto.ID)
	if err != nil {
		return WorkspaceDTO{}, err
	}
	ws.Name = name
	ws.SourcePaths = sources
	ws.DestinationPath = destPath
	ws.IndexExistingDest = dto.IndexExistingDest
	if dto.ApplyMode != "" {
		ws.ApplyMode = db.ApplyMode(dto.ApplyMode)
	}
	if dto.MaxDepth > 0 {
		ws.MaxDepth = dto.MaxDepth
	}
	ws.WImg = dto.WImg
	ws.WText = dto.WText
	ws.MinConfidence = dto.MinConfidence
	ws.MinMargin = dto.MinMargin
	if dto.SimilarityPercent > 0 || dto.PerceptualThreshold == 0 {
		ws.PerceptualThreshold = scanner.SimilarityPercentToMaxHamming(dto.SimilarityPercent)
	} else {
		ws.PerceptualThreshold = dto.PerceptualThreshold
	}
	if dto.AIModel != "" {
		ws.AIModel = dto.AIModel
	}
	if err := s.repo.UpdateWorkspace(s.bgCtx(), ws); err != nil {
		return WorkspaceDTO{}, err
	}
	s.invalidateSession(ws.ID)
	return workspaceToDTO(ws), nil
}

// DeleteWorkspace removes a workspace and all its SQLite records.
func (s *Service) DeleteWorkspace(workspaceID string) error {
	s.invalidateSession(workspaceID)
	return s.repo.DeleteWorkspace(s.bgCtx(), workspaceID)
}

// ScanWorkspace runs file discovery, hashing, thumbnailing, and duplicate detection.
func (s *Service) ScanWorkspace(workspaceID string) (scanner.ScanResult, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return scanner.ScanResult{}, err
	}
	cfg := scanner.DefaultConfig(ws.ID)
	cfg.ThumbnailDir = filepath.Join(s.thumbBaseDir, ws.ID)
	cfg.Perceptual.MaxHamming = ws.PerceptualThreshold
	cfg.ProgressFn = func(p scanner.ScanProgress) {
		s.emit("scan:progress", p)
	}

	res, err := scanner.New(s.repo, cfg).ScanWorkspace(s.bgCtx(), ws)
	if err != nil {
		return res, err
	}

	if err := s.repo.MarkWorkspaceScanned(s.bgCtx(), ws.ID, time.Now().UTC()); err != nil {
		return res, err
	}

	s.mu.Lock()
	s.videoKeyframes[ws.ID] = res.VideoKeyframes
	s.mu.Unlock()
	s.invalidateSession(ws.ID)
	return res, nil
}

// EmbedWorkspace computes media embeddings (using 3-frame averaging for videos)
// and Mode A folder text vectors, requiring the requested model to already be loaded
// or cached (or previously consented via EnsureModel).
func (s *Service) EmbedWorkspace(workspaceID, modelID string, allowDownload bool) (ai.EmbedSummary, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return ai.EmbedSummary{}, err
	}
	if modelID == "" {
		modelID = ws.AIModel
	}
	if err := s.EnsureModel(modelID, allowDownload); err != nil {
		return ai.EmbedSummary{}, err
	}

	s.mu.Lock()
	emb := s.embedder
	kfs := s.videoKeyframes[ws.ID]
	s.mu.Unlock()

	sum, err := ai.EmbedWorkspaceMedia(s.bgCtx(), s.repo, emb, ws.ID, kfs, ai.EmbedOptions{
		ModelID: modelID,
		ProgressFn: func(p ai.EmbedProgress) {
			s.emit("embed:progress", p)
		},
	})
	if err != nil {
		return sum, err
	}

	if _, err := ai.EmbedFolderTexts(s.bgCtx(), s.repo, emb, ws.ID, modelID, false); err != nil {
		return sum, err
	}
	s.invalidateSession(ws.ID)
	return sum, nil
}

// GetDuplicateGroups returns enriched exact and/or perceptual duplicate groups.
func (s *Service) GetDuplicateGroups(workspaceID, groupType string) ([]DuplicateGroupDTO, error) {
	items, err := s.repo.ListMediaItems(s.bgCtx(), db.MediaFilter{WorkspaceID: workspaceID})
	if err != nil {
		return nil, err
	}
	byID := make(map[string]db.MediaItem, len(items))
	for _, it := range items {
		byID[it.ID] = it
	}

	groups, err := s.repo.ListDuplicateGroups(s.bgCtx(), workspaceID, db.DuplicateGroupType(groupType), false)
	if err != nil {
		return nil, err
	}

	out := make([]DuplicateGroupDTO, 0, len(groups))
	for _, g := range groups {
		keeperID := ""
		if g.Group.KeeperMediaID != nil {
			keeperID = *g.Group.KeeperMediaID
		}
		dto := DuplicateGroupDTO{
			ID:            g.Group.ID,
			GroupType:     string(g.Group.GroupType),
			SignatureKey:  g.Group.SignatureKey,
			KeeperMediaID: keeperID,
			Resolved:      g.Group.Resolved,
			Members:       make([]DuplicateMemberDTO, 0, len(g.Members)),
		}
		for _, m := range g.Members {
			it, ok := byID[m.MediaID]
			if !ok {
				continue
			}
			w, h := 0, 0
			if it.Width != nil {
				w = *it.Width
			}
			if it.Height != nil {
				h = *it.Height
			}
			dateStr := it.FileModifiedAt.Format(time.RFC3339)
			if it.ExifTakenAt != nil {
				dateStr = it.ExifTakenAt.Format(time.RFC3339)
			}
			decision := m.Decision
			dto.Members = append(dto.Members, DuplicateMemberDTO{
				MediaID:                it.ID,
				Filename:               it.Filename,
				SourcePath:             it.SourcePath,
				MediaType:              string(it.MediaType),
				IsDestinationExisting:  it.IsDestinationExisting,
				SizeBytes:              it.SizeBytes,
				Width:                  w,
				Height:                 h,
				DateISO:                dateStr,
				ThumbURL:               ThumbURL(workspaceID, it.ThumbPath),
				MediaURL:               MediaURL(workspaceID, it.ID),
				DistanceToKeeper:       m.DistanceToKeeper,
				Decision:               string(decision),
				DuplicateOfMediaID:     derefString(it.DuplicateOfMediaID),
				DuplicateOfFilename:    it.DuplicateOfFilename,
				DuplicateSimilarityPct: it.DuplicateSimilarityPct,
			})
		}
		// A valid duplicate cluster always has at least two existing, distinct
		// media items. Stale rows can remain after an item is removed.
		if len(dto.Members) < 2 {
			continue
		}
		out = append(out, dto)
	}
	return out, nil
}

// RecomputePerceptualDuplicates re-clusters already-scanned images/GIFs in SQLite
// at the user's selected 0-100% similarity slider setting.
func (s *Service) RecomputePerceptualDuplicates(workspaceID string, similarityPercent int) ([]DuplicateGroupDTO, error) {
	similarityPercent = scanner.NormalizeSimilarityPercent(similarityPercent)
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return nil, err
	}
	ws.PerceptualThreshold = scanner.SimilarityPercentToMaxHamming(similarityPercent)
	_ = s.repo.UpdateWorkspace(s.bgCtx(), ws)

	cfg := scanner.DefaultConfig(ws.ID)
	_, err = scanner.New(s.repo, cfg).RecomputePerceptualDuplicates(s.bgCtx(), ws.ID, scanner.PerceptualConfig{
		SimilarityPercent:      &similarityPercent,
		Mode:                   scanner.MatchBothAverage,
		ExcludeExactDuplicates: true,
	})
	if err != nil {
		return nil, err
	}
	return s.GetDuplicateGroups(workspaceID, string(db.DuplicateGroupPerceptual))
}

// SetDuplicateKeepRule recalculates the suggested keeper for every cluster.
// Existing Skip and Quarantine decisions are retained.
func (s *Service) SetDuplicateKeepRule(workspaceID, rule string) error {
	if rule != KeepRuleBestVisualQuality && rule != KeepRuleHighestResolution {
		return fmt.Errorf("app: invalid duplicate keep rule %q", rule)
	}
	ctx := s.bgCtx()
	items, err := s.repo.ListMediaItems(ctx, db.MediaFilter{WorkspaceID: workspaceID, Status: db.MediaStatusActive})
	if err != nil {
		return err
	}
	byID := make(map[string]db.MediaItem, len(items))
	for _, item := range items {
		byID[item.ID] = item
	}
	groups, err := s.repo.ListDuplicateGroups(ctx, workspaceID, "", false)
	if err != nil {
		return err
	}
	selections := make([]repo.DuplicateKeeperSelection, 0, len(groups))
	for _, group := range groups {
		candidates := make([]db.MediaItem, 0, len(group.Members))
		for _, member := range group.Members {
			if member.Decision == db.DecisionSkipOnApply || member.Decision == db.DecisionQuarantine {
				continue
			}
			if item, ok := byID[member.MediaID]; ok {
				candidates = append(candidates, item)
			}
		}
		if len(candidates) == 0 {
			continue
		}
		keeper, err := s.chooseDuplicateKeeper(rule, candidates)
		if err != nil {
			return err
		}
		selections = append(selections, repo.DuplicateKeeperSelection{GroupID: group.Group.ID, KeeperID: keeper, KeeperName: byID[keeper].Filename})
	}
	return s.repo.SetDuplicateGroupKeepers(ctx, selections)
}

// SetDuplicateMemberDecision updates keep/quarantine decision for a duplicate member.
func (s *Service) SetDuplicateMemberDecision(groupID, mediaID, decision string) error {
	ctx := s.bgCtx()
	dec := db.DuplicateDecision(decision)
	if dec != db.DecisionKeep && dec != db.DecisionSkipOnApply && dec != db.DecisionQuarantine && dec != db.DecisionUndecided {
		return fmt.Errorf("app: invalid duplicate decision %q", decision)
	}
	if err := s.repo.SetDuplicateMemberDecision(ctx, groupID, mediaID, dec); err != nil {
		return err
	}
	return s.repo.SetMediaSkipOnApply(ctx, mediaID, dec == db.DecisionSkipOnApply)
}

// SetDuplicateDecisionForMedia queues an item for Skip or Quarantine on Apply.
// Items without an existing duplicate membership can still be explicitly
// routed to Quarantined or Skipped by the user from Virtual Organizer.
func (s *Service) SetDuplicateDecisionForMedia(workspaceID, mediaID, decision string) error {
	ctx := s.bgCtx()
	dec := db.DuplicateDecision(decision)
	if dec != db.DecisionKeep && dec != db.DecisionSkipOnApply && dec != db.DecisionQuarantine && dec != db.DecisionUndecided {
		return fmt.Errorf("app: invalid duplicate decision %q", decision)
	}
	if _, err := s.repo.GetWorkspace(ctx, workspaceID); err != nil {
		return err
	}
	item, err := s.repo.GetMediaItem(ctx, mediaID)
	if err != nil {
		return err
	}
	if item.WorkspaceID != workspaceID {
		return fmt.Errorf("app: media item %q is outside workspace %q", mediaID, workspaceID)
	}
	hasMembership, err := s.repo.HasDuplicateMembership(ctx, mediaID)
	if err != nil {
		return err
	}
	if hasMembership {
		return s.repo.SetDuplicateMemberDecisionByMediaID(ctx, mediaID, dec)
	}
	if dec == db.DecisionSkipOnApply {
		if err := s.repo.SetMediaSkipOnApply(ctx, mediaID, true); err != nil {
			return err
		}
		return s.repo.ClearAssignment(ctx, mediaID)
	}
	if dec == db.DecisionQuarantine {
		dupFolder, err := s.repo.EnsureQuarantinedFolder(ctx, workspaceID)
		if err != nil {
			return err
		}
		folderID := dupFolder.ID
		if err := s.repo.UpsertAssignments(ctx, []db.Assignment{{
			MediaID: mediaID, WorkspaceID: workspaceID, FolderID: &folderID,
			Source: db.SourceManual, Confidence: 1, Margin: 1,
			IsLocked: true, ProposedRelPath: "Quarantined/" + item.Filename,
		}}, false); err != nil {
			return err
		}
		if err := s.repo.SetMediaSkipOnApply(ctx, mediaID, false); err != nil {
			return err
		}
		return nil
	}
	if err := s.repo.SetMediaSkipOnApply(ctx, mediaID, false); err != nil {
		return err
	}
	return s.repo.ClearAssignment(ctx, mediaID)
}

// QuarantineDuplicates moves selected duplicate media items (and companion sidecars)
// into <destination>/Quarantined/ and recomputes duplicate groups excluding quarantined files.
func (s *Service) QuarantineDuplicates(workspaceID string, mediaIDs []string) (fsops.BatchResult, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return fsops.BatchResult{}, err
	}
	plan, err := fsops.PlanQuarantine(s.bgCtx(), s.repo, ws, mediaIDs, nil)
	if err != nil {
		return fsops.BatchResult{}, err
	}
	res, err := fsops.ExecuteQuarantine(s.bgCtx(), s.repo, plan, nil)
	if err != nil {
		return res, err
	}
	s.recomputeWorkspaceDuplicates(ws)
	s.invalidateSession(ws.ID)
	return res, nil
}

// PurgeQuarantine permanently removes quarantined duplicate files after confirmation
// and updates duplicate clusters so purged items remain excluded from perceptual hashing.
func (s *Service) PurgeQuarantine(workspaceID string, confirmed bool) (fsops.PurgeResult, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return fsops.PurgeResult{}, err
	}
	res, err := fsops.PurgeQuarantine(s.bgCtx(), s.repo, ws, confirmed)
	if err != nil {
		return res, err
	}
	s.recomputeWorkspaceDuplicates(ws)
	s.invalidateSession(ws.ID)
	return res, nil
}

func (s *Service) recomputeWorkspaceDuplicates(ws db.Workspace) {
	cfg := scanner.DefaultConfig(ws.ID)
	_, _, _ = scanner.New(s.repo, cfg).RecomputeDuplicateGroups(s.bgCtx(), ws)
}

// GetWorkspaceView returns the current virtual tree, rules, and organizer grid items.
func (s *Service) GetWorkspaceView(workspaceID string) (WorkspaceViewDTO, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return WorkspaceViewDTO{}, err
	}
	revFolder, _ := s.repo.EnsureReviewFolder(s.bgCtx(), ws.ID)
	dupFolder, _ := s.repo.EnsureQuarantinedFolder(s.bgCtx(), ws.ID)
	skippedFolder, _ := s.repo.EnsureSkippedFolder(s.bgCtx(), ws.ID)
	if revFolder.ID != "" {
		_ = s.repo.ReassignNullFoldersToReview(s.bgCtx(), ws.ID, revFolder.ID)
	}

	folders, err := s.repo.ListFolders(s.bgCtx(), ws.ID)
	if err != nil {
		return WorkspaceViewDTO{}, err
	}
	rules, err := s.repo.ListRules(s.bgCtx(), ws.ID, "")
	if err != nil {
		return WorkspaceViewDTO{}, err
	}

	isDest := false
	items, err := s.repo.ListMediaItems(s.bgCtx(), db.MediaFilter{
		WorkspaceID:           ws.ID,
		Status:                db.MediaStatusActive,
		IsDestinationExisting: &isDest,
	})
	if err != nil {
		return WorkspaceViewDTO{}, err
	}

	quarantined, err := s.repo.ListMediaItems(s.bgCtx(), db.MediaFilter{
		WorkspaceID: ws.ID,
		Status:      db.MediaStatusQuarantined,
	})
	if err != nil {
		return WorkspaceViewDTO{}, err
	}

	assigns, err := s.repo.ListAssignments(s.bgCtx(), db.AssignmentFilter{WorkspaceID: ws.ID})
	if err != nil {
		return WorkspaceViewDTO{}, err
	}
	assignByMedia := make(map[string]db.Assignment, len(assigns))
	for _, a := range assigns {
		assignByMedia[a.MediaID] = a
	}
	duplicateDecisionByMedia := make(map[string]db.DuplicateDecision)
	duplicateGroups, err := s.repo.ListDuplicateGroups(s.bgCtx(), ws.ID, "", false)
	if err != nil {
		return WorkspaceViewDTO{}, err
	}
	for _, group := range duplicateGroups {
		for _, member := range group.Members {
			if member.Decision == db.DecisionSkipOnApply || member.Decision == db.DecisionQuarantine {
				duplicateDecisionByMedia[member.MediaID] = member.Decision
			}
		}
	}

	embs, err := s.repo.ListWorkspaceEmbeddings(s.bgCtx(), ws.ID)
	if err != nil {
		return WorkspaceViewDTO{}, err
	}
	hasEmb := make(map[string]bool, len(embs))
	for _, e := range embs {
		hasEmb[e.MediaID] = true
	}

	countByFolder := make(map[string]int)
	seedCountByFolder := make(map[string]int)
	manualCountByFolder := make(map[string]int)
	bySource := make(map[string]int)
	var staleUnlocked []db.Assignment
	itemDTOs := make([]OrganizerItemDTO, 0, len(items)+len(quarantined))
	for _, it := range items {
		a := assignByMedia[it.ID]
		if a.MediaID != "" && a.IsLocked && a.Source != db.SourceManual {
			a.IsLocked = false
			a.IsSeed = false
			staleUnlocked = append(staleUnlocked, a)
		}
		duplicateDecision := duplicateDecisionByMedia[it.ID]
		if it.SkipOnApply {
			duplicateDecision = db.DecisionSkipOnApply
		}
		assignedToQuarantine := a.FolderID != nil && *a.FolderID == dupFolder.ID
		if !it.SkipOnApply && assignedToQuarantine {
			duplicateDecision = db.DecisionQuarantine
		}
		virtualSkipped := it.SkipOnApply
		virtualQuarantined := !virtualSkipped && (duplicateDecision == db.DecisionQuarantine || assignedToQuarantine)
		fid := ""
		source := string(a.Source)
		proposedRelPath := a.ProposedRelPath
		if virtualSkipped {
			fid = skippedFolder.ID
			source = "skipped"
			proposedRelPath = ""
			countByFolder[fid]++
			bySource["skipped"]++
		} else if virtualQuarantined {
			fid = dupFolder.ID
			source = "quarantined"
			proposedRelPath = "Quarantined/" + it.Filename
			countByFolder[fid]++
			bySource["quarantined"]++
		} else if a.FolderID != nil {
			fid = *a.FolderID
			countByFolder[fid]++
			if a.IsSeed {
				seedCountByFolder[fid]++
			}
			if a.IsSeed || a.Source == db.SourceManual {
				manualCountByFolder[fid]++
			}
		}
		if !virtualSkipped && !virtualQuarantined {
			if a.Source != "" {
				bySource[string(a.Source)]++
			} else {
				bySource["unassigned"]++
			}
		}
		isManualLock := !virtualSkipped && !virtualQuarantined && a.IsLocked && a.Source == db.SourceManual
		itemDTO := mediaToOrganizerDTO(
			ws.ID, it, fid, source, proposedRelPath,
			a.Confidence, a.Margin, a.IsSeed, isManualLock, hasEmb[it.ID],
		)
		itemDTO.SkipOnApply = it.SkipOnApply
		itemDTO.DuplicateDecision = string(duplicateDecision)
		itemDTOs = append(itemDTOs, itemDTO)
	}
	if len(staleUnlocked) > 0 {
		_ = s.repo.UpsertAssignments(s.bgCtx(), staleUnlocked, false)
	}
	for _, q := range quarantined {
		if dupFolder.ID != "" {
			countByFolder[dupFolder.ID]++
		}
		bySource["quarantined"]++
		itemDTO := mediaToOrganizerDTO(
			ws.ID, q, dupFolder.ID, "quarantined", "Quarantined/"+q.Filename,
			1.0, 1.0, false, false, hasEmb[q.ID],
		)
		itemDTO.DuplicateDecision = string(db.DecisionQuarantine)
		itemDTOs = append(itemDTOs, itemDTO)
	}

	relPaths := classifier.BuildFolderPaths(folders)
	folderDTOs := make([]FolderDTO, 0, len(folders))
	for _, f := range folders {
		pid := ""
		if f.ParentID != nil {
			pid = *f.ParentID
		}
		seedCount := f.SeedCount
		if !f.IsSystem {
			seedCount = manualCountByFolder[f.ID]
		}
		if f.Description == "Auto-discovered category" {
			actualSeeds := seedCountByFolder[f.ID]
			if f.SeedCount != actualSeeds {
				_ = s.repo.UpdateFolderVectors(s.bgCtx(), f.ID, f.TextVector, f.TextVectorModel, f.ImageCentroid, actualSeeds)
			}
		}
		folderDTOs = append(folderDTOs, FolderDTO{
			ID:          f.ID,
			ParentID:    pid,
			Name:        f.Name,
			Description: f.Description,
			Depth:       f.Depth,
			SortOrder:   f.SortOrder,
			IsSystem:    f.IsSystem,
			HasTextVec:  len(f.TextVector) > 0,
			HasCentroid: len(f.ImageCentroid) > 0,
			SeedCount:   seedCount,
			ItemCount:   countByFolder[f.ID],
			RelPath:     relPaths[f.ID],
		})
	}

	ruleDTOs := make([]RuleDTO, 0, len(rules))
	for _, ru := range rules {
		ruleDTOs = append(ruleDTOs, RuleDTO{
			ID:               ru.ID,
			FolderID:         ru.FolderID,
			Priority:         ru.Priority,
			Enabled:          ru.Enabled,
			Extensions:       ru.Extensions,
			FilenameRegex:    ru.FilenameRegex,
			MinWidth:         ru.MinWidth,
			MaxWidth:         ru.MaxWidth,
			MinHeight:        ru.MinHeight,
			MaxHeight:        ru.MaxHeight,
			DateSubfolderFmt: ru.DateSubfolderFmt,
		})
	}

	return WorkspaceViewDTO{
		Workspace:  workspaceToDTO(ws),
		Folders:    folderDTOs,
		Rules:      ruleDTOs,
		Items:      itemDTOs,
		BySource:   bySource,
		TotalItems: len(itemDTOs),
	}, nil
}

func mediaDimensionsAndDate(it db.MediaItem) (int, int, string) {
	w, h := 0, 0
	if it.Width != nil {
		w = *it.Width
	}
	if it.Height != nil {
		h = *it.Height
	}
	dateStr := it.FileModifiedAt.Format(time.RFC3339)
	if it.ExifTakenAt != nil {
		dateStr = it.ExifTakenAt.Format(time.RFC3339)
	}
	return w, h, dateStr
}

func mediaToOrganizerDTO(
	wsID string,
	it db.MediaItem,
	folderID, source, proposedRelPath string,
	conf, margin float64,
	isSeed, isLocked, hasEmb bool,
) OrganizerItemDTO {
	w, h, dateStr := mediaDimensionsAndDate(it)
	return OrganizerItemDTO{
		MediaID:                it.ID,
		Filename:               it.Filename,
		TargetFilename:         it.TargetFilename,
		Extension:              it.Extension,
		SourcePath:             it.SourcePath,
		MediaType:              string(it.MediaType),
		SizeBytes:              it.SizeBytes,
		Width:                  w,
		Height:                 h,
		DateISO:                dateStr,
		ThumbURL:               ThumbURL(wsID, it.ThumbPath),
		MediaURL:               MediaURL(wsID, it.ID),
		FolderID:               folderID,
		Source:                 source,
		Confidence:             conf,
		Margin:                 margin,
		IsSeed:                 isSeed,
		IsLocked:               isLocked,
		ProposedRelPath:        proposedRelPath,
		HasEmbedding:           hasEmb,
		DuplicateOfFilename:    it.DuplicateOfFilename,
		DuplicateOfMediaID:     derefString(it.DuplicateOfMediaID),
		DuplicateSimilarityPct: it.DuplicateSimilarityPct,
	}
}

func derefString(value *string) string {
	if value == nil {
		return ""
	}
	return *value
}

func searchMatchesToDTOs(wsID string, matches []classifier.SearchMatch) []SemanticSearchResultDTO {
	out := make([]SemanticSearchResultDTO, 0, len(matches))
	for _, m := range matches {
		w, h, dateStr := mediaDimensionsAndDate(m.Item)
		out = append(out, SemanticSearchResultDTO{
			MediaID:         m.Item.ID,
			Filename:        m.Item.Filename,
			Extension:       m.Item.Extension,
			SourcePath:      m.Item.SourcePath,
			MediaType:       string(m.Item.MediaType),
			SizeBytes:       m.Item.SizeBytes,
			Width:           w,
			Height:          h,
			DateISO:         dateStr,
			ThumbURL:        ThumbURL(wsID, m.Item.ThumbPath),
			MediaURL:        MediaURL(wsID, m.Item.ID),
			FolderID:        m.FolderID,
			FolderName:      m.FolderName,
			FolderRelPath:   m.FolderRelPath,
			Source:          m.Source,
			ProposedRelPath: m.ProposedRelPath,
			Score:           m.Score,
			SimilarityPct:   m.SimilarityPct,
		})
	}
	return out
}

// CreateFolder adds a virtual category node to the workspace tree.
func (s *Service) CreateFolder(workspaceID, parentID, name, description string) (FolderDTO, error) {
	cleanName := classifier.SanitizeFolderName(name)
	if cleanName == "" {
		return FolderDTO{}, errors.New("app: folder name cannot be empty")
	}
	var pid *string
	if parentID != "" {
		pid = &parentID
	}
	existing, err := s.repo.ListFolders(s.bgCtx(), workspaceID)
	if err == nil && hasSiblingFolderName(existing, pid, "", cleanName) {
		return FolderDTO{}, fmt.Errorf("app: a folder named %q already exists at this level", cleanName)
	}
	f, err := s.repo.CreateFolder(s.bgCtx(), db.Folder{
		WorkspaceID: workspaceID,
		ParentID:    pid,
		Name:        cleanName,
		Description: strings.TrimSpace(description),
	})
	if err != nil {
		return FolderDTO{}, err
	}
	s.invalidateSession(workspaceID)
	return FolderDTO{
		ID:          f.ID,
		ParentID:    parentID,
		Name:        f.Name,
		Description: f.Description,
		Depth:       f.Depth,
	}, nil
}

// RenameFolder updates a folder's name and description, clears stale text embeddings,
// and rewrites proposed_rel_path on assignments under the renamed folder or its descendants.
func (s *Service) RenameFolder(workspaceID, folderID, name, description string) error {
	ctx := s.bgCtx()
	f, err := s.repo.GetFolder(ctx, folderID)
	if err != nil {
		return err
	}
	if f.IsSystem {
		return errors.New("app: cannot rename system folder")
	}
	cleanName := classifier.SanitizeFolderName(name)
	if cleanName == "" {
		return errors.New("app: folder name cannot be empty")
	}
	cleanDesc := strings.TrimSpace(description)

	allFolders, err := s.repo.ListFolders(ctx, f.WorkspaceID)
	if err != nil {
		return err
	}
	if hasSiblingFolderName(allFolders, f.ParentID, f.ID, cleanName) {
		return fmt.Errorf("app: a folder named %q already exists at this level", cleanName)
	}
	oldPaths := classifier.BuildFolderPaths(allFolders)
	nameChanged := f.Name != cleanName

	if nameChanged || f.Description != cleanDesc {
		f.TextVector = nil
		f.TextVectorModel = ""
	}
	f.Name = cleanName
	f.Description = cleanDesc
	if err := s.repo.UpdateFolder(ctx, f); err != nil {
		return err
	}

	if nameChanged {
		for i := range allFolders {
			if allFolders[i].ID == f.ID {
				allFolders[i].Name = cleanName
				break
			}
		}
		newPaths := classifier.BuildFolderPaths(allFolders)
		if assigns, err := s.repo.ListAssignments(ctx, db.AssignmentFilter{WorkspaceID: f.WorkspaceID}); err == nil {
			var updates []db.Assignment
			now := time.Now().UTC()
			for _, a := range assigns {
				if a.FolderID == nil {
					continue
				}
				oldFP := oldPaths[*a.FolderID]
				newFP := newPaths[*a.FolderID]
				if oldFP == "" || newFP == "" || oldFP == newFP {
					continue
				}
				if strings.HasPrefix(a.ProposedRelPath, oldFP+"/") {
					a.ProposedRelPath = newFP + "/" + strings.TrimPrefix(a.ProposedRelPath, oldFP+"/")
				} else if a.ProposedRelPath == oldFP || a.ProposedRelPath == "" {
					a.ProposedRelPath = newFP
				} else {
					continue
				}
				a.UpdatedAt = now
				updates = append(updates, a)
			}
			if len(updates) > 0 {
				if err := s.repo.UpsertAssignments(ctx, updates, false); err != nil {
					return err
				}
			}
		}
	}

	if workspaceID != "" {
		s.invalidateSession(workspaceID)
	}
	s.invalidateSession(f.WorkspaceID)
	return nil
}

func hasSiblingFolderName(folders []db.Folder, parentID *string, excludeID, candidate string) bool {
	for _, f := range folders {
		if f.ID == excludeID {
			continue
		}
		sameParent := (f.ParentID == nil && parentID == nil) ||
			(f.ParentID != nil && parentID != nil && *f.ParentID == *parentID)
		if sameParent && strings.EqualFold(f.Name, candidate) {
			return true
		}
	}
	return false
}

// DeleteFolder deletes a virtual category node and its children/rules.
func (s *Service) DeleteFolder(workspaceID, folderID string) (DeleteFolderResultDTO, error) {
	result, err := s.repo.DeleteFolderSubtree(s.bgCtx(), workspaceID, folderID)
	if err != nil {
		return DeleteFolderResultDTO{}, err
	}
	s.invalidateSession(workspaceID)
	return DeleteFolderResultDTO{DeletedFolderIDs: result.DeletedFolderIDs, ReviewFolderID: result.ReviewFolderID}, nil
}

// ImportDestinationTree imports an existing destination directory hierarchy.
func (s *Service) ImportDestinationTree(workspaceID string, maxDepth int, seedFromExisting bool) (classifier.ImportResult, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return classifier.ImportResult{}, err
	}
	res, err := classifier.ImportDestinationTree(s.bgCtx(), s.repo, ws, classifier.ImportOptions{
		MaxDepth:              maxDepth,
		SkipHidden:            true,
		SeedFromExistingFiles: seedFromExisting,
	})
	s.invalidateSession(workspaceID)
	return res, err
}

// CreateRule attaches a deterministic routing rule to a folder.
func (s *Service) CreateRule(req SaveRuleRequest) (RuleDTO, error) {
	if req.Priority == 0 {
		req.Priority = 100
	}
	// Validate regex early so invalid patterns surface cleanly in the UI.
	if _, err := classifier.CompileRules([]db.FolderRule{{
		ID:            "validate",
		Enabled:       true,
		FilenameRegex: req.FilenameRegex,
	}}); err != nil {
		return RuleDTO{}, err
	}
	ru, err := s.repo.CreateRule(s.bgCtx(), db.FolderRule{
		WorkspaceID:      req.WorkspaceID,
		FolderID:         req.FolderID,
		Priority:         req.Priority,
		Enabled:          true,
		Extensions:       req.Extensions,
		FilenameRegex:    req.FilenameRegex,
		MinWidth:         req.MinWidth,
		MaxWidth:         req.MaxWidth,
		MinHeight:        req.MinHeight,
		MaxHeight:        req.MaxHeight,
		DateSubfolderFmt: req.DateSubfolderFmt,
	})
	if err != nil {
		return RuleDTO{}, err
	}
	s.invalidateSession(req.WorkspaceID)
	return RuleDTO{
		ID:               ru.ID,
		FolderID:         ru.FolderID,
		Priority:         ru.Priority,
		Enabled:          ru.Enabled,
		Extensions:       ru.Extensions,
		FilenameRegex:    ru.FilenameRegex,
		MinWidth:         ru.MinWidth,
		MaxWidth:         ru.MaxWidth,
		MinHeight:        ru.MinHeight,
		MaxHeight:        ru.MaxHeight,
		DateSubfolderFmt: ru.DateSubfolderFmt,
	}, nil
}

// DeleteRule removes a deterministic routing rule.
func (s *Service) DeleteRule(workspaceID, ruleID string) error {
	if err := s.repo.DeleteRule(s.bgCtx(), ruleID); err != nil {
		return err
	}
	s.invalidateSession(workspaceID)
	return nil
}

// ClassifyWorkspace runs deterministic rules + hierarchical vector classification
// using live threshold/weight settings, persists the adjusted thresholds, and
// returns the refreshed WorkspaceViewDTO.
func (s *Service) ClassifyWorkspace(workspaceID string, req ClassifyRequest) (WorkspaceViewDTO, error) {
	sess, ws, err := s.getSession(workspaceID)
	if err != nil {
		return WorkspaceViewDTO{}, err
	}
	opts := classifier.OptionsFromWorkspace(ws)
	if req.WImg >= 0 {
		opts.WImg = req.WImg
		ws.WImg = req.WImg
	}
	if req.WText >= 0 {
		opts.WText = req.WText
		ws.WText = req.WText
	}
	if req.MinConfidence >= 0 {
		opts.MinConfidence = req.MinConfidence
		ws.MinConfidence = req.MinConfidence
	}
	if req.MinMargin >= 0 {
		opts.MinMargin = req.MinMargin
		ws.MinMargin = req.MinMargin
	}
	if req.MaxDepth > 0 {
		opts.MaxDepth = req.MaxDepth
		ws.MaxDepth = req.MaxDepth
	}
	_ = s.repo.UpdateWorkspace(s.bgCtx(), ws)
	sess.SetWorkspace(ws)
	if _, err := sess.ClassifyAll(s.bgCtx(), opts); err != nil {
		return WorkspaceViewDTO{}, err
	}
	return s.GetWorkspaceView(workspaceID)
}

// AssignManual assigns mediaID to folderID, optionally marks it as a Mode B seed,
// updates the folder centroid, and re-scores unlocked items live.
func (s *Service) AssignManual(workspaceID, mediaID, folderID string, markAsSeed bool, req ClassifyRequest) (WorkspaceViewDTO, error) {
	if targetFolder, err := s.repo.GetFolder(s.bgCtx(), folderID); err == nil && targetFolder.IsSystem && (targetFolder.Name == "Quarantined" || targetFolder.Name == "Skipped") {
		decision := db.DecisionQuarantine
		if targetFolder.Name == "Skipped" {
			decision = db.DecisionSkipOnApply
		}
		if err := s.SetDuplicateDecisionForMedia(workspaceID, mediaID, string(decision)); err != nil {
			return WorkspaceViewDTO{}, err
		}
		return s.GetWorkspaceView(workspaceID)
	}
	sess, ws, err := s.getSession(workspaceID)
	if err != nil {
		return WorkspaceViewDTO{}, err
	}
	opts := classifier.OptionsFromWorkspace(ws)
	if req.MinConfidence >= 0 {
		opts.MinConfidence = req.MinConfidence
	}
	if req.MinMargin >= 0 {
		opts.MinMargin = req.MinMargin
	}
	if _, err := sess.AssignManual(s.bgCtx(), mediaID, folderID, markAsSeed, opts); err != nil {
		return WorkspaceViewDTO{}, err
	}
	// A manual folder assignment is an explicit decision to keep this item in
	// that category. Preserve duplicate lineage while removing any prior
	// skip/quarantine decision so Apply follows the selected destination.
	if err := s.repo.MarkDuplicateMemberKeptByMediaID(s.bgCtx(), mediaID); err != nil {
		return WorkspaceViewDTO{}, err
	}
	return s.GetWorkspaceView(workspaceID)
}

// AssignManualBatch applies one virtual folder target to many selected items
// with a single binding call and one workspace refresh. Bulk assignment does
// not mark Teach-by-Example seeds, so it does not need a full reclassification.
func (s *Service) AssignManualBatch(workspaceID string, mediaIDs []string, folderID string) (WorkspaceViewDTO, error) {
	ctx := s.bgCtx()
	ws, err := s.repo.GetWorkspace(ctx, workspaceID)
	if err != nil {
		return WorkspaceViewDTO{}, err
	}
	target, err := s.repo.GetFolder(ctx, folderID)
	if err != nil {
		return WorkspaceViewDTO{}, err
	}
	if target.WorkspaceID != workspaceID {
		return WorkspaceViewDTO{}, fmt.Errorf("app: target folder is outside workspace")
	}
	if target.IsSystem && (target.Name == "Quarantined" || target.Name == "Skipped") {
		decision := db.DecisionQuarantine
		if target.Name == "Skipped" {
			decision = db.DecisionSkipOnApply
		}
		if err := s.repo.SetDuplicateMemberDecisionForMediaIDs(ctx, mediaIDs, decision); err != nil {
			return WorkspaceViewDTO{}, err
		}
		for _, id := range mediaIDs {
			if decision == db.DecisionQuarantine {
				if err := s.SetDuplicateDecisionForMedia(workspaceID, id, string(decision)); err != nil {
					return WorkspaceViewDTO{}, err
				}
			} else if err := s.repo.ClearAssignment(ctx, id); err != nil {
				return WorkspaceViewDTO{}, err
			}
		}
		s.invalidateSession(workspaceID)
		return s.GetWorkspaceView(workspaceID)
	}
	items, err := s.repo.ListMediaItems(ctx, db.MediaFilter{WorkspaceID: workspaceID, Status: db.MediaStatusActive})
	if err != nil {
		return WorkspaceViewDTO{}, err
	}
	byID := make(map[string]db.MediaItem, len(items))
	for _, item := range items {
		byID[item.ID] = item
	}
	folders, err := s.repo.ListFolders(ctx, workspaceID)
	if err != nil {
		return WorkspaceViewDTO{}, err
	}
	paths := classifier.BuildFolderPaths(folders)
	source := db.SourceManual
	locked := true
	if target.IsSystem {
		source = db.SourceReview
		locked = false
	}
	folderIDCopy := target.ID
	now := time.Now().UTC()
	assignments := make([]db.Assignment, 0, len(mediaIDs))
	ids := make([]string, 0, len(mediaIDs))
	seen := make(map[string]struct{}, len(mediaIDs))
	for _, id := range mediaIDs {
		if _, ok := seen[id]; ok {
			continue
		}
		seen[id] = struct{}{}
		item, ok := byID[id]
		if !ok {
			return WorkspaceViewDTO{}, fmt.Errorf("app: media item %q is not active in workspace %q", id, workspaceID)
		}
		assignments = append(assignments, db.Assignment{MediaID: id, WorkspaceID: workspaceID, FolderID: &folderIDCopy, Source: source, Confidence: 1, Margin: 1, IsLocked: locked, ProposedRelPath: filepath.ToSlash(filepath.Join(paths[target.ID], item.Filename)), UpdatedAt: now})
		ids = append(ids, id)
	}
	if err := s.repo.UpsertAssignments(ctx, assignments, false); err != nil {
		return WorkspaceViewDTO{}, err
	}
	if err := s.repo.SetDuplicateMemberDecisionForMediaIDs(ctx, ids, db.DecisionKeep); err != nil {
		return WorkspaceViewDTO{}, err
	}
	s.invalidateSession(ws.ID)
	return s.GetWorkspaceView(workspaceID)
}

// UnassignManual removes an item's virtual category assignment, leaving it
// untouched at its source path when Apply runs.
func (s *Service) UnassignManual(workspaceID, mediaID string) (WorkspaceViewDTO, error) {
	if _, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID); err != nil {
		return WorkspaceViewDTO{}, err
	}
	if err := s.repo.ClearAssignment(s.bgCtx(), mediaID); err != nil {
		return WorkspaceViewDTO{}, err
	}
	if err := s.repo.SetDuplicateMemberDecisionByMediaID(s.bgCtx(), mediaID, db.DecisionUndecided); err != nil {
		return WorkspaceViewDTO{}, err
	}
	s.invalidateSession(workspaceID)
	return s.GetWorkspaceView(workspaceID)
}

// UnassignManualBatch removes virtual assignments for multiple selected items
// and refreshes the workspace only once.
func (s *Service) UnassignManualBatch(workspaceID string, mediaIDs []string) (WorkspaceViewDTO, error) {
	ctx := s.bgCtx()
	if _, err := s.repo.GetWorkspace(ctx, workspaceID); err != nil {
		return WorkspaceViewDTO{}, err
	}
	if err := s.repo.ClearAssignments(ctx, mediaIDs); err != nil {
		return WorkspaceViewDTO{}, err
	}
	if err := s.repo.SetDuplicateMemberDecisionForMediaIDs(ctx, mediaIDs, db.DecisionUndecided); err != nil {
		return WorkspaceViewDTO{}, err
	}
	s.invalidateSession(workspaceID)
	return s.GetWorkspaceView(workspaceID)
}

// PlanApply generates a Dry-Run preview with collision auto-renames and companion sidecars.
func (s *Service) PlanApply(workspaceID, mode string, skipReview bool) (fsops.DryRunPlan, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return fsops.DryRunPlan{}, err
	}
	return fsops.PlanApply(s.bgCtx(), s.repo, ws, fsops.ApplyOptions{
		Mode:       db.ApplyMode(mode),
		SkipReview: skipReview,
	})
}

// ExecuteApply applies the planned disk Move/Copy operations with full Undo journaling.
func (s *Service) ExecuteApply(workspaceID, mode string, skipReview bool) (fsops.BatchResult, error) {
	plan, err := s.PlanApply(workspaceID, mode, skipReview)
	if err != nil {
		return fsops.BatchResult{}, err
	}
	res, err := fsops.ExecuteApply(s.bgCtx(), s.repo, plan, func(p fsops.ExecProgress) {
		s.emit("apply:progress", p)
	})
	s.invalidateSession(workspaceID)
	return res, err
}

// ListBatches lists Apply/Quarantine/Purge batches for the multi-batch Undo drawer.
func (s *Service) ListBatches(workspaceID string) ([]db.ApplyBatch, error) {
	return s.repo.ListBatches(s.bgCtx(), workspaceID)
}

// UndoBatch reverts a batch safely in reverse order and returns a detailed UndoSummary.
func (s *Service) UndoBatch(workspaceID, batchID string) (fsops.UndoSummary, error) {
	res, err := fsops.UndoBatch(s.bgCtx(), s.repo, batchID, func(p fsops.ExecProgress) {
		s.emit("undo:progress", p)
	})
	if err == nil && res.BatchType == db.BatchTypeQuarantine {
		if ws, wsErr := s.repo.GetWorkspace(s.bgCtx(), workspaceID); wsErr == nil {
			s.recomputeWorkspaceDuplicates(ws)
		}
	}
	s.invalidateSession(workspaceID)
	return res, err
}

// DetectOllamaNaming quickly probes the local Ollama API (~300ms timeout) to see
// whether a vision-capable model is available for Mode 3 folder naming.
func (s *Service) DetectOllamaNaming() OllamaStatusDTO {
	return probeOllamaEndpoint(s.bgCtx(), s.ollamaEndpoint, s.ollamaClient)
}

// DiscoverCategories runs Mode 3 vector clustering and label suggestion on
// embedded workspace media without creating folders until user confirmation.
func (s *Service) DiscoverCategories(workspaceID string, req AutoDiscoverRequest) (AutoDiscoverPreviewDTO, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return AutoDiscoverPreviewDTO{}, err
	}

	s.emit("discover:progress", classifier.DiscoverProgress{
		Phase:   "probing",
		Current: "Checking local Ollama & preparing embeddings...",
	})

	s.mu.Lock()
	cl := s.clusterLabeler
	s.mu.Unlock()
	if cl == nil {
		if _, err := s.EnsureSidecarStarted(); err != nil {
			s.emit("discover:progress", classifier.DiscoverProgress{Phase: "done"})
			return AutoDiscoverPreviewDTO{}, err
		}
		s.mu.Lock()
		cl = s.clusterLabeler
		s.mu.Unlock()
	}
	if cl == nil {
		s.emit("discover:progress", classifier.DiscoverProgress{Phase: "done"})
		return AutoDiscoverPreviewDTO{}, ai.ErrSidecarDepsMissing
	}

	vlmEnabled := req.VLMEnabled
	vlmEndpoint := strings.TrimSpace(req.VLMEndpoint)
	vlmModel := strings.TrimSpace(req.VLMModel)
	if !vlmEnabled || vlmModel == "" {
		endpointToProbe := s.ollamaEndpoint
		if vlmEndpoint != "" {
			endpointToProbe = vlmEndpoint
		}
		ollama := probeOllamaEndpoint(s.bgCtx(), endpointToProbe, s.ollamaClient)
		if ollama.Available {
			vlmEnabled = true
			vlmEndpoint = ollama.Endpoint
			vlmModel = ollama.Model
		}
	}

	preview, err := classifier.DiscoverClusters(s.bgCtx(), s.repo, cl, ws, classifier.AutoDiscoverOptions{
		Method:         req.Method,
		NClusters:      req.NClusters,
		MinClusterSize: req.MinClusterSize,
		OnlyUnassigned: req.OnlyUnassigned,
		VLMEnabled:     vlmEnabled,
		VLMEndpoint:    vlmEndpoint,
		VLMModel:       vlmModel,
		ProgressFn: func(p classifier.DiscoverProgress) {
			s.emit("discover:progress", p)
		},
	})
	if err != nil {
		s.emit("discover:progress", classifier.DiscoverProgress{Phase: "done"})
		return AutoDiscoverPreviewDTO{}, err
	}

	items, err := s.repo.ListMediaItems(s.bgCtx(), db.MediaFilter{WorkspaceID: workspaceID})
	if err != nil {
		return AutoDiscoverPreviewDTO{}, err
	}
	itemByID := make(map[string]db.MediaItem, len(items))
	thumbByID := make(map[string]string, len(items))
	for _, it := range items {
		itemByID[it.ID] = it
		thumbByID[it.ID] = ThumbURL(workspaceID, it.ThumbPath)
	}

	usedVLM := false
	for _, c := range preview.Clusters {
		for _, cand := range c.Candidates {
			if cand.Source == "vlm" && strings.TrimSpace(cand.Label) != "" {
				usedVLM = true
				break
			}
		}
		if usedVLM {
			break
		}
	}
	namingMode := "clip_vocab"
	namingModel := ""
	if usedVLM || (vlmEnabled && len(preview.Clusters) == 0) {
		namingMode = "ollama"
		namingModel = vlmModel
	}

	out := AutoDiscoverPreviewDTO{
		TotalEmbedded: preview.TotalEmbedded,
		NamingMode:    namingMode,
		NamingModel:   namingModel,
		NoiseMediaIDs: preview.NoiseMediaIDs,
		Clusters:      make([]ClusterDraftDTO, 0, len(preview.Clusters)),
	}
	for _, c := range preview.Clusters {
		thumbs := make([]string, 0, len(c.SampleMediaIDs))
		for _, mid := range c.SampleMediaIDs {
			if u := thumbByID[mid]; u != "" {
				thumbs = append(thumbs, u)
			}
		}
		mediaItems := make([]ClusterMediaItemDTO, 0, len(c.MediaIDs))
		for _, mid := range c.MediaIDs {
			if it, ok := itemByID[mid]; ok {
				mediaItems = append(mediaItems, ClusterMediaItemDTO{
					MediaID:   mid,
					Filename:  it.Filename,
					ThumbURL:  thumbByID[mid],
					MediaType: string(it.MediaType),
				})
			}
		}
		out.Clusters = append(out.Clusters, ClusterDraftDTO{
			ClusterID:       c.ClusterID,
			SuggestedName:   c.SuggestedName,
			Candidates:      c.Candidates,
			ItemCount:       c.ItemCount,
			SampleMediaIDs:  c.SampleMediaIDs,
			SampleThumbURLs: thumbs,
			MediaItems:      mediaItems,
			MediaIDs:        c.MediaIDs,
			Centroid:        c.Centroid,
		})
	}
	return out, nil
}

// ApplyDiscoveredCategories persists user-reviewed/merged Mode C clusters as
// virtual folders and assignments, returning the updated WorkspaceViewDTO.
func (s *Service) ApplyDiscoveredCategories(req ApplyAutoDiscoverRequest) (WorkspaceViewDTO, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), req.WorkspaceID)
	if err != nil {
		return WorkspaceViewDTO{}, err
	}
	drafts := make([]classifier.ClusterDraft, 0, len(req.Clusters))
	for _, c := range req.Clusters {
		drafts = append(drafts, clusterDraftToModel(c))
	}

	s.mu.Lock()
	emb := s.embedder
	s.mu.Unlock()

	if _, err := classifier.ApplyDiscoveredClusters(
		s.bgCtx(), s.repo, emb, ws, drafts, req.NoiseMediaIDs, req.ReplaceExisting,
	); err != nil {
		return WorkspaceViewDTO{}, err
	}
	s.invalidateSession(ws.ID)
	return s.GetWorkspaceView(ws.ID)
}

// SearchSemantic encodes query via the loaded AI text encoder (caching recent query vectors
// safely with sync.RWMutex) and ranks embedded workspace items by cosine similarity using the
// default minimum similarity filter to hide low-relevance noise.
func (s *Service) SearchSemantic(workspaceID string, query string, limit int) (SemanticSearchResponseDTO, error) {
	return s.SearchSemanticWithMinScore(workspaceID, query, limit, classifier.DefaultMinSearchScore)
}

// SearchSemanticWithMinScore performs text-to-media semantic search with an explicit minScore threshold.
func (s *Service) SearchSemanticWithMinScore(workspaceID string, query string, limit int, minScore float64) (SemanticSearchResponseDTO, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return SemanticSearchResponseDTO{}, err
	}
	trimmed := strings.TrimSpace(query)
	if trimmed == "" {
		return SemanticSearchResponseDTO{Results: []SemanticSearchResultDTO{}}, nil
	}

	s.mu.Lock()
	emb := s.embedder
	s.mu.Unlock()
	if emb == nil {
		if _, err := s.EnsureSidecarStarted(); err != nil {
			return SemanticSearchResponseDTO{}, err
		}
		s.mu.Lock()
		emb = s.embedder
		s.mu.Unlock()
	}
	if emb == nil {
		return SemanticSearchResponseDTO{}, ai.ErrSidecarDepsMissing
	}

	modelID := ws.AIModel
	if st, err := emb.Health(s.bgCtx()); err == nil && st.LoadedModel != "" {
		modelID = st.LoadedModel
	}

	if limit <= 0 || limit > classifier.DefaultSearchLimit {
		limit = classifier.DefaultSearchLimit
	}
	matches, total, err := classifier.SearchWorkspaceByTextWithTotal(
		s.bgCtx(), s.repo, emb, s.queryVecCache, s.searchEmbeddings, ws.ID, modelID, trimmed, limit, minScore,
	)
	if err != nil {
		return SemanticSearchResponseDTO{}, err
	}
	return SemanticSearchResponseDTO{Results: searchMatchesToDTOs(ws.ID, matches), TotalMatches: total}, nil
}

// FindSimilar ranks embedded workspace items visually similar to mediaID using its stored
// embedding vector in SQLite, excluding mediaID itself, with the default noise filter.
func (s *Service) FindSimilar(workspaceID string, mediaID string, limit int) ([]SemanticSearchResultDTO, error) {
	return s.FindSimilarWithMinScore(workspaceID, mediaID, limit, classifier.DefaultMinSearchScore)
}

// FindSimilarWithMinScore performs item-to-item visual similarity search with an explicit minScore threshold.
func (s *Service) FindSimilarWithMinScore(workspaceID string, mediaID string, limit int, minScore float64) ([]SemanticSearchResultDTO, error) {
	if _, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID); err != nil {
		return nil, err
	}
	if limit <= 0 || limit > classifier.DefaultSimilarLimit {
		limit = classifier.DefaultSimilarLimit
	}
	matches, err := classifier.FindSimilarWorkspaceMediaCached(s.bgCtx(), s.repo, s.searchEmbeddings, workspaceID, mediaID, limit, minScore)
	if err != nil {
		return nil, err
	}
	return searchMatchesToDTOs(workspaceID, matches), nil
}

// GetSearchSuggestions returns 3-4 workspace-adaptive quick search tags: up to 3 user
// category folder names (excluding Review/system folders), supplemented when fewer than 3 exist
// by top matching CLIP vocabulary tags scored against stored workspace embeddings.
func (s *Service) GetSearchSuggestions(workspaceID string) ([]string, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return nil, err
	}

	modelID, loadedEmb := s.loadedSearchEmbedder(ws.AIModel)
	return classifier.SuggestSearchQueries(s.bgCtx(), s.repo, loadedEmb, s.queryVecCache, ws.ID, modelID)
}

func (s *Service) loadedSearchEmbedder(fallbackModel string) (string, ai.Embedder) {
	s.mu.Lock()
	emb := s.embedder
	s.mu.Unlock()
	if emb == nil {
		return fallbackModel, nil
	}
	if st, err := emb.Health(s.bgCtx()); err == nil && st.LoadedModel != "" {
		return st.LoadedModel, emb
	}
	return fallbackModel, nil
}

func (s *Service) resolveRenameTags(ws db.Workspace, pattern string) map[string]string {
	effectivePattern := strings.TrimSpace(pattern)
	if effectivePattern == "" {
		effectivePattern = fsops.DefaultRenamePattern
	}
	if !strings.Contains(effectivePattern, "{tag}") {
		return nil
	}
	modelID, loadedEmb := s.loadedSearchEmbedder(ws.AIModel)
	return classifier.ResolveCachedAITags(s.bgCtx(), s.repo, loadedEmb, s.queryVecCache, ws.ID, modelID)
}

// PreviewBatchRename computes a live in-memory before-and-after rename table for Smart Renamer
// without modifying any files on disk.
func (s *Service) PreviewBatchRename(workspaceID string, req fsops.RenamePatternRequest) (fsops.BatchRenamePreview, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return fsops.BatchRenamePreview{}, err
	}
	tagMap := s.resolveRenameTags(ws, req.Pattern)
	preview, err := fsops.PlanBatchRename(s.bgCtx(), s.repo, ws, req, fsops.PlanRenameOptions{
		TagByMedia: tagMap,
	})
	if err != nil {
		return fsops.BatchRenamePreview{}, err
	}

	items, err := s.repo.ListMediaItems(s.bgCtx(), db.MediaFilter{
		WorkspaceID: ws.ID,
		Status:      db.MediaStatusActive,
	})
	if err == nil {
		byID := make(map[string]db.MediaItem, len(items))
		for _, it := range items {
			byID[it.ID] = it
		}
		for i := range preview.Rows {
			if it, ok := byID[preview.Rows[i].MediaID]; ok {
				w, h, _ := mediaDimensionsAndDate(it)
				preview.Rows[i].ThumbURL = ThumbURL(ws.ID, it.ThumbPath)
				preview.Rows[i].MediaURL = MediaURL(ws.ID, it.ID)
				preview.Rows[i].Width = w
				preview.Rows[i].Height = h
				preview.Rows[i].SizeBytes = it.SizeBytes
			}
		}
	}
	return preview, nil
}

// StageBatchRename updates the virtual target filenames for a workspace without
// performing any disk operations or creating an apply batch.
func (s *Service) StageBatchRename(workspaceID string, req fsops.RenamePatternRequest) (int, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return 0, err
	}
	tagMap := s.resolveRenameTags(ws, req.Pattern)
	preview, err := fsops.PlanBatchRename(s.bgCtx(), s.repo, ws, req, fsops.PlanRenameOptions{
		TagByMedia: tagMap,
	})
	if err != nil {
		return 0, err
	}
	names := make(map[string]string, preview.RenameCount)
	for _, row := range preview.Rows {
		if row.Status == "ready" || row.Status == "collision_resolved" {
			names[row.MediaID] = row.NewName
		}
	}
	if err := s.repo.ReplaceStagedRenames(s.bgCtx(), ws.ID, names); err != nil {
		return 0, err
	}
	return len(names), nil
}

// ClearStagedRenames clears virtual rename targets without touching the filesystem.
func (s *Service) ClearStagedRenames(workspaceID string) error {
	if _, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID); err != nil {
		return err
	}
	return s.repo.ClearStagedRenames(s.bgCtx(), workspaceID)
}

// GetStagedRenameCount returns the current virtual rename plan size.
func (s *Service) GetStagedRenameCount(workspaceID string) (int, error) {
	if _, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID); err != nil {
		return 0, err
	}
	return s.repo.CountStagedRenames(s.bgCtx(), workspaceID)
}

func (s *Service) getSession(workspaceID string) (*classifier.Session, db.Workspace, error) {
	ws, err := s.repo.GetWorkspace(s.bgCtx(), workspaceID)
	if err != nil {
		return nil, db.Workspace{}, err
	}
	s.mu.Lock()
	sess, ok := s.sessions[workspaceID]
	s.mu.Unlock()
	if ok {
		return sess, ws, nil
	}

	sess, err = classifier.NewSession(s.bgCtx(), s.repo, ws)
	if err != nil {
		return nil, ws, err
	}
	s.mu.Lock()
	s.sessions[workspaceID] = sess
	s.mu.Unlock()
	return sess, ws, nil
}

func (s *Service) invalidateSession(workspaceID string) {
	s.mu.Lock()
	delete(s.sessions, workspaceID)
	s.mu.Unlock()
}
