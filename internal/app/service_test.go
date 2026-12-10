package app_test

import (
	"context"
	"errors"
	"image"
	"image/color"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/app"
	"github.com/AutoAsteroid/ai-media-organizer/internal/classifier"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
	"github.com/AutoAsteroid/ai-media-organizer/internal/fsops"
)

type stubAI struct {
	cached      bool
	ensureCalls int
}

func (s *stubAI) Health(ctx context.Context) (ai.SidecarStatus, error) {
	return ai.SidecarStatus{Status: "ok", Device: "cpu", LoadedModel: "ViT-B-32", Dim: 3}, nil
}

func (s *stubAI) EmbedImages(ctx context.Context, paths []string) (ai.EmbeddingBatchResult, error) {
	vecs := make([][]float32, len(paths))
	for i := range paths {
		vecs[i] = []float32{1, 0, 0}
	}
	return ai.EmbeddingBatchResult{ModelID: "ViT-B-32", Dim: 3, Vectors: vecs}, nil
}

func (s *stubAI) EmbedTexts(ctx context.Context, texts []string) ([][]float32, error) {
	vecs := make([][]float32, len(texts))
	for i := range texts {
		vecs[i] = []float32{1, 0, 0}
	}
	return vecs, nil
}

func (s *stubAI) ListModels(ctx context.Context) ([]ai.ModelSpec, error) {
	m := ai.CatalogModels()
	m[0].Cached = s.cached
	return m, nil
}

func (s *stubAI) StartModelDownload(ctx context.Context, modelID string, allowDownload bool) error {
	if !s.cached && !allowDownload {
		return ai.ErrConsentRequired
	}
	s.cached = true
	return nil
}

func (s *stubAI) DownloadStatus(ctx context.Context) (ai.ModelDownloadProgress, error) {
	return ai.ModelDownloadProgress{Phase: "ready", Percent: 100}, nil
}

func (s *stubAI) EnsureModel(ctx context.Context, modelID string, allowDownload bool, progressFn func(ai.ModelDownloadProgress)) error {
	s.ensureCalls++
	if !s.cached && !allowDownload {
		return ai.ErrConsentRequired
	}
	s.cached = true
	if progressFn != nil {
		progressFn(ai.ModelDownloadProgress{Phase: "ready", ModelID: modelID, Percent: 100})
	}
	return nil
}

type failingHealthEmbedder struct{}

func (failingHealthEmbedder) Health(context.Context) (ai.SidecarStatus, error) {
	return ai.SidecarStatus{}, errors.New("connectex: No connection could be made")
}
func (failingHealthEmbedder) EmbedImages(context.Context, []string) (ai.EmbeddingBatchResult, error) {
	return ai.EmbeddingBatchResult{}, nil
}
func (failingHealthEmbedder) EmbedTexts(context.Context, []string) ([][]float32, error) {
	return nil, nil
}

func TestMissingSidecarDependenciesPromptSetupWithoutModelRequest(t *testing.T) {
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	root := t.TempDir()
	manager := &stubAI{cached: true}
	var emittedErrors []string
	svc := app.NewService(app.ServiceConfig{
		Store: store,
		SidecarCfg: ai.SidecarConfig{
			SidecarDir: filepath.Join(root, "sidecar"),
			PythonPath: filepath.Join(root, "missing-python"),
		},
		Embedder:     failingHealthEmbedder{},
		ModelManager: manager,
		Emitter: func(event string, data any) {
			if event == "model:download" {
				if p, ok := data.(ai.ModelDownloadProgress); ok && p.Phase == "error" {
					emittedErrors = append(emittedErrors, p.Message)
				}
			}
		},
	})
	defer svc.Shutdown(context.Background())

	// Opening the modal reads health, then clicking a cached model while runtime
	// dependencies are missing must prompt for setup without calling its model API.
	health := svc.GetSystemHealth()
	if health.SidecarAvailable {
		t.Fatal("expected unavailable sidecar with missing Python runtime")
	}
	err = svc.EnsureModel("ViT-B-32", false)
	if !errors.Is(err, ai.ErrConsentRequired) {
		t.Fatalf("expected setup consent prompt, got %v", err)
	}
	if strings.Contains(strings.ToLower(err.Error()), "connectex") || strings.Contains(strings.ToLower(err.Error()), "connection refused") {
		t.Fatalf("setup prompt exposed a connection-refused error: %v", err)
	}
	if manager.ensureCalls != 0 {
		t.Fatalf("model HTTP manager was called before dependencies were ready: %d", manager.ensureCalls)
	}
	if len(emittedErrors) != 0 {
		t.Fatalf("unexpected model download error event: %v", emittedErrors)
	}
}

func (s *stubAI) Cluster(ctx context.Context, req ai.ClusterRequest) (ai.ClusterResponse, error) {
	labels := make([]int, len(req.Vectors))
	return ai.ClusterResponse{
		Labels:                labels,
		Centroids:             map[string][]float32{"0": {1, 0, 0}},
		RepresentativeIndices: map[string][]int{"0": {0}},
	}, nil
}

func (s *stubAI) SuggestLabels(ctx context.Context, req ai.LabelRequest) ([]ai.LabelSuggestion, error) {
	if req.VLMEnabled && req.VLMModel != "" {
		return []ai.LabelSuggestion{
			{Label: "Coastal Landscapes", Score: 1.0, Source: "vlm"},
			{Label: "Beaches", Score: 0.95, Source: "clip_vocab"},
		}, nil
	}
	return []ai.LabelSuggestion{{Label: "Beaches", Score: 0.95, Source: "clip_vocab"}}, nil
}

func TestThumbnailHandlerAndTraversalGuard(t *testing.T) {
	base := t.TempDir()
	wsDir := filepath.Join(base, "ws1")
	if err := os.MkdirAll(wsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(wsDir, "abcd.jpg"), []byte("jpeg"), 0o644); err != nil {
		t.Fatal(err)
	}

	h := app.NewThumbnailHandler(base)

	req := httptest.NewRequest(http.MethodGet, "/thumbs/ws1/abcd.jpg", nil)
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK || rec.Body.String() != "jpeg" {
		t.Fatalf("expected 200 jpeg, got %d %q", rec.Code, rec.Body.String())
	}

	// Path traversal or non-jpg extension must return 404.
	for _, bad := range []string{"/thumbs/ws1/secret.txt", "/thumbs/../ws1/abcd.jpg", "/thumbs/ws1/sub/abcd.jpg"} {
		recBad := httptest.NewRecorder()
		h.ServeHTTP(recBad, httptest.NewRequest(http.MethodGet, bad, nil))
		if recBad.Code != http.StatusNotFound {
			t.Fatalf("expected 404 for %q, got %d", bad, recBad.Code)
		}
	}
}

func TestEndToEndServiceFlow(t *testing.T) {
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}

	root := t.TempDir()
	src := filepath.Join(root, "src")
	dst := filepath.Join(root, "dst")
	thumbs := filepath.Join(root, "thumbs")
	if err := os.MkdirAll(src, 0o755); err != nil {
		t.Fatal(err)
	}

	// Create 1 PNG + companion .xmp.
	imgPath := filepath.Join(src, "beach.png")
	f, err := os.Create(imgPath)
	if err != nil {
		t.Fatal(err)
	}
	im := image.NewRGBA(image.Rect(0, 0, 32, 32))
	im.Set(0, 0, color.RGBA{R: 255, A: 255})
	_ = png.Encode(f, im)
	_ = f.Close()
	if err := os.WriteFile(filepath.Join(src, "beach.xmp"), []byte("<xmp/>"), 0o644); err != nil {
		t.Fatal(err)
	}

	stub := &stubAI{}
	var events []string
	svc := app.NewService(app.ServiceConfig{
		Store:          store,
		ThumbBaseDir:   thumbs,
		OllamaEndpoint: "http://127.0.0.1:0",
		Embedder:       stub,
		ModelManager:   stub,
		ClusterLabeler: stub,
		Emitter: func(ev string, _ any) {
			events = append(events, ev)
		},
	})
	defer svc.Shutdown(context.Background())

	ws, err := svc.CreateWorkspace(app.CreateWorkspaceRequest{
		Name:            "Test",
		SourcePaths:     []string{src},
		DestinationPath: dst,
	})
	if err != nil {
		t.Fatal(err)
	}
	if ws.MinConfidence != 0.20 || ws.MinMargin != 0.02 {
		t.Fatalf("expected Balanced default thresholds 0.20/0.02, got %.2f/%.2f", ws.MinConfidence, ws.MinMargin)
	}
	if ws.LastScannedAt != "" {
		t.Fatalf("expected empty LastScannedAt on create, got %q", ws.LastScannedAt)
	}

	if _, err := svc.CreateFolder(ws.ID, "", "Travel", "Vacation beaches"); err != nil {
		t.Fatal(err)
	}

	scanRes, err := svc.ScanWorkspace(ws.ID)
	if err != nil || scanRes.ProcessedCount != 1 {
		t.Fatalf("ScanWorkspace: %+v err=%v", scanRes, err)
	}
	listed, err := svc.ListWorkspaces()
	if err != nil || len(listed) != 1 || listed[0].LastScannedAt == "" {
		t.Fatalf("expected LastScannedAt populated after ScanWorkspace, got %+v err=%v", listed, err)
	}

	// Without user consent, BootstrapSidecar and EmbedWorkspace return ErrConsentRequired.
	if _, err := svc.BootstrapSidecar(false); !errors.Is(err, ai.ErrConsentRequired) {
		t.Fatalf("expected BootstrapSidecar ErrConsentRequired, got %v", err)
	}
	if _, err := svc.EmbedWorkspace(ws.ID, "ViT-B-32", false); !errors.Is(err, ai.ErrConsentRequired) {
		t.Fatalf("expected ErrConsentRequired, got %v", err)
	}

	// With consent, EmbedWorkspace succeeds and ClassifyWorkspace assigns beach.png to Travel.
	if _, err := svc.EmbedWorkspace(ws.ID, "ViT-B-32", true); err != nil {
		t.Fatalf("EmbedWorkspace with consent: %v", err)
	}

	view, err := svc.ClassifyWorkspace(ws.ID, app.ClassifyRequest{WImg: 0.5, WText: 0.5, MinConfidence: 0.2, MinMargin: 0.05})
	if err != nil {
		t.Fatalf("ClassifyWorkspace: %v", err)
	}
	if len(view.Items) != 1 || view.Items[0].ProposedRelPath != "Travel/beach.png" {
		t.Fatalf("expected Travel/beach.png assignment, got %+v", view.Items)
	}
	if view.Workspace.MinConfidence != 0.2 || view.Workspace.MinMargin != 0.05 {
		t.Fatalf("expected persisted thresholds 0.20/0.05 after ClassifyWorkspace, got %+v", view.Workspace)
	}

	// Dry-run + Apply + Undo moves beach.png + beach.xmp and reverts both cleanly.
	applyRes, err := svc.ExecuteApply(ws.ID, "move", false)
	if err != nil || applyRes.Succeeded != 2 {
		t.Fatalf("ExecuteApply: %+v err=%v", applyRes, err)
	}
	if _, err := os.Stat(filepath.Join(dst, "Travel", "beach.xmp")); err != nil {
		t.Fatal("expected companion beach.xmp moved to Travel/")
	}

	undoRes, err := svc.UndoBatch(ws.ID, applyRes.Batch.ID)
	if err != nil || undoRes.Status != db.BatchStatusUndone {
		t.Fatalf("UndoBatch: %+v err=%v", undoRes, err)
	}
	if _, err := os.Stat(imgPath); err != nil {
		t.Fatal("expected beach.png restored on Undo")
	}

	// Mode C Auto-Discover -> Apply -> assigns beach.png into Beaches/.
	preview, err := svc.DiscoverCategories(ws.ID, app.AutoDiscoverRequest{Method: "kmeans", NClusters: 2})
	if err != nil || len(preview.Clusters) != 1 || preview.Clusters[0].SuggestedName != "Beaches" {
		t.Fatalf("DiscoverCategories: %+v err=%v", preview, err)
	}
	modeCView, err := svc.ApplyDiscoveredCategories(app.ApplyAutoDiscoverRequest{
		WorkspaceID: ws.ID,
		Clusters:    preview.Clusters,
	})
	if err != nil || len(modeCView.Items) != 1 || modeCView.Items[0].ProposedRelPath != "Beaches/beach.png" {
		t.Fatalf("ApplyDiscoveredCategories: %+v err=%v", modeCView.Items, err)
	}

	// Deleting the Beaches folder moves beach.png cleanly back into Review instead of orphaning it.
	if _, err := svc.DeleteFolder(ws.ID, modeCView.Items[0].FolderID); err != nil {
		t.Fatalf("DeleteFolder Beaches: %v", err)
	}
	afterDelView, err := svc.GetWorkspaceView(ws.ID)
	if err != nil || len(afterDelView.Items) != 1 || afterDelView.Items[0].Source != "review" ||
		afterDelView.Items[0].ProposedRelPath != "Review/beach.png" || afterDelView.BySource["review"] != 1 {
		t.Fatalf("expected beach.png back in Review after folder delete, got items=%+v bySource=%+v err=%v",
			afterDelView.Items, afterDelView.BySource, err)
	}

	// Verify NewAssetHandler serves the full-resolution original PNG at /media/<wsID>/<mediaID>.
	assetHandler := app.NewAssetHandler(thumbs, store)
	mediaURL := modeCView.Items[0].MediaURL
	recMedia := httptest.NewRecorder()
	assetHandler.ServeHTTP(recMedia, httptest.NewRequest(http.MethodGet, mediaURL, nil))
	if recMedia.Code != http.StatusOK || recMedia.Body.Len() == 0 {
		t.Fatalf("expected 200 full-res media at %q, got %d", mediaURL, recMedia.Code)
	}
	recWrongWS := httptest.NewRecorder()
	assetHandler.ServeHTTP(recWrongWS, httptest.NewRequest(http.MethodGet, "/media/other-ws/"+modeCView.Items[0].MediaID, nil))
	if recWrongWS.Code != http.StatusNotFound {
		t.Fatalf("expected 404 for mismatched workspace ID, got %d", recWrongWS.Code)
	}

	// Quarantine moves beach.png into Quarantined/ and surfaces it inside the Quarantined folder in GetWorkspaceView,
	// and automatically clears resolved duplicate groups from perceptual/exact duplicate views.
	dupCopyPath := filepath.Join(src, "beach_dup.png")
	if raw, rErr := os.ReadFile(imgPath); rErr != nil {
		t.Fatal(rErr)
	} else if wErr := os.WriteFile(dupCopyPath, raw, 0o644); wErr != nil {
		t.Fatal(wErr)
	}
	if resDupScan, err := svc.ScanWorkspace(ws.ID); err != nil || resDupScan.ExactGroups != 1 {
		t.Fatalf("expected 1 exact duplicate group before quarantine, got %+v err=%v", resDupScan, err)
	}
	groupsBeforeQ, err := svc.GetDuplicateGroups(ws.ID, "")
	if err != nil || len(groupsBeforeQ) != 1 {
		t.Fatalf("GetDuplicateGroups before quarantine: %+v err=%v", groupsBeforeQ, err)
	}
	var toQuarantine []string
	for _, m := range groupsBeforeQ[0].Members {
		if m.MediaID != groupsBeforeQ[0].KeeperMediaID {
			toQuarantine = append(toQuarantine, m.MediaID)
		}
	}
	if len(toQuarantine) != 1 {
		t.Fatalf("expected one duplicate candidate, got %v", toQuarantine)
	}
	triageID := toQuarantine[0]
	if err := svc.SetDuplicateMemberDecision(groupsBeforeQ[0].ID, triageID, string(db.DecisionSkipOnApply)); err != nil {
		t.Fatalf("mark duplicate skip-on-apply: %v", err)
	}
	triagedView, err := svc.GetWorkspaceView(ws.ID)
	if err != nil {
		t.Fatalf("GetWorkspaceView after virtual skip: %v", err)
	}
	var duplicateFolderID string
	for _, folder := range triagedView.Folders {
		if folder.Name == "Skipped" {
			duplicateFolderID = folder.ID
		}
	}
	var skippedItem *app.OrganizerItemDTO
	for i := range triagedView.Items {
		if triagedView.Items[i].MediaID == triageID {
			skippedItem = &triagedView.Items[i]
		}
	}
	if duplicateFolderID == "" || skippedItem == nil || !skippedItem.SkipOnApply ||
		skippedItem.FolderID != duplicateFolderID || skippedItem.Source != "skipped" || skippedItem.DuplicateOfFilename == "" {
		t.Fatalf("skip-on-apply item should appear in virtual Skipped with lineage and triage state: folder=%q item=%+v", duplicateFolderID, skippedItem)
	}
	applyPlan, err := svc.PlanApply(ws.ID, "copy", false)
	if err != nil || applyPlan.SkippedCount != 1 || applyPlan.QuarantineCount != 0 {
		t.Fatalf("apply plan should count skipped duplicate without queueing an operation: %+v err=%v", applyPlan, err)
	}
	if err := svc.SetDuplicateMemberDecision(groupsBeforeQ[0].ID, triageID, string(db.DecisionUndecided)); err != nil {
		t.Fatalf("restore duplicate to review: %v", err)
	}
	if err := svc.SetDuplicateMemberDecision(groupsBeforeQ[0].ID, triageID, string(db.DecisionQuarantine)); err != nil {
		t.Fatalf("mark duplicate quarantine-on-apply: %v", err)
	}
	quarantineView, err := svc.GetWorkspaceView(ws.ID)
	if err != nil {
		t.Fatalf("GetWorkspaceView after virtual quarantine: %v", err)
	}
	var quarantinedItem *app.OrganizerItemDTO
	var quarantineFolderID string
	for _, folder := range quarantineView.Folders {
		if folder.Name == "Quarantined" {
			quarantineFolderID = folder.ID
		}
	}
	for i := range quarantineView.Items {
		if quarantineView.Items[i].MediaID == triageID {
			quarantinedItem = &quarantineView.Items[i]
		}
	}
	quarantinePlan, err := svc.PlanApply(ws.ID, "copy", false)
	if err != nil || quarantinedItem == nil || quarantinedItem.FolderID != quarantineFolderID ||
		quarantinedItem.DuplicateDecision != string(db.DecisionQuarantine) || quarantinePlan.QuarantineCount != 1 {
		t.Fatalf("quarantine-on-apply item should appear in virtual Quarantined and Apply summary: item=%+v plan=%+v err=%v", quarantinedItem, quarantinePlan, err)
	}
	if err := svc.SetDuplicateMemberDecision(groupsBeforeQ[0].ID, triageID, string(db.DecisionUndecided)); err != nil {
		t.Fatalf("restore quarantined duplicate to review: %v", err)
	}
	qRes, err := svc.QuarantineDuplicates(ws.ID, toQuarantine)
	if err != nil || qRes.Succeeded == 0 {
		t.Fatalf("QuarantineDuplicates: %+v err=%v", qRes, err)
	}
	if groupsAfterQ, err := svc.GetDuplicateGroups(ws.ID, ""); err != nil || len(groupsAfterQ) != 0 {
		t.Fatalf("expected 0 active duplicate groups after quarantine, got %+v err=%v", groupsAfterQ, err)
	}
	keeperID := triageID
	if err := repo.New(store).ReplaceDuplicateGroups(context.Background(), ws.ID, db.DuplicateGroupExact, []db.DuplicateGroupInput{{
		Group:   db.DuplicateGroup{ID: "stale-singleton", WorkspaceID: ws.ID, GroupType: db.DuplicateGroupExact, SignatureKey: "stale", KeeperMediaID: &keeperID},
		Members: []db.DuplicateMember{{MediaID: triageID, Decision: db.DecisionKeep}},
	}}); err != nil {
		t.Fatalf("seed stale singleton duplicate group: %v", err)
	}
	if singletonGroups, err := svc.GetDuplicateGroups(ws.ID, ""); err != nil || len(singletonGroups) != 0 {
		t.Fatalf("singleton duplicate groups should not be shown in review: %+v err=%v", singletonGroups, err)
	}
	if err := repo.New(store).ReplaceDuplicateGroups(context.Background(), ws.ID, db.DuplicateGroupExact, nil); err != nil {
		t.Fatalf("clear stale singleton duplicate group: %v", err)
	}
	if percAfterQ, err := svc.RecomputePerceptualDuplicates(ws.ID, 60); err != nil || len(percAfterQ) != 0 {
		t.Fatalf("expected 0 perceptual groups after quarantine when clamping 60%% to the 80%% floor, got %+v err=%v", percAfterQ, err)
	}
	clampedWS, err := repo.New(store).GetWorkspace(context.Background(), ws.ID)
	if err != nil || clampedWS.PerceptualThreshold != 13 {
		t.Fatalf("expected legacy similarity to persist as the 80%% floor (13 Hamming bits), got threshold=%d err=%v", clampedWS.PerceptualThreshold, err)
	}
	dupView, err := svc.GetWorkspaceView(ws.ID)
	if err != nil {
		t.Fatalf("GetWorkspaceView after quarantine: %v", err)
	}
	var dupFolderCount int
	for _, fld := range dupView.Folders {
		if fld.Name == "Quarantined" {
			dupFolderCount = fld.ItemCount
		}
	}
	if dupFolderCount != 1 || dupView.BySource["quarantined"] != 1 {
		t.Fatalf("expected 1 item in Quarantined tree folder, got count=%d bySource=%+v", dupFolderCount, dupView.BySource)
	}
	if purgeRes, err := svc.PurgeQuarantine(ws.ID, true); err != nil || purgeRes.PurgedFiles == 0 {
		t.Fatalf("PurgeQuarantine: %+v err=%v", purgeRes, err)
	}
	if groupsAfterPurge, err := svc.GetDuplicateGroups(ws.ID, ""); err != nil || len(groupsAfterPurge) != 0 {
		t.Fatalf("expected 0 duplicate groups after purge, got %+v err=%v", groupsAfterPurge, err)
	}

	// RenameWorkspace updates the display name cleanly and DeleteWorkspace removes it.
	if _, err := svc.RenameWorkspace(ws.ID, "   "); err == nil {
		t.Fatal("expected empty RenameWorkspace name to fail")
	}
	renamed, err := svc.RenameWorkspace(ws.ID, "Renamed Library")
	if err != nil || renamed.Name != "Renamed Library" || renamed.CreatedAt == "" {
		t.Fatalf("RenameWorkspace: %+v err=%v", renamed, err)
	}

	// UpdateWorkspace updates source/destination paths cleanly and rejects empty paths.
	badPaths := renamed
	badPaths.SourcePaths = nil
	if _, err := svc.UpdateWorkspace(badPaths); err == nil {
		t.Fatal("expected empty SourcePaths UpdateWorkspace to fail")
	}
	altSrc := filepath.Join(root, "src_alt")
	altDst := filepath.Join(root, "dst_alt")
	if err := os.MkdirAll(altSrc, 0o755); err != nil {
		t.Fatal(err)
	}
	renamed.SourcePaths = []string{altSrc}
	renamed.DestinationPath = altDst
	updatedWS, err := svc.UpdateWorkspace(renamed)
	if err != nil || len(updatedWS.SourcePaths) != 1 || updatedWS.SourcePaths[0] != altSrc || updatedWS.DestinationPath != altDst {
		t.Fatalf("UpdateWorkspace paths: %+v err=%v", updatedWS, err)
	}
	// Re-scanning after removing old src marks old source file as missing from active organizer items.
	if resAfterPathChange, err := svc.ScanWorkspace(ws.ID); err != nil || resAfterPathChange.ProcessedCount != 0 {
		t.Fatalf("expected 0 active files in empty altSrc, got %+v err=%v", resAfterPathChange, err)
	}
	viewAfterPathChange, err := svc.GetWorkspaceView(ws.ID)
	if err != nil || viewAfterPathChange.TotalItems != 0 {
		t.Fatalf("expected 0 active items in view after removing old source folder, got %+v err=%v", viewAfterPathChange, err)
	}
	if err := svc.DeleteWorkspace(ws.ID); err != nil {
		t.Fatalf("DeleteWorkspace: %v", err)
	}
	remaining, err := svc.ListWorkspaces()
	if err != nil || len(remaining) != 0 {
		t.Fatalf("expected 0 workspaces after delete, got %+v err=%v", remaining, err)
	}
}

type roundTripFunc func(*http.Request) (*http.Response, error)

func (fn roundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) {
	return fn(r)
}

func jsonResponse(status int, body string) *http.Response {
	return &http.Response{
		StatusCode: status,
		Header:     make(http.Header),
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func TestOllamaAutoDetectionAndDiscoverProgress(t *testing.T) {
	// 1. Vision model detected -> prefers qwen2.5vl over non-vision llama3.2 and llava.
	visionClient := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.String() != "http://localhost:11434/api/tags" {
				return jsonResponse(http.StatusNotFound, ""), nil
			}
			return jsonResponse(http.StatusOK, `{"models":[{"name":"llama3.2:latest"},{"name":"llava:7b"},{"name":"qwen2.5vl:7b"}]}`), nil
		}),
	}

	// 2. Non-vision models only -> Available=false.
	textOnlyClient := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			return jsonResponse(http.StatusOK, `{"models":[{"name":"llama3.2:latest","details":{"families":["llama"]}}]}`), nil
		}),
	}

	// 3. Slow/hanging server > 300ms -> fast timeout returns Available=false cleanly.
	slowClient := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			select {
			case <-r.Context().Done():
				return nil, r.Context().Err()
			case <-time.After(600 * time.Millisecond):
				return jsonResponse(http.StatusOK, `{"models":[{"name":"llava:7b"}]}`), nil
			}
		}),
	}

	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	slowSvc := app.NewService(app.ServiceConfig{Store: store, OllamaHTTPClient: slowClient})
	start := time.Now()
	if st := slowSvc.DetectOllamaNaming(); st.Available {
		t.Fatalf("expected slow Ollama probe to time out cleanly, got %+v", st)
	}
	if elapsed := time.Since(start); elapsed > 900*time.Millisecond {
		t.Fatalf("expected fast ~300ms probe timeout, took %v", elapsed)
	}

	textSvc := app.NewService(app.ServiceConfig{Store: store, OllamaHTTPClient: textOnlyClient})
	if st := textSvc.DetectOllamaNaming(); st.Available {
		t.Fatalf("expected text-only Ollama server to report Available=false, got %+v", st)
	}

	// 4. Models detected via /api/show "vision" capability (e.g., gemma3:4b vs text-only gemma3:1b).
	showCapClient := &http.Client{
		Transport: roundTripFunc(func(r *http.Request) (*http.Response, error) {
			if r.URL.Path == "/api/tags" {
				return jsonResponse(http.StatusOK, `{"models":[{"name":"gemma3:1b"},{"name":"gemma3:4b"}]}`), nil
			}
			if r.URL.Path == "/api/show" {
				bodyBytes, _ := io.ReadAll(r.Body)
				if strings.Contains(string(bodyBytes), "gemma3:4b") {
					return jsonResponse(http.StatusOK, `{"capabilities":["completion","vision"]}`), nil
				}
				return jsonResponse(http.StatusOK, `{"capabilities":["completion"]}`), nil
			}
			return jsonResponse(http.StatusNotFound, ""), nil
		}),
	}
	showSvc := app.NewService(app.ServiceConfig{Store: store, OllamaHTTPClient: showCapClient})
	if st := showSvc.DetectOllamaNaming(); !st.Available || st.Model != "gemma3:4b" {
		t.Fatalf("expected /api/show capability probe to pick gemma3:4b, got %+v", st)
	}

	root := t.TempDir()
	src := filepath.Join(root, "src")
	dst := filepath.Join(root, "dst")
	if err := os.MkdirAll(src, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"a.png", "b.png"} {
		f, err := os.Create(filepath.Join(src, name))
		if err != nil {
			t.Fatal(err)
		}
		im := image.NewRGBA(image.Rect(0, 0, 16, 16))
		im.Set(0, 0, color.RGBA{G: 200, A: 255})
		_ = png.Encode(f, im)
		_ = f.Close()
	}

	stub := &stubAI{cached: true}
	var discoverEvents []classifier.DiscoverProgress
	visionSvc := app.NewService(app.ServiceConfig{
		Store:            store,
		ThumbBaseDir:     filepath.Join(root, "thumbs"),
		OllamaHTTPClient: visionClient,
		Embedder:         stub,
		ModelManager:     stub,
		ClusterLabeler:   stub,
		Emitter: func(event string, data any) {
			if event == "discover:progress" {
				if p, ok := data.(classifier.DiscoverProgress); ok {
					discoverEvents = append(discoverEvents, p)
				}
			}
		},
	})
	if st := visionSvc.DetectOllamaNaming(); !st.Available || st.Model != "qwen2.5vl:7b" {
		t.Fatalf("expected Available=true Model=qwen2.5vl:7b, got %+v", st)
	}

	ws, err := visionSvc.CreateWorkspace(app.CreateWorkspaceRequest{
		Name:            "AutoOllama",
		SourcePaths:     []string{src},
		DestinationPath: dst,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := visionSvc.ScanWorkspace(ws.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := visionSvc.EmbedWorkspace(ws.ID, "ViT-B-32", false); err != nil {
		t.Fatal(err)
	}

	preview, err := visionSvc.DiscoverCategories(ws.ID, app.AutoDiscoverRequest{Method: "kmeans", NClusters: 2})
	if err != nil {
		t.Fatalf("DiscoverCategories: %v", err)
	}
	if preview.NamingMode != "ollama" || preview.NamingModel != "qwen2.5vl:7b" {
		t.Fatalf("expected ollama naming mode with qwen2.5vl:7b, got mode=%q model=%q", preview.NamingMode, preview.NamingModel)
	}
	if len(preview.Clusters) != 1 || preview.Clusters[0].SuggestedName != "Coastal Landscapes" {
		t.Fatalf("expected auto-discovered VLM folder name Coastal Landscapes, got %+v", preview.Clusters)
	}
	if len(preview.Clusters[0].MediaItems) != 2 {
		t.Fatalf("expected all 2 MediaItems populated for scrollable cluster list, got %+v", preview.Clusters[0].MediaItems)
	}
	if len(discoverEvents) == 0 || discoverEvents[len(discoverEvents)-1].Phase != "done" {
		t.Fatalf("expected discover:progress events ending in done, got %+v", discoverEvents)
	}
}

func TestRenameFolderUpdatesPathsAndBlocksInvalidRenames(t *testing.T) {
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	root := t.TempDir()
	src := filepath.Join(root, "src")
	dst := filepath.Join(root, "dst")
	if err := os.MkdirAll(src, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"one.png", "two.png"} {
		f, err := os.Create(filepath.Join(src, name))
		if err != nil {
			t.Fatal(err)
		}
		im := image.NewRGBA(image.Rect(0, 0, 8, 8))
		_ = png.Encode(f, im)
		_ = f.Close()
	}

	svc := app.NewService(app.ServiceConfig{
		Store:        store,
		ThumbBaseDir: filepath.Join(root, "thumbs"),
	})
	ws, err := svc.CreateWorkspace(app.CreateWorkspaceRequest{
		Name:            "RenameFolders",
		SourcePaths:     []string{src},
		DestinationPath: dst,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ScanWorkspace(ws.ID); err != nil {
		t.Fatal(err)
	}

	parent, err := svc.CreateFolder(ws.ID, "", "Trips", "vacation photos")
	if err != nil {
		t.Fatalf("CreateFolder parent: %v", err)
	}
	child, err := svc.CreateFolder(ws.ID, parent.ID, "Beaches", "")
	if err != nil {
		t.Fatalf("CreateFolder child: %v", err)
	}
	other, err := svc.CreateFolder(ws.ID, "", "Family", "")
	if err != nil {
		t.Fatalf("CreateFolder sibling: %v", err)
	}

	view, err := svc.GetWorkspaceView(ws.ID)
	if err != nil {
		t.Fatal(err)
	}
	var revID string
	for _, f := range view.Folders {
		if f.IsSystem && f.Name == "Review" {
			revID = f.ID
			break
		}
	}
	if len(view.Items) != 2 {
		t.Fatalf("expected 2 scanned items, got %d", len(view.Items))
	}
	if _, err := svc.AssignManual(ws.ID, view.Items[0].MediaID, parent.ID, false, app.ClassifyRequest{MinConfidence: 0.2}); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.AssignManual(ws.ID, view.Items[1].MediaID, child.ID, false, app.ClassifyRequest{MinConfidence: 0.2}); err != nil {
		t.Fatal(err)
	}

	// Reject system folder renames, empty names, and sibling duplicates.
	if err := svc.RenameFolder(ws.ID, revID, "RenamedReview", ""); err == nil {
		t.Fatal("expected error renaming system folder")
	}
	if err := svc.RenameFolder(ws.ID, parent.ID, "   ", ""); err == nil {
		t.Fatal("expected error for empty folder name")
	}
	if err := svc.RenameFolder(ws.ID, parent.ID, other.Name, ""); err == nil {
		t.Fatal("expected error renaming to duplicate sibling folder name")
	}

	// Valid rename must update parent, descendant rel_paths, assignments, and dry-run plan targets.
	if err := svc.RenameFolder(ws.ID, parent.ID, "Travel", "trips and holidays"); err != nil {
		t.Fatalf("RenameFolder parent: %v", err)
	}

	updatedView, err := svc.GetWorkspaceView(ws.ID)
	if err != nil {
		t.Fatal(err)
	}
	byFolderID := map[string]app.FolderDTO{}
	for _, f := range updatedView.Folders {
		byFolderID[f.ID] = f
	}
	if byFolderID[parent.ID].Name != "Travel" || byFolderID[parent.ID].Description != "trips and holidays" {
		t.Fatalf("unexpected renamed parent folder: %+v", byFolderID[parent.ID])
	}
	if byFolderID[child.ID].RelPath != "Travel/Beaches" {
		t.Fatalf("expected descendant RelPath Travel/Beaches, got %q", byFolderID[child.ID].RelPath)
	}

	gotPaths := map[string]bool{}
	for _, it := range updatedView.Items {
		gotPaths[it.ProposedRelPath] = true
	}
	if !gotPaths["Travel/one.png"] && !gotPaths["Travel/two.png"] {
		t.Fatalf("expected item in Travel/, got %+v", gotPaths)
	}
	if !gotPaths["Travel/Beaches/two.png"] && !gotPaths["Travel/Beaches/one.png"] {
		t.Fatalf("expected item in Travel/Beaches/, got %+v", gotPaths)
	}

	plan, err := svc.PlanApply(ws.ID, "copy", false)
	if err != nil {
		t.Fatal(err)
	}
	if plan.ByFolder["Travel"].FileCount != 1 || plan.ByFolder["Travel/Beaches"].FileCount != 1 {
		t.Fatalf("expected DryRunPlan to reflect renamed folders, got %+v", plan.ByFolder)
	}

	// Assigning an item into system Review must keep IsLocked=false while real folder manual items stay locked.
	reviewView, err := svc.AssignManual(ws.ID, view.Items[0].MediaID, revID, false, app.ClassifyRequest{MinConfidence: 0.2})
	if err != nil {
		t.Fatal(err)
	}
	for _, it := range reviewView.Items {
		if it.MediaID == view.Items[0].MediaID {
			if it.Source != "review" || it.IsLocked {
				t.Fatalf("expected Review item unlocked (IsLocked=false), got %+v", it)
			}
		} else if it.Source != "manual" || !it.IsLocked {
			t.Fatalf("expected manual folder item locked (IsLocked=true), got %+v", it)
		}
	}
}

func TestServiceSearchSemanticAndFindSimilar(t *testing.T) {
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	srcDir := t.TempDir()
	dstDir := t.TempDir()
	for name, col := range map[string]color.RGBA{
		"sunset.png": {R: 250, G: 120, B: 40, A: 255},
		"beach.png":  {R: 40, G: 180, B: 240, A: 255},
	} {
		f, err := os.Create(filepath.Join(srcDir, name))
		if err != nil {
			t.Fatal(err)
		}
		im := image.NewRGBA(image.Rect(0, 0, 8, 8))
		for y := 0; y < 8; y++ {
			for x := 0; x < 8; x++ {
				im.SetRGBA(x, y, col)
			}
		}
		if err := png.Encode(f, im); err != nil {
			t.Fatal(err)
		}
		_ = f.Close()
	}

	svc := app.NewService(app.ServiceConfig{
		Store:        store,
		ThumbBaseDir: t.TempDir(),
		Embedder:     &stubAI{cached: true},
		ModelManager: &stubAI{cached: true},
	})

	ws, err := svc.CreateWorkspace(app.CreateWorkspaceRequest{
		Name:            "SearchSvc",
		SourcePaths:     []string{srcDir},
		DestinationPath: dstDir,
		AIModel:         "ViT-B-32",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ScanWorkspace(ws.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.EmbedWorkspace(ws.ID, "ViT-B-32", false); err != nil {
		t.Fatal(err)
	}

	view, err := svc.GetWorkspaceView(ws.ID)
	if err != nil {
		t.Fatal(err)
	}
	folder, err := svc.CreateFolder(ws.ID, "", "Landscapes", "outdoor views")
	if err != nil {
		t.Fatal(err)
	}
	if len(view.Items) != 2 {
		t.Fatalf("expected 2 items, got %d", len(view.Items))
	}
	if _, err := svc.AssignManual(ws.ID, view.Items[0].MediaID, folder.ID, false, app.ClassifyRequest{MinConfidence: 0.2}); err != nil {
		t.Fatal(err)
	}

	results, err := svc.SearchSemantic(ws.ID, "outdoor sunset", 10)
	if err != nil {
		t.Fatalf("SearchSemantic: %v", err)
	}
	if len(results.Results) != 2 || results.TotalMatches != 2 {
		t.Fatalf("expected 2 search results from stubAI matching vectors, got %+v", results)
	}
	var assignedMatched bool
	for _, r := range results.Results {
		if r.MediaID == view.Items[0].MediaID && r.FolderName == "Landscapes" && r.SimilarityPct == 100 {
			assignedMatched = true
		}
	}
	if !assignedMatched {
		t.Fatalf("expected Landscapes folder badge and 100%% match on item[0], got %+v", results)
	}

	similar, err := svc.FindSimilar(ws.ID, view.Items[0].MediaID, 10)
	if err != nil {
		t.Fatalf("FindSimilar: %v", err)
	}
	if len(similar) != 1 || similar[0].MediaID != view.Items[1].MediaID {
		t.Fatalf("expected FindSimilar to exclude anchor and return item[1], got %+v", similar)
	}

	suggestions, err := svc.GetSearchSuggestions(ws.ID)
	if err != nil {
		t.Fatalf("GetSearchSuggestions: %v", err)
	}
	if len(suggestions) < 3 || suggestions[0] != "Landscapes" {
		t.Fatalf("expected Landscapes first plus matched suggestions, got %v", suggestions)
	}
}

func TestServiceStagesRenamesWithoutDiskChangesThenAppliesAndUndoes(t *testing.T) {
	store, err := db.OpenMemory()
	if err != nil {
		t.Fatal(err)
	}
	defer store.Close()

	srcDir := t.TempDir()
	dstDir := t.TempDir()
	imgPath := filepath.Join(srcDir, "IMG_TEST.PNG")
	xmpPath := filepath.Join(srcDir, "IMG_TEST.xmp")
	f, err := os.Create(imgPath)
	if err != nil {
		t.Fatal(err)
	}
	im := image.NewRGBA(image.Rect(0, 0, 8, 8))
	if err := png.Encode(f, im); err != nil {
		t.Fatal(err)
	}
	_ = f.Close()
	if err := os.WriteFile(xmpPath, []byte("<xmp>meta</xmp>"), 0o644); err != nil {
		t.Fatal(err)
	}

	svc := app.NewService(app.ServiceConfig{
		Store:        store,
		ThumbBaseDir: t.TempDir(),
		Embedder:     &stubAI{cached: true},
		ModelManager: &stubAI{cached: true},
	})
	ws, err := svc.CreateWorkspace(app.CreateWorkspaceRequest{
		Name:            "SmartRenamerSvc",
		SourcePaths:     []string{srcDir},
		DestinationPath: dstDir,
		AIModel:         "ViT-B-32",
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := svc.ScanWorkspace(ws.ID); err != nil {
		t.Fatal(err)
	}
	if _, err := svc.EmbedWorkspace(ws.ID, "ViT-B-32", false); err != nil {
		t.Fatal(err)
	}

	req := fsops.RenamePatternRequest{
		Pattern: "{date}_{tag}_{seq}",
		Scope:   "all",
	}
	prev, err := svc.PreviewBatchRename(ws.ID, req)
	if err != nil {
		t.Fatalf("PreviewBatchRename: %v", err)
	}
	if prev.TotalFiles != 1 || prev.RenameCount != 1 || prev.Rows[0].ThumbURL == "" || prev.Rows[0].MediaURL == "" {
		t.Fatalf("unexpected rename preview: %+v", prev)
	}
	if prev.Rows[0].AITag == "" || prev.Rows[0].AITag == "Untagged" {
		t.Fatalf("expected resolved cached AI tag, got %+v", prev.Rows[0])
	}

	folder, err := svc.CreateFolder(ws.ID, "", "Events", "")
	if err != nil {
		t.Fatalf("CreateFolder: %v", err)
	}
	if _, err := svc.AssignManualBatch(ws.ID, []string{prev.Rows[0].MediaID}, folder.ID); err != nil {
		t.Fatalf("AssignManualBatch: %v", err)
	}

	staged, err := svc.StageBatchRename(ws.ID, req)
	if err != nil || staged != 1 {
		t.Fatalf("StageBatchRename: count=%d err=%v", staged, err)
	}
	if _, err := os.Stat(imgPath); err != nil {
		t.Fatalf("staging must leave the source image in place: %v", err)
	}
	if _, err := os.Stat(filepath.Join(srcDir, prev.Rows[0].NewName)); !os.IsNotExist(err) {
		t.Fatalf("staging must not create renamed source file, stat err=%v", err)
	}
	batches, err := svc.ListBatches(ws.ID)
	if err != nil || len(batches) != 0 {
		t.Fatalf("staging must not create an apply batch, batches=%+v err=%v", batches, err)
	}
	view, err := svc.GetWorkspaceView(ws.ID)
	if err != nil || len(view.Items) != 1 || view.Items[0].TargetFilename != prev.Rows[0].NewName {
		t.Fatalf("workspace view should expose the staged filename, view=%+v err=%v", view, err)
	}

	plan, err := svc.PlanApply(ws.ID, "move", false)
	if err != nil || plan.TotalFiles != 1 || plan.RenameCount != 1 || filepath.Base(plan.Operations[0].DstPath) != prev.Rows[0].NewName {
		t.Fatalf("expected unified apply plan to include staged target filename, plan=%+v err=%v", plan, err)
	}

	batchRes, err := svc.ExecuteApply(ws.ID, "move", false)
	if err != nil {
		t.Fatalf("ExecuteApply: %v", err)
	}
	if batchRes.Failed != 0 || batchRes.PrimarySucceeded != 1 || batchRes.SidecarSucceeded != 1 {
		t.Fatalf("expected one primary and one sidecar operation, got %+v", batchRes)
	}
	newImgPath := filepath.Join(dstDir, "Events", prev.Rows[0].NewName)
	newXMPPath := filepath.Join(dstDir, "Events", strings.TrimSuffix(prev.Rows[0].NewName, filepath.Ext(prev.Rows[0].NewName))+".xmp")
	if _, err := os.Stat(newImgPath); err != nil {
		t.Fatalf("Review & Apply should write renamed image to its assigned folder: %v", err)
	}
	if _, err := os.Stat(newXMPPath); err != nil {
		t.Fatalf("Review & Apply should move the companion sidecar with the renamed image: %v", err)
	}

	// Undo restores original source names and paths as a single unified batch.
	undoSum, err := svc.UndoBatch(ws.ID, batchRes.Batch.ID)
	if err != nil {
		t.Fatalf("UndoBatch: %v", err)
	}
	if undoSum.UndoneOps != 2 || undoSum.FailedOps != 0 {
		t.Fatalf("expected 2 undone ops, got %+v", undoSum)
	}
	if _, err := os.Stat(imgPath); err != nil {
		t.Fatalf("expected original image restored after undo: %v", err)
	}
	if _, err := os.Stat(xmpPath); err != nil {
		t.Fatalf("expected original xmp restored after undo: %v", err)
	}
	if _, err := os.Stat(newImgPath); !os.IsNotExist(err) {
		t.Fatalf("undo should remove renamed destination image, stat err=%v", err)
	}
	view, err = svc.GetWorkspaceView(ws.ID)
	if err != nil || len(view.Items) != 1 || view.Items[0].Filename != filepath.Base(imgPath) || view.Items[0].SourcePath != imgPath || view.Items[0].TargetFilename != prev.Rows[0].NewName {
		t.Fatalf("undo should restore original virtual path/name while retaining the staged rename, view=%+v err=%v", view, err)
	}
}
