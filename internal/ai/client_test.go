package ai_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
)

// handlerRoundTripper adapts an http.Handler directly to http.RoundTripper so
// HTTP client tests (including NDJSON streaming) run without binding TCP sockets.
type handlerRoundTripper struct {
	handler http.Handler
}

func (rt handlerRoundTripper) RoundTrip(req *http.Request) (*http.Response, error) {
	rec := httptest.NewRecorder()
	rt.handler.ServeHTTP(rec, req)
	resp := rec.Result()
	return resp, nil
}

func TestHTTPClientConsentProgressAndBatching(t *testing.T) {
	var imageCalls atomic.Int32
	cached := false

	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"status":       "ok",
			"device":       "mps",
			"loaded_model": "ViT-B-32",
			"dim":          4,
			"active_download": map[string]any{
				"phase":   "idle",
				"percent": 0.0,
			},
		})
	})
	mux.HandleFunc("/models/download/status", func(w http.ResponseWriter, r *http.Request) {
		phase := "idle"
		pct := 0.0
		if cached {
			phase = "ready"
			pct = 100.0
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"phase":    phase,
			"model_id": "ViT-B-32",
			"percent":  pct,
		})
	})
	mux.HandleFunc("/models/download/start", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			AllowDownload bool `json:"allow_download"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if !cached && !req.AllowDownload {
			w.WriteHeader(http.StatusConflict)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"detail": map[string]any{"code": "model_not_cached", "message": "not cached"},
			})
			return
		}
		cached = true
		w.WriteHeader(http.StatusAccepted)
		_ = json.NewEncoder(w).Encode(map[string]any{"started": true})
	})
	mux.HandleFunc("/models", func(w http.ResponseWriter, r *http.Request) {
		models := ai.CatalogModels()
		models[0].Cached = cached
		_ = json.NewEncoder(w).Encode(map[string]any{"models": models})
	})
	mux.HandleFunc("/models/load", func(w http.ResponseWriter, r *http.Request) {
		if !cached {
			w.WriteHeader(http.StatusConflict)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"detail": map[string]any{
					"code":    "model_not_cached",
					"message": "not cached locally",
				},
			})
			return
		}
		_ = json.NewEncoder(w).Encode(map[string]any{"model_id": "ViT-B-32", "dim": 4})
	})
	mux.HandleFunc("/models/download", func(w http.ResponseWriter, r *http.Request) {
		cached = true
		w.Header().Set("Content-Type", "application/x-ndjson")
		_, _ = io.WriteString(w, `{"phase":"downloading","model_id":"ViT-B-32","percent":45.0,"message":"Downloading..."}`+"\n")
		_, _ = io.WriteString(w, `{"phase":"ready","model_id":"ViT-B-32","percent":100.0,"message":"Ready"}`+"\n")
	})
	mux.HandleFunc("/embed/images", func(w http.ResponseWriter, r *http.Request) {
		imageCalls.Add(1)
		var req struct {
			Paths []string `json:"paths"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		vecs := make([][]float32, len(req.Paths))
		for i := range req.Paths {
			vecs[i] = []float32{1, 0, 0, 0}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model_id": "ViT-B-32",
			"dim":      4,
			"vectors":  vecs,
			"failed":   []any{},
		})
	})
	mux.HandleFunc("/embed/texts", func(w http.ResponseWriter, r *http.Request) {
		_ = json.NewEncoder(w).Encode(map[string]any{
			"model_id": "ViT-B-32",
			"dim":      4,
			"vectors":  [][]float32{{0, 1, 0, 0}},
		})
	})

	client := ai.NewHTTPClient(ai.ClientConfig{
		BaseURL:    "http://sidecar.local",
		BatchSize:  2, // force 5 paths -> 3 batches
		HTTPClient: &http.Client{Transport: handlerRoundTripper{handler: mux}},
	})
	ctx := context.Background()

	st, err := client.Health(ctx)
	if err != nil || st.Device != "mps" {
		t.Fatalf("Health mismatch: %+v err=%v", st, err)
	}

	// Without user consent, both EnsureModel and StartModelDownload reject uncached model.
	err = client.EnsureModel(ctx, "ViT-B-32", false, nil)
	if !errors.Is(err, ai.ErrConsentRequired) || !errors.Is(err, ai.ErrModelNotCached) {
		t.Fatalf("expected ErrConsentRequired & ErrModelNotCached, got %v", err)
	}
	if err := client.StartModelDownload(ctx, "ViT-B-32", false); !errors.Is(err, ai.ErrConsentRequired) {
		t.Fatalf("expected StartModelDownload ErrConsentRequired, got %v", err)
	}

	// Non-blocking start + status poll works cleanly.
	if err := client.StartModelDownload(ctx, "ViT-B-32", true); err != nil {
		t.Fatalf("StartModelDownload with consent: %v", err)
	}
	prog, err := client.DownloadStatus(ctx)
	if err != nil || prog.Phase != "ready" || prog.Percent != 100.0 {
		t.Fatalf("DownloadStatus mismatch: %+v err=%v", prog, err)
	}

	// With consent, EnsureModel streams download progress events to the callback.
	var phases []string
	err = client.EnsureModel(ctx, "ViT-B-32", true, func(p ai.ModelDownloadProgress) {
		phases = append(phases, p.Phase)
	})
	if err != nil {
		t.Fatalf("EnsureModel with consent: %v", err)
	}
	if len(phases) < 3 || phases[len(phases)-1] != "ready" {
		t.Fatalf("expected checking -> downloading -> ready phases, got %v", phases)
	}

	// Now cached: EnsureModel with allowDownload=false succeeds immediately.
	if err := client.EnsureModel(ctx, "ViT-B-32", false, nil); err != nil {
		t.Fatalf("EnsureModel cached: %v", err)
	}

	// Batching check: 5 paths with BatchSize=2 => 3 HTTP calls.
	var embedProgress [][2]int
	res, err := client.EmbedImagesWithProgress(ctx, []string{"1.jpg", "2.jpg", "3.jpg", "4.jpg", "5.jpg"}, func(processed, total int) {
		embedProgress = append(embedProgress, [2]int{processed, total})
	})
	if err != nil {
		t.Fatalf("EmbedImages: %v", err)
	}
	if len(res.Vectors) != 5 || imageCalls.Load() != 3 {
		t.Fatalf("expected 5 vectors across 3 batches, got %d vectors in %d calls", len(res.Vectors), imageCalls.Load())
	}
	wantProgress := [][2]int{{2, 5}, {4, 5}, {5, 5}}
	if len(embedProgress) != len(wantProgress) {
		t.Fatalf("expected progress after each batch, got %v", embedProgress)
	}
	for i := range wantProgress {
		if embedProgress[i] != wantProgress[i] {
			t.Fatalf("progress[%d] = %v, want %v", i, embedProgress[i], wantProgress[i])
		}
	}

	tvecs, err := client.EmbedTexts(ctx, []string{"Travel"})
	if err != nil || len(tvecs) != 1 {
		t.Fatalf("EmbedTexts: %+v err=%v", tvecs, err)
	}
}

func TestCatalogModelsWithCacheAndMissingDepsError(t *testing.T) {
	cacheDir := t.TempDir()
	// Populate ViT-B-32 and ViT-B-16-SigLIP inside HF hub snapshot structure.
	b32Snap := filepath.Join(cacheDir, "hub", "models--laion--CLIP-ViT-B-32-laion2B-s34B-b79K", "snapshots", "rev1")
	siglipSnap := filepath.Join(cacheDir, "hub", "models--timm--ViT-B-16-SigLIP", "snapshots", "rev1")
	for p, body := range map[string]string{
		filepath.Join(b32Snap, "open_clip_pytorch_model.bin"): "weights",
		filepath.Join(siglipSnap, "open_clip_model.safetensors"): "siglip-weights",
	} {
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(body), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	catalog := ai.CatalogModelsWithCache(cacheDir)
	byID := make(map[string]ai.ModelSpec, len(catalog))
	for _, m := range catalog {
		byID[m.ID] = m
	}
	if !byID["ViT-B-32"].Cached || !byID["ViT-B-16-SigLIP"].Cached {
		t.Fatalf("expected cached flags true for ViT-B-32 and ViT-B-16-SigLIP, got %+v", byID)
	}
	if byID["ViT-B-16"].Cached || byID["ViT-L-14"].Cached {
		t.Fatalf("expected uncached models false, got %+v", byID)
	}

	// Verify HTTP 424 missing_model_deps maps cleanly to ErrSidecarDepsMissing.
	mux := http.NewServeMux()
	mux.HandleFunc("/models/download", func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusFailedDependency)
		_ = json.NewEncoder(w).Encode(map[string]any{
			"detail": map[string]any{
				"code":    "missing_model_deps",
				"message": "SigLIP requires transformers, sentencepiece, and protobuf.",
			},
		})
	})
	client := ai.NewHTTPClient(ai.ClientConfig{
		BaseURL:    "http://sidecar.local",
		HTTPClient: &http.Client{Transport: handlerRoundTripper{handler: mux}},
	})
	err := client.EnsureModel(context.Background(), "ViT-B-16-SigLIP", true, nil)
	if !errors.Is(err, ai.ErrSidecarDepsMissing) {
		t.Fatalf("expected ErrSidecarDepsMissing, got %v", err)
	}
}
