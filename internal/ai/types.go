// Package ai defines the Embedder, ModelManager, and ClusterLabeler interfaces,
// manages the local Python FastAPI sidecar process, and orchestrates media
// and folder text embedding persistence.
package ai

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
)

var (
	// ErrConsentRequired is returned when a public AI model is not yet cached locally
	// and the caller has not provided explicit user download consent.
	ErrConsentRequired = errors.New("ai: user consent required to download model weights")

	// ErrModelNotCached indicates a model is not present in the local cache directory.
	ErrModelNotCached = errors.New("ai: model weights not cached locally")

	// ErrModelNotLoaded indicates an embedding call was attempted before any model was loaded.
	ErrModelNotLoaded = errors.New("ai: no model loaded in sidecar")

	// ErrSidecarDepsMissing indicates Python or sidecar dependencies are not installed.
	ErrSidecarDepsMissing = errors.New("ai: python sidecar dependencies not installed")
)

// SidecarStatus reports live health and compute device info from the AI backend.
type SidecarStatus struct {
	Status         string                 `json:"status"`
	Device         string                 `json:"device"` // "cuda", "mps", or "cpu"
	LoadedModel    string                 `json:"loaded_model"`
	Dim            int                    `json:"dim"`
	CacheDir       string                 `json:"cache_dir"`
	BaseURL        string                 `json:"base_url,omitempty"`
	CUDAWarning    string                 `json:"cuda_warning,omitempty"`
	ActiveDownload *ModelDownloadProgress `json:"active_download,omitempty"`
}

// ModelSpec describes a curated or custom multimodal CLIP/SigLIP model.
// Weights are never bundled in the binary; they are downloaded on user consent.
type ModelSpec struct {
	ID           string `json:"id"`
	DisplayName  string `json:"display_name"`
	Arch         string `json:"arch"`
	Pretrained   string `json:"pretrained"`
	ApproxSizeMB int    `json:"approx_size_mb"`
	Description  string `json:"description"`
	Recommended  bool   `json:"recommended"`
	Cached       bool   `json:"cached"`
	Loaded       bool   `json:"loaded"`
}

// CatalogModels returns the built-in list of supported public multimodal models
// for startup selection UIs before or after the sidecar starts.
func CatalogModels() []ModelSpec {
	return []ModelSpec{
		{
			ID:           "ViT-B-32",
			DisplayName:  "CLIP ViT-B/32 (Fast & Light)",
			Arch:         "ViT-B-32",
			Pretrained:   "laion2b_s34b_b79k",
			ApproxSizeMB: 350,
			Description:  "Fastest startup and low memory usage; great default for 10k-50k libraries.",
			Recommended:  true,
		},
		{
			ID:           "ViT-B-16",
			DisplayName:  "CLIP ViT-B/16 (Balanced)",
			Arch:         "ViT-B-16",
			Pretrained:   "laion2b_s34b_b88k",
			ApproxSizeMB: 590,
			Description:  "Higher spatial detail than ViT-B/32 at moderate compute cost.",
		},
		{
			ID:           "ViT-B-16-SigLIP",
			DisplayName:  "SigLIP ViT-B/16 (High Zero-Shot Accuracy)",
			Arch:         "ViT-B-16-SigLIP",
			Pretrained:   "webli",
			ApproxSizeMB: 820,
			Description:  "Strong zero-shot text-to-image category matching for your folders.",
		},
		{
			ID:           "ViT-L-14",
			DisplayName:  "CLIP ViT-L/14 (Best Quality, Heavy)",
			Arch:         "ViT-L-14",
			Pretrained:   "laion2b_s32b_b82k",
			ApproxSizeMB: 1710,
			Description:  "Highest semantic precision; recommended with CUDA or Apple Silicon GPU.",
		},
	}
}

var catalogHFRepos = map[string]string{
	"ViT-B-32":        "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
	"ViT-B-16":        "laion/CLIP-ViT-B-16-laion2B-s34B-b88K",
	"ViT-B-16-SigLIP": "timm/ViT-B-16-SigLIP",
	"ViT-L-14":        "laion/CLIP-ViT-L-14-laion2B-s32B-b82K",
}

// CatalogModelsWithCache returns CatalogModels() with Cached populated directly
// from local HuggingFace cache directories so startup UI renders cached badges
// immediately before the Python sidecar finishes booting.
func CatalogModelsWithCache(modelCacheDir string) []ModelSpec {
	models := CatalogModels()
	searchDirs := hfSearchDirs(modelCacheDir)
	for i := range models {
		repoID, ok := catalogHFRepos[models[i].ID]
		if ok && isHFModelCached(repoID, searchDirs) {
			models[i].Cached = true
		}
	}
	return models
}

func hfSearchDirs(modelCacheDir string) []string {
	var dirs []string
	add := func(d string) {
		if strings.TrimSpace(d) != "" {
			dirs = append(dirs, filepath.Clean(d))
		}
	}
	if modelCacheDir != "" {
		add(filepath.Join(modelCacheDir, "hub"))
		add(modelCacheDir)
		return dirs
	}
	if v := os.Getenv("HF_HUB_CACHE"); v != "" {
		add(v)
	}
	if v := os.Getenv("HF_HOME"); v != "" {
		add(filepath.Join(v, "hub"))
		add(v)
	}
	if len(dirs) == 0 {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			add(filepath.Join(home, ".cache", "huggingface", "hub"))
		}
	}
	return dirs
}

func isHFModelCached(repoID string, searchDirs []string) bool {
	repoFolder := "models--" + strings.ReplaceAll(strings.TrimSuffix(repoID, "/"), "/", "--")
	weightNames := []string{
		"open_clip_pytorch_model.bin",
		"open_clip_model.safetensors",
		"pytorch_model.bin",
		"model.safetensors",
	}
	for _, root := range searchDirs {
		snapsDir := filepath.Join(root, repoFolder, "snapshots")
		entries, err := os.ReadDir(snapsDir)
		if err != nil {
			continue
		}
		for _, e := range entries {
			if !e.IsDir() {
				continue
			}
			for _, wName := range weightNames {
				info, err := os.Stat(filepath.Join(snapsDir, e.Name(), wName))
				if err == nil && !info.IsDir() && info.Size() > 0 {
					return true
				}
			}
		}
	}
	return false
}

// ModelDownloadProgress reports real-time progress while bootstrapping, downloading,
// or loading a selected model so the UI can display a natural progress bar.
type ModelDownloadProgress struct {
	Phase           string  `json:"phase"` // "checking", "bootstrapping", "downloading", "loading", "ready", "cancelled", "error"
	ModelID         string  `json:"model_id"`
	DownloadedBytes int64   `json:"downloaded_bytes"`
	TotalBytes      int64   `json:"total_bytes"`
	Percent         float64 `json:"percent"`
	SpeedMBps       float64 `json:"speed_mbps,omitempty"`
	Message         string  `json:"message"`
}

// ImageEmbedError records a single image path that failed decoding/embedding.
type ImageEmbedError struct {
	Path  string `json:"path"`
	Error string `json:"error"`
}

// EmbeddingBatchResult holds L2-normalized vectors aligned by index with input paths.
// Failed items have nil entries in Vectors and corresponding entries in Failed.
type EmbeddingBatchResult struct {
	ModelID string            `json:"model_id"`
	Dim     int               `json:"dim"`
	Vectors [][]float32       `json:"vectors"`
	Failed  []ImageEmbedError `json:"failed,omitempty"`
}

// ClusterRequest configures Mode C vector clustering in the AI sidecar.
type ClusterRequest struct {
	Vectors        [][]float32 `json:"vectors"`
	Method         string      `json:"method"` // "kmeans" or "hdbscan"
	NClusters      int         `json:"n_clusters"`
	MinClusterSize int         `json:"min_cluster_size"`
}

// ClusterResponse returns cluster assignments, unit centroids, and representative sample indices.
type ClusterResponse struct {
	Labels                []int                `json:"labels"`
	Centroids             map[string][]float32 `json:"centroids"`
	RepresentativeIndices map[string][]int     `json:"representative_indices"`
}

// LabelRequest requests folder name suggestions for a Mode C cluster centroid.
type LabelRequest struct {
	Centroid          []float32 `json:"centroid"`
	Vocabulary        []string  `json:"vocabulary,omitempty"`
	SampleImagePaths  []string  `json:"sample_image_paths,omitempty"`
	VLMEnabled        bool      `json:"vlm_enabled"`
	VLMEndpoint       string    `json:"vlm_endpoint,omitempty"`
	VLMModel          string    `json:"vlm_model,omitempty"`
}

// LabelSuggestion represents one candidate folder name ranked by similarity or VLM output.
type LabelSuggestion struct {
	Label  string  `json:"label"`
	Score  float64 `json:"score"`
	Source string  `json:"source"` // "clip_vocab" or "vlm"
}

// Embedder is the provider-agnostic interface used by the Go backend to generate
// joint image+text embeddings.
type Embedder interface {
	Health(ctx context.Context) (SidecarStatus, error)
	EmbedImages(ctx context.Context, paths []string) (EmbeddingBatchResult, error)
	EmbedTexts(ctx context.Context, texts []string) ([][]float32, error)
}

// ModelManager handles model catalog inspection and consent-gated model loading.
type ModelManager interface {
	ListModels(ctx context.Context) ([]ModelSpec, error)
	StartModelDownload(ctx context.Context, modelID string, allowDownload bool) error
	DownloadStatus(ctx context.Context) (ModelDownloadProgress, error)
	EnsureModel(ctx context.Context, modelID string, allowDownload bool, progressFn func(ModelDownloadProgress)) error
}

// ClusterLabeler exposes Mode C clustering and category name suggestion endpoints.
type ClusterLabeler interface {
	Cluster(ctx context.Context, req ClusterRequest) (ClusterResponse, error)
	SuggestLabels(ctx context.Context, req LabelRequest) ([]LabelSuggestion, error)
}
