package ai

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

// ClientConfig configures the HTTPClient used to talk to the local AI sidecar.
type ClientConfig struct {
	BaseURL        string
	BatchSize      int
	RequestTimeout time.Duration
	HTTPClient     *http.Client
}

// HTTPClient implements Embedder, ModelManager, and ClusterLabeler over localhost HTTP.
type HTTPClient struct {
	baseURL   string
	batchSize int
	client    *http.Client
}

// NewHTTPClient constructs an HTTPClient targeting cfg.BaseURL.
func NewHTTPClient(cfg ClientConfig) *HTTPClient {
	timeout := cfg.RequestTimeout
	if timeout <= 0 {
		timeout = 5 * time.Minute
	}
	hc := cfg.HTTPClient
	if hc == nil {
		hc = &http.Client{Timeout: timeout}
	}
	bs := cfg.BatchSize
	if bs <= 0 {
		bs = 32
	}
	return &HTTPClient{
		baseURL:   strings.TrimRight(cfg.BaseURL, "/"),
		batchSize: bs,
		client:    hc,
	}
}

// BaseURL returns the configured sidecar base URL.
func (c *HTTPClient) BaseURL() string {
	return c.baseURL
}

// Health queries GET /health to verify sidecar readiness and compute device.
func (c *HTTPClient) Health(ctx context.Context) (SidecarStatus, error) {
	var st SidecarStatus
	if err := c.doJSON(ctx, http.MethodGet, "/health", nil, &st); err != nil {
		return SidecarStatus{}, err
	}
	st.BaseURL = c.baseURL
	return st, nil
}

// ListModels fetches the public model catalog along with local cache/load flags.
func (c *HTTPClient) ListModels(ctx context.Context) ([]ModelSpec, error) {
	var resp struct {
		Models []ModelSpec `json:"models"`
	}
	if err := c.doJSON(ctx, http.MethodGet, "/models", nil, &resp); err != nil {
		return nil, err
	}
	return resp.Models, nil
}

// StartModelDownload kicks off a non-blocking background model download/load in
// the sidecar (202 Accepted), rejecting uncached models with ErrConsentRequired
// if allowDownload is false. Poll progress via DownloadStatus or Health.
func (c *HTTPClient) StartModelDownload(ctx context.Context, modelID string, allowDownload bool) error {
	return c.doJSON(ctx, http.MethodPost, "/models/download/start", map[string]any{
		"model_id":       modelID,
		"allow_download": allowDownload,
	}, nil)
}

// DownloadStatus returns the latest non-blocking model download/load progress.
func (c *HTTPClient) DownloadStatus(ctx context.Context) (ModelDownloadProgress, error) {
	var prog ModelDownloadProgress
	if err := c.doJSON(ctx, http.MethodGet, "/models/download/status", nil, &prog); err != nil {
		return ModelDownloadProgress{}, err
	}
	return prog, nil
}

// EnsureModel ensures modelID is loaded in the sidecar. If the model weights are
// not cached locally and allowDownload is false, it returns ErrConsentRequired
// without downloading anything. When allowDownload is true, it streams live
// download/load progress events to progressFn.
func (c *HTTPClient) EnsureModel(
	ctx context.Context,
	modelID string,
	allowDownload bool,
	progressFn func(ModelDownloadProgress),
) error {
	if progressFn != nil {
		progressFn(ModelDownloadProgress{
			Phase:   "checking",
			ModelID: modelID,
			Percent: 0,
			Message: fmt.Sprintf("Checking local cache for %s...", modelID),
		})
	}

	reqBody := map[string]any{
		"model_id":       modelID,
		"allow_download": allowDownload,
	}

	// Fast path: if already cached (or consent not given), /models/load handles it
	// synchronously and returns 409 model_not_cached when uncached & !allowDownload.
	if !allowDownload {
		var out map[string]any
		err := c.doJSON(ctx, http.MethodPost, "/models/load", reqBody, &out)
		if err != nil {
			return err
		}
		if progressFn != nil {
			progressFn(ModelDownloadProgress{
				Phase:   "ready",
				ModelID: modelID,
				Percent: 100,
				Message: fmt.Sprintf("%s loaded from local cache", modelID),
			})
		}
		return nil
	}

	// Streaming path when user consented to download/load.
	payload, err := json.Marshal(reqBody)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/models/download", bytes.NewReader(payload))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")

	streamClient := &http.Client{
		Transport: c.client.Transport,
	}
	resp, err := streamClient.Do(req)
	if err != nil {
		return fmt.Errorf("ai: download request failed: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		return parseSidecarHTTPError(resp)
	}

	scanner := bufio.NewScanner(resp.Body)
	scanner.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	var readySeen bool
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var ev ModelDownloadProgress
		if err := json.Unmarshal([]byte(line), &ev); err != nil {
			continue
		}
		if progressFn != nil {
			progressFn(ev)
		}
		if ev.Phase == "error" {
			return fmt.Errorf("ai: model download failed: %s", ev.Message)
		}
		if ev.Phase == "ready" {
			readySeen = true
		}
	}
	if err := scanner.Err(); err != nil {
		return fmt.Errorf("ai: read download stream: %w", err)
	}
	if !readySeen {
		return fmt.Errorf("ai: model stream ended before ready confirmation")
	}
	return nil
}

// EmbedImages embeds image file paths in configured BatchSize chunks.
func (c *HTTPClient) EmbedImages(ctx context.Context, paths []string) (EmbeddingBatchResult, error) {
	return c.EmbedImagesWithProgress(ctx, paths, nil)
}

// EmbedImagesWithProgress embeds image paths in configured BatchSize chunks and
// reports the number of paths completed after each successful request.
func (c *HTTPClient) EmbedImagesWithProgress(ctx context.Context, paths []string, progressFn func(processed, total int)) (EmbeddingBatchResult, error) {
	if len(paths) == 0 {
		return EmbeddingBatchResult{}, nil
	}

	result := EmbeddingBatchResult{
		Vectors: make([][]float32, len(paths)),
	}
	for start := 0; start < len(paths); start += c.batchSize {
		if err := ctx.Err(); err != nil {
			return result, err
		}
		end := start + c.batchSize
		if end > len(paths) {
			end = len(paths)
		}
		chunk := paths[start:end]

		var chunkRes EmbeddingBatchResult
		if err := c.doJSON(ctx, http.MethodPost, "/embed/images", map[string]any{"paths": chunk}, &chunkRes); err != nil {
			return result, err
		}
		if result.ModelID == "" {
			result.ModelID = chunkRes.ModelID
		}
		if result.Dim == 0 {
			result.Dim = chunkRes.Dim
		}
		for i := range chunkRes.Vectors {
			if start+i < len(result.Vectors) {
				result.Vectors[start+i] = chunkRes.Vectors[i]
			}
		}
		result.Failed = append(result.Failed, chunkRes.Failed...)
		if progressFn != nil {
			progressFn(end, len(paths))
		}
	}
	return result, nil
}

// EmbedTexts embeds folder names/descriptions or label vocabulary strings.
func (c *HTTPClient) EmbedTexts(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return nil, nil
	}
	var resp struct {
		Vectors [][]float32 `json:"vectors"`
	}
	if err := c.doJSON(ctx, http.MethodPost, "/embed/texts", map[string]any{"texts": texts}, &resp); err != nil {
		return nil, err
	}
	return resp.Vectors, nil
}

// Cluster invokes Mode C vector clustering in the sidecar.
func (c *HTTPClient) Cluster(ctx context.Context, req ClusterRequest) (ClusterResponse, error) {
	var resp ClusterResponse
	if err := c.doJSON(ctx, http.MethodPost, "/cluster", req, &resp); err != nil {
		return ClusterResponse{}, err
	}
	return resp, nil
}

// SuggestLabels invokes Mode C label matching (CLIP vocabulary and/or local VLM).
func (c *HTTPClient) SuggestLabels(ctx context.Context, req LabelRequest) ([]LabelSuggestion, error) {
	var resp struct {
		Suggestions []LabelSuggestion `json:"suggestions"`
	}
	if err := c.doJSON(ctx, http.MethodPost, "/label", req, &resp); err != nil {
		return nil, err
	}
	return resp.Suggestions, nil
}

func (c *HTTPClient) doJSON(ctx context.Context, method, path string, in any, out any) error {
	var body io.Reader
	if in != nil {
		raw, err := json.Marshal(in)
		if err != nil {
			return fmt.Errorf("ai: marshal request %s: %w", path, err)
		}
		body = bytes.NewReader(raw)
	}

	req, err := http.NewRequestWithContext(ctx, method, c.baseURL+path, body)
	if err != nil {
		return err
	}
	if in != nil {
		req.Header.Set("Content-Type", "application/json")
	}

	resp, err := c.client.Do(req)
	if err != nil {
		return fmt.Errorf("ai: request %s %s: %w", method, path, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode >= 400 {
		return parseSidecarHTTPError(resp)
	}
	if out == nil {
		return nil
	}
	if err := json.NewDecoder(resp.Body).Decode(out); err != nil {
		return fmt.Errorf("ai: decode response %s: %w", path, err)
	}
	return nil
}

func parseSidecarHTTPError(resp *http.Response) error {
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 32*1024))
	var envelope struct {
		Detail any `json:"detail"`
	}
	if json.Unmarshal(raw, &envelope) == nil {
		if m, ok := envelope.Detail.(map[string]any); ok {
			code, _ := m["code"].(string)
			msg, _ := m["message"].(string)
			switch code {
			case "model_not_cached":
				return fmt.Errorf("%w (%w): %s", ErrConsentRequired, ErrModelNotCached, msg)
			case "model_not_loaded":
				return fmt.Errorf("%w: %s", ErrModelNotLoaded, msg)
			case "missing_model_deps":
				return fmt.Errorf("%w: %s", ErrSidecarDepsMissing, msg)
			}
			if msg != "" {
				return fmt.Errorf("ai: sidecar HTTP %d (%s): %s", resp.StatusCode, code, msg)
			}
		}
	}
	return fmt.Errorf("ai: sidecar HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
}
