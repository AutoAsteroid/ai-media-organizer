package ai

import (
	"context"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

// EmbedProgress reports live media embedding progress for UI progress bars.
type EmbedProgress struct {
	Processed int    `json:"processed"`
	Total     int    `json:"total"`
	Current   string `json:"current"`
}

// EmbedOptions configures workspace media and folder text embedding runs.
type EmbedOptions struct {
	ModelID             string
	PersistBatchSize    int
	ImageBatchSize      int  // Maximum image paths sent in one sidecar request; defaults to 64.
	UseThumbnailsForAll bool // Prefer cached JPEG thumbnails over original files for faster I/O
	ProgressFn          func(EmbedProgress)
}

const defaultImageBatchSize = 64

// EmbedSummary summarizes a completed EmbedWorkspaceMedia run.
type EmbedSummary struct {
	EmbeddedCount int               `json:"embedded_count"`
	SkippedCached int               `json:"skipped_cached"`
	SkippedDocs   int               `json:"skipped_docs"`
	FailedCount   int               `json:"failed_count"`
	Errors        []ImageEmbedError `json:"errors,omitempty"`
}

// NormalizeL2 returns a unit-length copy of vec (or a zero slice if norm is 0).
func NormalizeL2(vec []float32) []float32 {
	if len(vec) == 0 {
		return nil
	}
	var sumSq float64
	for _, v := range vec {
		sumSq += float64(v) * float64(v)
	}
	out := make([]float32, len(vec))
	if sumSq <= 1e-24 {
		return out
	}
	inv := float32(1.0 / math.Sqrt(sumSq))
	for i, v := range vec {
		out[i] = v * inv
	}
	return out
}

// AverageVectors computes the element-wise mean of non-empty vectors and returns
// the L2-normalized result (used to combine 3 video keyframes or Mode B seeds).
func AverageVectors(vecs [][]float32) []float32 {
	var dim int
	for _, v := range vecs {
		if len(v) > 0 {
			dim = len(v)
			break
		}
	}
	if dim == 0 {
		return nil
	}
	acc := make([]float64, dim)
	var count int
	for _, v := range vecs {
		if len(v) != dim {
			continue
		}
		for i, val := range v {
			acc[i] += float64(val)
		}
		count++
	}
	if count == 0 {
		return nil
	}
	mean := make([]float32, dim)
	inv := 1.0 / float64(count)
	for i, s := range acc {
		mean[i] = float32(s * inv)
	}
	return NormalizeL2(mean)
}

// CosineSimilarity computes the cosine similarity between two equal-length vectors.
func CosineSimilarity(a, b []float32) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, na, nb float64
	for i := range a {
		fa := float64(a[i])
		fb := float64(b[i])
		dot += fa * fb
		na += fa * fa
		nb += fb * fb
	}
	denom := math.Sqrt(na) * math.Sqrt(nb)
	if denom <= 1e-24 {
		return 0
	}
	return dot / denom
}

// EmbedWorkspaceMedia embeds all active images, GIFs, and videos (via 3-keyframe
// averaging) in workspaceID that do not already have an embedding for opts.ModelID.
// Documents are skipped because v1 routes them strictly via deterministic rules.
func EmbedWorkspaceMedia(
	ctx context.Context,
	r *repo.Repo,
	embedder Embedder,
	workspaceID string,
	videoKeyframes map[string][]string,
	opts EmbedOptions,
) (EmbedSummary, error) {
	if opts.PersistBatchSize <= 0 {
		opts.PersistBatchSize = 200
	}

	items, err := r.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID: workspaceID,
		Status:      db.MediaStatusActive,
	})
	if err != nil {
		return EmbedSummary{}, fmt.Errorf("ai: list active media: %w", err)
	}

	existing, err := r.ListWorkspaceEmbeddings(ctx, workspaceID)
	if err != nil {
		return EmbedSummary{}, fmt.Errorf("ai: list existing embeddings: %w", err)
	}
	cachedByMediaID := make(map[string]string, len(existing))
	for _, e := range existing {
		cachedByMediaID[e.MediaID] = e.ModelName
	}

	type pendingVideo struct {
		item      db.MediaItem
		frameIdxs []int
	}

	var (
		summary     EmbedSummary
		imagePaths  []string
		singleItems []struct {
			item    db.MediaItem
			pathIdx int
		}
		pendingVideos []pendingVideo
	)

	for _, it := range items {
		if it.IsDestinationExisting {
			// Destination read-only index items are only used for dedup/existing tree seeding.
			continue
		}
		if it.MediaType == db.MediaTypeDocument || it.MediaType == db.MediaTypeOther {
			summary.SkippedDocs++
			continue
		}
		if opts.ModelID != "" && cachedByMediaID[it.ID] == opts.ModelID {
			summary.SkippedCached++
			continue
		}

		switch it.MediaType {
		case db.MediaTypeImage, db.MediaTypeGIF:
			p := selectImageEmbedPath(it, opts.UseThumbnailsForAll)
			if p == "" {
				continue
			}
			idx := len(imagePaths)
			imagePaths = append(imagePaths, p)
			singleItems = append(singleItems, struct {
				item    db.MediaItem
				pathIdx int
			}{item: it, pathIdx: idx})
		case db.MediaTypeVideo:
			kfs := videoKeyframes[it.ID]
			if len(kfs) == 0 && it.ThumbPath != "" {
				kfs = []string{it.ThumbPath}
			}
			if len(kfs) == 0 {
				continue
			}
			var idxs []int
			for _, kf := range kfs {
				idxs = append(idxs, len(imagePaths))
				imagePaths = append(imagePaths, kf)
			}
			pendingVideos = append(pendingVideos, pendingVideo{item: it, frameIdxs: idxs})
		}
	}

	if len(imagePaths) == 0 {
		return summary, nil
	}

	totalMedia := len(singleItems) + len(pendingVideos)
	if opts.ProgressFn != nil {
		opts.ProgressFn(EmbedProgress{Processed: 0, Total: totalMedia, Current: "Embedding media..."})
	}

	imageBatchSize := opts.ImageBatchSize
	if imageBatchSize <= 0 {
		imageBatchSize = defaultImageBatchSize
	}
	// Map the flat image-path stream back to media items, allowing a video's
	// keyframes to span batches without retaining the whole embedding response.
	singleByPath := make([]int, len(imagePaths))
	for i := range singleByPath {
		singleByPath[i] = -1
	}
	videoByPath := make([]int, len(imagePaths))
	for i := range videoByPath {
		videoByPath[i] = -1
	}
	videoLastPath := make([]int, len(pendingVideos))
	videosEndingAtPath := make(map[int][]int, len(pendingVideos))
	for i := range pendingVideos {
		videoLastPath[i] = -1
	}
	for i, si := range singleItems {
		singleByPath[si.pathIdx] = i
	}
	for i, pv := range pendingVideos {
		for _, pathIdx := range pv.frameIdxs {
			videoByPath[pathIdx] = i
			if pathIdx > videoLastPath[i] {
				videoLastPath[i] = pathIdx
			}
		}
		if videoLastPath[i] >= 0 {
			videosEndingAtPath[videoLastPath[i]] = append(videosEndingAtPath[videoLastPath[i]], i)
		}
	}
	videoSums := make([][]float32, len(pendingVideos))
	videoCounts := make([]int, len(pendingVideos))
	modelName := opts.ModelID
	completedMedia := 0
	progressEmbedder, supportsProgress := embedder.(interface {
		EmbedImagesWithProgress(context.Context, []string, func(processed, total int)) (EmbeddingBatchResult, error)
	})
	for start := 0; start < len(imagePaths); start += imageBatchSize {
		if err := ctx.Err(); err != nil {
			return summary, err
		}
		end := start + imageBatchSize
		if end > len(imagePaths) {
			end = len(imagePaths)
		}
		var batchRes EmbeddingBatchResult
		if supportsProgress {
			batchRes, err = progressEmbedder.EmbedImagesWithProgress(ctx, imagePaths[start:end], func(processed, total int) {
				if opts.ProgressFn == nil || len(imagePaths) == 0 {
					return
				}
				pathDone := start + processed
				mediaDone := pathDone * totalMedia / len(imagePaths)
				if mediaDone >= totalMedia {
					mediaDone = totalMedia - 1
				}
				opts.ProgressFn(EmbedProgress{Processed: mediaDone, Total: totalMedia, Current: "Embedding media..."})
			})
		} else {
			batchRes, err = embedder.EmbedImages(ctx, imagePaths[start:end])
		}
		if err != nil {
			return summary, err
		}
		summary.Errors = append(summary.Errors, batchRes.Failed...)
		summary.FailedCount += len(batchRes.Failed)
		if modelName == "" {
			modelName = batchRes.ModelID
		}
		now := time.Now().UTC()
		toPersist := make([]db.MediaEmbedding, 0, end-start)
		for globalIdx := start; globalIdx < end; globalIdx++ {
			localIdx := globalIdx - start
			if si := singleByPath[globalIdx]; si >= 0 {
				completedMedia++
				if localIdx < len(batchRes.Vectors) && len(batchRes.Vectors[localIdx]) > 0 {
					normed := NormalizeL2(batchRes.Vectors[localIdx])
					toPersist = append(toPersist, db.MediaEmbedding{MediaID: singleItems[si].item.ID, ModelName: modelName, Dim: len(normed), Vector: normed, CreatedAt: now})
				}
				continue
			}
			if vi := videoByPath[globalIdx]; vi >= 0 {
				if localIdx >= len(batchRes.Vectors) || len(batchRes.Vectors[localIdx]) == 0 {
					continue
				}
				vec := batchRes.Vectors[localIdx]
				if len(videoSums[vi]) == 0 {
					videoSums[vi] = make([]float32, len(vec))
				}
				if len(videoSums[vi]) == len(vec) {
					for j, v := range vec {
						videoSums[vi][j] += v
					}
					videoCounts[vi]++
				}
			}
		}
		for lastIdx := start; lastIdx < end; lastIdx++ {
			for _, vi := range videosEndingAtPath[lastIdx] {
				if videoCounts[vi] > 0 {
					mean := videoSums[vi]
					for j := range mean {
						mean[j] /= float32(videoCounts[vi])
					}
					avg := NormalizeL2(mean)
					toPersist = append(toPersist, db.MediaEmbedding{MediaID: pendingVideos[vi].item.ID, ModelName: modelName, Dim: len(avg), Vector: avg, CreatedAt: now})
				}
				completedMedia++
				videoSums[vi] = nil
			}
		}
		for persistStart := 0; persistStart < len(toPersist); persistStart += opts.PersistBatchSize {
			persistEnd := persistStart + opts.PersistBatchSize
			if persistEnd > len(toPersist) {
				persistEnd = len(toPersist)
			}
			if err := r.UpsertMediaEmbeddings(ctx, toPersist[persistStart:persistEnd]); err != nil {
				return summary, fmt.Errorf("ai: persist embeddings: %w", err)
			}
		}
		summary.EmbeddedCount += len(toPersist)
		if opts.ProgressFn != nil {
			done := completedMedia
			if done > totalMedia {
				done = totalMedia
			}
			opts.ProgressFn(EmbedProgress{Processed: done, Total: totalMedia, Current: "Embedding media..."})
		}
	}
	if opts.ProgressFn != nil {
		opts.ProgressFn(EmbedProgress{Processed: totalMedia, Total: totalMedia, Current: "Done"})
	}
	return summary, nil
}

// EmbedFolderTexts computes and persists Mode A text vectors for all non-system
// folders in workspaceID whose text vector is missing or stale for modelID.
func EmbedFolderTexts(
	ctx context.Context,
	r *repo.Repo,
	embedder Embedder,
	workspaceID, modelID string,
	force bool,
) (int, error) {
	folders, err := r.ListFolders(ctx, workspaceID)
	if err != nil {
		return 0, fmt.Errorf("ai: list folders: %w", err)
	}

	var pending []db.Folder
	var prompts []string
	for _, f := range folders {
		if f.IsSystem {
			continue
		}
		if !force && len(f.TextVector) > 0 && (modelID == "" || f.TextVectorModel == modelID) {
			continue
		}
		prompt := strings.TrimSpace(f.Name)
		if desc := strings.TrimSpace(f.Description); desc != "" {
			prompt = fmt.Sprintf("%s: %s", prompt, desc)
		}
		pending = append(pending, f)
		prompts = append(prompts, prompt)
	}
	if len(pending) == 0 {
		return 0, nil
	}

	vecs, err := embedder.EmbedTexts(ctx, prompts)
	if err != nil {
		return 0, fmt.Errorf("ai: embed folder texts: %w", err)
	}
	if len(vecs) != len(pending) {
		return 0, fmt.Errorf("ai: expected %d folder text vectors, got %d", len(pending), len(vecs))
	}

	for i, f := range pending {
		normed := NormalizeL2(vecs[i])
		// Preserve existing Mode B image_centroid and seed_count.
		if err := r.UpdateFolderVectors(ctx, f.ID, normed, modelID, f.ImageCentroid, f.SeedCount); err != nil {
			return i, fmt.Errorf("ai: update folder %q text vector: %w", f.Name, err)
		}
	}
	return len(pending), nil
}

func selectImageEmbedPath(it db.MediaItem, useThumbs bool) string {
	if useThumbs && it.ThumbPath != "" {
		return it.ThumbPath
	}
	// GIFs and specialized camera RAW/HEIC formats use the decoded JPEG thumbnail
	// so the Python PIL sidecar does not need extra system codecs.
	switch strings.ToLower(it.Extension) {
	case ".gif", ".heic", ".heif", ".raw", ".cr2", ".nef", ".arw", ".dng":
		if it.ThumbPath != "" {
			return it.ThumbPath
		}
	}
	if it.SourcePath != "" {
		return it.SourcePath
	}
	return it.ThumbPath
}
