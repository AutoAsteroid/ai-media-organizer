package classifier

import (
	"context"
	"fmt"
	"math"
	"slices"
	"sort"
	"strings"
	"sync"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

const (
	// DefaultSearchLimit caps returned matches when callers omit or pass <= 0.
	DefaultSearchLimit = 100
	// DefaultMinSearchScore hides low-relevance cosine similarity noise (< 18%).
	DefaultMinSearchScore = 0.18
	maxQueryVectorCache   = 128
)

// SearchCandidate bundles an embedded workspace media item with its current virtual folder metadata.
type SearchCandidate struct {
	Item            db.MediaItem
	Embedding       []float32
	ModelName       string
	FolderID        string
	FolderName      string
	FolderRelPath   string
	Source          string
	ProposedRelPath string
}

// SearchMatch represents one ranked result from text-to-image or image-to-image search.
type SearchMatch struct {
	Item            db.MediaItem `json:"item"`
	Score           float64      `json:"score"`
	SimilarityPct   int          `json:"similarity_pct"`
	FolderID        string       `json:"folder_id"`
	FolderName      string       `json:"folder_name"`
	FolderRelPath   string       `json:"folder_rel_path"`
	Source          string       `json:"source"`
	ProposedRelPath string       `json:"proposed_rel_path"`
}

// QueryVectorCache caches normalized query text embeddings in memory with RWMutex safety
// so repeated searches and Min Match % threshold adjustments avoid redundant sidecar calls.
type QueryVectorCache struct {
	mu      sync.RWMutex
	maxSize int
	entries map[string][]float32
	order   []string
}

// NewQueryVectorCache constructs a bounded, concurrency-safe query vector cache.
func NewQueryVectorCache(maxSize int) *QueryVectorCache {
	if maxSize <= 0 {
		maxSize = maxQueryVectorCache
	}
	return &QueryVectorCache{
		maxSize: maxSize,
		entries: make(map[string][]float32, maxSize),
		order:   make([]string, 0, maxSize),
	}
}

func queryCacheKey(modelID, query string) string {
	return strings.TrimSpace(modelID) + "\x00" + strings.TrimSpace(query)
}

// Get returns a defensive copy of a cached query vector if present.
func (c *QueryVectorCache) Get(modelID, query string) ([]float32, bool) {
	if c == nil {
		return nil, false
	}
	key := queryCacheKey(modelID, query)
	c.mu.RLock()
	vec, ok := c.entries[key]
	c.mu.RUnlock()
	if !ok {
		return nil, false
	}
	return slices.Clone(vec), true
}

// Set stores a defensive copy of vec under (modelID, query), evicting the oldest entry if full.
func (c *QueryVectorCache) Set(modelID, query string, vec []float32) {
	if c == nil || len(vec) == 0 {
		return
	}
	key := queryCacheKey(modelID, query)
	cp := slices.Clone(vec)

	c.mu.Lock()
	defer c.mu.Unlock()

	if _, exists := c.entries[key]; exists {
		c.entries[key] = cp
		return
	}
	for len(c.entries) >= c.maxSize && len(c.order) > 0 {
		oldest := c.order[0]
		c.order = c.order[1:]
		delete(c.entries, oldest)
	}
	c.entries[key] = cp
	c.order = append(c.order, key)
}

// Len returns the number of cached query vectors.
func (c *QueryVectorCache) Len() int {
	if c == nil {
		return 0
	}
	c.mu.RLock()
	n := len(c.entries)
	c.mu.RUnlock()
	return n
}

// RankSemanticMatches scores candidates against queryVec using cosine similarity,
// filters out scores below minScore and optional excludeMediaID, and sorts descending.
func RankSemanticMatches(
	queryVec []float32,
	targetModel string,
	candidates []SearchCandidate,
	limit int,
	minScore float64,
	excludeMediaID string,
) []SearchMatch {
	if len(queryVec) == 0 {
		return nil
	}
	if limit <= 0 {
		limit = DefaultSearchLimit
	}
	if minScore < 0 {
		minScore = 0
	}

	normQuery := ai.NormalizeL2(queryVec)
	matches := make([]SearchMatch, 0, len(candidates))
	for _, c := range candidates {
		if excludeMediaID != "" && c.Item.ID == excludeMediaID {
			continue
		}
		if len(c.Embedding) != len(normQuery) {
			continue
		}
		if targetModel != "" && c.ModelName != "" && c.ModelName != targetModel {
			continue
		}
		score := ai.CosineSimilarity(normQuery, c.Embedding)
		if math.IsNaN(score) || math.IsInf(score, 0) || score < minScore {
			continue
		}
		pct := int(math.Round(score * 100))
		if pct < 0 {
			pct = 0
		} else if pct > 100 {
			pct = 100
		}
		matches = append(matches, SearchMatch{
			Item:            c.Item,
			Score:           score,
			SimilarityPct:   pct,
			FolderID:        c.FolderID,
			FolderName:      c.FolderName,
			FolderRelPath:   c.FolderRelPath,
			Source:          c.Source,
			ProposedRelPath: c.ProposedRelPath,
		})
	}

	sort.Slice(matches, func(i, j int) bool {
		if matches[i].Score != matches[j].Score {
			return matches[i].Score > matches[j].Score
		}
		if matches[i].Item.Filename != matches[j].Item.Filename {
			return matches[i].Item.Filename < matches[j].Item.Filename
		}
		return matches[i].Item.ID < matches[j].Item.ID
	})

	if len(matches) > limit {
		matches = matches[:limit]
	}
	return matches
}

// LoadSearchCandidates loads active source items that have stored embeddings along with their
// current virtual folder assignments for fast in-memory semantic ranking.
func LoadSearchCandidates(ctx context.Context, r *repo.Repo, workspaceID string) ([]SearchCandidate, error) {
	isDest := false
	items, err := r.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID:           workspaceID,
		Status:                db.MediaStatusActive,
		IsDestinationExisting: &isDest,
	})
	if err != nil {
		return nil, fmt.Errorf("classifier: list searchable media: %w", err)
	}
	embs, err := r.ListWorkspaceEmbeddings(ctx, workspaceID)
	if err != nil {
		return nil, fmt.Errorf("classifier: list searchable embeddings: %w", err)
	}
	embByID := make(map[string]db.MediaEmbedding, len(embs))
	for _, e := range embs {
		embByID[e.MediaID] = e
	}

	folders, err := r.ListFolders(ctx, workspaceID)
	if err != nil {
		return nil, fmt.Errorf("classifier: list search folders: %w", err)
	}
	folderByID := make(map[string]db.Folder, len(folders))
	for _, f := range folders {
		folderByID[f.ID] = f
	}
	folderRelPaths := BuildFolderPaths(folders)

	assigns, err := r.ListAssignments(ctx, db.AssignmentFilter{WorkspaceID: workspaceID})
	if err != nil {
		return nil, fmt.Errorf("classifier: list search assignments: %w", err)
	}
	assignByMedia := make(map[string]db.Assignment, len(assigns))
	for _, a := range assigns {
		assignByMedia[a.MediaID] = a
	}

	candidates := make([]SearchCandidate, 0, len(embs))
	for _, it := range items {
		e, ok := embByID[it.ID]
		if !ok || len(e.Vector) == 0 {
			continue
		}
		var folderID, folderName, folderRel, source, proposed string
		if a, hasAssign := assignByMedia[it.ID]; hasAssign {
			source = string(a.Source)
			proposed = a.ProposedRelPath
			if a.FolderID != nil && *a.FolderID != "" {
				folderID = *a.FolderID
				if f, hasFolder := folderByID[folderID]; hasFolder {
					folderName = f.Name
					folderRel = folderRelPaths[folderID]
				}
			}
		}
		if folderName == "" {
			folderName = "Unassigned"
		}
		candidates = append(candidates, SearchCandidate{
			Item:            it,
			Embedding:       e.Vector,
			ModelName:       e.ModelName,
			FolderID:        folderID,
			FolderName:      folderName,
			FolderRelPath:   folderRel,
			Source:          source,
			ProposedRelPath: proposed,
		})
	}
	return candidates, nil
}

// SearchWorkspaceByText encodes query via emb (using cache first) and returns matching workspace items.
func SearchWorkspaceByText(
	ctx context.Context,
	r *repo.Repo,
	emb ai.Embedder,
	cache *QueryVectorCache,
	workspaceID, modelID, query string,
	limit int,
	minScore float64,
) ([]SearchMatch, error) {
	trimmed := strings.TrimSpace(query)
	if trimmed == "" {
		return nil, nil
	}
	if emb == nil {
		return nil, fmt.Errorf("classifier: text embedder unavailable")
	}

	qVec, ok := cache.Get(modelID, trimmed)
	if !ok {
		vecs, err := emb.EmbedTexts(ctx, []string{trimmed})
		if err != nil {
			return nil, fmt.Errorf("classifier: encode search query: %w", err)
		}
		if len(vecs) == 0 || len(vecs[0]) == 0 {
			return nil, fmt.Errorf("classifier: empty query embedding returned")
		}
		qVec = ai.NormalizeL2(vecs[0])
		cache.Set(modelID, trimmed, qVec)
	}

	candidates, err := LoadSearchCandidates(ctx, r, workspaceID)
	if err != nil {
		return nil, err
	}
	return RankSemanticMatches(qVec, modelID, candidates, limit, minScore, ""), nil
}

// FindSimilarWorkspaceMedia ranks embedded items in workspaceID against mediaID's stored vector,
// excluding mediaID itself from the results.
func FindSimilarWorkspaceMedia(
	ctx context.Context,
	r *repo.Repo,
	workspaceID, mediaID string,
	limit int,
	minScore float64,
) ([]SearchMatch, error) {
	item, err := r.GetMediaItem(ctx, mediaID)
	if err != nil {
		return nil, fmt.Errorf("classifier: load target media %q: %w", mediaID, err)
	}
	if item.WorkspaceID != workspaceID {
		return nil, fmt.Errorf("classifier: media %q does not belong to workspace %q", mediaID, workspaceID)
	}
	targetEmb, err := r.GetMediaEmbedding(ctx, mediaID)
	if err != nil {
		return nil, fmt.Errorf("classifier: target item has no embedding yet: %w", err)
	}
	candidates, err := LoadSearchCandidates(ctx, r, workspaceID)
	if err != nil {
		return nil, err
	}
	return RankSemanticMatches(targetEmb.Vector, targetEmb.ModelName, candidates, limit, minScore, mediaID), nil
}
