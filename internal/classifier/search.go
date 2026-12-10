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
	// DefaultSearchLimit is the safety ceiling for semantic search results.
	DefaultSearchLimit = 5000
	// DefaultSimilarLimit keeps item-to-item similarity responses reasonably sized.
	DefaultSimilarLimit = 300
	// DefaultMinSearchScore hides low-relevance cosine similarity noise (< 18%).
	DefaultMinSearchScore = 0.18
	maxQueryVectorCache   = 512
	// MaxCachedEmbeddingWorkspaces bounds decoded vector memory to two workspaces.
	MaxCachedEmbeddingWorkspaces = 2
)

// EmbeddingCache retains decoded workspace vectors while a cheap SQLite revision
// fingerprint (active count + latest created_at) remains unchanged.
type EmbeddingCache struct {
	mu      sync.RWMutex
	entries map[string]embeddingCacheEntry
	order   []string // least recently used first
}

type embeddingCacheEntry struct {
	count  int
	latest string
	byID   map[string]db.MediaEmbedding
}

func NewEmbeddingCache() *EmbeddingCache {
	return &EmbeddingCache{entries: make(map[string]embeddingCacheEntry)}
}

func (c *EmbeddingCache) workspaceEmbeddings(ctx context.Context, r *repo.Repo, workspaceID string) (map[string]db.MediaEmbedding, error) {
	count, latest, err := r.WorkspaceEmbeddingRevision(ctx, workspaceID)
	if err != nil {
		return nil, err
	}
	key := workspaceID
	c.mu.Lock()
	entry, ok := c.entries[key]
	if ok && entry.count == count && entry.latest == latest {
		c.touchLocked(key)
		c.mu.Unlock()
		return entry.byID, nil
	}
	c.mu.Unlock()
	embs, err := r.ListWorkspaceEmbeddings(ctx, workspaceID)
	if err != nil {
		return nil, err
	}
	byID := make(map[string]db.MediaEmbedding, len(embs))
	for _, e := range embs {
		byID[e.MediaID] = e
	}
	c.mu.Lock()
	c.entries[key] = embeddingCacheEntry{count: count, latest: latest, byID: byID}
	c.touchLocked(key)
	for len(c.order) > MaxCachedEmbeddingWorkspaces {
		oldest := c.order[0]
		c.order = c.order[1:]
		delete(c.entries, oldest)
	}
	c.mu.Unlock()
	return byID, nil
}

func (c *EmbeddingCache) touchLocked(workspaceID string) {
	for i, id := range c.order {
		if id == workspaceID {
			c.order = append(c.order[:i], c.order[i+1:]...)
			break
		}
	}
	c.order = append(c.order, workspaceID)
}

// Len returns the number of cached workspaces.
func (c *EmbeddingCache) Len() int {
	if c == nil {
		return 0
	}
	c.mu.RLock()
	n := len(c.entries)
	c.mu.RUnlock()
	return n
}

var defaultFallbackSuggestionTags = []string{"screenshots", "receipts", "outdoor sunset"}

// DefaultSearchSuggestionTags returns a curated 25-tag CLIP/SigLIP search vocabulary
// evaluated against workspace embeddings when fewer than 3 user folders exist.
func DefaultSearchSuggestionTags() []string {
	return []string{
		"screenshots",
		"selfies",
		"documents",
		"receipts",
		"food",
		"pets",
		"cars",
		"landscapes",
		"night photos",
		"memes",
		"outdoor sunset",
		"beach",
		"mountains",
		"portraits",
		"travel",
		"nature",
		"city",
		"architecture",
		"flowers",
		"animals",
		"snow",
		"artwork",
		"indoors",
		"celebrations",
		"sports",
	}
}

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
	matches, _ := RankSemanticMatchesWithTotal(queryVec, targetModel, candidates, limit, minScore, excludeMediaID)
	return matches
}

// RankSemanticMatchesWithTotal returns the capped ranked result list and the
// number of candidates that passed minScore before applying the result limit.
func RankSemanticMatchesWithTotal(
	queryVec []float32,
	targetModel string,
	candidates []SearchCandidate,
	limit int,
	minScore float64,
	excludeMediaID string,
) ([]SearchMatch, int) {
	if len(queryVec) == 0 {
		return nil, 0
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

	totalMatches := len(matches)
	if len(matches) > limit {
		matches = matches[:limit]
	}
	return matches, totalMatches
}

// LoadSearchCandidates loads active source items that have stored embeddings along with their
// current virtual folder assignments for fast in-memory semantic ranking.
func LoadSearchCandidates(ctx context.Context, r *repo.Repo, workspaceID string) ([]SearchCandidate, error) {
	return loadSearchCandidates(ctx, r, workspaceID, nil)
}

// LoadSearchCandidatesCached uses cached decoded vectors while loading current
// media, assignment, and folder metadata for each request.
func LoadSearchCandidatesCached(ctx context.Context, r *repo.Repo, cache *EmbeddingCache, workspaceID string) ([]SearchCandidate, error) {
	return loadSearchCandidates(ctx, r, workspaceID, cache)
}

func loadSearchCandidates(ctx context.Context, r *repo.Repo, workspaceID string, cache *EmbeddingCache) ([]SearchCandidate, error) {
	isDest := false
	items, err := r.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID:           workspaceID,
		Status:                db.MediaStatusActive,
		IsDestinationExisting: &isDest,
	})
	if err != nil {
		return nil, fmt.Errorf("classifier: list searchable media: %w", err)
	}
	var embByID map[string]db.MediaEmbedding
	if cache != nil {
		embByID, err = cache.workspaceEmbeddings(ctx, r, workspaceID)
	} else {
		var embs []db.MediaEmbedding
		embs, err = r.ListWorkspaceEmbeddings(ctx, workspaceID)
		if err == nil {
			embByID = make(map[string]db.MediaEmbedding, len(embs))
			for _, e := range embs {
				embByID[e.MediaID] = e
			}
		}
	}
	if err != nil {
		return nil, fmt.Errorf("classifier: list searchable embeddings: %w", err)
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

	candidates := make([]SearchCandidate, 0, len(embByID))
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
	matches, _, err := SearchWorkspaceByTextWithTotal(ctx, r, emb, cache, nil, workspaceID, modelID, query, limit, minScore)
	return matches, err
}

// SearchWorkspaceByTextWithTotal is SearchWorkspaceByText with reusable decoded
// workspace embeddings and the pre-cap match count.
func SearchWorkspaceByTextWithTotal(
	ctx context.Context,
	r *repo.Repo,
	emb ai.Embedder,
	queryCache *QueryVectorCache,
	embeddingCache *EmbeddingCache,
	workspaceID, modelID, query string,
	limit int,
	minScore float64,
) ([]SearchMatch, int, error) {
	trimmed := strings.TrimSpace(query)
	if trimmed == "" {
		return nil, 0, nil
	}
	if emb == nil {
		return nil, 0, fmt.Errorf("classifier: text embedder unavailable")
	}

	qVec, ok := queryCache.Get(modelID, trimmed)
	if !ok {
		vecs, err := emb.EmbedTexts(ctx, []string{trimmed})
		if err != nil {
			return nil, 0, fmt.Errorf("classifier: encode search query: %w", err)
		}
		if len(vecs) == 0 || len(vecs[0]) == 0 {
			return nil, 0, fmt.Errorf("classifier: empty query embedding returned")
		}
		qVec = ai.NormalizeL2(vecs[0])
		queryCache.Set(modelID, trimmed, qVec)
	}

	candidates, err := loadSearchCandidates(ctx, r, workspaceID, embeddingCache)
	if err != nil {
		return nil, 0, err
	}
	matches, total := RankSemanticMatchesWithTotal(qVec, modelID, candidates, limit, minScore, "")
	return matches, total, nil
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
	return findSimilarWorkspaceMedia(ctx, r, nil, workspaceID, mediaID, limit, minScore)
}

// FindSimilarWorkspaceMediaCached is FindSimilarWorkspaceMedia with reusable
// decoded workspace embedding vectors.
func FindSimilarWorkspaceMediaCached(
	ctx context.Context,
	r *repo.Repo,
	cache *EmbeddingCache,
	workspaceID, mediaID string,
	limit int,
	minScore float64,
) ([]SearchMatch, error) {
	return findSimilarWorkspaceMedia(ctx, r, cache, workspaceID, mediaID, limit, minScore)
}

func findSimilarWorkspaceMedia(
	ctx context.Context,
	r *repo.Repo,
	cache *EmbeddingCache,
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
	candidates, err := loadSearchCandidates(ctx, r, workspaceID, cache)
	if err != nil {
		return nil, err
	}
	return RankSemanticMatches(targetEmb.Vector, targetEmb.ModelName, candidates, limit, minScore, mediaID), nil
}

// SuggestSearchQueries builds 3-4 adaptive quick-search suggestion pills for workspaceID:
//  1. Up to 3 non-system workspace folder names (excluding Review/Duplicates), preferring populated folders.
//  2. If fewer than 3 folders exist and workspace embeddings exist (with a loaded text embedder),
//     picks top curated tags that produce real hits (>= DefaultMinSearchScore) against cached embeddings.
//  3. Falls back to ["screenshots", "receipts", "outdoor sunset"] when no embeddings exist (or sidecar cannot encode tags).
func SuggestSearchQueries(
	ctx context.Context,
	r *repo.Repo,
	emb ai.Embedder,
	cache *QueryVectorCache,
	workspaceID, modelID string,
) ([]string, error) {
	folders, err := r.ListFolders(ctx, workspaceID)
	if err != nil {
		return nil, fmt.Errorf("classifier: list suggestion folders: %w", err)
	}
	assigns, err := r.ListAssignments(ctx, db.AssignmentFilter{WorkspaceID: workspaceID})
	if err != nil {
		return nil, fmt.Errorf("classifier: list suggestion assignments: %w", err)
	}
	itemCounts := make(map[string]int, len(folders))
	for _, a := range assigns {
		if a.FolderID != nil && *a.FolderID != "" {
			itemCounts[*a.FolderID]++
		}
	}

	var userFolders []db.Folder
	for _, f := range folders {
		lower := strings.ToLower(strings.TrimSpace(f.Name))
		if f.IsSystem || lower == "" || lower == "review" || lower == "quarantined" || lower == "skipped" {
			continue
		}
		userFolders = append(userFolders, f)
	}
	sort.Slice(userFolders, func(i, j int) bool {
		ci, cj := itemCounts[userFolders[i].ID], itemCounts[userFolders[j].ID]
		if ci != cj {
			return ci > cj
		}
		if userFolders[i].Depth != userFolders[j].Depth {
			return userFolders[i].Depth < userFolders[j].Depth
		}
		if userFolders[i].SortOrder != userFolders[j].SortOrder {
			return userFolders[i].SortOrder < userFolders[j].SortOrder
		}
		return userFolders[i].Name < userFolders[j].Name
	})

	pills := make([]string, 0, 4)
	seen := make(map[string]bool, 4)
	addPill := func(label string) {
		trimmed := strings.TrimSpace(label)
		key := strings.ToLower(trimmed)
		if trimmed == "" || seen[key] {
			return
		}
		seen[key] = true
		pills = append(pills, trimmed)
	}

	for _, f := range userFolders {
		addPill(f.Name)
		if len(pills) >= 3 {
			return pills, nil
		}
	}

	candidates, err := LoadSearchCandidates(ctx, r, workspaceID)
	if err != nil {
		return nil, err
	}
	if len(candidates) == 0 {
		for _, fb := range defaultFallbackSuggestionTags {
			if len(pills) >= 3 {
				break
			}
			addPill(fb)
		}
		return pills, nil
	}

	targetModel := strings.TrimSpace(modelID)
	if targetModel == "" {
		targetModel = candidates[0].ModelName
	}

	tags := DefaultSearchSuggestionTags()
	tagVecs := loadSuggestionTagVectors(ctx, emb, cache, targetModel, tags)

	type scoredTag struct {
		tag       string
		hits      int
		bestScore float64
	}
	var scored []scoredTag
	var bestOverall []scoredTag
	for _, tag := range tags {
		if seen[strings.ToLower(tag)] {
			continue
		}
		tVec := tagVecs[tag]
		if len(tVec) == 0 {
			continue
		}
		var hits int
		var best float64
		for _, c := range candidates {
			if len(c.Embedding) != len(tVec) {
				continue
			}
			if targetModel != "" && c.ModelName != "" && c.ModelName != targetModel {
				continue
			}
			sc := ai.CosineSimilarity(tVec, c.Embedding)
			if math.IsNaN(sc) || math.IsInf(sc, 0) {
				continue
			}
			if sc >= DefaultMinSearchScore {
				hits++
			}
			if sc > best {
				best = sc
			}
		}
		if hits > 0 {
			scored = append(scored, scoredTag{tag: tag, hits: hits, bestScore: best})
		}
		if best > 0 {
			bestOverall = append(bestOverall, scoredTag{tag: tag, hits: hits, bestScore: best})
		}
	}

	sort.Slice(scored, func(i, j int) bool {
		if scored[i].hits != scored[j].hits {
			return scored[i].hits > scored[j].hits
		}
		if scored[i].bestScore != scored[j].bestScore {
			return scored[i].bestScore > scored[j].bestScore
		}
		return scored[i].tag < scored[j].tag
	})

	for _, st := range scored {
		if len(pills) >= 4 {
			break
		}
		addPill(st.tag)
	}

	// If no model was available to score tags yet (no tag vectors encoded), top up cleanly
	// with fallback tags until a model is loaded; if tags were scored and none hit >=18%,
	// pick highest-similarity curated tags rather than hardcoded defaults.
	if len(tagVecs) == 0 {
		for _, fb := range defaultFallbackSuggestionTags {
			if len(pills) >= 3 {
				break
			}
			addPill(fb)
		}
	} else if len(pills) < 3 && len(scored) == 0 {
		sort.Slice(bestOverall, func(i, j int) bool {
			if bestOverall[i].bestScore != bestOverall[j].bestScore {
				return bestOverall[i].bestScore > bestOverall[j].bestScore
			}
			return bestOverall[i].tag < bestOverall[j].tag
		})
		for _, st := range bestOverall {
			if len(pills) >= 3 {
				break
			}
			addPill(st.tag)
		}
	}
	return pills, nil
}

func loadSuggestionTagVectors(
	ctx context.Context,
	emb ai.Embedder,
	cache *QueryVectorCache,
	modelID string,
	tags []string,
) map[string][]float32 {
	tagVecs := make(map[string][]float32, len(tags))
	var missing []string
	for _, tag := range tags {
		if v, ok := cache.Get(modelID, tag); ok && len(v) > 0 {
			tagVecs[tag] = v
		} else {
			missing = append(missing, tag)
		}
	}
	if len(missing) > 0 && emb != nil {
		if vecs, err := emb.EmbedTexts(ctx, missing); err == nil && len(vecs) == len(missing) {
			for i, tag := range missing {
				if len(vecs[i]) == 0 {
					continue
				}
				norm := ai.NormalizeL2(vecs[i])
				tagVecs[tag] = norm
				cache.Set(modelID, tag, norm)
			}
		}
	}
	return tagVecs
}
