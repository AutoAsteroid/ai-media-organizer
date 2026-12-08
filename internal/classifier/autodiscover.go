package classifier

import (
	"context"
	"fmt"
	"path"
	"sort"
	"strings"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

// DefaultLabelVocabulary returns a built-in set of common photo/media folder names
// matched against cluster centroids via CLIP/SigLIP text embeddings when VLM is disabled.
func DefaultLabelVocabulary() []string {
	return []string{
		"Travel",
		"Beach & Ocean",
		"Mountains & Hiking",
		"Nature & Landscapes",
		"City & Architecture",
		"Food & Dining",
		"Pets & Animals",
		"Portraits & People",
		"Family & Friends",
		"Celebrations & Parties",
		"Sports & Fitness",
		"Concerts & Events",
		"Art & Illustrations",
		"Screenshots",
		"Receipts & Documents",
		"Cars & Vehicles",
		"Sunsets & Sky",
		"Night Photography",
		"Home & Interior",
		"Garden & Flowers",
		"Winter & Snow",
		"Gaming",
		"Work & Office",
		"Wildlife",
	}
}

// DiscoverProgress reports real-time Mode 3 clustering and folder naming progress.
type DiscoverProgress struct {
	Phase     string `json:"phase"`
	Processed int    `json:"processed"`
	Total     int    `json:"total"`
	Current   string `json:"current"`
}

// AutoDiscoverOptions configures Mode C clustering and folder name suggestion.
type AutoDiscoverOptions struct {
	Method         string // "kmeans" (default) or "hdbscan"
	NClusters      int    // Target cluster count for kmeans (default 8)
	MinClusterSize int    // Minimum cluster size for hdbscan (default 5)
	OnlyUnassigned bool   // Only cluster unassigned or Review items
	Vocabulary     []string
	VLMEnabled     bool
	VLMEndpoint    string
	VLMModel       string
	ProgressFn     func(DiscoverProgress)
}

// ClusterDraft represents one discovered cluster ready for user review, renaming, or merging.
type ClusterDraft struct {
	ClusterID      string               `json:"cluster_id"`
	SuggestedName  string               `json:"suggested_name"`
	Candidates     []ai.LabelSuggestion `json:"candidates"`
	ItemCount      int                  `json:"item_count"`
	SampleMediaIDs []string             `json:"sample_media_ids"`
	MediaIDs       []string             `json:"media_ids"`
	Centroid       []float32            `json:"centroid"`
}

// AutoDiscoverPreview holds Mode C clustering results prior to creating folders.
type AutoDiscoverPreview struct {
	TotalEmbedded int            `json:"total_embedded"`
	NoiseMediaIDs []string       `json:"noise_media_ids"`
	Clusters      []ClusterDraft `json:"clusters"`
}

// ApplyClustersResult summarizes Mode C folder creation and virtual assignments.
type ApplyClustersResult struct {
	FoldersCreated int `json:"folders_created"`
	FoldersMerged  int `json:"folders_merged"`
	ItemsAssigned  int `json:"items_assigned"`
}

// DiscoverClusters embeds active items (from SQLite), clusters their vectors via
// clusterer.Cluster, and generates category name suggestions via CLIP vocabulary
// matching and/or an optional local VLM endpoint.
func DiscoverClusters(
	ctx context.Context,
	r *repo.Repo,
	clusterer ai.ClusterLabeler,
	ws db.Workspace,
	opts AutoDiscoverOptions,
) (AutoDiscoverPreview, error) {
	if clusterer == nil {
		return AutoDiscoverPreview{}, fmt.Errorf("classifier: cluster labeler is nil")
	}
	method := strings.ToLower(strings.TrimSpace(opts.Method))
	if method == "" {
		method = "kmeans"
	}
	if opts.NClusters <= 0 {
		opts.NClusters = 8
	}
	if opts.MinClusterSize <= 0 {
		opts.MinClusterSize = 5
	}
	vocab := opts.Vocabulary
	if len(vocab) == 0 {
		vocab = DefaultLabelVocabulary()
	}

	isDest := false
	items, err := r.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID:           ws.ID,
		Status:                db.MediaStatusActive,
		IsDestinationExisting: &isDest,
	})
	if err != nil {
		return AutoDiscoverPreview{}, fmt.Errorf("classifier: list active media: %w", err)
	}
	itemByID := make(map[string]db.MediaItem, len(items))
	for _, it := range items {
		itemByID[it.ID] = it
	}

	var reviewSet map[string]bool
	if opts.OnlyUnassigned {
		assigns, err := r.ListAssignments(ctx, db.AssignmentFilter{WorkspaceID: ws.ID})
		if err != nil {
			return AutoDiscoverPreview{}, fmt.Errorf("classifier: list assignments: %w", err)
		}
		reviewSet = make(map[string]bool, len(items))
		assigned := make(map[string]db.Assignment, len(assigns))
		for _, a := range assigns {
			assigned[a.MediaID] = a
		}
		for _, it := range items {
			a, ok := assigned[it.ID]
			if !ok || a.Source == db.SourceReview || a.FolderID == nil {
				reviewSet[it.ID] = true
			}
		}
	}

	embs, err := r.ListWorkspaceEmbeddings(ctx, ws.ID)
	if err != nil {
		return AutoDiscoverPreview{}, fmt.Errorf("classifier: list embeddings: %w", err)
	}

	var (
		candItems []db.MediaItem
		vectors   [][]float32
	)
	for _, e := range embs {
		it, ok := itemByID[e.MediaID]
		if !ok || len(e.Vector) == 0 {
			continue
		}
		if opts.OnlyUnassigned && !reviewSet[it.ID] {
			continue
		}
		candItems = append(candItems, it)
		vectors = append(vectors, e.Vector)
	}

	preview := AutoDiscoverPreview{TotalEmbedded: len(vectors)}
	if len(vectors) == 0 {
		if opts.ProgressFn != nil {
			opts.ProgressFn(DiscoverProgress{Phase: "done", Processed: 0, Total: 0})
		}
		return preview, nil
	}

	if opts.ProgressFn != nil {
		opts.ProgressFn(DiscoverProgress{
			Phase:   "clustering",
			Total:   len(vectors),
			Current: fmt.Sprintf("Clustering %d items using %s...", len(vectors), strings.ToUpper(method)),
		})
	}

	nClusters := opts.NClusters
	if nClusters > len(vectors) {
		nClusters = len(vectors)
	}
	clusterRes, err := clusterer.Cluster(ctx, ai.ClusterRequest{
		Vectors:        vectors,
		Method:         method,
		NClusters:      nClusters,
		MinClusterSize: opts.MinClusterSize,
	})
	if err != nil {
		return AutoDiscoverPreview{}, fmt.Errorf("classifier: cluster vectors: %w", err)
	}

	membersByCID := make(map[string][]string)
	for idx, lbl := range clusterRes.Labels {
		if idx >= len(candItems) {
			break
		}
		if lbl < 0 {
			preview.NoiseMediaIDs = append(preview.NoiseMediaIDs, candItems[idx].ID)
			continue
		}
		cid := fmt.Sprintf("%d", lbl)
		membersByCID[cid] = append(membersByCID[cid], candItems[idx].ID)
	}

	var cids []string
	for cid := range membersByCID {
		cids = append(cids, cid)
	}
	sort.Slice(cids, func(i, j int) bool {
		li, lj := len(membersByCID[cids[i]]), len(membersByCID[cids[j]])
		if li != lj {
			return li > lj
		}
		return cids[i] < cids[j]
	})

	vlmEnabled := opts.VLMEnabled || ws.VLMEnabled
	vlmEndpoint := opts.VLMEndpoint
	if vlmEndpoint == "" {
		vlmEndpoint = ws.VLMEndpoint
	}
	vlmModel := opts.VLMModel
	if vlmModel == "" {
		vlmModel = ws.VLMModel
	}

	usedNames := make(map[string]int)
	for idx, cid := range cids {
		if opts.ProgressFn != nil {
			opts.ProgressFn(DiscoverProgress{
				Phase:     "labeling",
				Processed: idx,
				Total:     len(cids),
				Current:   fmt.Sprintf("Naming folder group %d of %d...", idx+1, len(cids)),
			})
		}
		mids := membersByCID[cid]
		centroid := clusterRes.Centroids[cid]
		repIdxs := clusterRes.RepresentativeIndices[cid]

		var sampleIDs, samplePaths []string
		for _, rIdx := range repIdxs {
			if rIdx >= 0 && rIdx < len(candItems) {
				it := candItems[rIdx]
				sampleIDs = append(sampleIDs, it.ID)
				p := it.ThumbPath
				if p == "" {
					p = it.SourcePath
				}
				if p != "" {
					samplePaths = append(samplePaths, p)
				}
			}
		}
		if len(sampleIDs) == 0 {
			for i := 0; i < len(mids) && i < 3; i++ {
				sampleIDs = append(sampleIDs, mids[i])
			}
		}
		if len(samplePaths) == 0 {
			for _, mid := range sampleIDs {
				if it, ok := itemByID[mid]; ok {
					p := it.ThumbPath
					if p == "" {
						p = it.SourcePath
					}
					if p != "" {
						samplePaths = append(samplePaths, p)
					}
				}
			}
		}

		suggestions, err := clusterer.SuggestLabels(ctx, ai.LabelRequest{
			Centroid:         centroid,
			Vocabulary:       vocab,
			SampleImagePaths: samplePaths,
			VLMEnabled:       vlmEnabled,
			VLMEndpoint:      vlmEndpoint,
			VLMModel:         vlmModel,
		})
		if err != nil {
			// Degrade gracefully to generic cluster naming if label service fails.
			suggestions = nil
		}

		baseName := fmt.Sprintf("Cluster %d", idx+1)
		if len(suggestions) > 0 && strings.TrimSpace(suggestions[0].Label) != "" {
			baseName = SanitizeFolderName(suggestions[0].Label)
		}
		usedNames[strings.ToLower(baseName)]++
		finalName := baseName
		if n := usedNames[strings.ToLower(baseName)]; n > 1 {
			finalName = fmt.Sprintf("%s (%d)", baseName, n)
		}

		preview.Clusters = append(preview.Clusters, ClusterDraft{
			ClusterID:      cid,
			SuggestedName:  finalName,
			Candidates:     suggestions,
			ItemCount:      len(mids),
			SampleMediaIDs: sampleIDs,
			MediaIDs:       mids,
			Centroid:       centroid,
		})
	}

	if opts.ProgressFn != nil {
		opts.ProgressFn(DiscoverProgress{
			Phase:     "done",
			Processed: len(cids),
			Total:     len(cids),
		})
	}

	return preview, nil
}

// ApplyDiscoveredClusters creates (or merges by identical name) virtual folders
// from user-reviewed Mode C drafts, stores their cluster centroids so future items
// work with the unified scorer, and writes virtual assignments.
func ApplyDiscoveredClusters(
	ctx context.Context,
	r *repo.Repo,
	embedder ai.Embedder,
	ws db.Workspace,
	drafts []ClusterDraft,
	noiseMediaIDs []string,
	replaceExisting bool,
) (ApplyClustersResult, error) {
	reviewFolder, err := r.EnsureReviewFolder(ctx, ws.ID)
	if err != nil {
		return ApplyClustersResult{}, err
	}

	if replaceExisting {
		existingFolders, err := r.ListFolders(ctx, ws.ID)
		if err != nil {
			return ApplyClustersResult{}, err
		}
		for _, f := range existingFolders {
			if f.ParentID == nil && !f.IsSystem {
				if err := r.DeleteFolder(ctx, f.ID); err != nil {
					return ApplyClustersResult{}, err
				}
			}
		}
	}

	// Merge drafts that share the same user-edited folder name (case-insensitive).
	type mergedGroup struct {
		name      string
		mediaIDs  []string
		centroids [][]float32
	}
	mergedOrder := make([]string, 0, len(drafts))
	mergedByKey := make(map[string]*mergedGroup)

	for _, d := range drafts {
		cleanName := SanitizeFolderName(d.SuggestedName)
		if cleanName == "" || len(d.MediaIDs) == 0 {
			continue
		}
		key := strings.ToLower(cleanName)
		grp, ok := mergedByKey[key]
		if !ok {
			grp = &mergedGroup{name: cleanName}
			mergedByKey[key] = grp
			mergedOrder = append(mergedOrder, key)
		}
		grp.mediaIDs = append(grp.mediaIDs, d.MediaIDs...)
		if len(d.Centroid) > 0 {
			grp.centroids = append(grp.centroids, d.Centroid)
		}
	}

	existing, err := r.ListFolders(ctx, ws.ID)
	if err != nil {
		return ApplyClustersResult{}, err
	}
	existingRootByName := make(map[string]db.Folder)
	for _, f := range existing {
		if f.ParentID == nil && !f.IsSystem {
			existingRootByName[strings.ToLower(f.Name)] = f
		}
	}

	items, err := r.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID: ws.ID,
		Status:      db.MediaStatusActive,
	})
	if err != nil {
		return ApplyClustersResult{}, err
	}
	itemByID := make(map[string]db.MediaItem, len(items))
	for _, it := range items {
		itemByID[it.ID] = it
	}

	var res ApplyClustersResult
	var assignments []db.Assignment
	var createdOrUpdated []db.Folder
	now := time.Now().UTC()

	for _, key := range mergedOrder {
		grp := mergedByKey[key]
		centroid := ai.AverageVectors(grp.centroids)

		var targetFolder db.Folder
		if prev, ok := existingRootByName[key]; ok {
			targetFolder = prev
			if len(centroid) > 0 {
				if err := r.UpdateFolderVectors(ctx, prev.ID, prev.TextVector, prev.TextVectorModel, centroid, prev.SeedCount); err != nil {
					return res, err
				}
			}
			res.FoldersMerged++
		} else {
			created, err := r.CreateFolder(ctx, db.Folder{
				WorkspaceID:   ws.ID,
				Name:          grp.name,
				Description:   "Auto-discovered category",
				ImageCentroid: centroid,
				SeedCount:     0,
			})
			if err != nil {
				return res, fmt.Errorf("classifier: create discovered folder %q: %w", grp.name, err)
			}
			targetFolder = created
			existingRootByName[key] = created
			res.FoldersCreated++
		}
		createdOrUpdated = append(createdOrUpdated, targetFolder)

		fid := targetFolder.ID
		for _, mid := range grp.mediaIDs {
			it, ok := itemByID[mid]
			if !ok {
				continue
			}
			assignments = append(assignments, db.Assignment{
				MediaID:         mid,
				WorkspaceID:     ws.ID,
				FolderID:        &fid,
				Source:          db.SourceAI,
				Confidence:      0.9,
				Margin:          0.5,
				ProposedRelPath: path.Join(targetFolder.Name, it.Filename),
				UpdatedAt:       now,
			})
			res.ItemsAssigned++
		}
	}

	// Route HDBSCAN outlier items to Review.
	revID := reviewFolder.ID
	for _, mid := range noiseMediaIDs {
		it, ok := itemByID[mid]
		if !ok {
			continue
		}
		assignments = append(assignments, db.Assignment{
			MediaID:         mid,
			WorkspaceID:     ws.ID,
			FolderID:        &revID,
			Source:          db.SourceReview,
			ProposedRelPath: path.Join(reviewFolder.Name, it.Filename),
			UpdatedAt:       now,
		})
	}

	if err := r.UpsertAssignments(ctx, assignments, true); err != nil {
		return res, fmt.Errorf("classifier: save Mode C assignments: %w", err)
	}

	// Optionally populate text_vectors on newly created folders so Mode A/blended
	// scoring also works immediately without requiring a separate Embed step.
	if embedder != nil && len(createdOrUpdated) > 0 {
		_, _ = ai.EmbedFolderTexts(ctx, r, embedder, ws.ID, ws.AIModel, false)
	}

	return res, nil
}

// SanitizeFolderName strips characters unsafe for OS folder segments cleanly.
func SanitizeFolderName(name string) string {
	s := strings.TrimSpace(name)
	s = strings.NewReplacer("/", "-", `\`, "-", ":", "-", "*", "", "?", "", `"`, "", "<", "", ">", "", "|", "").Replace(s)
	return strings.Trim(s, ". ")
}
