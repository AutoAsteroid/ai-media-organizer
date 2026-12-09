package classifier

import (
	"context"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
)

// ImportOptions configures importing an existing destination folder hierarchy
// as the starting Mode A/B category tree.
type ImportOptions struct {
	MaxDepth              int  // 0 = use workspace.MaxDepth (default 4 -> depths 0..3)
	SkipHidden            bool // Skip dot-prefixed directories (default true)
	SeedFromExistingFiles bool // Compute folder image_centroid from embedded destination items
}

// ImportResult summarizes a completed ImportDestinationTree call.
type ImportResult struct {
	CreatedFolders int
	ReusedFolders  int
	SeededFolders  int
	Folders        []db.Folder
}

// ImportDestinationTree mirrors subdirectories under ws.DestinationPath into the
// workspace's virtual folder tree up to opts.MaxDepth levels, reusing any matching
// folders already defined in SQLite.
func ImportDestinationTree(
	ctx context.Context,
	r *repo.Repo,
	ws db.Workspace,
	opts ImportOptions,
) (ImportResult, error) {
	if strings.TrimSpace(ws.DestinationPath) == "" {
		return ImportResult{}, fmt.Errorf("classifier: workspace destination_path is empty")
	}
	absDest, err := filepath.Abs(ws.DestinationPath)
	if err != nil {
		absDest = filepath.Clean(ws.DestinationPath)
	}
	info, err := os.Stat(absDest)
	if err != nil {
		return ImportResult{}, fmt.Errorf("classifier: stat destination %q: %w", absDest, err)
	}
	if !info.IsDir() {
		return ImportResult{}, fmt.Errorf("classifier: destination %q is not a directory", absDest)
	}

	maxDepth := opts.MaxDepth
	if maxDepth <= 0 {
		maxDepth = ws.MaxDepth
	}
	if maxDepth <= 0 {
		maxDepth = 4
	}

	existing, err := r.ListFolders(ctx, ws.ID)
	if err != nil {
		return ImportResult{}, fmt.Errorf("classifier: list existing folders: %w", err)
	}

	type folderKey struct {
		parentID string
		name     string
	}
	byKey := make(map[folderKey]db.Folder, len(existing))
	for _, f := range existing {
		pid := ""
		if f.ParentID != nil {
			pid = *f.ParentID
		}
		byKey[folderKey{parentID: pid, name: f.Name}] = f
	}

	// Collect relative directory paths first so parent folders are always created
	// before children in deterministic depth/lexicographical order.
	var relDirs []string
	err = filepath.WalkDir(absDest, func(p string, d fs.DirEntry, walkErr error) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if walkErr != nil || !d.IsDir() {
			return nil
		}
		rel, err := filepath.Rel(absDest, p)
		if err != nil || rel == "." {
			return nil
		}
		name := d.Name()
		lower := strings.ToLower(name)
		if lower == "duplicates" || lower == "quarantined" || lower == "skipped" || lower == "review" {
			return filepath.SkipDir
		}
		if opts.SkipHidden && strings.HasPrefix(name, ".") {
			return filepath.SkipDir
		}

		slashed := filepath.ToSlash(rel)
		depth := strings.Count(slashed, "/")
		if depth >= maxDepth {
			return filepath.SkipDir
		}
		relDirs = append(relDirs, slashed)
		return nil
	})
	if err != nil {
		return ImportResult{}, fmt.Errorf("classifier: walk destination tree: %w", err)
	}

	sort.Slice(relDirs, func(i, j int) bool {
		di := strings.Count(relDirs[i], "/")
		dj := strings.Count(relDirs[j], "/")
		if di != dj {
			return di < dj
		}
		return relDirs[i] < relDirs[j]
	})

	var res ImportResult
	folderByRel := make(map[string]db.Folder, len(relDirs))

	for _, rel := range relDirs {
		parts := strings.Split(rel, "/")
		name := parts[len(parts)-1]
		depth := len(parts) - 1

		var parentID *string
		var parentKey string
		if depth > 0 {
			parentRel := strings.Join(parts[:len(parts)-1], "/")
			parent, ok := folderByRel[parentRel]
			if !ok {
				continue
			}
			pid := parent.ID
			parentID = &pid
			parentKey = pid
		}

		key := folderKey{parentID: parentKey, name: name}
		if existingFolder, ok := byKey[key]; ok {
			folderByRel[rel] = existingFolder
			res.ReusedFolders++
			continue
		}

		created, err := r.CreateFolder(ctx, db.Folder{
			WorkspaceID: ws.ID,
			ParentID:    parentID,
			Name:        name,
			Depth:       depth,
		})
		if err != nil {
			return res, fmt.Errorf("classifier: create imported folder %q: %w", rel, err)
		}
		byKey[key] = created
		folderByRel[rel] = created
		res.CreatedFolders++
	}

	if opts.SeedFromExistingFiles && len(folderByRel) > 0 {
		seeded, err := seedImportedFolders(ctx, r, ws.ID, absDest, folderByRel)
		if err != nil {
			return res, err
		}
		res.SeededFolders = seeded
	}

	allFolders, err := r.ListFolders(ctx, ws.ID)
	if err != nil {
		return res, err
	}
	res.Folders = allFolders
	return res, nil
}

func seedImportedFolders(
	ctx context.Context,
	r *repo.Repo,
	workspaceID, absDest string,
	folderByRel map[string]db.Folder,
) (int, error) {
	isDest := true
	destItems, err := r.ListMediaItems(ctx, db.MediaFilter{
		WorkspaceID:           workspaceID,
		Status:                db.MediaStatusActive,
		IsDestinationExisting: &isDest,
	})
	if err != nil {
		return 0, fmt.Errorf("classifier: list existing dest media: %w", err)
	}
	if len(destItems) == 0 {
		return 0, nil
	}

	embs, err := r.ListWorkspaceEmbeddings(ctx, workspaceID)
	if err != nil {
		return 0, fmt.Errorf("classifier: list workspace embeddings: %w", err)
	}
	vecByMediaID := make(map[string][]float32, len(embs))
	for _, e := range embs {
		vecByMediaID[e.MediaID] = e.Vector
	}

	vecsByFolderID := make(map[string][][]float32)
	folderByID := make(map[string]db.Folder, len(folderByRel))
	for _, f := range folderByRel {
		folderByID[f.ID] = f
	}

	for _, it := range destItems {
		vec := vecByMediaID[it.ID]
		if len(vec) == 0 {
			continue
		}
		relDir, err := filepath.Rel(absDest, filepath.Dir(it.SourcePath))
		if err != nil || relDir == "." {
			continue
		}
		f, ok := folderByRel[filepath.ToSlash(relDir)]
		if !ok {
			continue
		}
		vecsByFolderID[f.ID] = append(vecsByFolderID[f.ID], vec)
	}

	seededCount := 0
	for fid, vecs := range vecsByFolderID {
		centroid := ai.AverageVectors(vecs)
		if len(centroid) == 0 {
			continue
		}
		f := folderByID[fid]
		if err := r.UpdateFolderVectors(ctx, fid, f.TextVector, f.TextVectorModel, centroid, len(vecs)); err != nil {
			return seededCount, fmt.Errorf("classifier: seed folder %q centroid: %w", f.Name, err)
		}
		seededCount++
	}
	return seededCount, nil
}
