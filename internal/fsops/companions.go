// Package fsops implements the dry-run planner, move/copy apply engine with
// companion sidecar handling, duplicate quarantine/purge, and verified multi-batch undo.
package fsops

import (
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// DefaultCompanionExtensions lists sidecar metadata extensions co-located with media files.
var DefaultCompanionExtensions = []string{".xmp", ".aae"}

// CompanionFile describes a discovered sidecar file paired with a parent media file.
type CompanionFile struct {
	SrcPath    string
	Ext        string // Original casing of the companion extension (e.g. ".xmp" or ".XMP")
	AppendMode bool   // True if named <parent.ext><compExt> instead of <stem><compExt>
}

type companionEntry struct {
	name string
	ext  string
}

// companionIndex caches one directory read and indexes companion candidates by
// canonicalized filename stem for the lifetime of a plan or execution.
type companionIndex struct {
	readDir func(string) ([]os.DirEntry, error)
	dirs    map[string]map[string][]companionEntry
}

func newCompanionIndex() *companionIndex {
	return &companionIndex{readDir: os.ReadDir, dirs: make(map[string]map[string][]companionEntry)}
}

func (c *companionIndex) FindCompanions(mediaSrcPath string, companionExts []string) []CompanionFile {
	if c == nil {
		return FindCompanions(mediaSrcPath, companionExts)
	}
	wantExts := companionExtensionSet(companionExts)
	dir := filepath.Dir(mediaSrcPath)
	dirKey := canonicalPathKey(dir)
	byStem, ok := c.dirs[dirKey]
	if !ok {
		byStem = make(map[string][]companionEntry)
		entries, err := c.readDir(dir)
		if err != nil {
			c.dirs[dirKey] = byStem
			return nil
		}
		for _, entry := range entries {
			if entry.IsDir() {
				continue
			}
			name := entry.Name()
			ext := filepath.Ext(name)
			stem := strings.TrimSuffix(name, ext)
			key := strings.ToLower(stem)
			byStem[key] = append(byStem[key], companionEntry{name: name, ext: ext})
		}
		c.dirs[dirKey] = byStem
	}
	base := filepath.Base(mediaSrcPath)
	stem := strings.TrimSuffix(base, filepath.Ext(base))
	candidates := append([]companionEntry(nil), byStem[strings.ToLower(stem)]...)
	if !strings.EqualFold(stem, base) {
		candidates = append(candidates, byStem[strings.ToLower(base)]...)
	}
	sort.Slice(candidates, func(i, j int) bool { return candidates[i].name < candidates[j].name })
	out := make([]CompanionFile, 0, len(candidates))
	for _, entry := range candidates {
		if strings.EqualFold(entry.name, base) {
			continue
		}
		if _, ok := wantExts[strings.ToLower(entry.ext)]; !ok {
			continue
		}
		entryStem := strings.TrimSuffix(entry.name, entry.ext)
		if strings.EqualFold(entryStem, stem) {
			out = append(out, CompanionFile{SrcPath: filepath.Join(dir, entry.name), Ext: entry.ext})
		} else if strings.EqualFold(entryStem, base) {
			out = append(out, CompanionFile{SrcPath: filepath.Join(dir, entry.name), Ext: entry.ext, AppendMode: true})
		}
	}
	return out
}

func companionExtensionSet(companionExts []string) map[string]struct{} {
	if len(companionExts) == 0 {
		companionExts = DefaultCompanionExtensions
	}
	wantExts := make(map[string]struct{}, len(companionExts))
	for _, e := range companionExts {
		norm := strings.ToLower(strings.TrimSpace(e))
		if norm != "" && !strings.HasPrefix(norm, ".") {
			norm = "." + norm
		}
		if norm != "" {
			wantExts[norm] = struct{}{}
		}
	}
	return wantExts
}

// FindCompanions locates companion sidecar files (such as .xmp or .aae) in the
// same directory as mediaSrcPath sharing its basename (e.g. IMG_001.xmp) or
// full filename prefix (e.g. IMG_001.JPG.xmp).
func FindCompanions(mediaSrcPath string, companionExts []string) []CompanionFile {
	wantExts := companionExtensionSet(companionExts)

	dir := filepath.Dir(mediaSrcPath)
	base := filepath.Base(mediaSrcPath)
	stem := strings.TrimSuffix(base, filepath.Ext(base))

	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil
	}

	var out []CompanionFile
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		if strings.EqualFold(name, base) {
			continue
		}
		ext := filepath.Ext(name)
		if _, ok := wantExts[strings.ToLower(ext)]; !ok {
			continue
		}
		entryStem := strings.TrimSuffix(name, ext)
		switch {
		case strings.EqualFold(entryStem, stem):
			out = append(out, CompanionFile{
				SrcPath:    filepath.Join(dir, name),
				Ext:        ext,
				AppendMode: false,
			})
		case strings.EqualFold(entryStem, base):
			out = append(out, CompanionFile{
				SrcPath:    filepath.Join(dir, name),
				Ext:        ext,
				AppendMode: true,
			})
		}
	}
	return out
}

// companionDstPath derives the destination path for a companion file so it stays
// paired with its parent even if the parent was auto-renamed on collision.
func companionDstPath(parentDstPath string, comp CompanionFile) string {
	dir := filepath.Dir(parentDstPath)
	parentBase := filepath.Base(parentDstPath)
	if comp.AppendMode {
		return filepath.Join(dir, parentBase+comp.Ext)
	}
	parentStem := strings.TrimSuffix(parentBase, filepath.Ext(parentBase))
	return filepath.Join(dir, parentStem+comp.Ext)
}
