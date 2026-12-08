// Package fsops implements the dry-run planner, move/copy apply engine with
// companion sidecar handling, duplicate quarantine/purge, and verified multi-batch undo.
package fsops

import (
	"os"
	"path/filepath"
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

// FindCompanions locates companion sidecar files (such as .xmp or .aae) in the
// same directory as mediaSrcPath sharing its basename (e.g. IMG_001.xmp) or
// full filename prefix (e.g. IMG_001.JPG.xmp).
func FindCompanions(mediaSrcPath string, companionExts []string) []CompanionFile {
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
