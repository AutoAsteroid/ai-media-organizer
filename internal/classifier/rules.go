// Package classifier implements deterministic pre-filter routing rules,
// existing destination tree import, and the unified top-down hierarchical
// vector scorer (supporting Mode A zero-shot and Mode B few-shot centroids).
package classifier

import (
	"fmt"
	"path"
	"regexp"
	"sort"
	"strings"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

// CompiledRule pairs a persisted FolderRule with pre-normalized extensions and
// a compiled filename regular expression for fast evaluation over 10k-50k items.
type CompiledRule struct {
	Rule          db.FolderRule
	ExtensionsSet map[string]struct{}
	Regex         *regexp.Regexp
}

// CompileRules validates, compiles, and sorts enabled rules by ascending priority.
func CompileRules(rules []db.FolderRule) ([]CompiledRule, error) {
	sorted := make([]db.FolderRule, 0, len(rules))
	for _, r := range rules {
		if r.Enabled {
			sorted = append(sorted, r)
		}
	}
	sort.SliceStable(sorted, func(i, j int) bool {
		if sorted[i].Priority != sorted[j].Priority {
			return sorted[i].Priority < sorted[j].Priority
		}
		return sorted[i].CreatedAt.Before(sorted[j].CreatedAt)
	})

	out := make([]CompiledRule, 0, len(sorted))
	for _, r := range sorted {
		cr := CompiledRule{Rule: r}
		if len(r.Extensions) > 0 {
			cr.ExtensionsSet = make(map[string]struct{}, len(r.Extensions))
			for _, ext := range r.Extensions {
				norm := normalizeExt(ext)
				if norm != "" {
					cr.ExtensionsSet[norm] = struct{}{}
				}
			}
		}
		if strings.TrimSpace(r.FilenameRegex) != "" {
			re, err := regexp.Compile(r.FilenameRegex)
			if err != nil {
				return nil, fmt.Errorf("classifier: compile rule %s regex %q: %w", r.ID, r.FilenameRegex, err)
			}
			cr.Regex = re
		}
		out = append(out, cr)
	}
	return out, nil
}

// Matches returns true if item satisfies every non-nil condition on the rule.
func (cr CompiledRule) Matches(item db.MediaItem) bool {
	if len(cr.ExtensionsSet) > 0 {
		if _, ok := cr.ExtensionsSet[normalizeExt(item.Extension)]; !ok {
			return false
		}
	}
	if cr.Regex != nil && !cr.Regex.MatchString(item.Filename) {
		return false
	}

	r := cr.Rule
	if r.MinWidth != nil && (item.Width == nil || *item.Width < *r.MinWidth) {
		return false
	}
	if r.MaxWidth != nil && (item.Width == nil || *item.Width > *r.MaxWidth) {
		return false
	}
	if r.MinHeight != nil && (item.Height == nil || *item.Height < *r.MinHeight) {
		return false
	}
	if r.MaxHeight != nil && (item.Height == nil || *item.Height > *r.MaxHeight) {
		return false
	}

	if r.AspectRatioMin != nil || r.AspectRatioMax != nil {
		if item.Width == nil || item.Height == nil || *item.Height <= 0 {
			return false
		}
		ar := float64(*item.Width) / float64(*item.Height)
		if r.AspectRatioMin != nil && ar < *r.AspectRatioMin {
			return false
		}
		if r.AspectRatioMax != nil && ar > *r.AspectRatioMax {
			return false
		}
	}

	if r.DateAfter != nil || r.DateBefore != nil {
		t := effectiveItemTime(item)
		if r.DateAfter != nil && t.Before(*r.DateAfter) {
			return false
		}
		if r.DateBefore != nil && t.After(*r.DateBefore) {
			return false
		}
	}

	return true
}

// MatchFirstRule evaluates compiled rules in priority order and returns the first match.
func MatchFirstRule(item db.MediaItem, rules []CompiledRule) (CompiledRule, bool) {
	for _, cr := range rules {
		if cr.Matches(item) {
			return cr, true
		}
	}
	return CompiledRule{}, false
}

// FormatDateSubfolder expands user-friendly date tokens (e.g. "YYYY/MM" or "YYYY/MM/DD")
// using item's effective timestamp (EXIF date -> file created -> file modified).
func FormatDateSubfolder(item db.MediaItem, fmtSpec string) string {
	fmtSpec = strings.TrimSpace(fmtSpec)
	if fmtSpec == "" {
		return ""
	}
	t := effectiveItemTime(item).UTC()

	replacer := strings.NewReplacer(
		"YYYY", "2006",
		"MM", "01",
		"DD", "02",
	)
	goLayout := replacer.Replace(fmtSpec)
	formatted := t.Format(goLayout)

	// Clean path segments to prevent accidental leading/trailing slashes or traversal.
	cleaned := path.Clean(strings.ReplaceAll(formatted, `\`, "/"))
	cleaned = strings.TrimPrefix(cleaned, "/")
	if cleaned == "." || cleaned == ".." || strings.HasPrefix(cleaned, "../") {
		return ""
	}
	return cleaned
}

func effectiveItemTime(it db.MediaItem) time.Time {
	if it.ExifTakenAt != nil {
		return *it.ExifTakenAt
	}
	if it.FileCreatedAt != nil {
		return *it.FileCreatedAt
	}
	return it.FileModifiedAt
}

func normalizeExt(ext string) string {
	s := strings.ToLower(strings.TrimSpace(ext))
	if s != "" && !strings.HasPrefix(s, ".") {
		s = "." + s
	}
	return s
}
