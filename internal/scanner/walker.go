package scanner

import (
	"context"
	"io/fs"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

var defaultExtensionTypes = map[string]db.MediaType{
	// Still images
	".jpg":  db.MediaTypeImage,
	".jpeg": db.MediaTypeImage,
	".png":  db.MediaTypeImage,
	".webp": db.MediaTypeImage,
	".bmp":  db.MediaTypeImage,
	".tif":  db.MediaTypeImage,
	".tiff": db.MediaTypeImage,
	".heic": db.MediaTypeImage,
	".heif": db.MediaTypeImage,
	".avif": db.MediaTypeImage,
	".raw":  db.MediaTypeImage,
	".cr2":  db.MediaTypeImage,
	".nef":  db.MediaTypeImage,
	".arw":  db.MediaTypeImage,
	".dng":  db.MediaTypeImage,

	// Animated GIFs
	".gif": db.MediaTypeGIF,

	// Videos
	".mp4":  db.MediaTypeVideo,
	".mov":  db.MediaTypeVideo,
	".mkv":  db.MediaTypeVideo,
	".avi":  db.MediaTypeVideo,
	".webm": db.MediaTypeVideo,
	".m4v":  db.MediaTypeVideo,
	".wmv":  db.MediaTypeVideo,
	".flv":  db.MediaTypeVideo,

	// Documents (routed strictly via deterministic rules in v1)
	".pdf":  db.MediaTypeDocument,
	".txt":  db.MediaTypeDocument,
	".md":   db.MediaTypeDocument,
	".doc":  db.MediaTypeDocument,
	".docx": db.MediaTypeDocument,
	".xls":  db.MediaTypeDocument,
	".xlsx": db.MediaTypeDocument,
	".csv":  db.MediaTypeDocument,
	".ppt":  db.MediaTypeDocument,
	".pptx": db.MediaTypeDocument,
	".rtf":  db.MediaTypeDocument,
	".odt":  db.MediaTypeDocument,
}

var systemJunkNames = map[string]struct{}{
	".ds_store":                 {},
	"thumbs.db":                 {},
	"desktop.ini":               {},
	"$recycle.bin":              {},
	"system volume information": {},
	"@eadir":                    {},
}

// ClassifyExtension maps a file extension (with or without leading dot) to a MediaType,
// applying any user-supplied ExtensionOverrides first.
func ClassifyExtension(ext string, overrides map[string]db.MediaType) db.MediaType {
	norm := strings.ToLower(strings.TrimSpace(ext))
	if norm != "" && !strings.HasPrefix(norm, ".") {
		norm = "." + norm
	}
	for k, v := range overrides {
		ok := strings.ToLower(strings.TrimSpace(k))
		if ok != "" && !strings.HasPrefix(ok, ".") {
			ok = "." + ok
		}
		if ok == norm {
			return v
		}
	}
	if mt, ok := defaultExtensionTypes[norm]; ok {
		return mt
	}
	return db.MediaTypeOther
}

// DiscoveredFile holds filesystem metadata collected during directory walking
// before expensive hashing or decoding runs.
type DiscoveredFile struct {
	Path                  string
	Filename              string
	Extension             string
	MediaType             db.MediaType
	SizeBytes             int64
	ModifiedAt            time.Time
	IsDestinationExisting bool
}

// DiscoverFiles walks all configured workspace source directories and (optionally)
// the destination directory as a read-only duplicate index.
func DiscoverFiles(ctx context.Context, ws db.Workspace, cfg Config) ([]DiscoveredFile, error) {
	cfg = cfg.normalized()
	seen := make(map[string]struct{})
	var out []DiscoveredFile

	walkRoot := func(root string, isDestExisting bool) error {
		if strings.TrimSpace(root) == "" {
			return nil
		}
		absRoot, err := filepath.Abs(root)
		if err != nil {
			absRoot = filepath.Clean(root)
		}
		if _, err := os.Stat(absRoot); err != nil {
			if os.IsNotExist(err) && isDestExisting {
				// Destination may not exist yet before the first Apply.
				return nil
			}
			return err
		}
		markNestedDestination := !isDestExisting && isStrictSubdirectory(ws.DestinationPath, absRoot)

		return filepath.WalkDir(absRoot, func(path string, d fs.DirEntry, walkErr error) error {
			if err := ctx.Err(); err != nil {
				return err
			}
			if walkErr != nil {
				// Skip unreadable entries instead of aborting the entire workspace scan.
				return nil
			}

			name := d.Name()
			isRoot := canonicalPathKey(path) == canonicalPathKey(absRoot)
			lowerName := strings.ToLower(name)
			if d.IsDir() && IsInQuarantineDir(path, ws.DestinationPath) {
				return filepath.SkipDir
			}
			if isDestExisting && d.IsDir() && canonicalPathKey(filepath.Dir(path)) == canonicalPathKey(absRoot) &&
				(lowerName == "duplicates" || lowerName == "quarantined" || lowerName == "skipped" || lowerName == "review") {
				return filepath.SkipDir
			}
			if !isRoot && shouldSkipEntry(name, path, d.IsDir(), cfg) {
				if d.IsDir() {
					return filepath.SkipDir
				}
				return nil
			}

			if d.Type()&fs.ModeSymlink != 0 && !cfg.FollowSymlinks {
				if d.IsDir() {
					return filepath.SkipDir
				}
				return nil
			}

			if d.IsDir() {
				return nil
			}

			ext := strings.ToLower(filepath.Ext(name))
			if cfg.SkipCompanionSidecars && cfg.isCompanionExt(ext) {
				return nil
			}

			mt := ClassifyExtension(ext, cfg.ExtensionOverrides)
			if mt == db.MediaTypeOther {
				return nil
			}

			info, err := d.Info()
			if err != nil {
				return nil
			}
			if cfg.MaxFileSizeBytes > 0 && info.Size() > cfg.MaxFileSizeBytes {
				return nil
			}

			key := canonicalPathKey(path)
			if _, exists := seen[key]; exists {
				return nil
			}
			seen[key] = struct{}{}

			out = append(out, DiscoveredFile{
				Path:                  filepath.Clean(path),
				Filename:              name,
				Extension:             ext,
				MediaType:             mt,
				SizeBytes:             info.Size(),
				ModifiedAt:            info.ModTime().UTC(),
				IsDestinationExisting: isDestExisting || (markNestedDestination && isUnderDir(path, ws.DestinationPath)),
			})
			return nil
		})
	}

	for _, src := range ws.SourcePaths {
		if err := walkRoot(src, false); err != nil {
			return nil, err
		}
	}
	if ws.IndexExistingDest && ws.DestinationPath != "" {
		if err := walkRoot(ws.DestinationPath, true); err != nil {
			return nil, err
		}
	}
	return out, nil
}

func isStrictSubdirectory(candidate, parent string) bool {
	if strings.TrimSpace(candidate) == "" || strings.TrimSpace(parent) == "" {
		return false
	}
	absCandidate, err := filepath.Abs(candidate)
	if err != nil {
		absCandidate = filepath.Clean(candidate)
	}
	absParent, err := filepath.Abs(parent)
	if err != nil {
		absParent = filepath.Clean(parent)
	}
	return canonicalPathKey(absCandidate) != canonicalPathKey(absParent) && isUnderDir(absCandidate, absParent)
}

func shouldSkipEntry(name, fullPath string, isDir bool, cfg Config) bool {
	lowerName := strings.ToLower(name)
	if cfg.SkipHidden && strings.HasPrefix(name, ".") {
		return true
	}
	if cfg.SkipSystemJunk {
		if _, junk := systemJunkNames[lowerName]; junk {
			return true
		}
	}
	for _, pat := range cfg.IgnorePatterns {
		if pat == "" {
			continue
		}
		if matched, err := filepath.Match(strings.ToLower(pat), lowerName); err == nil && matched {
			return true
		}
		if strings.Contains(strings.ToLower(filepath.ToSlash(fullPath)), strings.ToLower(pat)) {
			return true
		}
	}
	return false
}

func canonicalPathKey(p string) string {
	clean := filepath.Clean(p)
	if runtime.GOOS == "windows" {
		return strings.ToLower(clean)
	}
	return clean
}

// IsInQuarantineDir reports whether filePath is inside the current or legacy quarantine destination.
// Such files are never re-scanned or included in perceptual/exact duplicate hashing.
func IsInQuarantineDir(filePath, destPath string) bool {
	if strings.TrimSpace(destPath) == "" {
		return false
	}
	return isUnderDir(filePath, filepath.Join(destPath, "Quarantined")) || isUnderDir(filePath, filepath.Join(destPath, "Duplicates"))
}

func isUnderDir(filePath, dirPath string) bool {
	if strings.TrimSpace(dirPath) == "" || strings.TrimSpace(filePath) == "" {
		return false
	}
	absDir, err := filepath.Abs(dirPath)
	if err != nil {
		absDir = filepath.Clean(dirPath)
	}
	absFile, err := filepath.Abs(filePath)
	if err != nil {
		absFile = filepath.Clean(filePath)
	}
	fKey := canonicalPathKey(absFile)
	dKey := canonicalPathKey(absDir)
	return fKey == dKey || strings.HasPrefix(fKey, dKey+string(filepath.Separator))
}
