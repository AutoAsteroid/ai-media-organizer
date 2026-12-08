package app

import (
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strings"
)

// DefaultThumbBaseDir returns the OS cache directory root for disk-cached thumbnails.
func DefaultThumbBaseDir() string {
	base, err := os.UserCacheDir()
	if err != nil || base == "" {
		base = os.TempDir()
	}
	return filepath.Join(base, "ai-media-organizer", "thumbs")
}

// ThumbURL converts an on-disk thumbnail path into a safe AssetServer route (/thumbs/<wsID>/<file>).
func ThumbURL(workspaceID, thumbPath string) string {
	if workspaceID == "" || thumbPath == "" {
		return ""
	}
	return "/thumbs/" + workspaceID + "/" + filepath.Base(thumbPath)
}

// NewThumbnailHandler serves cached JPEG thumbnails from thumbBaseDir at
// /thumbs/<workspace_id>/<xxhash>.jpg with strict path-traversal validation.
func NewThumbnailHandler(thumbBaseDir string) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet && r.Method != http.MethodHead {
			http.NotFound(w, r)
			return
		}
		if !strings.HasPrefix(r.URL.Path, "/thumbs/") || strings.Contains(r.URL.Path, "..") {
			http.NotFound(w, r)
			return
		}
		trimmed := strings.TrimPrefix(r.URL.Path, "/thumbs/")
		cleaned := path.Clean("/" + trimmed)
		parts := strings.Split(strings.TrimPrefix(cleaned, "/"), "/")
		if len(parts) != 2 {
			http.NotFound(w, r)
			return
		}
		wsID, fileName := parts[0], parts[1]
		if !isSafeSegment(wsID) || !isSafeSegment(fileName) || !strings.HasSuffix(strings.ToLower(fileName), ".jpg") {
			http.NotFound(w, r)
			return
		}
		fullPath := filepath.Join(thumbBaseDir, wsID, fileName)
		if info, err := os.Stat(fullPath); err != nil || info.IsDir() {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Cache-Control", "public, max-age=86400")
		http.ServeFile(w, r, fullPath)
	})
}

func isSafeSegment(s string) bool {
	if s == "" || s == "." || s == ".." {
		return false
	}
	return !strings.ContainsAny(s, `/\`)
}
