package app

import (
	"net/http"
	"os"
	"path"
	"path/filepath"
	"strings"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db/repo"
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

// MediaURL returns the safe AssetServer route (/media/<wsID>/<mediaID>) for full-resolution previews.
func MediaURL(workspaceID, mediaID string) string {
	if workspaceID == "" || mediaID == "" {
		return ""
	}
	return "/media/" + workspaceID + "/" + mediaID
}

// NewAssetHandler serves both cached thumbnails (/thumbs/<wsID>/<file>.jpg)
// and full-resolution scanned media (/media/<wsID>/<mediaID>) over Wails AssetServer.
func NewAssetHandler(thumbBaseDir string, store *db.Store) http.Handler {
	thumbHandler := NewThumbnailHandler(thumbBaseDir)
	var r *repo.Repo
	if store != nil {
		r = repo.New(store)
	}

	return http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		if strings.HasPrefix(req.URL.Path, "/thumbs/") {
			thumbHandler.ServeHTTP(w, req)
			return
		}
		if r == nil || !strings.HasPrefix(req.URL.Path, "/media/") || strings.Contains(req.URL.Path, "..") {
			http.NotFound(w, req)
			return
		}
		if req.Method != http.MethodGet && req.Method != http.MethodHead {
			http.NotFound(w, req)
			return
		}

		trimmed := strings.TrimPrefix(req.URL.Path, "/media/")
		cleaned := path.Clean("/" + trimmed)
		parts := strings.Split(strings.TrimPrefix(cleaned, "/"), "/")
		if len(parts) != 2 {
			http.NotFound(w, req)
			return
		}
		wsID, mediaID := parts[0], parts[1]
		if !isSafeSegment(wsID) || !isSafeSegment(mediaID) {
			http.NotFound(w, req)
			return
		}

		it, err := r.GetMediaItem(req.Context(), mediaID)
		if err != nil || it.WorkspaceID != wsID {
			http.NotFound(w, req)
			return
		}

		target := selectPreviewPath(it)
		if target == "" {
			http.NotFound(w, req)
			return
		}
		w.Header().Set("Cache-Control", "public, max-age=3600")
		http.ServeFile(w, req, target)
	})
}

func selectPreviewPath(it db.MediaItem) string {
	// Serve original full-resolution file when browser-renderable and present on disk.
	switch strings.ToLower(it.Extension) {
	case ".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".avif", ".mp4", ".webm", ".mov":
		if info, err := os.Stat(it.SourcePath); err == nil && !info.IsDir() {
			return it.SourcePath
		}
	}
	if it.ThumbPath != "" {
		if info, err := os.Stat(it.ThumbPath); err == nil && !info.IsDir() {
			return it.ThumbPath
		}
	}
	return ""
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
