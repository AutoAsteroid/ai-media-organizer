package main

import (
	"context"
	"embed"
	"log"
	"os"
	"path/filepath"

	"github.com/wailsapp/wails/v2"
	"github.com/wailsapp/wails/v2/pkg/options"
	"github.com/wailsapp/wails/v2/pkg/options/assetserver"
	wailsRuntime "github.com/wailsapp/wails/v2/pkg/runtime"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/app"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

//go:embed all:frontend/dist
var assets embed.FS

func main() {
	cfgDir, err := os.UserConfigDir()
	if err != nil || cfgDir == "" {
		cfgDir = "."
	}
	dbPath := filepath.Join(cfgDir, "ai-media-organizer", "app.db")

	store, err := db.Open(dbPath)
	if err != nil {
		log.Fatalf("open sqlite db: %v", err)
	}

	sidecarDir := resolveSidecarDir()
	sidecarCfg := ai.DefaultSidecarConfig(sidecarDir)
	thumbBase := app.DefaultThumbBaseDir()

	var lifecycleCtx context.Context
	svc := app.NewService(app.ServiceConfig{
		Store:        store,
		ThumbBaseDir: thumbBase,
		SidecarCfg:   sidecarCfg,
		Emitter: func(event string, data any) {
			if lifecycleCtx != nil {
				wailsRuntime.EventsEmit(lifecycleCtx, event, data)
			}
		},
		DirPicker: func(ctx context.Context, title string) (string, error) {
			return wailsRuntime.OpenDirectoryDialog(ctx, wailsRuntime.OpenDialogOptions{
				Title: title,
			})
		},
	})

	err = wails.Run(&options.App{
		Title:     "Local AI Media Organizer",
		Width:     1400,
		Height:    880,
		MinWidth:  1080,
		MinHeight: 700,
		AssetServer: &assetserver.Options{
			Assets:  assets,
			Handler: app.NewAssetHandler(thumbBase, store),
		},
		OnStartup: func(ctx context.Context) {
			lifecycleCtx = ctx
			svc.Startup(ctx)
		},
		OnShutdown: func(ctx context.Context) {
			svc.Shutdown(ctx)
		},
		Bind: []interface{}{
			svc,
		},
	})
	if err != nil {
		log.Fatalf("wails run: %v", err)
	}
}

func resolveSidecarDir() string {
	// Prefer a local dev sidecar/.venv when running inside a configured repo checkout;
	// otherwise use the OS user cache directory where embedded files are extracted.
	if info, err := os.Stat(filepath.Join("sidecar", ".venv")); err == nil && info.IsDir() {
		return "sidecar"
	}
	return ai.ManagedSidecarDir()
}
