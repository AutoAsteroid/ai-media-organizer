package main

import (
	"context"
	"embed"
	"log"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/wailsapp/wails/v2"
	"github.com/wailsapp/wails/v2/pkg/options"
	"github.com/wailsapp/wails/v2/pkg/options/assetserver"
	wailsRuntime "github.com/wailsapp/wails/v2/pkg/runtime"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/app"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/procutil"
	"github.com/AutoAsteroid/ai-media-organizer/sidecar"
)

// AppVersion is set by release builds with -ldflags.
var AppVersion = ""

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
	if err := sidecar.ExtractTo(sidecarDir); err != nil {
		log.Fatalf("extract embedded sidecar: %v", err)
	}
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
	svc.SetAppVersion(resolveAppVersion())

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
	return ai.ManagedSidecarDir()
}

func resolveAppVersion() string {
	if version := strings.TrimSpace(AppVersion); version != "" {
		return version
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "git", "describe", "--tags", "--abbrev=0")
	procutil.ConfigureNoWindow(cmd)
	output, err := cmd.Output()
	if err == nil {
		if version := strings.TrimSpace(string(output)); version != "" {
			return version
		}
	}
	return "v0.0.0"
}
