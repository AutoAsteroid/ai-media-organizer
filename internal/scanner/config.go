// Package scanner discovers workspace media files, computes exact and perceptual
// hashes, generates disk-cached thumbnails and video keyframes, and clusters duplicates.
package scanner

import (
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"

	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
)

// TieBreakerCriterion identifies one rule in the auto-keep duplicate tie-breaker.
type TieBreakerCriterion string

const (
	TieExistingDest      TieBreakerCriterion = "existing_dest" // Prefer files already inside the organized destination
	TieHighestResolution TieBreakerCriterion = "resolution"    // Prefer larger width * height
	TieLargestSize       TieBreakerCriterion = "size"          // Prefer larger file byte size
	TieOldestDate        TieBreakerCriterion = "oldest_date"   // Prefer earliest EXIF / file creation date
	TieShortestPath      TieBreakerCriterion = "shortest_path" // Prefer shorter source path
)

// DefaultAutoKeepPriority returns the default keeper selection priority order.
func DefaultAutoKeepPriority() []TieBreakerCriterion {
	return []TieBreakerCriterion{
		TieExistingDest,
		TieHighestResolution,
		TieLargestSize,
		TieOldestDate,
		TieShortestPath,
	}
}

// PerceptualMatchMode controls how pHash and dHash are combined during perceptual clustering.
type PerceptualMatchMode string

const (
	// MatchPHashOnly compares 64-bit DCT perceptual hashes only.
	MatchPHashOnly PerceptualMatchMode = "phash"
	// MatchDHashOnly compares 64-bit gradient difference hashes only.
	MatchDHashOnly PerceptualMatchMode = "dhash"
	// MatchBothAll requires both pHash and dHash distances to be within MaxHamming.
	MatchBothAll PerceptualMatchMode = "both_all"
	// MatchBothAverage compares the rounded average of pHash and dHash Hamming distances.
	MatchBothAverage PerceptualMatchMode = "both_avg"
)

// SimilarityPreset provides human-friendly duplicate sensitivity presets.
type SimilarityPreset struct {
	Name              string `json:"name"`
	Label             string `json:"label"`
	SimilarityPercent int    `json:"similarity_percent"`
	MaxHamming        int    `json:"max_hamming"`
}

const MinimumPerceptualSimilarityPercent = 80

func NormalizeSimilarityPercent(percent int) int {
	if percent < MinimumPerceptualSimilarityPercent {
		return MinimumPerceptualSimilarityPercent
	}
	if percent > 100 {
		return 100
	}
	return percent
}

// SimilarityPresets returns built-in user-friendly sensitivity presets for the UI.
func SimilarityPresets() []SimilarityPreset {
	return []SimilarityPreset{
		{Name: "exact_visual", Label: "Exact Visual (100%)", SimilarityPercent: 100, MaxHamming: 0},
		{Name: "strict", Label: "Strict (90%)", SimilarityPercent: 90, MaxHamming: SimilarityPercentToMaxHamming(90)},
		{Name: "balanced", Label: "Balanced (85%)", SimilarityPercent: 85, MaxHamming: SimilarityPercentToMaxHamming(85)},
		{Name: "loose", Label: "Loose (80%)", SimilarityPercent: 80, MaxHamming: SimilarityPercentToMaxHamming(80)},
	}
}

// SimilarityPercentToMaxHamming converts a similarity percentage into a 64-bit
// Hamming distance threshold. Values below 80% are clamped to 80% (13 bits).
func SimilarityPercentToMaxHamming(percent int) int {
	percent = NormalizeSimilarityPercent(percent)
	if percent >= 100 {
		return 0
	}
	return int(math.Round(float64(100-percent) / 100.0 * 64.0))
}

// MaxHammingToSimilarityPercent converts a 0–64 Hamming distance into a 0–100% similarity score.
func MaxHammingToSimilarityPercent(maxHamming int) int {
	if maxHamming <= 0 {
		return 100
	}
	if maxHamming >= 64 {
		return 0
	}
	return int(math.Round((1.0 - float64(maxHamming)/64.0) * 100.0))
}

// PerceptualConfig controls perceptual duplicate clustering sensitivity.
type PerceptualConfig struct {
	// SimilarityPercent (0-100), when non-nil, overrides MaxHamming via SimilarityPercentToMaxHamming.
	SimilarityPercent      *int
	MaxHamming             int
	Mode                   PerceptualMatchMode
	ExcludeExactDuplicates bool // Skip grouping files that already share the exact same xxhash64
}

// EffectiveMaxHamming resolves the active 0..64 Hamming bit distance threshold.
func (p PerceptualConfig) EffectiveMaxHamming() int {
	if p.SimilarityPercent != nil {
		return SimilarityPercentToMaxHamming(*p.SimilarityPercent)
	}
	if p.MaxHamming < 0 {
		return 0
	}
	if p.MaxHamming > 64 {
		p.MaxHamming = 64
	}
	if p.MaxHamming > SimilarityPercentToMaxHamming(MinimumPerceptualSimilarityPercent) {
		return SimilarityPercentToMaxHamming(MinimumPerceptualSimilarityPercent)
	}
	return p.MaxHamming
}

// ScanProgress reports live scan metrics to UI listeners.
type ScanProgress struct {
	Phase      string `json:"phase"` // "discover", "process", "dedup", "done"
	Processed  int    `json:"processed"`
	Total      int    `json:"total"`
	Current    string `json:"current"`
	ErrorCount int    `json:"error_count"`
}

// Config holds all user-configurable scanning, thumbnail, video, and dedup options.
type Config struct {
	WorkerCount           int
	SkipHidden            bool
	SkipSystemJunk        bool
	SkipCompanionSidecars bool
	FollowSymlinks        bool
	MaxFileSizeBytes      int64 // 0 = no limit
	IgnorePatterns        []string
	ExtensionOverrides    map[string]db.MediaType
	CompanionExtensions   []string

	ThumbnailDir     string
	ThumbnailMaxDim  int // 0 disables thumbnail generation
	ThumbnailQuality int // JPEG quality 1..100

	ExtractVideoKeyframes bool
	KeyframePositions     []float64 // Normalized positions in [0.0, 1.0], e.g. [0.15, 0.50, 0.85]
	FFmpegPath            string    // Empty = app-local binary, then PATH
	FFprobePath           string    // Empty = auto-detect on PATH

	Perceptual       PerceptualConfig
	AutoKeepPriority []TieBreakerCriterion
	BatchSize        int
	ProgressFn       func(ScanProgress)
}

// DefaultConfig returns a Config initialized with safe, balanced defaults for workspaceID.
func DefaultConfig(workspaceID string) Config {
	workers := runtime.NumCPU()
	if workers < 1 {
		workers = 1
	}
	if workers > 8 {
		workers = 8
	}

	cacheBase, err := os.UserCacheDir()
	if err != nil || cacheBase == "" {
		cacheBase = os.TempDir()
	}
	thumbDir := filepath.Join(cacheBase, "ai-media-organizer", "thumbs", workspaceID)

	return Config{
		WorkerCount:           workers,
		SkipHidden:            true,
		SkipSystemJunk:        true,
		SkipCompanionSidecars: true,
		FollowSymlinks:        false,
		IgnorePatterns:        []string{"node_modules", "__pycache__", ".venv"},
		CompanionExtensions:   []string{".xmp", ".aae"},
		ThumbnailDir:          thumbDir,
		ThumbnailMaxDim:       768,
		ThumbnailQuality:      88,
		ExtractVideoKeyframes: true,
		KeyframePositions:     []float64{0.15, 0.50, 0.85},
		Perceptual: PerceptualConfig{
			MaxHamming:             SimilarityPercentToMaxHamming(90), // 6 bits (~90% similarity)
			Mode:                   MatchBothAverage,
			ExcludeExactDuplicates: true,
		},
		AutoKeepPriority: DefaultAutoKeepPriority(),
		BatchSize:        250,
	}
}

func (c Config) normalized() Config {
	if c.WorkerCount < 1 {
		c.WorkerCount = 1
	}
	if c.WorkerCount > 16 {
		c.WorkerCount = 16
	}
	if c.ThumbnailQuality <= 0 {
		c.ThumbnailQuality = 88
	}
	if c.ThumbnailQuality > 100 {
		c.ThumbnailQuality = 100
	}
	if len(c.KeyframePositions) == 0 {
		c.KeyframePositions = []float64{0.15, 0.50, 0.85}
	}
	if c.Perceptual.Mode == "" {
		c.Perceptual.Mode = MatchBothAverage
	}
	if len(c.AutoKeepPriority) == 0 {
		c.AutoKeepPriority = DefaultAutoKeepPriority()
	}
	if c.BatchSize <= 0 {
		c.BatchSize = 250
	}
	if len(c.CompanionExtensions) == 0 {
		c.CompanionExtensions = []string{".xmp", ".aae"}
	}
	return c
}

func (c Config) isCompanionExt(ext string) bool {
	ext = strings.ToLower(ext)
	for _, ce := range c.CompanionExtensions {
		if strings.ToLower(ce) == ext {
			return true
		}
	}
	return false
}
