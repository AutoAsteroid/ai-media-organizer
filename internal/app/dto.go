package app

import (
	"time"

	"github.com/AutoAsteroid/ai-media-organizer/internal/ai"
	"github.com/AutoAsteroid/ai-media-organizer/internal/classifier"
	"github.com/AutoAsteroid/ai-media-organizer/internal/db"
	"github.com/AutoAsteroid/ai-media-organizer/internal/scanner"
)

// SystemHealth reports runtime availability of ffmpeg, Python sidecar, and AI models.
type SystemHealth struct {
	FFmpeg           scanner.FFmpegStatus `json:"ffmpeg"`
	SidecarAvailable bool                 `json:"sidecar_available"`
	SidecarStatus    ai.SidecarStatus     `json:"sidecar_status"`
	SidecarError     string               `json:"sidecar_error,omitempty"`
	SetupGuide       string               `json:"setup_guide,omitempty"`
	Catalog          []ai.ModelSpec       `json:"catalog"`
}

// WorkspaceDTO is the JSON-friendly representation of db.Workspace.
type WorkspaceDTO struct {
	ID                  string   `json:"id"`
	Name                string   `json:"name"`
	SourcePaths         []string `json:"source_paths"`
	DestinationPath     string   `json:"destination_path"`
	IndexExistingDest   bool     `json:"index_existing_dest"`
	ApplyMode           string   `json:"apply_mode"`
	MaxDepth            int      `json:"max_depth"`
	WImg                float64  `json:"w_img"`
	WText               float64  `json:"w_text"`
	MinConfidence       float64  `json:"min_confidence"`
	MinMargin           float64  `json:"min_margin"`
	PerceptualThreshold int      `json:"perceptual_threshold"`
	SimilarityPercent   int      `json:"similarity_percent"`
	AIModel             string   `json:"ai_model"`
	LastScannedAt       string   `json:"last_scanned_at,omitempty"`
	CreatedAt           string   `json:"created_at"`
	UpdatedAt           string   `json:"updated_at"`
}

// CreateWorkspaceRequest specifies fields when creating a new workspace.
type CreateWorkspaceRequest struct {
	Name              string   `json:"name"`
	SourcePaths       []string `json:"source_paths"`
	DestinationPath   string   `json:"destination_path"`
	IndexExistingDest bool     `json:"index_existing_dest"`
	ApplyMode         string   `json:"apply_mode"`
	MaxDepth          int      `json:"max_depth"`
	AIModel           string   `json:"ai_model"`
}

// DuplicateMemberDTO pairs a duplicate group member decision with media metadata and thumbnail URL.
type DuplicateMemberDTO struct {
	MediaID                string `json:"media_id"`
	Filename               string `json:"filename"`
	SourcePath             string `json:"source_path"`
	MediaType              string `json:"media_type"`
	IsDestinationExisting  bool   `json:"is_destination_existing"`
	SizeBytes              int64  `json:"size_bytes"`
	Width                  int    `json:"width"`
	Height                 int    `json:"height"`
	DateISO                string `json:"date_iso"`
	ThumbURL               string `json:"thumb_url"`
	MediaURL               string `json:"media_url"`
	DistanceToKeeper       int    `json:"distance_to_keeper"`
	Decision               string `json:"decision"`
	DuplicateOfMediaID     string `json:"duplicate_of_media_id"`
	DuplicateOfFilename    string `json:"duplicate_of_filename"`
	DuplicateSimilarityPct int    `json:"duplicate_similarity_pct"`
}

// DuplicateGroupDTO bundles a duplicate group with enriched member cards for the UI.
type DuplicateGroupDTO struct {
	ID            string               `json:"id"`
	GroupType     string               `json:"group_type"`
	SignatureKey  string               `json:"signature_key"`
	KeeperMediaID string               `json:"keeper_media_id"`
	Resolved      bool                 `json:"resolved"`
	Members       []DuplicateMemberDTO `json:"members"`
}

// FolderDTO represents a category node in the left-pane virtual tree.
type FolderDTO struct {
	ID          string `json:"id"`
	ParentID    string `json:"parent_id"`
	Name        string `json:"name"`
	Description string `json:"description"`
	Depth       int    `json:"depth"`
	SortOrder   int    `json:"sort_order"`
	IsSystem    bool   `json:"is_system"`
	HasTextVec  bool   `json:"has_text_vec"`
	HasCentroid bool   `json:"has_centroid"`
	SeedCount   int    `json:"seed_count"`
	ItemCount   int    `json:"item_count"`
	RelPath     string `json:"rel_path"`
}

// DeleteFolderResultDTO supports an immediate local workspace-view update.
type DeleteFolderResultDTO struct {
	DeletedFolderIDs []string `json:"deleted_folder_ids"`
	ReviewFolderID   string   `json:"review_folder_id"`
}

// RuleDTO represents a deterministic pre-AI routing rule attached to a folder.
type RuleDTO struct {
	ID               string   `json:"id"`
	FolderID         string   `json:"folder_id"`
	Priority         int      `json:"priority"`
	Enabled          bool     `json:"enabled"`
	Extensions       []string `json:"extensions"`
	FilenameRegex    string   `json:"filename_regex"`
	MinWidth         *int     `json:"min_width,omitempty"`
	MaxWidth         *int     `json:"max_width,omitempty"`
	MinHeight        *int     `json:"min_height,omitempty"`
	MaxHeight        *int     `json:"max_height,omitempty"`
	DateSubfolderFmt string   `json:"date_subfolder_fmt"`
}

// SaveRuleRequest creates a deterministic rule on a folder.
type SaveRuleRequest struct {
	WorkspaceID      string   `json:"workspace_id"`
	FolderID         string   `json:"folder_id"`
	Priority         int      `json:"priority"`
	Extensions       []string `json:"extensions"`
	FilenameRegex    string   `json:"filename_regex"`
	MinWidth         *int     `json:"min_width,omitempty"`
	MaxWidth         *int     `json:"max_width,omitempty"`
	MinHeight        *int     `json:"min_height,omitempty"`
	MaxHeight        *int     `json:"max_height,omitempty"`
	DateSubfolderFmt string   `json:"date_subfolder_fmt"`
}

// OrganizerItemDTO represents a virtualized grid item combining MediaItem + Assignment.
type OrganizerItemDTO struct {
	MediaID                string  `json:"media_id"`
	Filename               string  `json:"filename"`
	TargetFilename         string  `json:"target_filename"`
	Extension              string  `json:"extension"`
	SourcePath             string  `json:"source_path"`
	MediaType              string  `json:"media_type"`
	SizeBytes              int64   `json:"size_bytes"`
	Width                  int     `json:"width"`
	Height                 int     `json:"height"`
	DateISO                string  `json:"date_iso"`
	ThumbURL               string  `json:"thumb_url"`
	MediaURL               string  `json:"media_url"`
	FolderID               string  `json:"folder_id"`
	Source                 string  `json:"source"` // "rule", "ai", "manual", "review", or ""
	Confidence             float64 `json:"confidence"`
	Margin                 float64 `json:"margin"`
	IsSeed                 bool    `json:"is_seed"`
	IsLocked               bool    `json:"is_locked"`
	ProposedRelPath        string  `json:"proposed_rel_path"`
	HasEmbedding           bool    `json:"has_embedding"`
	DuplicateOfMediaID     string  `json:"duplicate_of_media_id"`
	DuplicateOfFilename    string  `json:"duplicate_of_filename"`
	DuplicateSimilarityPct int     `json:"duplicate_similarity_pct"`
	SkipOnApply            bool    `json:"skip_on_apply"`
	DuplicateDecision      string  `json:"duplicate_decision"`
}

// ClassifyRequest passes live threshold/weight slider values from the UI.
type ClassifyRequest struct {
	WImg          float64 `json:"w_img"`
	WText         float64 `json:"w_text"`
	MinConfidence float64 `json:"min_confidence"`
	MinMargin     float64 `json:"min_margin"`
	MaxDepth      int     `json:"max_depth"`
}

// WorkspaceViewDTO is the complete snapshot rendered by the Split-Pane Organizer.
type WorkspaceViewDTO struct {
	Workspace  WorkspaceDTO       `json:"workspace"`
	Folders    []FolderDTO        `json:"folders"`
	Rules      []RuleDTO          `json:"rules"`
	Items      []OrganizerItemDTO `json:"items"`
	BySource   map[string]int     `json:"by_source"`
	TotalItems int                `json:"total_items"`
}

type TimelineItemDTO struct {
	OrganizerItemDTO
	Assigned     bool     `json:"assigned"`
	ReliableDate bool     `json:"reliable_date"`
	Triaged      bool     `json:"triaged"`
	Latitude     *float64 `json:"latitude,omitempty"`
	Longitude    *float64 `json:"longitude,omitempty"`
}
type TimelineClusterDTO struct {
	ID             string            `json:"id"`
	Title          string            `json:"title"`
	StartISO       string            `json:"start_iso"`
	EndISO         string            `json:"end_iso"`
	Undated        bool              `json:"undated"`
	Items          []TimelineItemDTO `json:"items"`
	Label          string            `json:"label"`
	Confidence     float64           `json:"confidence"`
	LabelAvailable bool              `json:"label_available"`
	Place          string            `json:"place"`
}

// OllamaStatusDTO reports auto-detected local Ollama vision availability.
type OllamaStatusDTO struct {
	Available bool   `json:"available"`
	Endpoint  string `json:"endpoint"`
	Model     string `json:"model,omitempty"`
}

// AutoDiscoverRequest configures Mode C clustering and auto-naming from the UI.
type AutoDiscoverRequest struct {
	Method         string `json:"method"`
	NClusters      int    `json:"n_clusters"`
	MinClusterSize int    `json:"min_cluster_size"`
	OnlyUnassigned bool   `json:"only_unassigned"`
	VLMEnabled     bool   `json:"vlm_enabled,omitempty"`
	VLMEndpoint    string `json:"vlm_endpoint,omitempty"`
	VLMModel       string `json:"vlm_model,omitempty"`
}

// ClusterMediaItemDTO describes a single media item inside a discovered cluster for scrollable preview.
type ClusterMediaItemDTO struct {
	MediaID   string `json:"media_id"`
	Filename  string `json:"filename"`
	ThumbURL  string `json:"thumb_url"`
	MediaType string `json:"media_type"`
}

// ClusterDraftDTO extends classifier.ClusterDraft with UI thumbnail URLs for preview.
type ClusterDraftDTO struct {
	ClusterID       string                `json:"cluster_id"`
	SuggestedName   string                `json:"suggested_name"`
	Candidates      []ai.LabelSuggestion  `json:"candidates"`
	ItemCount       int                   `json:"item_count"`
	SampleMediaIDs  []string              `json:"sample_media_ids"`
	SampleThumbURLs []string              `json:"sample_thumb_urls"`
	MediaItems      []ClusterMediaItemDTO `json:"media_items,omitempty"`
	MediaIDs        []string              `json:"media_ids"`
	Centroid        []float32             `json:"centroid"`
}

// AutoDiscoverPreviewDTO returns Mode C cluster drafts for user editing before creation.
type AutoDiscoverPreviewDTO struct {
	TotalEmbedded int               `json:"total_embedded"`
	NamingMode    string            `json:"naming_mode"`
	NamingModel   string            `json:"naming_model,omitempty"`
	NoiseMediaIDs []string          `json:"noise_media_ids"`
	Clusters      []ClusterDraftDTO `json:"clusters"`
}

// ApplyAutoDiscoverRequest creates/merges user-edited Mode C folders and assignments.
type ApplyAutoDiscoverRequest struct {
	WorkspaceID     string            `json:"workspace_id"`
	Clusters        []ClusterDraftDTO `json:"clusters"`
	NoiseMediaIDs   []string          `json:"noise_media_ids"`
	ReplaceExisting bool              `json:"replace_existing"`
}

// SemanticSearchResultDTO represents one matched media item from Semantic Search or Find Similar.
type SemanticSearchResultDTO struct {
	MediaID         string  `json:"media_id"`
	Filename        string  `json:"filename"`
	Extension       string  `json:"extension"`
	SourcePath      string  `json:"source_path"`
	MediaType       string  `json:"media_type"`
	SizeBytes       int64   `json:"size_bytes"`
	Width           int     `json:"width"`
	Height          int     `json:"height"`
	DateISO         string  `json:"date_iso"`
	ThumbURL        string  `json:"thumb_url"`
	MediaURL        string  `json:"media_url"`
	FolderID        string  `json:"folder_id"`
	FolderName      string  `json:"folder_name"`
	FolderRelPath   string  `json:"folder_rel_path"`
	Source          string  `json:"source"`
	ProposedRelPath string  `json:"proposed_rel_path"`
	Score           float64 `json:"score"`
	SimilarityPct   int     `json:"similarity_pct"`
}

// SemanticSearchResponseDTO reports the safety-capped results and the full number
// of workspace items that passed the requested minimum score.
type SemanticSearchResponseDTO struct {
	Results      []SemanticSearchResultDTO `json:"results"`
	TotalMatches int                       `json:"total_matches"`
}

func clusterDraftToModel(d ClusterDraftDTO) classifier.ClusterDraft {
	return classifier.ClusterDraft{
		ClusterID:      d.ClusterID,
		SuggestedName:  d.SuggestedName,
		Candidates:     d.Candidates,
		ItemCount:      d.ItemCount,
		SampleMediaIDs: d.SampleMediaIDs,
		MediaIDs:       d.MediaIDs,
		Centroid:       d.Centroid,
	}
}

func workspaceToDTO(w db.Workspace) WorkspaceDTO {
	var lastScanned string
	if w.LastScannedAt != nil {
		lastScanned = w.LastScannedAt.Format(time.RFC3339)
	}
	return WorkspaceDTO{
		ID:                  w.ID,
		Name:                w.Name,
		SourcePaths:         w.SourcePaths,
		DestinationPath:     w.DestinationPath,
		IndexExistingDest:   w.IndexExistingDest,
		ApplyMode:           string(w.ApplyMode),
		MaxDepth:            w.MaxDepth,
		WImg:                w.WImg,
		WText:               w.WText,
		MinConfidence:       w.MinConfidence,
		MinMargin:           w.MinMargin,
		PerceptualThreshold: w.PerceptualThreshold,
		SimilarityPercent:   scanner.NormalizeSimilarityPercent(scanner.MaxHammingToSimilarityPercent(w.PerceptualThreshold)),
		AIModel:             w.AIModel,
		LastScannedAt:       lastScanned,
		CreatedAt:           w.CreatedAt.Format(time.RFC3339),
		UpdatedAt:           w.UpdatedAt.Format(time.RFC3339),
	}
}
