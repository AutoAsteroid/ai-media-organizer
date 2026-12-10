package db

import "time"

// ApplyMode defines whether file application moves or copies source files.
type ApplyMode string

const (
	// ApplyModeCopy copies external source files to the destination, leaving originals intact (default for source -> destination).
	ApplyModeCopy ApplyMode = "copy"
	// ApplyModeMove moves source files to the destination (always enforced for destination -> destination).
	ApplyModeMove ApplyMode = "move"
)

// MediaType classifies scanned files by processing pipeline.
type MediaType string

const (
	MediaTypeImage    MediaType = "image"    // Still images: perceptual hash + CLIP/SigLIP embedding
	MediaTypeGIF      MediaType = "gif"      // Animated GIFs: middle/first frame hash + embedding
	MediaTypeVideo    MediaType = "video"    // Videos: exact hash only + 3 ffmpeg keyframes averaged
	MediaTypeDocument MediaType = "document" // Documents: routed strictly by deterministic rules
	MediaTypeOther    MediaType = "other"    // Unrecognized or non-media files
)

// MediaStatus tracks the lifecycle state of a media item in a workspace.
type MediaStatus string

const (
	MediaStatusActive      MediaStatus = "active"      // Eligible for classification and Apply
	MediaStatusQuarantined MediaStatus = "quarantined" // Moved into Quarantined/ bucket
	MediaStatusPurged      MediaStatus = "purged"      // Permanently removed from quarantine
	MediaStatusMissing     MediaStatus = "missing"     // Source file disappeared before Apply
)

// DuplicateGroupType distinguishes exact byte duplicates from perceptual matches.
type DuplicateGroupType string

const (
	DuplicateGroupExact      DuplicateGroupType = "exact"
	DuplicateGroupPerceptual DuplicateGroupType = "perceptual"
)

// DuplicateDecision records the user's or tie-breaker's choice for a duplicate member.
type DuplicateDecision string

const (
	DecisionKeep        DuplicateDecision = "keep"
	DecisionSkipOnApply DuplicateDecision = "skip_on_apply"
	DecisionQuarantine  DuplicateDecision = "quarantine"
	DecisionUndecided   DuplicateDecision = "undecided"
)

// AssignmentSource indicates which subsystem produced a virtual folder assignment.
type AssignmentSource string

const (
	SourceRule   AssignmentSource = "rule"   // Matched a deterministic folder_rule
	SourceAI     AssignmentSource = "ai"     // Scored by the hierarchical vector classifier
	SourceManual AssignmentSource = "manual" // Explicitly dragged/dropped by the user
	SourceReview AssignmentSource = "review" // Routed to Review due to low confidence or tie
)

// BatchType identifies the disk operation category of an apply_batches row.
type BatchType string

const (
	BatchTypeApply      BatchType = "apply"
	BatchTypeQuarantine BatchType = "quarantine"
	BatchTypePurge      BatchType = "purge"
)

// BatchStatus tracks execution and undo state of a disk batch.
type BatchStatus string

const (
	BatchStatusInProgress BatchStatus = "in_progress"
	BatchStatusApplied    BatchStatus = "applied"
	BatchStatusUndone     BatchStatus = "undone"
	BatchStatusPartial    BatchStatus = "partial" // Some operations skipped or failed during Apply/Undo
)

// OpType identifies an individual filesystem action recorded in operations_log.
type OpType string

const (
	OpMove          OpType = "move"
	OpCopy          OpType = "copy"
	OpQuarantineDup OpType = "quarantine_dup"
	OpMkdir         OpType = "mkdir"
	OpPurge         OpType = "purge"
)

// OpStatus tracks the applied or undone state of a logged filesystem operation.
type OpStatus string

const (
	OpStatusApplied         OpStatus = "applied"
	OpStatusUndone          OpStatus = "undone"
	OpStatusSkippedMissing  OpStatus = "skipped_missing"  // Target disappeared externally before Undo
	OpStatusSkippedModified OpStatus = "skipped_modified" // Target hash changed externally before Undo
	OpStatusSkippedConflict OpStatus = "skipped_conflict" // Original source path is now occupied on Undo
	OpStatusFailed          OpStatus = "failed"
)

// Workspace stores configuration, paths, and scoring thresholds for an organizing session.
type Workspace struct {
	ID                  string
	Name                string
	SourcePaths         []string
	DestinationPath     string
	IndexExistingDest   bool
	ApplyMode           ApplyMode
	MaxDepth            int
	WImg                float64
	WText               float64
	MinConfidence       float64
	MinMargin           float64
	PerceptualThreshold int
	AIModel             string
	VLMEnabled          bool
	VLMEndpoint         string
	VLMModel            string
	LastScannedAt       *time.Time
	CreatedAt           time.Time
	UpdatedAt           time.Time
}

// MediaItem represents a scanned file in a source directory or read-only destination index.
type MediaItem struct {
	ID                     string
	WorkspaceID            string
	SourcePath             string
	Filename               string
	TargetFilename         string
	Extension              string
	MediaType              MediaType
	IsDestinationExisting  bool
	SizeBytes              int64
	Width                  *int
	Height                 *int
	DurationMs             *int
	XXHash64               string
	PHash64                *uint64 // Stored losslessly as signed int64 in SQLite
	DHash64                *uint64 // Stored losslessly as signed int64 in SQLite
	ExifTakenAt            *time.Time
	FileCreatedAt          *time.Time
	FileModifiedAt         time.Time
	ThumbPath              string
	Status                 MediaStatus
	ScanError              string
	SkipOnApply            bool
	DuplicateOfMediaID     *string
	DuplicateOfFilename    string
	DuplicateSimilarityPct int
	DuplicateGroupType     string
	CreatedAt              time.Time
	UpdatedAt              time.Time
}

// MediaFilter narrows ListMediaItems queries.
type MediaFilter struct {
	WorkspaceID           string
	MediaType             MediaType
	Status                MediaStatus
	IsDestinationExisting *bool
	Limit                 int
	Offset                int
}

// MediaEmbedding stores an L2-normalized float32 vector for a media item.
type MediaEmbedding struct {
	MediaID   string
	ModelName string
	Dim       int
	Vector    []float32
	CreatedAt time.Time
}

// DuplicateGroup represents a cluster of exact or perceptually similar files.
type DuplicateGroup struct {
	ID            string
	WorkspaceID   string
	GroupType     DuplicateGroupType
	SignatureKey  string
	KeeperMediaID *string
	Resolved      bool
	CreatedAt     time.Time
}

// DuplicateMember links a media item to a duplicate group with its Hamming distance and decision.
type DuplicateMember struct {
	GroupID          string
	MediaID          string
	DistanceToKeeper int
	Decision         DuplicateDecision
}

// DuplicateGroupWithMembers bundles a duplicate group with all its member rows.
type DuplicateGroupWithMembers struct {
	Group   DuplicateGroup
	Members []DuplicateMember
}

// DuplicateGroupInput is passed to ReplaceDuplicateGroups to persist groups atomically.
type DuplicateGroupInput struct {
	Group   DuplicateGroup
	Members []DuplicateMember
}

// Folder represents a node in the hierarchical virtual category tree.
type Folder struct {
	ID                string
	WorkspaceID       string
	ParentID          *string
	Name              string
	Description       string
	Depth             int
	SortOrder         int
	IsSystem          bool
	TextVector        []float32
	TextVectorModel   string
	ImageCentroid     []float32
	SeedCount         int
	CentroidUpdatedAt *time.Time
	CreatedAt         time.Time
	UpdatedAt         time.Time
}

// FolderRule defines a deterministic pre-AI routing rule attached to a folder.
type FolderRule struct {
	ID               string
	FolderID         string
	WorkspaceID      string
	Priority         int
	Enabled          bool
	Extensions       []string
	FilenameRegex    string
	MinWidth         *int
	MaxWidth         *int
	MinHeight        *int
	MaxHeight        *int
	AspectRatioMin   *float64
	AspectRatioMax   *float64
	DateAfter        *time.Time
	DateBefore       *time.Time
	DateSubfolderFmt string
	CreatedAt        time.Time
}

// Assignment stores the virtual destination for a media item prior to Apply.
type Assignment struct {
	MediaID           string
	WorkspaceID       string
	FolderID          *string
	Source            AssignmentSource
	Confidence        float64
	Margin            float64
	MatchedRuleID     *string
	IsSeed            bool
	IsLocked          bool
	ProposedRelPath   string
	AppliedOutputPath string
	UpdatedAt         time.Time
}

// AssignmentFilter narrows ListAssignments queries.
type AssignmentFilter struct {
	WorkspaceID string
	FolderID    *string
	Source      AssignmentSource
	OnlySeeds   bool
}

// BatchErrorSummary aggregates distinct operation errors within a batch for UI diagnosis.
type BatchErrorSummary struct {
	Message string `json:"message"`
	Count   int    `json:"count"`
}

// ApplyBatch tracks a single Apply, Quarantine, or Purge execution for Undo.
type ApplyBatch struct {
	ID             string
	WorkspaceID    string
	BatchType      BatchType
	ApplyMode      string
	OperationLabel string `json:"operation_label,omitempty"`
	Status         BatchStatus
	TotalOps       int
	SucceededOps   int
	FailedOps      int
	UndoableOps    int `json:"undoable_ops"`
	CreatedAt      time.Time
	UndoneAt       *time.Time
	TopErrors      []BatchErrorSummary `json:"top_errors,omitempty"`
}

// OperationLog records an individual filesystem operation inside an ApplyBatch.
type OperationLog struct {
	ID                 string
	BatchID            string
	WorkspaceID        string
	MediaID            *string
	SeqNo              int
	OpType             OpType
	IsCompanion        bool
	IsOutputRelocation bool
	SrcPath            string
	DstPath            string
	ExpectedXXHash     string
	CollidedFromPath   string
	Status             OpStatus
	ErrorMessage       string
	CreatedAt          time.Time
	UndoneAt           *time.Time
}
