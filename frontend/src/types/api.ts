export interface FFmpegStatus {
  available: boolean;
  ffmpeg_path: string;
  ffprobe_path: string;
  version: string;
  error?: string;
}

export interface FFmpegDownloadProgress {
  phase: "downloading" | "extracting" | "verifying" | "ready" | "error";
  downloaded_bytes: number;
  total_bytes: number;
  percent: number;
  message: string;
  error?: string;
}

export interface ModelDownloadProgress {
  phase: "idle" | "checking" | "bootstrapping" | "downloading" | "loading" | "ready" | "cancelled" | "error";
  model_id: string;
  downloaded_bytes: number;
  total_bytes: number;
  percent: number;
  speed_mbps?: number;
  message: string;
}

export interface SidecarStatus {
  status: string;
  device: string;
  loaded_model: string;
  dim: number;
  cache_dir: string;
  base_url?: string;
  cuda_warning?: string;
  active_download?: ModelDownloadProgress;
}

export interface ModelSpec {
  id: string;
  display_name: string;
  arch: string;
  pretrained: string;
  approx_size_mb: number;
  description: string;
  recommended: boolean;
  cached: boolean;
  loaded: boolean;
}

export interface SystemHealth {
  ffmpeg: FFmpegStatus;
  sidecar_available: boolean;
  sidecar_status: SidecarStatus;
  sidecar_error?: string;
  setup_guide?: string;
  catalog: ModelSpec[];
}

export interface WorkspaceDTO {
  id: string;
  name: string;
  source_paths: string[];
  destination_path: string;
  index_existing_dest: boolean;
  apply_mode: "move" | "copy";
  max_depth: number;
  w_img: number;
  w_text: number;
  min_confidence: number;
  min_margin: number;
  perceptual_threshold: number;
  similarity_percent: number;
  ai_model: string;
  last_scanned_at?: string;
  created_at?: string;
  updated_at?: string;
}

export interface CreateWorkspaceRequest {
  name: string;
  source_paths: string[];
  destination_path: string;
  index_existing_dest: boolean;
  apply_mode?: "move" | "copy";
  max_depth?: number;
  ai_model?: string;
}

export interface ScanProgress {
  phase: string;
  processed: number;
  total: number;
  current: string;
  error_count: number;
}

export interface ScanResult {
  workspace_id: string;
  total_discovered: number;
  processed_count: number;
  by_type: Record<string, number>;
  exact_groups: number;
  perceptual_groups: number;
  ffmpeg: FFmpegStatus;
  errors?: Array<{ path: string; error: string }>;
}

export interface EmbedProgress {
  processed: number;
  total: number;
  current: string;
}

export interface EmbedSummary {
  embedded_count: number;
  skipped_cached: number;
  skipped_docs: number;
  failed_count: number;
}

export interface DuplicateMemberDTO {
  media_id: string;
  filename: string;
  source_path: string;
  media_type: string;
  is_destination_existing: boolean;
  size_bytes: number;
  width: number;
  height: number;
  date_iso: string;
  thumb_url: string;
  media_url: string;
  distance_to_keeper: number;
  decision: "keep" | "skip_on_apply" | "quarantine" | "undecided";
  duplicate_of_media_id: string;
  duplicate_of_filename: string;
  duplicate_similarity_pct: number;
}

export interface DuplicateGroupDTO {
  id: string;
  group_type: "exact" | "perceptual";
  signature_key: string;
  keeper_media_id: string;
  resolved: boolean;
  members: DuplicateMemberDTO[];
}

export interface FolderDTO {
  id: string;
  parent_id: string;
  name: string;
  description: string;
  depth: number;
  sort_order: number;
  is_system: boolean;
  has_text_vec: boolean;
  has_centroid: boolean;
  seed_count: number;
  item_count: number;
  rel_path: string;
}

export interface DeleteFolderResultDTO {
  deleted_folder_ids: string[];
  review_folder_id: string;
}

export interface RuleDTO {
  id: string;
  folder_id: string;
  priority: number;
  enabled: boolean;
  extensions: string[];
  filename_regex: string;
  min_width?: number;
  max_width?: number;
  min_height?: number;
  max_height?: number;
  date_subfolder_fmt: string;
}

export interface SaveRuleRequest {
  workspace_id: string;
  folder_id: string;
  priority: number;
  extensions: string[];
  filename_regex: string;
  min_width?: number;
  max_width?: number;
  min_height?: number;
  max_height?: number;
  date_subfolder_fmt: string;
}

export interface OrganizerItemDTO {
  media_id: string;
  filename: string;
  target_filename: string;
  extension: string;
  source_path: string;
  media_type: string;
  size_bytes: number;
  width: number;
  height: number;
  date_iso: string;
  thumb_url: string;
  media_url: string;
  folder_id: string;
  source: "rule" | "ai" | "manual" | "review" | "quarantined" | "skipped" | "duplicate" | "";
  confidence: number;
  margin: number;
  is_seed: boolean;
  is_locked: boolean;
  proposed_rel_path: string;
  has_embedding: boolean;
  duplicate_of_media_id: string;
  duplicate_of_filename: string;
  duplicate_similarity_pct: number;
  skip_on_apply: boolean;
  duplicate_decision: "keep" | "skip_on_apply" | "quarantine" | "undecided" | "";
}

export interface ClassifyRequest {
  w_img: number;
  w_text: number;
  min_confidence: number;
  min_margin: number;
  max_depth: number;
}

export interface WorkspaceViewDTO {
  workspace: WorkspaceDTO;
  folders: FolderDTO[];
  rules: RuleDTO[];
  items: OrganizerItemDTO[];
  by_source: Record<string, number>;
  total_items: number;
}

export interface TimelineItemDTO extends OrganizerItemDTO { assigned: boolean; reliable_date: boolean; latitude?: number; longitude?: number }
export interface TimelineClusterDTO { id: string; title: string; start_iso: string; end_iso: string; undated: boolean; items: TimelineItemDTO[]; label: string; confidence: number; label_available: boolean; place: string }

export interface CollisionInfo {
  media_id: string;
  original_dst: string;
  resolved_dst: string;
  is_companion: boolean;
  source_path: string;
}

export interface MissingSourceInfo {
  media_id: string;
  filename: string;
  source_path: string;
  error: string;
}

export interface BatchErrorSummary {
  message: string;
  count: number;
}

export interface DryRunPlan {
  workspace_id: string;
  mode: "move" | "copy";
  destination_path: string;
  total_files: number;
  rename_count: number;
  total_companions: number;
  total_bytes: number;
  copy_count: number;
  move_count: number;
  dest_to_dest_move_count: number;
  already_synced_count: number;
  cross_volume_count: number;
  review_count: number;
  skipped_count: number;
  quarantine_count: number;
  embedded_count: number;
  all_review_unclassified: boolean;
  by_folder: Record<string, { rel_folder: string; file_count: number; total_bytes: number }>;
  collisions?: CollisionInfo[];
  missing_sources?: MissingSourceInfo[];
}

export interface ExecProgress {
  phase: string;
  processed: number;
  total: number;
  current: string;
}

export interface ApplyBatch {
  ID: string;
  WorkspaceID: string;
  BatchType: "apply" | "quarantine" | "purge";
  ApplyMode: string;
  operation_label?: string;
  Status: "in_progress" | "applied" | "undone" | "partial";
  TotalOps: number;
  SucceededOps: number;
  FailedOps: number;
  undoable_ops: number;
  CreatedAt: string;
  UndoneAt?: string;
  top_errors?: BatchErrorSummary[];
}

export interface BatchResult {
  batch: ApplyBatch;
  succeeded: number;
  primary_succeeded: number;
  sidecar_succeeded: number;
  failed: number;
  errors?: Array<{ path: string; error: string }>;
}

export interface PurgeResult {
  batch: ApplyBatch;
  purged_files: number;
  freed_bytes: number;
  failed: number;
}

export interface UndoItemReport {
  op_id: string;
  op_type: string;
  is_companion: boolean;
  src_path: string;
  dst_path: string;
  status: string;
  reason?: string;
}

export interface UndoSummary {
  batch_id: string;
  batch_type: string;
  status: string;
  total_ops: number;
  undone_ops: number;
  skipped_missing: number;
  skipped_modified: number;
  skipped_conflict: number;
  failed_ops: number;
  items?: UndoItemReport[];
}

export interface LabelSuggestion {
  label: string;
  score: number;
  source: "clip_vocab" | "vlm";
}

export interface OllamaStatusDTO {
  available: boolean;
  endpoint: string;
  model?: string;
}

export interface AutoDiscoverRequest {
  method: "kmeans" | "hdbscan";
  n_clusters: number;
  min_cluster_size: number;
  only_unassigned: boolean;
  vlm_enabled?: boolean;
  vlm_endpoint?: string;
  vlm_model?: string;
}

export interface ClusterMediaItemDTO {
  media_id: string;
  filename: string;
  thumb_url: string;
  media_type: string;
}

export interface ClusterDraftDTO {
  cluster_id: string;
  suggested_name: string;
  candidates: LabelSuggestion[];
  item_count: number;
  sample_media_ids: string[];
  sample_thumb_urls: string[];
  media_items?: ClusterMediaItemDTO[];
  media_ids: string[];
  centroid: number[];
}

export interface AutoDiscoverPreviewDTO {
  total_embedded: number;
  naming_mode?: "ollama" | "clip_vocab";
  naming_model?: string;
  noise_media_ids: string[];
  clusters: ClusterDraftDTO[];
}

export interface ApplyAutoDiscoverRequest {
  workspace_id: string;
  clusters: ClusterDraftDTO[];
  noise_media_ids: string[];
  replace_existing: boolean;
}

export interface SemanticSearchResultDTO {
  media_id: string;
  filename: string;
  extension: string;
  source_path: string;
  media_type: string;
  size_bytes: number;
  width: number;
  height: number;
  date_iso: string;
  thumb_url: string;
  media_url: string;
  folder_id: string;
  folder_name: string;
  folder_rel_path: string;
  source: string;
  proposed_rel_path: string;
  score: number;
  similarity_pct: number;
}

export interface SemanticSearchResponseDTO {
  results: SemanticSearchResultDTO[];
  total_matches: number;
}

export interface RenamePatternRequest {
  pattern: string;
  space_replacer: "_" | "-" | "keep";
  scope: "all" | "assigned" | "folder";
  folder_id: string;
  sort_order: "date" | "filename";
  seq_start?: number;
  seq_pad_width?: number;
}

export interface RenamePreviewRow {
  media_id: string;
  thumb_url: string;
  media_url: string;
  media_type: string;
  width: number;
  height: number;
  size_bytes: number;
  src_path: string;
  current_name: string;
  new_name: string;
  dst_path: string;
  category: string;
  ai_tag: string;
  date_taken_iso: string;
  companion_count: number;
  companion_exts?: string[];
  status: "ready" | "collision_resolved" | "unchanged" | "missing_source" | "error";
  collision: boolean;
  collided_from?: string;
  status_note?: string;
}

export interface BatchRenamePreview {
  workspace_id: string;
  pattern: string;
  total_files: number;
  rename_count: number;
  unchanged_count: number;
  collision_count: number;
  missing_count: number;
  companion_count: number;
  rows: RenamePreviewRow[];
}
