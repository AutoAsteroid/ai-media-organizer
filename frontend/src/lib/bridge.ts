import type {
  ApplyAutoDiscoverRequest,
  ApplyBatch,
  AutoDiscoverPreviewDTO,
  AutoDiscoverRequest,
  BatchRenamePreview,
  BatchResult,
  ClassifyRequest,
  CreateWorkspaceRequest,
  DryRunPlan,
  DuplicateGroupDTO,
  EmbedSummary,
  FFmpegStatus,
  FolderDTO,
  DeleteFolderResultDTO,
  ModelDownloadProgress,
  OllamaStatusDTO,
  PurgeResult,
  RenamePatternRequest,
  RuleDTO,
  SaveRuleRequest,
  ScanResult,
  SemanticSearchResultDTO,
  SemanticSearchResponseDTO,
  SidecarStatus,
  SystemHealth,
  UndoSummary,
  WorkspaceDTO,
  WorkspaceViewDTO,
  TimelineClusterDTO,
} from "../types/api";

interface WailsServiceBinding {
  CheckForUpdate(force: boolean): Promise<UpdateCheckResult>;
  PickDirectory(title: string): Promise<string>;
  EnsureSidecarStarted(): Promise<SidecarStatus>;
  BootstrapSidecar(allowInstall: boolean): Promise<SidecarStatus>;
  GetSystemHealth(): Promise<SystemHealth>;
  DownloadFFmpeg(): Promise<FFmpegStatus>;
  EnsureModel(modelID: string, allowDownload: boolean): Promise<void>;
  CancelModelSetup(): Promise<void>;
  GetModelDownloadStatus(): Promise<ModelDownloadProgress>;
  ListWorkspaces(): Promise<WorkspaceDTO[]>;
  CreateWorkspace(req: CreateWorkspaceRequest): Promise<WorkspaceDTO>;
  RenameWorkspace(workspaceID: string, name: string): Promise<WorkspaceDTO>;
  UpdateWorkspace(dto: WorkspaceDTO): Promise<WorkspaceDTO>;
  DeleteWorkspace(workspaceID: string): Promise<void>;
  ScanWorkspace(workspaceID: string): Promise<ScanResult>;
  EmbedWorkspace(workspaceID: string, modelID: string, allowDownload: boolean): Promise<EmbedSummary>;
  GetDuplicateGroups(workspaceID: string, groupType: string): Promise<DuplicateGroupDTO[]>;
  SetDuplicateKeepRule(workspaceID: string, rule: string): Promise<void>;
  RecomputePerceptualDuplicates(workspaceID: string, similarityPercent: number): Promise<DuplicateGroupDTO[]>;
  SetDuplicateMemberDecision(groupID: string, mediaID: string, decision: string): Promise<void>;
  SetDuplicateDecisionForMedia(workspaceID: string, mediaID: string, decision: string): Promise<void>;
  QuarantineDuplicates(workspaceID: string, mediaIDs: string[]): Promise<BatchResult>;
  PurgeQuarantine(workspaceID: string, confirmed: boolean): Promise<PurgeResult>;
  GetWorkspaceView(workspaceID: string): Promise<WorkspaceViewDTO>;
  CreateFolder(workspaceID: string, parentID: string, name: string, description: string): Promise<FolderDTO>;
  RenameFolder(workspaceID: string, folderID: string, name: string, description: string): Promise<void>;
  DeleteFolder(workspaceID: string, folderID: string): Promise<DeleteFolderResultDTO>;
  ImportDestinationTree(workspaceID: string, maxDepth: number, seedFromExisting: boolean): Promise<unknown>;
  CreateRule(req: SaveRuleRequest): Promise<RuleDTO>;
  DeleteRule(workspaceID: string, ruleID: string): Promise<void>;
  ClassifyWorkspace(workspaceID: string, req: ClassifyRequest): Promise<WorkspaceViewDTO>;
  AssignManual(workspaceID: string, mediaID: string, folderID: string, markAsSeed: boolean, req: ClassifyRequest): Promise<WorkspaceViewDTO>;
  AssignManualBatch(workspaceID: string, mediaIDs: string[], folderID: string): Promise<WorkspaceViewDTO>;
  UnassignManual(workspaceID: string, mediaID: string): Promise<WorkspaceViewDTO>;
  UnassignManualBatch(workspaceID: string, mediaIDs: string[]): Promise<WorkspaceViewDTO>;
  PlanApply(workspaceID: string, mode: string, skipReview: boolean): Promise<DryRunPlan>;
  ExecuteApply(workspaceID: string, mode: string, skipReview: boolean): Promise<BatchResult>;
  ListBatches(workspaceID: string): Promise<ApplyBatch[]>;
  UndoBatch(workspaceID: string, batchID: string): Promise<UndoSummary>;
  DetectOllamaNaming(): Promise<OllamaStatusDTO>;
  DiscoverCategories(workspaceID: string, req: AutoDiscoverRequest): Promise<AutoDiscoverPreviewDTO>;
  ApplyDiscoveredCategories(req: ApplyAutoDiscoverRequest): Promise<WorkspaceViewDTO>;
  SearchSemantic(workspaceID: string, query: string, limit: number): Promise<SemanticSearchResponseDTO>;
  SearchSemanticWithMinScore(workspaceID: string, query: string, limit: number, minScore: number): Promise<SemanticSearchResponseDTO>;
  FindSimilar(workspaceID: string, mediaID: string, limit: number): Promise<SemanticSearchResultDTO[]>;
  FindSimilarWithMinScore(workspaceID: string, mediaID: string, limit: number, minScore: number): Promise<SemanticSearchResultDTO[]>;
  GetSearchSuggestions(workspaceID: string): Promise<string[]>;
  PreviewBatchRename(workspaceID: string, req: RenamePatternRequest): Promise<BatchRenamePreview>;
  StageBatchRename(workspaceID: string, req: RenamePatternRequest): Promise<number>;
  ClearStagedRenames(workspaceID: string): Promise<void>;
  GetStagedRenameCount(workspaceID: string): Promise<number>;
  GetTimeline(workspaceID: string, gapHours: number, includeResolved: boolean): Promise<TimelineClusterDTO[]>;
  RenameTimelineCluster(workspaceID: string, clusterID: string, title: string): Promise<void>;
  AssignTimelineCluster(workspaceID: string, mediaIDs: string[], folderID: string, newFolderName: string): Promise<WorkspaceViewDTO>;
}

export interface UpdateCheckResult {
  appVersion: string;
  updateAvailable: boolean;
  latestVersion: string;
  releaseUrl: string;
}

declare global {
  interface Window {
    go?: {
      app?: {
        Service?: WailsServiceBinding;
      };
    };
    runtime?: {
      EventsOn(eventName: string, callback: (data: unknown) => void): () => void;
      BrowserOpenURL(url: string): void;
      WindowFullscreen(): void;
      WindowUnfullscreen(): void;
      WindowIsFullscreen(): Promise<boolean>;
    };
  }
}

export function hasWailsBridge(): boolean {
  return Boolean(window.go?.app?.Service);
}

export function backend(): WailsServiceBinding {
  const svc = window.go?.app?.Service;
  if (!svc) {
    throw new Error("Wails desktop bridge is unavailable. Launch via the desktop app or `wails dev`.");
  }
  return svc;
}

export function subscribeEvent<T>(eventName: string, cb: (payload: T) => void): () => void {
  const fn = window.runtime?.EventsOn;
  if (!fn) {
    return () => {};
  }
  return fn(eventName, (data) => cb(data as T));
}

export function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0 B";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  let val = bytes;
  while (val >= 1024 && i < units.length - 1) {
    val /= 1024;
    i++;
  }
  return `${val.toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
}
