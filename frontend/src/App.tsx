import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Cpu,
  FolderCog,
  FolderPlus,
  HardDrive,
  History,
  Home,
  LayoutGrid,
  PenLine,
  Pencil,
  ScanSearch,
  Search,
  Sparkles,
  CopyCheck,
  Download,
  X,
} from "lucide-react";
import { backend, hasWailsBridge, subscribeEvent, type UpdateCheckResult } from "./lib/bridge";
import type {
  ApplyBatch,
  ClassifyRequest,
  DuplicateGroupDTO,
  EmbedProgress,
  FFmpegDownloadProgress,
  ScanProgress,
  SystemHealth,
  WorkspaceDTO,
  WorkspaceViewDTO,
} from "./types/api";
import { WorkspaceSetupModal } from "./components/WorkspaceSetupModal";
import { WorkspaceHome } from "./components/WorkspaceHome";
import { ModelConsentModal } from "./components/ModelConsentModal";
import { DuplicatesTab } from "./components/DuplicatesTab";
import { OrganizerSplitPane } from "./components/OrganizerSplitPane";
import { SemanticSearchTab, type FindSimilarTrigger } from "./components/SemanticSearchTab";
import { SmartRenamerTab } from "./components/SmartRenamerTab";
import { TimelineTab } from "./components/TimelineTab";
import { DryRunAndHistoryModal } from "./components/DryRunAndHistoryModal";

export default function App() {
  const [health, setHealth] = useState<SystemHealth | null>(null);
  const [updateCheck, setUpdateCheck] = useState<UpdateCheckResult>({
    appVersion: "v1.0.0",
    updateAvailable: false,
    latestVersion: "",
    releaseUrl: "",
  });
  const [updateBusy, setUpdateBusy] = useState(false);
  const [updateStatus, setUpdateStatus] = useState<"" | "up-to-date" | "failed">("");
  const [updateError, setUpdateError] = useState("");
  const updateStatusTimeoutRef = useRef<number | null>(null);
  const [workspaces, setWorkspaces] = useState<WorkspaceDTO[]>([]);
  const [activeWS, setActiveWS] = useState<WorkspaceDTO | null>(null);
  const [view, setView] = useState<WorkspaceViewDTO | null>(null);
  const [selectedManualIDs, setSelectedManualIDs] = useState<string[]>([]);
  const [dupGroups, setDupGroups] = useState<DuplicateGroupDTO[]>([]);
  const [activeTab, setActiveTab] = useState<"organizer" | "duplicates" | "search" | "renamer" | "timeline">("organizer");
  const [similarTrigger, setSimilarTrigger] = useState<FindSimilarTrigger | null>(null);

  const toggleManualSelection = useCallback((mediaID: string) => {
    setSelectedManualIDs((prev) =>
      prev.includes(mediaID) ? prev.filter((id) => id !== mediaID) : [...prev, mediaID],
    );
  }, []);

  useEffect(() => {
    setSelectedManualIDs([]);
  }, [activeWS?.id]);

  useEffect(() => {
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "F11") return;
      event.preventDefault();
      const runtime = window.runtime;
      if (!runtime) return;
      void runtime.WindowIsFullscreen().then((isFullscreen) => {
        if (isFullscreen) {
          runtime.WindowUnfullscreen();
        } else {
          runtime.WindowFullscreen();
        }
      }).catch((error) => {
        console.error("Could not toggle fullscreen:", error);
      });
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, []);

  const [showNewWS, setShowNewWS] = useState(false);
  const [editingWS, setEditingWS] = useState<WorkspaceDTO | null>(null);
  const [showModelModal, setShowModelModal] = useState(false);
  const [modelPromptPendingTask, setModelPromptPendingTask] = useState(false);
  const [applyModalTab, setApplyModalTab] = useState<"apply" | "history" | null>(null);

  const [scanProg, setScanProg] = useState<ScanProgress | null>(null);
  const [scanningWSID, setScanningWSID] = useState("");
  const [embedProg, setEmbedProg] = useState<EmbedProgress | null>(null);
  const [ffmpegDownload, setFFmpegDownload] = useState<FFmpegDownloadProgress | null>(null);
  const [aiBusy, setAiBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");

  useEffect(() => {
    if (!hasWailsBridge()) return;
    void backend().CheckForUpdate(false).then(setUpdateCheck).catch((error) => {
      console.error("Startup update check failed:", error);
      setUpdateError(error instanceof Error ? error.message : String(error));
      setUpdateStatus("failed");
      updateStatusTimeoutRef.current = window.setTimeout(() => {
        setUpdateStatus("");
        updateStatusTimeoutRef.current = null;
      }, 4000);
    });
  }, []);

  const handleCheckForUpdates = useCallback(async () => {
    if (updateStatusTimeoutRef.current !== null) {
      window.clearTimeout(updateStatusTimeoutRef.current);
      updateStatusTimeoutRef.current = null;
    }
    setUpdateBusy(true);
    setUpdateStatus("");
    setUpdateError("");
    let transientStatus: "" | "up-to-date" | "failed" = "";
    let errorMessage = "";
    try {
      const result = await backend().CheckForUpdate(true);
      setUpdateCheck(result);
      transientStatus = result.updateAvailable ? "" : "up-to-date";
    } catch (error) {
      console.error("Update check failed:", error);
      errorMessage = error instanceof Error ? error.message : String(error);
      transientStatus = "failed";
    } finally {
      setUpdateBusy(false);
    }
    setUpdateError(errorMessage);
    setUpdateStatus(transientStatus);
    if (transientStatus) {
      updateStatusTimeoutRef.current = window.setTimeout(() => {
        setUpdateStatus("");
        updateStatusTimeoutRef.current = null;
      }, transientStatus === "failed" ? 4000 : 3500);
    }
  }, []);
  const [lastSavedBatch, setLastSavedBatch] = useState<ApplyBatch | null>(null);
  const [selectedModelID, setSelectedModelID] = useState("ViT-B-32");
  const selectedModelIDRef = useRef("ViT-B-32");
  selectedModelIDRef.current = selectedModelID;
  const pendingModelWaiterRef = useRef<((loaded: boolean) => void) | null>(null);
  const didLoadModelInModalRef = useRef(false);
  const [renamingActive, setRenamingActive] = useState(false);
  const [renameDraft, setRenameDraft] = useState("");
  const wsEpochRef = useRef(0);
  const dupGroupsRefreshEpochRef = useRef(0);
  const similarityRecomputeQueueRef = useRef(Promise.resolve());
  const activeWSIDRef = useRef("");
  const autoScannedIDsRef = useRef<Set<string>>(new Set());
  const pendingAutoScanIDRef = useRef<string | null>(null);
  const scanInFlightRef = useRef("");

  const refreshHealth = useCallback(async () => {
    if (!hasWailsBridge()) return;
    const h = await backend().GetSystemHealth();
    setHealth(h);
  }, []);

  const refreshWorkspaces = useCallback(async () => {
    if (!hasWailsBridge()) return;
    const epoch = wsEpochRef.current;
    const wsList = await backend().ListWorkspaces();
    if (epoch !== wsEpochRef.current) return;
    const list = wsList || [];
    setWorkspaces(list);
    setActiveWS((prev) => {
      if (!prev) return null;
      return list.find((w) => w.id === prev.id) || null;
    });
  }, []);

  const refreshWorkspaceData = useCallback(async (wsID: string) => {
    if (!hasWailsBridge() || !wsID) return;
    const groupsEpoch = ++dupGroupsRefreshEpochRef.current;
    const [v, g, b] = await Promise.all([
      backend().GetWorkspaceView(wsID),
      backend().GetDuplicateGroups(wsID, ""),
      backend().ListBatches(wsID),
    ]);
    if (activeWSIDRef.current !== wsID) return;
    setView(v);
    if (groupsEpoch === dupGroupsRefreshEpochRef.current) setDupGroups(g || []);
    const activeApply = (b || []).find(
      (batch) =>
        batch.BatchType === "apply" &&
        (batch.Status === "applied" || batch.Status === "partial") &&
        batch.SucceededOps > 0,
    );
    setLastSavedBatch(activeApply || null);
  }, []);

  const updateWorkspaceViewLocally = useCallback((next: WorkspaceViewDTO | ((current: WorkspaceViewDTO) => WorkspaceViewDTO)) => {
    setView((current) => {
      if (!current) return current;
      const updated = typeof next === "function" ? next(current) : next;
      return current.workspace.id === updated.workspace.id ? updated : current;
    });
  }, []);

  const refreshDuplicateGroups = useCallback(async (wsID: string) => {
    if (!hasWailsBridge() || !wsID) return;
    const groupsEpoch = ++dupGroupsRefreshEpochRef.current;
    const groups = await backend().GetDuplicateGroups(wsID, "");
    if (activeWSIDRef.current !== wsID || groupsEpoch !== dupGroupsRefreshEpochRef.current) return;
    setDupGroups(groups || []);
  }, []);

  useEffect(() => {
    void refreshHealth();
    void refreshWorkspaces();
  }, [refreshHealth, refreshWorkspaces]);

  const runScanForWorkspace = useCallback(async (wsID: string) => {
    if (scanInFlightRef.current === wsID) return;
    scanInFlightRef.current = wsID;
    setScanningWSID(wsID);
    setStatusMsg("");
    let pollBusy = false;
    const livePoll = window.setInterval(() => {
      if (pollBusy || activeWSIDRef.current !== wsID) return;
      pollBusy = true;
      void refreshWorkspaceData(wsID).finally(() => {
        pollBusy = false;
      });
    }, 450);

    try {
      const res = await backend().ScanWorkspace(wsID);
      const scannedAt = new Date().toISOString();
      setWorkspaces((prev) => prev.map((w) => (w.id === wsID ? { ...w, last_scanned_at: scannedAt } : w)));
      setActiveWS((prev) => (prev && prev.id === wsID ? { ...prev, last_scanned_at: scannedAt } : prev));
      setStatusMsg(
        `Scanned ${res.processed_count} file(s): ${res.exact_groups} exact & ${res.perceptual_groups} perceptual duplicate group(s).`,
      );
      await refreshWorkspaceData(wsID);
    } catch (e) {
      setStatusMsg(`Scan error: ${String(e)}`);
    } finally {
      window.clearInterval(livePoll);
      if (scanInFlightRef.current === wsID) {
        scanInFlightRef.current = "";
      }
      setScanningWSID((prev) => (prev === wsID ? "" : prev));
      setScanProg(null);
    }
  }, [refreshWorkspaceData]);

  const activeWSID = activeWS?.id || "";
  activeWSIDRef.current = activeWSID;
  useEffect(() => {
    if (!activeWSID) return;
    // Always load the workspace shell/tree/grid immediately instead of blocking on scan completion.
    void refreshWorkspaceData(activeWSID);
    if (pendingAutoScanIDRef.current === activeWSID) {
      pendingAutoScanIDRef.current = null;
      void runScanForWorkspace(activeWSID);
    }
  }, [activeWSID, refreshWorkspaceData, runScanForWorkspace]);

  useEffect(() => {
    const u1 = subscribeEvent<ScanProgress>("scan:progress", (p) => {
      setScanProg(p.phase === "done" ? null : p);
    });
    const u2 = subscribeEvent<EmbedProgress>("embed:progress", (p) => {
      setEmbedProg(p.processed >= p.total && p.total > 0 ? null : p);
    });
    const u3 = subscribeEvent("sidecar:status", () => {
      void refreshHealth();
    });
    const u4 = subscribeEvent<FFmpegDownloadProgress>("ffmpeg:download", (p) => {
      setFFmpegDownload(p);
      if (p.phase === "ready") void refreshHealth();
    });
    return () => {
      u1();
      u2();
      u3();
      u4();
    };
  }, [refreshHealth]);

  const handleScan = async () => {
    if (!activeWS) return;
    await runScanForWorkspace(activeWS.id);
  };

  const handleDownloadFFmpeg = async () => {
    setFFmpegDownload({ phase: "downloading", downloaded_bytes: 0, total_bytes: 0, percent: 0, message: "Starting FFmpeg download..." });
    try {
      const status = await backend().DownloadFFmpeg();
      setHealth((prev) => prev ? { ...prev, ffmpeg: status } : prev);
      setFFmpegDownload({ phase: "ready", downloaded_bytes: 0, total_bytes: 0, percent: 100, message: "FFmpeg is ready" });
    } catch (e) {
      setFFmpegDownload({ phase: "error", downloaded_bytes: 0, total_bytes: 0, percent: 0, message: "FFmpeg download failed", error: String(e) });
    }
  };

  const handleModelLoadedInModal = useCallback(() => {
    didLoadModelInModalRef.current = true;
  }, []);

  const handleCloseModelModal = useCallback(() => {
    setShowModelModal(false);
    setModelPromptPendingTask(false);
    const resolve = pendingModelWaiterRef.current;
    pendingModelWaiterRef.current = null;
    const didLoad = didLoadModelInModalRef.current;
    didLoadModelInModalRef.current = false;
    if (resolve) {
      resolve(didLoad);
    }
  }, []);

  const ensureEmbeddingsReady = async (): Promise<boolean> => {
    if (!activeWS) return false;
    setStatusMsg("");
    let modelID = selectedModelIDRef.current || activeWS.ai_model || "ViT-B-32";
    let h = await backend().GetSystemHealth();
    setHealth(h);
    const modelSpec = h.catalog.find((m) => m.id === modelID);

    // Require an active AI model loaded in memory before any AI work runs;
    // prompts the user to load from cache or consent to download and resumes once ready.
    if (!h.sidecar_available || !h.sidecar_status.loaded_model || !modelSpec || !modelSpec.loaded) {
      if (pendingModelWaiterRef.current) {
        pendingModelWaiterRef.current(false);
        pendingModelWaiterRef.current = null;
      }
      didLoadModelInModalRef.current = false;
      setModelPromptPendingTask(true);
      const ready = await new Promise<boolean>((resolve) => {
        pendingModelWaiterRef.current = resolve;
        setShowModelModal(true);
      });
      if (!ready) {
        return false;
      }
      h = await backend().GetSystemHealth();
      setHealth(h);
      modelID = h.sidecar_status.loaded_model || selectedModelIDRef.current || modelID;
    }

    setAiBusy(true);
    try {
      const sum = await backend().EmbedWorkspace(activeWS.id, modelID, false);
      if (sum.embedded_count > 0) {
        setStatusMsg(`Embedded ${sum.embedded_count} item(s) (${sum.skipped_cached} cached, ${sum.skipped_docs} rule-only docs).`);
      }
      return true;
    } catch (e) {
      if (String(e).toLowerCase().includes("consent")) {
        setShowModelModal(true);
      } else {
        setStatusMsg(`AI Embed error: ${String(e)}`);
      }
      return false;
    } finally {
      setAiBusy(false);
      setEmbedProg(null);
    }
  };

  const handleEmbedAndSort = async (overrideReq?: ClassifyRequest) => {
    if (!activeWS) return;
    const ok = await ensureEmbeddingsReady();
    if (!ok) return;
    setAiBusy(true);
    try {
      const req: ClassifyRequest = overrideReq || {
        w_img: activeWS.w_img,
        w_text: activeWS.w_text,
        min_confidence: activeWS.min_confidence,
        min_margin: activeWS.min_margin,
        max_depth: activeWS.max_depth || 4,
      };
      const updatedView = await backend().ClassifyWorkspace(activeWS.id, req);
      setView(updatedView);
      setStatusMsg(
        `Virtual Preview updated: ${updatedView.by_source["ai"] || 0} AI-matched, ${updatedView.by_source["rule"] || 0} rule-matched, ${updatedView.by_source["review"] || 0} Review (no disk changes yet).`,
      );
    } catch (e) {
      setStatusMsg(`AI Sort error: ${String(e)}`);
    } finally {
      setAiBusy(false);
    }
  };

  const handleSimilarityChange = async (pct: number, keepRule: "best_visual_quality" | "highest_pixel_resolution"): Promise<void> => {
    if (!activeWS) return;
    const workspaceID = activeWS.id;
    setActiveWS((current) => current?.id === workspaceID ? { ...current, similarity_percent: pct } : current);
    const operation = similarityRecomputeQueueRef.current.catch(() => undefined).then(async () => {
      await backend().RecomputePerceptualDuplicates(workspaceID, pct);
      await backend().SetDuplicateKeepRule(workspaceID, keepRule);
      const groups = await backend().GetDuplicateGroups(workspaceID, "");
      if (activeWSIDRef.current === workspaceID) setDupGroups(groups || []);
    });
    similarityRecomputeQueueRef.current = operation.then(() => undefined, () => undefined);
    try {
      await operation;
    } catch (error) {
      if (activeWSIDRef.current === workspaceID) setStatusMsg(`Duplicate refresh failed: ${String(error)}`);
      throw error;
    }
  };

  const handleOpenWorkspace = (ws: WorkspaceDTO) => {
    setRenamingActive(false);
    setStatusMsg("");
    setActiveTab("organizer");
    setSimilarTrigger(null);
    if (activeWS?.id !== ws.id) {
      setView(null);
      setDupGroups([]);
      setLastSavedBatch(null);
    }
    if (!ws.last_scanned_at && !autoScannedIDsRef.current.has(ws.id)) {
      autoScannedIDsRef.current.add(ws.id);
      pendingAutoScanIDRef.current = ws.id;
    }
    setActiveWS(ws);
    const wsModel = ws.ai_model || "ViT-B-32";
    selectedModelIDRef.current = wsModel;
    setSelectedModelID(wsModel);
  };

  const handleGoHome = () => {
    setRenamingActive(false);
    setStatusMsg("");
    setActiveWS(null);
    setView(null);
    setDupGroups([]);
    setLastSavedBatch(null);
    setSimilarTrigger(null);
  };

  const handleRenameWorkspace = async (workspaceID: string, newName: string) => {
    wsEpochRef.current += 1;
    const updated = await backend().RenameWorkspace(workspaceID, newName);
    setWorkspaces((prev) => prev.map((w) => (w.id === workspaceID ? updated : w)));
    setActiveWS((prev) => (prev && prev.id === workspaceID ? updated : prev));
    setView((prev) => (prev && prev.workspace.id === workspaceID ? { ...prev, workspace: updated } : prev));
  };

  const handleDeleteWorkspace = async (workspaceID: string) => {
    wsEpochRef.current += 1;
    await backend().DeleteWorkspace(workspaceID);
    setWorkspaces((prev) => prev.filter((w) => w.id !== workspaceID));
    if (activeWS?.id === workspaceID) {
      handleGoHome();
    }
  };

  const saveActiveRename = async () => {
    if (!activeWS) return;
    const trimmed = renameDraft.trim();
    if (!trimmed) return;
    try {
      await handleRenameWorkspace(activeWS.id, trimmed);
      setRenamingActive(false);
    } catch (e) {
      setStatusMsg(`Rename error: ${String(e)}`);
    }
  };

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-slate-950 text-slate-100">
      {/* Top Toolbar */}
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900 px-4 py-2.5">
        <div className="flex items-center gap-3">
          <button
            onClick={handleGoHome}
            title="Return to Workspaces Home"
            className="flex items-center gap-2 rounded-lg px-1.5 py-1 font-semibold text-white transition hover:bg-slate-800"
          >
            <Sparkles className="h-5 w-5 text-indigo-400" />
            <span>AI Media Organizer</span>
          </button>

          <button
            onClick={handleGoHome}
            className={`flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-medium ${
              !activeWS ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-200 hover:bg-slate-700"
            }`}
          >
            <Home className="h-3.5 w-3.5" /> Workspaces
          </button>

          {activeWS && (
            renamingActive ? (
              <div className="flex items-center gap-1">
                <input
                  autoFocus
                  value={renameDraft}
                  onChange={(e) => setRenameDraft(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") void saveActiveRename();
                    if (e.key === "Escape") setRenamingActive(false);
                  }}
                  className="w-44 rounded-lg border border-indigo-500 bg-slate-950 px-2.5 py-1 text-xs text-white focus:outline-none"
                />
                <button
                  onClick={() => void saveActiveRename()}
                  title="Save workspace name"
                  className="rounded bg-emerald-600 p-1 text-white hover:bg-emerald-500"
                >
                  <Check className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={() => setRenamingActive(false)}
                  title="Cancel rename"
                  className="rounded bg-slate-800 p-1 text-slate-300 hover:bg-slate-700"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            ) : (
              <div className="flex items-center gap-1">
                <select
                  value={activeWS.id}
                  onChange={(e) => {
                    const found = workspaces.find((w) => w.id === e.target.value);
                    if (found) handleOpenWorkspace(found);
                  }}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                >
                  {workspaces.map((w) => (
                    <option key={w.id} value={w.id}>
                      {w.name}
                    </option>
                  ))}
                </select>
                <button
                  onClick={() => {
                    setRenameDraft(activeWS.name);
                    setRenamingActive(true);
                  }}
                  title="Rename current workspace"
                  className="rounded-lg border border-slate-700 bg-slate-800 p-1.5 text-slate-300 hover:bg-slate-700 hover:text-white"
                >
                  <Pencil className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={() => {
                    setEditingWS(activeWS);
                    setShowNewWS(true);
                  }}
                  title="Edit source & destination folders"
                  className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2 py-1.5 text-xs text-slate-200 hover:bg-slate-700 hover:text-white"
                >
                  <FolderCog className="h-3.5 w-3.5" /> Folders
                </button>
              </div>
            )
          )}

          <button
            onClick={() => {
              setEditingWS(null);
              setShowNewWS(true);
            }}
            className="flex items-center gap-1 rounded-lg bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
          >
            <FolderPlus className="h-3.5 w-3.5" /> New Workspace
          </button>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => setShowModelModal(true)}
            className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium ${
              health?.sidecar_available && health.sidecar_status.loaded_model
                ? "border-emerald-700/60 bg-emerald-950/30 text-emerald-300"
                : "border-amber-700/60 bg-amber-950/30 text-amber-300"
            }`}
          >
            <Cpu className="h-3.5 w-3.5" />
            {health?.sidecar_available
              ? health.sidecar_status.loaded_model
                ? `AI: ${health.sidecar_status.loaded_model} (${health.sidecar_status.device.toUpperCase()})`
                : `AI: ${selectedModelID} (Not Loaded)`
              : "Setup AI Model"}
          </button>

          {activeWS && (
            <>
              <div
                title={
                  lastSavedBatch
                    ? `Batch #${lastSavedBatch.ID.slice(0, 8)} saved ${lastSavedBatch.SucceededOps} operation(s) on ${new Date(lastSavedBatch.CreatedAt).toLocaleString()}`
                    : "All sorting previews happen safely in memory until you click Review & Apply to Disk"
                }
                className={`flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium ${
                  lastSavedBatch
                    ? "border-emerald-700/60 bg-emerald-950/30 text-emerald-200"
                    : "border-amber-700/60 bg-amber-950/30 text-amber-200"
                }`}
              >
                {lastSavedBatch ? (
                  <>
                    <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                    Last saved to disk: Batch #{lastSavedBatch.ID.slice(0, 8)}
                  </>
                ) : (
                  <>
                    <HardDrive className="h-3.5 w-3.5 text-amber-400" />
                    Virtual Preview Only
                  </>
                )}
              </div>

              <button
                onClick={handleScan}
                disabled={scanningWSID === activeWS.id}
                className="flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-white hover:bg-slate-700 disabled:opacity-50"
              >
                <ScanSearch className="h-3.5 w-3.5" /> {scanningWSID === activeWS.id ? "Scanning..." : "Scan"}
              </button>
              <button
                onClick={() => setApplyModalTab("apply")}
                title="Run AI Preview only organizes inside the app. Review & Apply to Disk is the only action that moves or copies files on your hard drive."
                className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
              >
                <HardDrive className="h-3.5 w-3.5" /> Review &amp; Apply to Disk
              </button>
              <button
                onClick={() => setApplyModalTab("history")}
                className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
              >
                <History className="h-3.5 w-3.5" /> Undo
              </button>
            </>
          )}
        </div>
      </header>

      {/* Health / Progress Banners */}
      {health && !health.ffmpeg.available && (
        <div className="flex flex-wrap items-center gap-3 border-b border-amber-800/50 bg-amber-950/40 px-4 py-2 text-xs text-amber-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
          <span className="min-w-64 flex-1">
            <strong>FFmpeg is missing:</strong> Images, GIFs, and documents still work normally, while video thumbnails and 3-keyframe AI sorting will be skipped.
          </span>
          <button
            onClick={() => void handleDownloadFFmpeg()}
            disabled={ffmpegDownload?.phase === "downloading" || ffmpegDownload?.phase === "extracting" || ffmpegDownload?.phase === "verifying"}
            className="flex shrink-0 items-center gap-1.5 rounded-md border border-amber-700 bg-amber-900/60 px-2.5 py-1.5 font-semibold text-amber-100 hover:bg-amber-800 disabled:cursor-wait disabled:opacity-60"
          >
            <Download className="h-3.5 w-3.5" />
            {ffmpegDownload?.phase === "downloading" ? "Downloading..." : ffmpegDownload?.phase === "extracting" || ffmpegDownload?.phase === "verifying" ? "Preparing..." : "Download FFmpeg"}
          </button>
          {(ffmpegDownload?.phase === "downloading" || ffmpegDownload?.phase === "extracting" || ffmpegDownload?.phase === "verifying") && (
            <div className="flex basis-full items-center gap-2 pl-6 text-amber-100">
              <span>{ffmpegDownload.phase === "downloading" && ffmpegDownload.total_bytes > 0 ? `${ffmpegDownload.percent.toFixed(0)}%` : ffmpegDownload.message}</span>
              <div className="h-1.5 min-w-24 flex-1 overflow-hidden rounded-full bg-amber-950">
                <div className="h-full bg-amber-400 transition-all" style={{ width: `${ffmpegDownload.total_bytes > 0 ? ffmpegDownload.percent : 8}%` }} />
              </div>
            </div>
          )}
          {ffmpegDownload?.phase === "error" && (
            <span className="basis-full pl-6 text-red-300">{ffmpegDownload.error || ffmpegDownload.message}</span>
          )}
        </div>
      )}

      {(scanProg || embedProg) && (
        <div className="border-b border-slate-800 bg-slate-900/90 px-4 py-2 text-xs">
          {scanProg && (
            <div className="flex items-center gap-3">
              <span className="text-indigo-300">Scanning ({scanProg.phase}): {scanProg.current}</span>
              <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full bg-indigo-500 transition-all"
                  style={{ width: `${scanProg.total ? (scanProg.processed / scanProg.total) * 100 : 15}%` }}
                />
              </div>
              <span className="font-mono text-slate-400">
                {scanProg.processed}/{scanProg.total}
              </span>
            </div>
          )}
          {embedProg && (
            <div className="flex items-center gap-3">
              <span className="text-emerald-300">Embedding media...</span>
              <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full bg-emerald-500 transition-all"
                  style={{ width: `${embedProg.total ? (embedProg.processed / embedProg.total) * 100 : 15}%` }}
                />
              </div>
              <span className="font-mono text-slate-400">
                {embedProg.processed}/{embedProg.total}
              </span>
            </div>
          )}
        </div>
      )}

      {statusMsg && (
        <div className="border-b border-slate-800 bg-slate-900/60 px-4 py-1.5 text-xs text-slate-300">{statusMsg}</div>
      )}

      {/* Sub-navigation Tabs */}
      {activeWS && (
        <div className="flex items-center gap-2 border-b border-slate-800 bg-slate-900/40 px-4 py-1.5">
          <button
            onClick={() => setActiveTab("organizer")}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium ${
              activeTab === "organizer" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <LayoutGrid className="h-3.5 w-3.5" /> Virtual Organizer ({view?.total_items || 0})
          </button>
          <button
            onClick={() => setActiveTab("duplicates")}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium ${
              activeTab === "duplicates" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <CopyCheck className="h-3.5 w-3.5" /> Duplicates Review ({new Set(dupGroups.flatMap(g => g.members.filter(m => m.decision !== "keep" && m.decision !== "skip_on_apply" && m.decision !== "quarantine").map(m => m.media_id))).size})
          </button>
          <button
            onClick={() => setActiveTab("search")}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium ${
              activeTab === "search" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Search className="h-3.5 w-3.5" /> Semantic Search
          </button>
          <button
            onClick={() => setActiveTab("renamer")}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium ${
              activeTab === "renamer" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <PenLine className="h-3.5 w-3.5" /> Smart Renamer
          </button>
          <button
            onClick={() => setActiveTab("timeline")}
            className={`flex items-center gap-1.5 rounded-lg px-3 py-1 text-xs font-medium ${activeTab === "timeline" ? "bg-slate-800 text-white" : "text-slate-400 hover:text-slate-200"}`}
          >Timeline &amp; Trips</button>
        </div>
      )}

      {/* Main Content */}
      <main className="flex-1 overflow-hidden">
        {!activeWS ? (
          <WorkspaceHome
            updateCheck={updateCheck}
            updateBusy={updateBusy}
            updateStatus={updateStatus}
            updateError={updateError}
            onCheckForUpdates={handleCheckForUpdates}
            onOpenUpdate={(url) => window.runtime?.BrowserOpenURL(url)}
            workspaces={workspaces}
            onOpenWorkspace={handleOpenWorkspace}
            onNewWorkspace={() => {
              setEditingWS(null);
              setShowNewWS(true);
            }}
            onEditWorkspace={(ws) => {
              setEditingWS(ws);
              setShowNewWS(true);
            }}
            onCheckModels={() => setShowModelModal(true)}
            onRenameWorkspace={handleRenameWorkspace}
            onDeleteWorkspace={handleDeleteWorkspace}
          />
        ) : activeTab === "duplicates" ? (
          <DuplicatesTab
            workspaceID={activeWS.id}
            groups={dupGroups}
            similarityPercent={activeWS.similarity_percent || 90}
            onRefresh={() => refreshWorkspaceData(activeWS.id)}
            onRefreshGroups={() => refreshDuplicateGroups(activeWS.id)}
            onSimilarityChange={handleSimilarityChange}
          />
        ) : activeTab === "renamer" ? (
          <SmartRenamerTab
            workspace={activeWS}
            folders={view?.folders || []}
            totalItems={view?.total_items || 0}
            embeddedCount={(view?.items || []).filter((it) => it.has_embedding).length}
            loadedModel={health?.sidecar_status.loaded_model || ""}
            onEnsureEmbeddings={ensureEmbeddingsReady}
            onRefresh={() => void refreshWorkspaceData(activeWS.id)}
          />
        ) : activeTab === "timeline" ? (
          <TimelineTab workspace={activeWS} folders={view?.folders || []} onRefresh={() => void refreshWorkspaceData(activeWS.id)} onEnsureEmbeddings={ensureEmbeddingsReady} />
        ) : activeTab === "search" ? (
          <SemanticSearchTab
            workspace={activeWS}
            folders={view?.folders || []}
            embeddedCount={(view?.items || []).filter((it) => it.has_embedding).length}
            loadedModel={health?.sidecar_status.loaded_model || ""}
            similarTrigger={similarTrigger}
            onEnsureEmbeddings={ensureEmbeddingsReady}
            onViewChange={setView}
            onRefresh={() => void refreshWorkspaceData(activeWS.id)}
            selectedIDs={selectedManualIDs}
            onToggleSelection={toggleManualSelection}
            onSetSelection={setSelectedManualIDs}
            onClearSelection={() => setSelectedManualIDs([])}
          />
        ) : view ? (
          <OrganizerSplitPane
            view={view}
            aiBusy={aiBusy}
            isScanning={scanningWSID === activeWS.id}
            onRunAISort={(req) => handleEmbedAndSort(req)}
            onEnsureEmbeddings={ensureEmbeddingsReady}
            onFindSimilar={(item) => {
              setSimilarTrigger({
                mediaID: item.media_id,
                filename: item.filename,
                hasEmbedding: item.has_embedding,
                nonce: Date.now() + Math.random(),
              });
              setActiveTab("search");
            }}
            onViewChange={updateWorkspaceViewLocally}
            onRefresh={() => void refreshWorkspaceData(activeWS.id)}
            selectedManualIDs={selectedManualIDs}
            onToggleManualSelection={toggleManualSelection}
            onSetManualSelection={setSelectedManualIDs}
            onClearManualSelection={() => setSelectedManualIDs([])}
          />
        ) : null}
      </main>

      <WorkspaceSetupModal
        open={showNewWS}
        workspace={editingWS}
        onClose={() => {
          setShowNewWS(false);
          setEditingWS(null);
        }}
        onCreated={(ws) => {
          wsEpochRef.current += 1;
          setWorkspaces((prev) => [ws, ...prev]);
          handleOpenWorkspace(ws);
        }}
        onUpdated={(updated, pathsChanged) => {
          wsEpochRef.current += 1;
          setWorkspaces((prev) => prev.map((w) => (w.id === updated.id ? updated : w)));
          setActiveWS((prev) => (prev && prev.id === updated.id ? updated : prev));
          setView((prev) => (prev && prev.workspace.id === updated.id ? { ...prev, workspace: updated } : prev));
          if (pathsChanged && activeWS?.id === updated.id) {
            void runScanForWorkspace(updated.id);
          }
        }}
      />

      <ModelConsentModal
        open={showModelModal}
        health={health}
        selectedModelId={selectedModelID}
        autoResumePending={modelPromptPendingTask}
        onSelectModel={(id) => {
          selectedModelIDRef.current = id;
          setSelectedModelID(id);
        }}
        onModelLoaded={handleModelLoadedInModal}
        onModelReady={refreshHealth}
        onClose={handleCloseModelModal}
      />

      {activeWS && (
        <DryRunAndHistoryModal
          open={applyModalTab !== null}
          initialTab={applyModalTab || "apply"}
          workspaceID={activeWS.id}
          defaultMode="copy"
          onClose={() => setApplyModalTab(null)}
          onAppliedOrUndone={() => void refreshWorkspaceData(activeWS.id)}
        />
      )}
    </div>
  );
}
