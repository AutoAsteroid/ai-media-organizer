import { useMemo, useRef, useState, useEffect } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  Check,
  ChevronDown,
  ChevronRight,
  FileText,
  Filter,
  Folder,
  FolderCheck,
  FolderInput,
  FolderOpen,
  FolderPlus,
  GraduationCap,
  HelpCircle,
  Lock,
  Maximize2,
  Pencil,
  Plus,
  Search,
  Sliders,
  Sparkles,
  Trash2,
  Video,
  Wand2,
  X,
} from "lucide-react";
import { backend, formatBytes, subscribeEvent } from "../lib/bridge";
import { AutoDiscoverModal } from "./AutoDiscoverModal";
import { MediaPreviewModal, type PreviewMediaItem } from "./MediaPreviewModal";
import type {
  AutoDiscoverPreviewDTO,
  AutoDiscoverRequest,
  ClassifyRequest,
  ExecProgress,
  FolderDTO,
  OllamaStatusDTO,
  OrganizerItemDTO,
  RuleDTO,
  WorkspaceViewDTO,
} from "../types/api";

interface Props {
  view: WorkspaceViewDTO;
  aiBusy?: boolean;
  isScanning?: boolean;
  onRunAISort: (req?: ClassifyRequest) => Promise<void>;
  onEnsureEmbeddings: () => Promise<boolean>;
  onFindSimilar?: (item: OrganizerItemDTO) => void;
  onViewChange: (next: WorkspaceViewDTO | ((current: WorkspaceViewDTO) => WorkspaceViewDTO)) => void;
  onRefresh: () => void;
  selectedManualIDs: string[];
  onToggleManualSelection: (mediaID: string) => void;
  onSetManualSelection: (mediaIDs: string[]) => void;
  onClearManualSelection: () => void;
}

const THRESHOLD_PRESETS = [
  { id: "lenient", label: "Lenient (16% / 1%)", minConfidence: 0.16, minMargin: 0.01 },
  { id: "balanced", label: "Balanced (20% / 2%)", minConfidence: 0.2, minMargin: 0.02 },
  { id: "strict", label: "Strict (25% / 5%)", minConfidence: 0.25, minMargin: 0.05 },
] as const;

const MIN_MATCH_HELP =
  "Minimum AI similarity required to place a file in a folder. Lower = sorts more files; higher = sends uncertain files to Review. (For CLIP/SigLIP, 18%–24% is typical.)";
const LEAD_MARGIN_HELP =
  "How far ahead the #1 folder must beat the #2 runner-up so close ties go to Review instead of guessing.";
const UNASSIGNED_TARGET = "__unassigned__";

export function OrganizerSplitPane({
  view,
  aiBusy = false,
  isScanning = false,
  onRunAISort,
  onEnsureEmbeddings,
  onFindSimilar,
  onViewChange,
  onRefresh,
  selectedManualIDs,
  onToggleManualSelection,
  onSetManualSelection,
  onClearManualSelection,
}: Props) {
  const [activeMethod, setActiveMethod] = useState<"folders" | "examples" | "discover">("folders");
  const [selectedFolderID, setSelectedFolderID] = useState<string>("all");
  const [collapsedFolderIDs, setCollapsedFolderIDs] = useState<Set<string>>(() => new Set());
  const [pendingDeleteReviewID, setPendingDeleteReviewID] = useState<string | null>(null);
  const [sourceFilter, setSourceFilter] = useState<string>("all");
  const [search, setSearch] = useState("");

  const [minConfidence, setMinConfidence] = useState(view.workspace.min_confidence);
  const [minMargin, setMinMargin] = useState(view.workspace.min_margin);
  const [wImg, setWImg] = useState(view.workspace.w_img);

  // Multi-select manual assignment state (available in every method; manual items guide Method 2)
  const [manualTargetFolderID, setManualTargetFolderID] = useState<string>("");
  const [manualBusy, setManualBusy] = useState(false);

  // Method 3: Auto-Discover embedded clustering controls
  const [clusterMethod, setClusterMethod] = useState<"kmeans" | "hdbscan">("kmeans");
  const [nClusters, setNClusters] = useState(6);
  const [minClusterSize, setMinClusterSize] = useState(4);
  const [onlyUnassigned, setOnlyUnassigned] = useState(false);
  const [ollamaStatus, setOllamaStatus] = useState<OllamaStatusDTO | null>(null);
  const [discoverProg, setDiscoverProg] = useState<ExecProgress | null>(null);
  const [discoverBusy, setDiscoverBusy] = useState(false);
  const [discoverError, setDiscoverError] = useState("");
  const [discoverPreview, setDiscoverPreview] = useState<AutoDiscoverPreviewDTO | null>(null);
  const [discoverReqSnapshot, setDiscoverReqSnapshot] = useState<AutoDiscoverRequest | null>(null);

  // Create/Rename/Import/Rule dialog states
  const [newFolderParent, setNewFolderParent] = useState<string | null>(null);
  const [newFolderName, setNewFolderName] = useState("");
  const [newFolderDesc, setNewFolderDesc] = useState("");
  const [newFolderError, setNewFolderError] = useState("");
  const [renameFolderTarget, setRenameFolderTarget] = useState<FolderDTO | null>(null);
  const [renameFolderName, setRenameFolderName] = useState("");
  const [renameFolderDesc, setRenameFolderDesc] = useState("");
  const [renameFolderError, setRenameFolderError] = useState("");
  const [ruleFolder, setRuleFolder] = useState<FolderDTO | null>(null);
  const [ruleExt, setRuleExt] = useState(".pdf, .docx");
  const [ruleRegex, setRuleRegex] = useState("");
  const [ruleMinW, setRuleMinW] = useState("");
  const [ruleDateFmt, setRuleDateFmt] = useState("YYYY/MM");
  const [draggedMediaID, setDraggedMediaID] = useState<string | null>(null);
  const [dropTargetID, setDropTargetID] = useState<string | null>(null);
  const [showAutoDiscover, setShowAutoDiscover] = useState(false);
  const [previewIndex, setPreviewIndex] = useState<number | null>(null);
  const [showThresholdHelp, setShowThresholdHelp] = useState(false);
  const reclassifyTimerRef = useRef<number | null>(null);
  const reclassifySeqRef = useRef(0);
  const pendingDeleteRefreshRef = useRef<string | null>(null);

  useEffect(() => {
    setCollapsedFolderIDs(new Set());
  }, [view.workspace.id]);

  useEffect(() => {
    if (!pendingDeleteReviewID) {
      pendingDeleteRefreshRef.current = null;
      return;
    }
    const hasReviewFolder = view.folders.some((folder) => folder.id === pendingDeleteReviewID);
    if (!hasReviewFolder && pendingDeleteRefreshRef.current !== pendingDeleteReviewID) {
      pendingDeleteRefreshRef.current = pendingDeleteReviewID;
      onRefresh();
    }
    setPendingDeleteReviewID(null);
  }, [pendingDeleteReviewID, view.folders, onRefresh]);

  useEffect(() => {
    if (reclassifyTimerRef.current !== null) return;
    setMinConfidence(view.workspace.min_confidence);
    setMinMargin(view.workspace.min_margin);
    setWImg(view.workspace.w_img);
  }, [view.workspace.id, view.workspace.min_confidence, view.workspace.min_margin, view.workspace.w_img]);

  useEffect(() => {
    if (activeMethod !== "discover") return;
    let cancelled = false;
    void backend()
      .DetectOllamaNaming()
      .then((res) => {
        if (!cancelled) setOllamaStatus(res);
      })
      .catch(() => {
        if (!cancelled) setOllamaStatus({ available: false, endpoint: "http://localhost:11434" });
      });
    return () => {
      cancelled = true;
    };
  }, [activeMethod, view.workspace.id]);

  useEffect(() => {
    const unsub = subscribeEvent<ExecProgress>("discover:progress", (p) => {
      setDiscoverProg(p.phase === "done" ? null : p);
    });
    return unsub;
  }, []);

  useEffect(() => {
    return () => {
      if (reclassifyTimerRef.current !== null) {
        window.clearTimeout(reclassifyTimerRef.current);
      }
    };
  }, []);

  const isReviewFolder = (f: FolderDTO) => {
    return f.is_system && f.name.trim().toLowerCase() === "review";
  };

  const isQuarantinedFolder = (f: FolderDTO) => f.is_system && f.name.trim().toLowerCase() === "quarantined";
  const isSkippedFolder = (f: FolderDTO) => f.is_system && f.name.trim().toLowerCase() === "skipped";
  const isTriageFolder = (f: FolderDTO) => isQuarantinedFolder(f) || isSkippedFolder(f);

  const handleSelectFolder = (folderID: string) => {
    setSelectedFolderID(folderID);
    if (folderID === "all") {
      if (sourceFilter === "review" || sourceFilter === "quarantined" || sourceFilter === "skipped") {
        setSourceFilter("all");
      }
      return;
    }
    const clicked = view.folders.find((f) => f.id === folderID);
    if (!clicked) return;
    if (isReviewFolder(clicked)) {
      setSourceFilter("review");
    } else if (isQuarantinedFolder(clicked)) {
      setSourceFilter("quarantined");
    } else if (isSkippedFolder(clicked)) {
      setSourceFilter("skipped");
    } else if (sourceFilter === "review" || sourceFilter === "quarantined" || sourceFilter === "skipped") {
      setSourceFilter("all");
    }
  };

  const handleSelectSourceFilter = (src: "all" | "rule" | "ai" | "manual" | "review" | "quarantined" | "skipped") => {
    setSourceFilter(src);
    if (src === "review") {
      const reviewFolder = view.folders.find(isReviewFolder);
      setSelectedFolderID(reviewFolder ? reviewFolder.id : "all");
      return;
    }
    if (src === "quarantined" || src === "skipped") {
      const folder = view.folders.find(src === "quarantined" ? isQuarantinedFolder : isSkippedFolder);
      setSelectedFolderID(folder ? folder.id : "all");
      return;
    }
    const currentFolder = view.folders.find((f) => f.id === selectedFolderID);
    if (currentFolder && (isReviewFolder(currentFolder) || isTriageFolder(currentFolder))) {
      setSelectedFolderID("all");
    }
  };

  useEffect(() => {
    if (selectedFolderID !== "all" && !view.folders.some((f) => f.id === selectedFolderID)) {
      setSelectedFolderID("all");
      if (sourceFilter === "review" || sourceFilter === "quarantined" || sourceFilter === "skipped") {
        setSourceFilter("all");
      }
    }
  }, [view.folders, selectedFolderID, sourceFilter]);

  const classifyOpts = (conf = minConfidence, marg = minMargin, imgWeight = wImg): ClassifyRequest => ({
    w_img: imgWeight,
    w_text: Math.max(0, 1 - imgWeight),
    min_confidence: conf,
    min_margin: marg,
    max_depth: view.workspace.max_depth || 4,
  });

  const handleSliderReclassify = (conf: number, marg: number, imgWeight: number, immediate = false) => {
    setMinConfidence(conf);
    setMinMargin(marg);
    setWImg(imgWeight);
    if (reclassifyTimerRef.current !== null) {
      window.clearTimeout(reclassifyTimerRef.current);
      reclassifyTimerRef.current = null;
    }
    const seq = ++reclassifySeqRef.current;
    const run = async () => {
      reclassifyTimerRef.current = null;
      if (!view.items.some((it) => it.has_embedding)) {
        const ready = await onEnsureEmbeddings();
        if (!ready) return;
      }
      const updated = await backend().ClassifyWorkspace(view.workspace.id, classifyOpts(conf, marg, imgWeight));
      if (seq === reclassifySeqRef.current) {
        onViewChange(updated);
      }
    };
    if (immediate) {
      void run();
    } else {
      reclassifyTimerRef.current = window.setTimeout(() => void run(), 150);
    }
  };

  const openNewFolderDialog = (parentID: string) => {
    setNewFolderError("");
    setNewFolderName("");
    setNewFolderDesc("");
    setNewFolderParent(parentID);
  };

  const handleCreateFolder = async () => {
    if (!newFolderName.trim()) {
      setNewFolderError("Folder name cannot be empty.");
      return;
    }
    setNewFolderError("");
    try {
      await backend().CreateFolder(view.workspace.id, newFolderParent || "", newFolderName.trim(), newFolderDesc.trim());
      setNewFolderParent(null);
      setNewFolderName("");
      setNewFolderDesc("");
      onRefresh();
    } catch (e) {
      setNewFolderError(String(e));
    }
  };

  const openRenameFolderDialog = (folder: FolderDTO) => {
    if (folder.is_system) return;
    setRenameFolderError("");
    setRenameFolderName(folder.name);
    setRenameFolderDesc(folder.description || "");
    setRenameFolderTarget(folder);
  };

  const handleRenameFolder = async () => {
    if (!renameFolderTarget) return;
    if (!renameFolderName.trim()) {
      setRenameFolderError("Folder name cannot be empty.");
      return;
    }
    setRenameFolderError("");
    try {
      await backend().RenameFolder(
        view.workspace.id,
        renameFolderTarget.id,
        renameFolderName.trim(),
        renameFolderDesc.trim(),
      );
      setRenameFolderTarget(null);
      onRefresh();
    } catch (e) {
      setRenameFolderError(String(e));
    }
  };

  const handleImportTree = async () => {
    await backend().ImportDestinationTree(view.workspace.id, view.workspace.max_depth || 4, true);
    onRefresh();
  };

  const handleDeleteFolder = async (folderID: string) => {
    const result = await backend().DeleteFolder(view.workspace.id, folderID);
    const deletedIDs = new Set(result.deleted_folder_ids || []);
    setPendingDeleteReviewID(result.review_folder_id);
    onViewChange((current) => {
      if (!current.folders.some((folder) => folder.id === result.review_folder_id)) return current;
      const sourceDeltas: Record<string, number> = {};
      let movedCount = 0;
      const items = current.items.map((item) => {
        if (!deletedIDs.has(item.folder_id)) return item;
        const oldSource = item.source || "unassigned";
        sourceDeltas[oldSource] = (sourceDeltas[oldSource] || 0) - 1;
        sourceDeltas.review = (sourceDeltas.review || 0) + 1;
        movedCount++;
        return {
          ...item,
          folder_id: result.review_folder_id,
          source: "review" as const,
          confidence: 0,
          margin: 0,
          is_seed: false,
          is_locked: false,
          proposed_rel_path: `Review/${item.filename}`,
        };
      });
      const folders = current.folders
        .filter((folder) => !deletedIDs.has(folder.id))
        .map((folder) => folder.id === result.review_folder_id
          ? { ...folder, item_count: folder.item_count + movedCount }
          : folder);
      const bySource = { ...current.by_source };
      for (const [source, delta] of Object.entries(sourceDeltas)) {
        bySource[source] = Math.max(0, (bySource[source] || 0) + delta);
      }
      const rules = current.rules.filter((rule) => !deletedIDs.has(rule.folder_id));
      return { ...current, folders, items, by_source: bySource, rules };
    });
    setCollapsedFolderIDs((current) => new Set([...current].filter((id) => !deletedIDs.has(id))));
    if (deletedIDs.has(selectedFolderID)) {
      if (view.folders.some((folder) => folder.id === result.review_folder_id)) {
        handleSelectFolder(result.review_folder_id);
      } else {
        setSelectedFolderID("all");
        setSourceFilter("all");
      }
    }
  };

  const handleAddRule = async () => {
    if (!ruleFolder) return;
    const exts = ruleExt
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
    const minW = ruleMinW.trim() ? Number(ruleMinW) : undefined;
    await backend().CreateRule({
      workspace_id: view.workspace.id,
      folder_id: ruleFolder.id,
      priority: 50,
      extensions: exts,
      filename_regex: ruleRegex.trim(),
      min_width: minW,
      date_subfolder_fmt: ruleDateFmt.trim(),
    });
    const updated = await backend().ClassifyWorkspace(view.workspace.id, classifyOpts());
    onViewChange(updated);
  };

  const handleDeleteRule = async (ruleID: string) => {
    await backend().DeleteRule(view.workspace.id, ruleID);
    const updated = await backend().ClassifyWorkspace(view.workspace.id, classifyOpts());
    onViewChange(updated);
  };

  const handleAssignToFolder = async (mediaID: string, folderID: string) => {
    const updated = await backend().AssignManual(view.workspace.id, mediaID, folderID, false, classifyOpts());
    onViewChange(updated);
  };

  const handleDiscoverAndPreview = async () => {
    setDiscoverError("");
    const ready = await onEnsureEmbeddings();
    if (!ready) return;
    setDiscoverBusy(true);
    setDiscoverProg({
      phase: "probing",
      processed: 0,
      total: 0,
      current: "Checking local Ollama & clustering media items...",
    });
    const req: AutoDiscoverRequest = {
      method: clusterMethod,
      n_clusters: nClusters,
      min_cluster_size: minClusterSize,
      only_unassigned: onlyUnassigned,
    };
    try {
      const res = await backend().DiscoverCategories(view.workspace.id, req);
      setDiscoverReqSnapshot(req);
      setDiscoverPreview(res);
      if (res.naming_mode === "ollama" && res.naming_model) {
        setOllamaStatus({ available: true, endpoint: "http://localhost:11434", model: res.naming_model });
      }
      setShowAutoDiscover(true);
    } catch (e) {
      setDiscoverError(String(e));
    } finally {
      setDiscoverBusy(false);
      setDiscoverProg(null);
    }
  };

  const itemsByFolder = useMemo(() => {
    const grouped = new Map<string, OrganizerItemDTO[]>();
    for (const item of view.items) {
      if (!item.folder_id) continue;
      const list = grouped.get(item.folder_id) || [];
      list.push(item);
      grouped.set(item.folder_id, list);
    }
    return grouped;
  }, [view.items]);

  const filteredItems = useMemo(() => {
    const q = search.trim().toLowerCase();
    const baseItems = selectedFolderID === "all" ? view.items : itemsByFolder.get(selectedFolderID) || [];
    return baseItems.filter((it) => {
      if (sourceFilter !== "all" && it.source !== sourceFilter) return false;
      if (q && !it.filename.toLowerCase().includes(q) && !it.proposed_rel_path.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [view.items, itemsByFolder, selectedFolderID, sourceFilter, search]);

  const rulesByFolder = useMemo(() => {
    const map = new Map<string, RuleDTO[]>();
    for (const r of view.rules) {
      const list = map.get(r.folder_id) || [];
      list.push(r);
      map.set(r.folder_id, list);
    }
    return map;
  }, [view.rules]);

  // Virtualized multi-column grid container
  const gridScrollRef = useRef<HTMLDivElement>(null);
  const treeScrollRef = useRef<HTMLDivElement>(null);
  const [cols, setCols] = useState(4);

  useEffect(() => {
    const el = gridScrollRef.current;
    if (!el) return;
    const updateCols = () => {
      const w = el.clientWidth;
      setCols(Math.max(2, Math.floor((w - 24) / 220)));
    };
    updateCols();
    const obs = new ResizeObserver(updateCols);
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  const rowCount = Math.ceil(filteredItems.length / cols);
  const previewItems = useMemo<PreviewMediaItem[]>(
    () =>
      filteredItems.map((it) => ({
        id: it.media_id,
        filename: it.filename,
        media_url: it.media_url,
        thumb_url: it.thumb_url,
        source_path: it.source_path,
        media_type: it.media_type,
        size_bytes: it.size_bytes,
        width: it.width,
        height: it.height,
        date_iso: it.date_iso,
        badge: it.source ? (it.source === "ai" ? `ai ${Math.round(it.confidence * 100)}%` : it.source) : undefined,
        badgeColorClass: it.source ? SOURCE_BADGE_COLORS[it.source] || "bg-slate-700 text-slate-200" : undefined,
      })),
    [filteredItems]
  );

  const rowVirtualizer = useVirtualizer({
    count: rowCount,
    getScrollElement: () => gridScrollRef.current,
    estimateSize: () => 232,
    overscan: 4,
  });

  const folderChildren = useMemo(() => {
    const children = new Map<string, FolderDTO[]>();
    for (const f of view.folders) {
      const pid = f.parent_id || "__root__";
      const list = children.get(pid) || [];
      list.push(f);
      children.set(pid, list);
    }
    for (const list of children.values()) {
      list.sort((a, b) => {
        if (a.is_system !== b.is_system) return a.is_system ? 1 : -1;
        if (a.is_system && b.is_system && a.sort_order !== b.sort_order) return a.sort_order - b.sort_order;
        return a.name.localeCompare(b.name);
      });
    }
    return children;
  }, [view.folders]);

  const sortedFolders = useMemo(() => {
    // Depth-first ordering keeps children immediately below their parent.
    const ordered: FolderDTO[] = [];
    const visit = (pid: string) => {
      for (const f of folderChildren.get(pid) || []) {
        ordered.push(f);
        visit(f.id);
      }
    };
    visit("__root__");
    return ordered;
  }, [folderChildren]);

  const visibleFolders = useMemo(() => {
    const folderByID = new Map(sortedFolders.map((folder) => [folder.id, folder]));
    return sortedFolders.filter((folder) => {
      let parentID = folder.parent_id;
      while (parentID) {
        if (collapsedFolderIDs.has(parentID)) return false;
        parentID = folderByID.get(parentID)?.parent_id || "";
      }
      return true;
    });
  }, [sortedFolders, collapsedFolderIDs]);

  const foldersWithChildren = useMemo(() => {
    const parents = new Set<string>();
    for (const folder of view.folders) {
      if (folder.parent_id) parents.add(folder.parent_id);
    }
    return parents;
  }, [view.folders]);

  const treeVirtualizer = useVirtualizer({
    count: visibleFolders.length + 1,
    getScrollElement: () => treeScrollRef.current,
    estimateSize: () => 36,
    overscan: 8,
  });

  const assignableFolders = useMemo(
    () => sortedFolders.filter((f) => !isTriageFolder(f)),
    [sortedFolders],
  );
  const effectiveManualTarget =
    manualTargetFolderID === UNASSIGNED_TARGET
      ? manualTargetFolderID
      : manualTargetFolderID && view.folders.some((f) => f.id === manualTargetFolderID && (!f.is_system || isReviewFolder(f) || isTriageFolder(f)))
      ? manualTargetFolderID
      : assignableFolders[0]?.id || UNASSIGNED_TARGET;
  const handleAssignSelectedManual = async () => {
    if (selectedManualIDs.length === 0 || !effectiveManualTarget) return;
    setManualBusy(true);
    try {
      const latestView = effectiveManualTarget === UNASSIGNED_TARGET
        ? await backend().UnassignManualBatch(view.workspace.id, selectedManualIDs)
        : await backend().AssignManualBatch(view.workspace.id, selectedManualIDs, effectiveManualTarget);
      onClearManualSelection();
      onViewChange(latestView);
    } finally {
      setManualBusy(false);
    }
  };

  return (
    <div className="flex h-full flex-col overflow-hidden">
      {/* Unified 3-Method Sorting Workflow Bar */}
      <div className="border-b border-slate-800 bg-slate-900/90 px-4 py-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="inline-flex rounded-lg border border-slate-800 bg-slate-950 p-1 text-xs">
            <button
              type="button"
              onClick={() => setActiveMethod("folders")}
              className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
                activeMethod === "folders"
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <FolderPlus className="h-3.5 w-3.5" />
              Method 1: Your Folders (AI Matches Names)
            </button>
            <button
              type="button"
              onClick={() => setActiveMethod("examples")}
              className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
                activeMethod === "examples"
                  ? "bg-emerald-600 text-white shadow-sm"
                  : "text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <GraduationCap className="h-3.5 w-3.5" />
              Method 2: Sort by Manual (Assign a Few, AI Finishes)
            </button>
            <button
              type="button"
              onClick={() => setActiveMethod("discover")}
              className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 font-medium transition ${
                activeMethod === "discover"
                  ? "bg-purple-600 text-white shadow-sm"
                  : "text-slate-300 hover:bg-slate-800 hover:text-white"
              }`}
            >
              <Wand2 className="h-3.5 w-3.5" />
              Method 3: Auto-Discover (AI Creates Folders)
            </button>
          </div>

          <span className="text-[11px] text-slate-400">
            Preview changes stay inside the app until you click <strong className="text-emerald-300">Review &amp; Apply to Disk</strong>
          </span>
        </div>

        {/* Active Method Step-by-Step Controls */}
        {activeMethod === "folders" && (
          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-950/70 px-3.5 py-2.5 text-xs">
            <p className="text-slate-300">
              Create folders on the left or load your existing output directory structure, then click{" "}
              <strong className="text-white">Run AI Preview</strong> to match files by folder name &amp; description.
            </p>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => openNewFolderDialog("")}
                className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 font-medium text-slate-200 hover:bg-slate-700"
              >
                <FolderPlus className="h-3.5 w-3.5" /> + Add Folder
              </button>
              <button
                type="button"
                onClick={handleImportTree}
                title="Scan your destination/output directory and load its existing folder structure into the Category Tree"
                className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 font-medium text-slate-200 hover:bg-slate-700"
              >
                <FolderInput className="h-3.5 w-3.5" /> Load Output Folders
              </button>
              <button
                type="button"
                disabled={aiBusy}
                onClick={() => void onRunAISort(classifyOpts())}
                title="Computes embeddings if needed and previews AI sorting in memory without touching disk"
                className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-1.5 font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {aiBusy ? "Running AI Preview..." : "Run AI Preview"}
              </button>
            </div>
          </div>
        )}

        {activeMethod === "examples" && (
          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-emerald-900/50 bg-emerald-950/20 px-3.5 py-2.5 text-xs">
            <p className="text-slate-200">
              Create your folders on the left, assign a few files into each folder and then click <strong>Sort Remaining by Manual</strong> so AI sorts the rest.
            </p>

            <div className="flex shrink-0 items-center gap-2">
              <button
                type="button"
                onClick={() => openNewFolderDialog("")}
                className="flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 font-medium text-slate-200 hover:bg-slate-700"
              >
                <FolderPlus className="h-3.5 w-3.5" /> + Add Folder
              </button>
              <button
                type="button"
                disabled={aiBusy}
                onClick={() => void onRunAISort(classifyOpts())}
                className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {aiBusy ? "Sorting..." : "Sort Remaining by Manual"}
              </button>
            </div>
          </div>
        )}

        {activeMethod === "discover" && (
          <div className="mt-2.5 space-y-2 rounded-lg border border-purple-900/50 bg-purple-950/15 px-3.5 py-2.5 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-3">
                <label className="flex items-center gap-1.5 text-slate-300">
                  <span>Algorithm:</span>
                  <select
                    value={clusterMethod}
                    onChange={(e) => setClusterMethod(e.target.value as "kmeans" | "hdbscan")}
                    className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-white"
                  >
                    <option value="kmeans">K-Means (Fixed Folder Count)</option>
                    <option value="hdbscan">HDBSCAN (Auto Folder Count)</option>
                  </select>
                </label>

                {clusterMethod === "kmeans" ? (
                  <label
                    className="flex items-center gap-1.5 text-slate-300"
                    title="Always groups your items into this exact number of folders."
                  >
                    <span>Target Folders:</span>
                    <input
                      type="range"
                      min={2}
                      max={24}
                      value={nClusters}
                      onChange={(e) => setNClusters(Number(e.target.value))}
                      className="w-20 accent-purple-500"
                    />
                    <span className="w-5 font-mono text-purple-300">{nClusters}</span>
                  </label>
                ) : (
                  <label
                    className="flex items-center gap-1.5 text-slate-300"
                    title="Smallest group of similar items required to form a folder (not the folder count). Smaller = more folders; larger = fewer, bigger folders + more items to Review."
                  >
                    <span>Min Items / Folder:</span>
                    <input
                      type="range"
                      min={2}
                      max={25}
                      value={minClusterSize}
                      onChange={(e) => setMinClusterSize(Number(e.target.value))}
                      className="w-20 accent-purple-500"
                    />
                    <span className="w-5 font-mono text-purple-300">{minClusterSize}</span>
                    <span className="text-[11px] text-slate-400">(smaller = more folders)</span>
                  </label>
                )}

                <label className="flex items-center gap-1.5 text-slate-300">
                  <input
                    type="checkbox"
                    checked={onlyUnassigned}
                    onChange={(e) => setOnlyUnassigned(e.target.checked)}
                    className="h-3.5 w-3.5 accent-purple-500"
                  />
                  Only unassigned / Review
                </label>

                {ollamaStatus?.available && ollamaStatus.model ? (
                  <span
                    title={`Local Ollama vision model "${ollamaStatus.model}" detected at ${ollamaStatus.endpoint} and will automatically name discovered folders cleanly.`}
                    className="inline-flex items-center gap-1.5 rounded-full border border-emerald-700/60 bg-emerald-950/35 px-2.5 py-1 text-[11px] font-medium text-emerald-200"
                  >
                    <Sparkles className="h-3 w-3 text-emerald-400" />
                    Folder Naming: Smart AI (Ollama • {ollamaStatus.model})
                  </span>
                ) : (
                  <span
                    title="Uses your loaded CLIP/SigLIP model to pick the best folder name from built-in visual categories. If you run Ollama locally with a vision model, the app will automatically use it for richer custom names."
                    className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-900/90 px-2.5 py-1 text-[11px] font-medium text-slate-300"
                  >
                    <Sparkles className="h-3 w-3 text-purple-400" />
                    Folder Naming: Built-in Keyword Matching
                  </span>
                )}
              </div>

              <button
                type="button"
                disabled={discoverBusy || aiBusy}
                onClick={() => void handleDiscoverAndPreview()}
                className="flex shrink-0 items-center gap-1.5 rounded-lg bg-purple-600 px-3.5 py-1.5 font-semibold text-white hover:bg-purple-500 disabled:opacity-50"
              >
                <Wand2 className="h-3.5 w-3.5" />
                {discoverBusy ? "Discovering..." : "Discover & Preview Folders"}
              </button>
            </div>
            {discoverBusy && (
              <div className="space-y-1.5 rounded-lg border border-purple-700/50 bg-slate-950/75 px-3 py-2 text-xs">
                <div className="flex items-center justify-between gap-2 text-purple-200">
                  <span className="font-medium">
                    {discoverProg?.current || "Clustering visual similarities..."}
                  </span>
                  <span className="font-mono text-[11px] text-purple-300">
                    {discoverProg && discoverProg.total > 0
                      ? discoverProg.phase === "labeling"
                        ? `${Math.min(discoverProg.processed + 1, discoverProg.total)} / ${discoverProg.total} groups`
                        : `${discoverProg.total} items`
                      : "Working..."}
                  </span>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className={`h-full bg-purple-500 transition-all duration-150 ${
                      !discoverProg || discoverProg.phase !== "labeling" || discoverProg.total === 0 ? "animate-pulse" : ""
                    }`}
                    style={{
                      width:
                        discoverProg && discoverProg.phase === "labeling" && discoverProg.total > 0
                          ? `${Math.min(100, Math.round(((discoverProg.processed + 0.5) / discoverProg.total) * 100))}%`
                          : "35%",
                    }}
                  />
                </div>
              </div>
            )}
            {discoverError && <p className="text-rose-300">{discoverError}</p>}
          </div>
        )}

        {filteredItems.length > 0 && (
          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-700/60 bg-emerald-950/35 px-3.5 py-2 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={effectiveManualTarget}
                onChange={(e) => setManualTargetFolderID(e.target.value)}
                className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-white"
              >
                <option value={UNASSIGNED_TARGET}>Unassigned</option>
                {assignableFolders.filter((f) => !isReviewFolder(f)).length === 0 ? (
                  <option value="">Create a folder first</option>
                ) : (
                  assignableFolders.filter((f) => !isReviewFolder(f)).map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.rel_path || f.name}
                    </option>
                  ))
                )}
                {view.folders.filter(isTriageFolder).map((f) => <option key={f.id} value={f.id}>{f.name}</option>)}
                {assignableFolders.filter(isReviewFolder).map((f) => (
                  <option key={f.id} value={f.id}>{f.rel_path || f.name}</option>
                ))}
              </select>
              <button type="button" disabled={manualBusy || selectedManualIDs.length === 0 || !effectiveManualTarget} onClick={() => void handleAssignSelectedManual()} className="rounded bg-emerald-600 px-2.5 py-1 font-semibold text-white disabled:opacity-50">
                {manualBusy ? "Assigning..." : <><FolderCheck className="mr-1 inline h-3.5 w-3.5" />Assign ({selectedManualIDs.length})</>}
              </button>
              <button
                type="button"
                disabled={manualBusy || filteredItems.every((item) => selectedManualIDs.includes(item.media_id))}
                onClick={() => onSetManualSelection(filteredItems.map((item) => item.media_id))}
                className="rounded px-2 py-1 text-emerald-200 hover:bg-emerald-900/60 hover:text-white disabled:opacity-40"
              >
                Select All
              </button>
              <button
                type="button"
                disabled={manualBusy || selectedManualIDs.length === 0}
                onClick={onClearManualSelection}
                className="rounded px-2 py-1 text-slate-300 hover:bg-slate-800 hover:text-white disabled:opacity-40"
              >
                Clear
              </button>
            </div>
            <span className="text-[11px] text-emerald-200/80">
              Updates virtual preview only. No disk changes yet.
            </span>
          </div>
        )}
      </div>

      <div className="flex min-h-0 flex-1 overflow-hidden">
        {/* Left Pane: Hierarchical Virtual Folder Tree */}
        <aside className="flex w-80 shrink-0 flex-col border-r border-slate-800 bg-slate-900/60">
          <div className="flex items-center justify-between border-b border-slate-800 px-3 py-2.5">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Category Tree</span>
            <div className="flex items-center gap-1">
              <button
                onClick={handleImportTree}
                title="Load the current folder structure from your destination/output directory"
                className="flex items-center gap-1 rounded bg-slate-800 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-700"
              >
                <FolderInput className="h-3.5 w-3.5" /> From Output
              </button>
              <button
                onClick={() => openNewFolderDialog("")}
                title="Add root category folder"
                className="flex items-center gap-1 rounded bg-indigo-600 px-2 py-1 text-[11px] font-medium text-white hover:bg-indigo-500"
              >
                <FolderPlus className="h-3.5 w-3.5" /> Add
              </button>
            </div>
          </div>

        <div ref={treeScrollRef} className="flex-1 overflow-y-auto p-2">
          <div style={{ height: `${treeVirtualizer.getTotalSize()}px`, position: "relative", width: "100%" }}>
          {treeVirtualizer.getVirtualItems().map((virtualRow) => {
            if (virtualRow.index === 0) {
              return (
                <button
                  key={virtualRow.key}
                  onClick={() => handleSelectFolder("all")}
                  title="Show every media item in the workspace."
                  style={{ position: "absolute", top: 0, left: 0, width: "100%", height: `${virtualRow.size}px`, transform: `translateY(${virtualRow.start}px)` }}
                  className={`flex items-center justify-between rounded-lg px-2.5 text-left text-xs ${
                    selectedFolderID === "all" ? "bg-indigo-600/20 text-indigo-200" : "text-slate-300 hover:bg-slate-800/70"
                  }`}
                >
                  <span className="flex items-center gap-1.5 font-medium">
                    <FolderOpen className="h-3.5 w-3.5 text-sky-400" />
                    All Items
                  </span>
                  <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">
                    {view.total_items}
                  </span>
                </button>
              );
            }
            const f = visibleFolders[virtualRow.index - 1];
            if (!f) return null;
            const active = selectedFolderID === f.id;
            const isTriageBucket = isTriageFolder(f);
            const isDrop = dropTargetID === f.id;
            const folderRules = rulesByFolder.get(f.id) || [];
            return (
              <div
                key={virtualRow.key}
                style={{ position: "absolute", top: 0, left: 0, width: "100%", height: `${virtualRow.size}px`, transform: `translateY(${virtualRow.start}px)`, paddingLeft: `${8 + f.depth * 14}px` }}
                onDragOver={(e) => {
                  e.preventDefault();
                  setDropTargetID(f.id);
                }}
                onDragLeave={() => setDropTargetID(null)}
                onDrop={(e) => {
                  e.preventDefault();
                  setDropTargetID(null);
                  const mid = draggedMediaID || e.dataTransfer.getData("text/plain");
                  if (mid) void handleAssignToFolder(mid, f.id);
                }}
                className={`group flex items-center justify-between rounded-lg pr-1.5 py-1.5 text-xs transition ${
                  isDrop
                    ? "border border-indigo-400 bg-indigo-600/30 text-white"
                    : active
                      ? "bg-indigo-600/20 text-indigo-200"
                      : "text-slate-300 hover:bg-slate-800/70"
                }`}
              >
                {foldersWithChildren.has(f.id) ? (
                  <button
                    type="button"
                    onClick={(e) => {
                      e.stopPropagation();
                      setCollapsedFolderIDs((current) => {
                        const next = new Set(current);
                        if (next.has(f.id)) next.delete(f.id);
                        else next.add(f.id);
                        return next;
                      });
                    }}
                    aria-label={collapsedFolderIDs.has(f.id) ? `Expand ${f.name}` : `Collapse ${f.name}`}
                    className="mr-0.5 rounded p-0.5 text-slate-500 hover:bg-slate-700 hover:text-slate-200"
                  >
                    {collapsedFolderIDs.has(f.id) ? <ChevronRight className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
                  </button>
                ) : <span className="mr-0.5 w-4 shrink-0" />}
                <button
                  onClick={() => handleSelectFolder(f.id)}
                  onDoubleClick={() => {
                    if (!f.is_system) openRenameFolderDialog(f);
                  }}
                  title={
                    isQuarantinedFolder(f)
                      ? "Queued for Apply into Quarantined/. Reversible through Batch Undo History."
                      : isSkippedFolder(f)
                        ? "Excluded from Apply. The source file stays where it is."
                        : f.is_system
                          ? f.name
                          : `${f.rel_path || f.name} (double-click to rename)`
                  }
                  className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
                >
                  <Folder
                    className={`h-3.5 w-3.5 shrink-0 ${
                      isTriageBucket ? "text-rose-400" : f.is_system ? "text-amber-400" : "text-indigo-400"
                    }`}
                  />
                  <span className="truncate font-medium">{f.name}</span>
                  {f.seed_count > 0 && (
                    <span
                      title={`${f.seed_count} manual file(s) (also used as visual guides in Method 2)`}
                      className="rounded-full bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-medium text-emerald-300"
                    >
                      {f.seed_count} manual
                    </span>
                  )}
                  {folderRules.length > 0 && (
                    <span title={`${folderRules.length} deterministic rule(s)`} className="rounded bg-sky-500/20 px-1 text-[10px] text-sky-300">
                      R{folderRules.length}
                    </span>
                  )}
                </button>

                <div className="flex items-center gap-1">
                  {!f.is_system && (
                    <div className={`items-center gap-0.5 ${active ? "flex" : "hidden group-hover:flex"}`}>
                      <button
                        onClick={() => openRenameFolderDialog(f)}
                        title="Rename folder / edit AI hint"
                        className="rounded p-1 text-slate-400 hover:bg-slate-700 hover:text-amber-300"
                      >
                        <Pencil className="h-3 w-3" />
                      </button>
                      <button
                        onClick={() => setRuleFolder(f)}
                        title="Attach deterministic rules"
                        className="rounded p-1 text-slate-400 hover:bg-slate-700 hover:text-sky-300"
                      >
                        <Filter className="h-3 w-3" />
                      </button>
                      <button
                        onClick={() => openNewFolderDialog(f.id)}
                        title="Add subfolder"
                        className="rounded p-1 text-slate-400 hover:bg-slate-700 hover:text-white"
                      >
                        <Plus className="h-3 w-3" />
                      </button>
                      <button
                        onClick={() => handleDeleteFolder(f.id)}
                        title="Delete folder"
                        className="rounded p-1 text-slate-400 hover:bg-slate-700 hover:text-rose-400"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                  )}
                  <span className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[10px] text-slate-300">
                    {itemsByFolder.get(f.id)?.length || 0}
                  </span>
                </div>
              </div>
            );
          })}
          </div>
        </div>
      </aside>

      {/* Right Pane: Controls + Virtualized Thumbnail Grid */}
      <section className="flex min-w-0 flex-1 flex-col overflow-hidden bg-slate-950">
        <div className="relative flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/40 px-4 py-2.5">
          <div className="flex flex-wrap items-center gap-1.5">
            {(["all", "rule", "ai", "manual", "review", "quarantined", "skipped"] as const)
              .map((src) => (
                <button
                  key={src}
                  onClick={() => handleSelectSourceFilter(src)}
                  className={`rounded-lg px-2.5 py-1 text-xs font-medium capitalize ${
                    sourceFilter === src ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                  }`}
                >
                  {src === "review" ? "Review" : src === "quarantined" ? "Quarantined" : src === "skipped" ? "Skipped" : src}{" "}
                  <span className="opacity-75">
                    ({src === "all" ? view.total_items : view.by_source[src] || 0})
                  </span>
                </button>
              ))}
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-xs">
            <input
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter filename or path..."
              className="w-40 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-white placeholder:text-slate-500 focus:border-indigo-500 focus:outline-none"
            />

            <div className="flex flex-wrap items-center gap-2 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1">
              <Sliders className="h-3.5 w-3.5 shrink-0 text-indigo-400" />

              <label className="flex items-center gap-1.5" title={MIN_MATCH_HELP}>
                <span className="cursor-help text-slate-300">Min Match:</span>
                <input
                  type="range"
                  min={0}
                  max={0.8}
                  step={0.01}
                  value={minConfidence}
                  onChange={(e) => handleSliderReclassify(Number(e.target.value), minMargin, wImg)}
                  className="w-20 accent-indigo-500"
                />
                <span className="w-8 font-mono text-indigo-300">{Math.round(minConfidence * 100)}%</span>
              </label>

              <label className="ml-1 flex items-center gap-1.5" title={LEAD_MARGIN_HELP}>
                <span className="cursor-help text-slate-300">Lead Margin:</span>
                <input
                  type="range"
                  min={0}
                  max={0.3}
                  step={0.01}
                  value={minMargin}
                  onChange={(e) => handleSliderReclassify(minConfidence, Number(e.target.value), wImg)}
                  className="w-16 accent-indigo-500"
                />
                <span className="w-7 font-mono text-indigo-300">{Math.round(minMargin * 100)}%</span>
              </label>

              <div className="ml-1 flex items-center gap-1 border-l border-slate-800 pl-2">
                {THRESHOLD_PRESETS.map((p) => {
                  const active =
                    Math.round(minConfidence * 100) === Math.round(p.minConfidence * 100) &&
                    Math.round(minMargin * 100) === Math.round(p.minMargin * 100);
                  return (
                    <button
                      key={p.id}
                      type="button"
                      onClick={() => handleSliderReclassify(p.minConfidence, p.minMargin, wImg, true)}
                      className={`rounded px-2 py-0.5 text-[11px] font-medium transition ${
                        active ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                      }`}
                    >
                      {p.label}
                    </button>
                  );
                })}
              </div>

              <button
                type="button"
                onClick={() => setShowThresholdHelp((v) => !v)}
                title="Explain Min Match & Lead Margin thresholds"
                className={`rounded p-1 transition ${
                  showThresholdHelp ? "bg-indigo-600 text-white" : "text-slate-400 hover:bg-slate-800 hover:text-white"
                }`}
              >
                <HelpCircle className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>

          {showThresholdHelp && (
            <div className="absolute right-4 top-full z-30 mt-1 w-full max-w-md rounded-xl border border-slate-700 bg-slate-900 p-3.5 text-xs text-slate-300 shadow-2xl">
              <div className="mb-2 flex items-center justify-between">
                <span className="font-semibold text-white">AI Threshold Controls</span>
                <button
                  type="button"
                  onClick={() => setShowThresholdHelp(false)}
                  className="rounded p-0.5 text-slate-400 hover:bg-slate-800 hover:text-white"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
              <div className="space-y-2 leading-relaxed">
                <p>
                  <strong className="text-indigo-300">Min Match (Confidence):</strong> {MIN_MATCH_HELP}
                </p>
                <p>
                  <strong className="text-indigo-300">Lead Margin:</strong> {LEAD_MARGIN_HELP}
                </p>
              </div>
            </div>
          )}
        </div>

        <div ref={gridScrollRef} className="flex-1 overflow-y-auto p-3">
          {filteredItems.length === 0 ? (
            <div className="flex h-64 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 text-slate-400">
              <Sparkles className={`mb-2 h-7 w-7 ${isScanning ? "animate-pulse text-indigo-400" : "text-slate-600"}`} />
              <p className="text-sm">
                {isScanning ? "Scanning workspace folders..." : "No media items match this filter."}
              </p>
              <p className="mt-1 text-xs text-slate-500">
                {isScanning
                  ? "File previews will appear here live as folders are indexed."
                  : "Click Scan in the top bar or adjust filters."}
              </p>
            </div>
          ) : (
            <div style={{ height: `${rowVirtualizer.getTotalSize()}px`, position: "relative", width: "100%" }}>
              {rowVirtualizer.getVirtualItems().map((vRow) => {
                const start = vRow.index * cols;
                const rowItems = filteredItems.slice(start, start + cols);
                return (
                  <div
                    key={vRow.key}
                    style={{
                      position: "absolute",
                      top: 0,
                      left: 0,
                      width: "100%",
                      height: `${vRow.size}px`,
                      transform: `translateY(${vRow.start}px)`,
                      display: "grid",
                      gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))`,
                      gap: "12px",
                    }}
                  >
                    {rowItems.map((it, colIdx) => (
                      <MediaCard
                        key={it.media_id}
                        item={it}
                        selectable
                        selected={selectedManualIDs.includes(it.media_id)}
                        onToggleSelect={() => onToggleManualSelection(it.media_id)}
                        onFindSimilar={onFindSimilar ? () => onFindSimilar(it) : undefined}
                        onPreview={() => setPreviewIndex(vRow.index * cols + colIdx)}
                        onDragStart={() => setDraggedMediaID(it.media_id)}
                        onDragEnd={() => {
                          setDraggedMediaID(null);
                          setDropTargetID(null);
                        }}
                      />
                    ))}
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </section>
      </div>

      {/* Add Folder Modal */}
      {newFolderParent !== null && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div className="w-full max-w-md rounded-xl border border-slate-700 bg-slate-900 p-5">
            <h3 className="mb-3 text-base font-semibold text-white">
              {newFolderParent ? "Add Subfolder" : "Add Root Category Folder"}
            </h3>
            <div className="space-y-3 text-sm">
              <input
                autoFocus
                value={newFolderName}
                onChange={(e) => setNewFolderName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void handleCreateFolder();
                }}
                placeholder="Folder name (e.g. Travel, Receipts, Pets)"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
              />
              <input
                value={newFolderDesc}
                onChange={(e) => setNewFolderDesc(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void handleCreateFolder();
                }}
                placeholder="Optional description (e.g. beach photos, sunsets, receipts)"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
              />
              <p className="text-[11px] text-slate-400">
                Optional AI hint: adding a short description helps AI match files by folder name &amp; meaning.
              </p>
              {newFolderError && <p className="rounded bg-rose-950/60 px-2.5 py-1.5 text-xs text-rose-300">{newFolderError}</p>}
            </div>
            <div className="mt-4 flex justify-end gap-2">
              <button onClick={() => setNewFolderParent(null)} className="rounded-lg px-3 py-1.5 text-sm text-slate-300">
                Cancel
              </button>
              <button onClick={() => void handleCreateFolder()} className="rounded-lg bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white">
                Create Folder
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Rename Folder Modal */}
      {renameFolderTarget && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div className="w-full max-w-md rounded-xl border border-slate-700 bg-slate-900 p-5">
            <h3 className="mb-3 text-base font-semibold text-white">Rename Category Folder</h3>
            <div className="space-y-3 text-sm">
              <input
                autoFocus
                value={renameFolderName}
                onChange={(e) => setRenameFolderName(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void handleRenameFolder();
                }}
                placeholder="Folder name"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
              />
              <input
                value={renameFolderDesc}
                onChange={(e) => setRenameFolderDesc(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void handleRenameFolder();
                }}
                placeholder="Optional AI description hint"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
              />
              <p className="text-[11px] text-slate-400">
                Updating the folder name automatically updates preview paths and subfolder paths for assigned files.
              </p>
              {renameFolderError && (
                <p className="rounded bg-rose-950/60 px-2.5 py-1.5 text-xs text-rose-300">{renameFolderError}</p>
              )}
            </div>
            <div className="mt-4 flex justify-end gap-2">
              <button onClick={() => setRenameFolderTarget(null)} className="rounded-lg px-3 py-1.5 text-sm text-slate-300">
                Cancel
              </button>
              <button onClick={() => void handleRenameFolder()} className="rounded-lg bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white">
                Save Name
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Deterministic Rules Modal */}
      {ruleFolder && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
          <div className="w-full max-w-lg rounded-xl border border-slate-700 bg-slate-900 p-5">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-base font-semibold text-white">Deterministic Rules — {ruleFolder.name}</h3>
              <button onClick={() => setRuleFolder(null)} className="text-slate-400 hover:text-white">
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="mb-4 max-h-40 space-y-2 overflow-y-auto">
              {(rulesByFolder.get(ruleFolder.id) || []).map((r) => (
                <div key={r.id} className="flex items-center justify-between rounded-lg bg-slate-950 px-3 py-2 text-xs text-slate-300">
                  <div>
                    <span className="font-semibold text-sky-300">Ext:</span> {(r.extensions || []).join(", ") || "any"}{" "}
                    {r.filename_regex && <span className="ml-2">Regex: {r.filename_regex}</span>}
                    {r.date_subfolder_fmt && <span className="ml-2 text-emerald-300">Date: {r.date_subfolder_fmt}</span>}
                  </div>
                  <button onClick={() => handleDeleteRule(r.id)} className="text-rose-400 hover:text-rose-300">
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              ))}
            </div>

            <div className="space-y-3 border-t border-slate-800 pt-3 text-xs">
              <div>
                <label className="mb-1 block text-slate-400">Extensions (comma-separated)</label>
                <input
                  value={ruleExt}
                  onChange={(e) => setRuleExt(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-white"
                />
              </div>
              <div className="grid grid-cols-3 gap-2">
                <div>
                  <label className="mb-1 block text-slate-400">Filename Regex</label>
                  <input
                    value={ruleRegex}
                    onChange={(e) => setRuleRegex(e.target.value)}
                    placeholder="^Screenshot_"
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">Min Width (px)</label>
                  <input
                    value={ruleMinW}
                    onChange={(e) => setRuleMinW(e.target.value)}
                    placeholder="e.g. 1920"
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                  />
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">Date Subfolder</label>
                  <input
                    value={ruleDateFmt}
                    onChange={(e) => setRuleDateFmt(e.target.value)}
                    placeholder="YYYY/MM"
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-white"
                  />
                </div>
              </div>
              <div className="flex justify-end gap-2 pt-2">
                <button onClick={() => setRuleFolder(null)} className="rounded-lg px-3 py-1.5 text-slate-300">
                  Done
                </button>
                <button onClick={handleAddRule} className="rounded-lg bg-sky-600 px-3 py-1.5 font-medium text-white hover:bg-sky-500">
                  Add Rule
                </button>
              </div>
            </div>
          </div>
        </div>
      )}

      <AutoDiscoverModal
        open={showAutoDiscover}
        workspaceID={view.workspace.id}
        initialRequest={discoverReqSnapshot}
        initialPreview={discoverPreview}
        onEnsureEmbeddings={onEnsureEmbeddings}
        onClose={() => setShowAutoDiscover(false)}
        onApplied={(next) => onViewChange(next)}
      />

      <MediaPreviewModal
        open={previewIndex !== null}
        items={previewItems}
        index={previewIndex ?? 0}
        onIndexChange={setPreviewIndex}
        onClose={() => setPreviewIndex(null)}
        onFindSimilar={
          onFindSimilar
            ? (previewItem) => {
                const match = filteredItems.find((it) => it.media_id === previewItem.id);
                if (match) {
                  setPreviewIndex(null);
                  onFindSimilar(match);
                }
              }
            : undefined
        }
      />
    </div>
  );
}

const SOURCE_BADGE_COLORS: Record<string, string> = {
  rule: "bg-sky-600 text-white",
  ai: "bg-indigo-600 text-white",
  manual: "bg-emerald-600 text-white",
  review: "bg-amber-600 text-white",
  duplicate: "bg-rose-600 text-white",
  quarantined: "bg-amber-600 text-white",
  skipped: "bg-indigo-600 text-white",
};

function MediaCard({
  item,
  selectable = false,
  selected = false,
  onToggleSelect,
  onFindSimilar,
  onPreview,
  onDragStart,
  onDragEnd,
}: {
  item: OrganizerItemDTO;
  selectable?: boolean;
  selected?: boolean;
  onToggleSelect?: () => void;
  onFindSimilar?: () => void;
  onPreview: () => void;
  onDragStart: () => void;
  onDragEnd: () => void;
}) {
  const isDuplicate = Boolean(item.duplicate_of_filename && item.duplicate_of_media_id !== item.media_id);
  const hasDuplicateLineage = Boolean(
    item.duplicate_of_filename && item.duplicate_of_media_id !== item.media_id,
  );
  const canFindSimilar =
    Boolean(onFindSimilar) &&
    (item.media_type === "image" || item.media_type === "gif" || item.media_type === "video");
  return (
    <div
      draggable={!isDuplicate}
      onClick={onPreview}
      onDragStart={(e) => {
        if (isDuplicate) return;
        e.dataTransfer.setData("text/plain", item.media_id);
        onDragStart();
      }}
      onDragEnd={onDragEnd}
      title={isDuplicate ? "Click to preview quarantined duplicate" : "Click to preview full resolution, or drag onto a category folder"}
      className={`group flex h-[220px] cursor-pointer flex-col overflow-hidden rounded-xl border bg-slate-900 transition active:cursor-grabbing ${
        selected ? "border-emerald-500 ring-1 ring-emerald-500/60" : "border-slate-800 hover:border-slate-600"
      }`}
    >
      <div className="relative h-32 bg-slate-950">
        {item.thumb_url ? (
          <img src={item.thumb_url} alt={item.filename} className="h-full w-full object-contain" loading="lazy" />
        ) : (
          <div className="flex h-full flex-col items-center justify-center text-slate-500">
            {item.media_type === "video" ? <Video className="h-7 w-7" /> : <FileText className="h-7 w-7" />}
            <span className="mt-1 text-[10px] uppercase">{item.extension || item.media_type}</span>
          </div>
        )}

        {item.source && (
          <span
            className={`absolute left-2 top-2 rounded px-1.5 py-0.5 text-[10px] font-bold uppercase ${
              SOURCE_BADGE_COLORS[item.source] || "bg-slate-700 text-slate-200"
            }`}
          >
            {item.source}
          </span>
        )}
        {item.source === "ai" && (
          <span className="absolute right-2 top-2 rounded bg-black/70 px-1.5 py-0.5 font-mono text-[10px] text-slate-200">
            {Math.round(item.confidence * 100)}%
          </span>
        )}
        <span className="pointer-events-none absolute bottom-2 left-2 rounded bg-black/70 p-1 text-slate-300 opacity-0 transition group-hover:opacity-100">
          <Maximize2 className="h-3 w-3" />
        </span>
        <div className="absolute bottom-2 right-2 flex items-center gap-1">
          {item.is_locked && item.source === "manual" && (
            <span
              title="Manual assignment (protected from AI re-sorting; you can still move or re-assign it manually)"
              className="rounded bg-black/70 p-1 text-emerald-300"
            >
              <Lock className="h-3 w-3" />
            </span>
          )}
          {canFindSimilar && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onFindSimilar?.();
              }}
              title="Find Similar in Semantic Search"
              className="flex items-center gap-1 rounded border border-slate-600 bg-black/75 px-1.5 py-0.5 text-[10px] font-medium text-slate-200 transition hover:border-indigo-400 hover:bg-indigo-600 hover:text-white"
            >
              <Search className="h-2.5 w-2.5" /> Similar
            </button>
          )}
          {selectable && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onToggleSelect?.();
              }}
              title="Select item to assign manually"
              className={`rounded border p-1 transition ${
                selected
                  ? "border-emerald-400 bg-emerald-600 text-white"
                  : "border-slate-600 bg-black/75 text-slate-300 hover:border-emerald-400 hover:text-white"
              }`}
            >
              <Check className="h-3 w-3" />
            </button>
          )}
        </div>
      </div>

      <div className="flex flex-1 flex-col justify-between p-2 text-[11px]">
        <div>
          <a
            href={item.media_url}
            onClick={(e) => {
              e.preventDefault();
              e.stopPropagation();
              onPreview();
            }}
            className="block truncate font-medium text-white underline decoration-slate-500 underline-offset-2 hover:text-indigo-300 hover:decoration-indigo-300"
            title={`Preview ${item.filename}`}
          >
            {item.filename}
          </a>
          {item.target_filename && item.target_filename !== item.filename && (
            <p className="mt-0.5 truncate text-[10px] text-sky-300" title={`${item.filename} → ${item.target_filename}`}>
              {item.filename} → {item.target_filename}
            </p>
          )}
          {isDuplicate && hasDuplicateLineage && (
            <p className="mt-0.5 truncate text-[10px] text-slate-400" title={`Duplicate of ${item.duplicate_of_filename} (${item.duplicate_similarity_pct}%)`}>
              Duplicate of {item.duplicate_of_filename} ({item.duplicate_similarity_pct}%)
            </p>
          )}
        </div>
        <div className="flex items-center justify-between text-[9px] text-slate-500">
          <span>{item.width && item.height ? `${item.width}×${item.height}` : item.media_type}</span>
          <span>{formatBytes(item.size_bytes)}</span>
        </div>
      </div>
    </div>
  );
}
