import { useMemo, useRef, useState, useEffect } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";
import {
  FileText,
  Filter,
  Folder,
  FolderInput,
  FolderPlus,
  HelpCircle,
  Lock,
  Maximize2,
  Plus,
  Sliders,
  Sparkles,
  Trash2,
  Video,
  Wand2,
  X,
} from "lucide-react";
import { backend, formatBytes } from "../lib/bridge";
import { AutoDiscoverModal } from "./AutoDiscoverModal";
import { MediaPreviewModal, type PreviewMediaItem } from "./MediaPreviewModal";
import type {
  ClassifyRequest,
  FolderDTO,
  OrganizerItemDTO,
  RuleDTO,
  WorkspaceViewDTO,
} from "../types/api";

interface Props {
  view: WorkspaceViewDTO;
  onViewChange: (next: WorkspaceViewDTO) => void;
  onRefresh: () => void;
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

export function OrganizerSplitPane({ view, onViewChange, onRefresh }: Props) {
  const [selectedFolderID, setSelectedFolderID] = useState<string>("all");
  const [sourceFilter, setSourceFilter] = useState<string>("all");
  const [search, setSearch] = useState("");
  const [seedOnDrop, setSeedOnDrop] = useState(true);

  const [minConfidence, setMinConfidence] = useState(view.workspace.min_confidence);
  const [minMargin, setMinMargin] = useState(view.workspace.min_margin);
  const [wImg, setWImg] = useState(view.workspace.w_img);

  // Create/Import/Rule dialog states
  const [newFolderParent, setNewFolderParent] = useState<string | null>(null);
  const [newFolderName, setNewFolderName] = useState("");
  const [newFolderDesc, setNewFolderDesc] = useState("");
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

  useEffect(() => {
    if (reclassifyTimerRef.current !== null) return;
    setMinConfidence(view.workspace.min_confidence);
    setMinMargin(view.workspace.min_margin);
    setWImg(view.workspace.w_img);
  }, [view.workspace.id, view.workspace.min_confidence, view.workspace.min_margin, view.workspace.w_img]);

  useEffect(() => {
    return () => {
      if (reclassifyTimerRef.current !== null) {
        window.clearTimeout(reclassifyTimerRef.current);
      }
    };
  }, []);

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

  const handleCreateFolder = async () => {
    if (!newFolderName.trim()) return;
    await backend().CreateFolder(view.workspace.id, newFolderParent || "", newFolderName.trim(), newFolderDesc.trim());
    setNewFolderParent(null);
    setNewFolderName("");
    setNewFolderDesc("");
    onRefresh();
  };

  const handleImportTree = async () => {
    await backend().ImportDestinationTree(view.workspace.id, view.workspace.max_depth || 4, true);
    onRefresh();
  };

  const handleDeleteFolder = async (folderID: string) => {
    await backend().DeleteFolder(view.workspace.id, folderID);
    if (selectedFolderID === folderID) setSelectedFolderID("all");
    onRefresh();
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
    const updated = await backend().AssignManual(view.workspace.id, mediaID, folderID, seedOnDrop, classifyOpts());
    onViewChange(updated);
  };

  const filteredItems = useMemo(() => {
    const q = search.trim().toLowerCase();
    return view.items.filter((it) => {
      if (selectedFolderID !== "all" && it.folder_id !== selectedFolderID) return false;
      if (sourceFilter !== "all" && it.source !== sourceFilter) return false;
      if (q && !it.filename.toLowerCase().includes(q) && !it.proposed_rel_path.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [view.items, selectedFolderID, sourceFilter, search]);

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
        subtitle: `→ ${it.proposed_rel_path || "Unassigned"}`,
      })),
    [filteredItems]
  );

  const rowVirtualizer = useVirtualizer({
    count: rowCount,
    getScrollElement: () => gridScrollRef.current,
    estimateSize: () => 256,
    overscan: 4,
  });

  const sortedFolders = useMemo(() => {
    // Depth-first tree ordering so subfolders render directly beneath their parent.
    const children = new Map<string, FolderDTO[]>();
    for (const f of view.folders) {
      const pid = f.parent_id || "__root__";
      const list = children.get(pid) || [];
      list.push(f);
      children.set(pid, list);
    }
    const ordered: FolderDTO[] = [];
    const visit = (pid: string) => {
      const list = (children.get(pid) || []).slice().sort((a, b) => {
        if (a.is_system !== b.is_system) return a.is_system ? 1 : -1;
        return a.name.localeCompare(b.name);
      });
      for (const f of list) {
        ordered.push(f);
        visit(f.id);
      }
    };
    visit("__root__");
    return ordered;
  }, [view.folders]);

  return (
    <div className="flex h-full overflow-hidden">
      {/* Left Pane: Hierarchical Virtual Folder Tree */}
      <aside className="flex w-80 shrink-0 flex-col border-r border-slate-800 bg-slate-900/60">
        <div className="flex items-center justify-between border-b border-slate-800 px-3 py-2.5">
          <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">Category Tree</span>
          <div className="flex items-center gap-1">
            <button
              onClick={() => setShowAutoDiscover(true)}
              title="Mode C: Auto-discover categories from vectors"
              className="flex items-center gap-1 rounded bg-purple-600/80 px-2 py-1 text-[11px] font-medium text-white hover:bg-purple-500"
            >
              <Wand2 className="h-3.5 w-3.5" /> Auto
            </button>
            <button
              onClick={handleImportTree}
              title="Import existing destination folders"
              className="flex items-center gap-1 rounded bg-slate-800 px-2 py-1 text-[11px] text-slate-200 hover:bg-slate-700"
            >
              <FolderInput className="h-3.5 w-3.5" /> Import
            </button>
            <button
              onClick={() => setNewFolderParent("")}
              title="Add root category folder"
              className="flex items-center gap-1 rounded bg-indigo-600 px-2 py-1 text-[11px] font-medium text-white hover:bg-indigo-500"
            >
              <FolderPlus className="h-3.5 w-3.5" /> Add
            </button>
          </div>
        </div>

        <div className="border-b border-slate-800 px-3 py-2 text-xs">
          <label className="flex items-center gap-2 text-slate-300">
            <input
              type="checkbox"
              checked={seedOnDrop}
              onChange={(e) => setSeedOnDrop(e.target.checked)}
              className="h-3.5 w-3.5 accent-indigo-500"
            />
            Drag-and-drop updates Mode B seed centroid
          </label>
        </div>

        <div className="flex-1 space-y-0.5 overflow-y-auto p-2">
          <button
            onClick={() => setSelectedFolderID("all")}
            className={`flex w-full items-center justify-between rounded-lg px-2.5 py-2 text-left text-xs ${
              selectedFolderID === "all" ? "bg-indigo-600/20 text-indigo-200" : "text-slate-300 hover:bg-slate-800/70"
            }`}
          >
            <span className="font-medium">All Items</span>
            <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[11px] text-slate-300">
              {view.total_items}
            </span>
          </button>

          {sortedFolders.map((f) => {
            const active = selectedFolderID === f.id;
            const isDuplicatesBucket = f.is_system && f.name === "Duplicates";
            const isDrop = !isDuplicatesBucket && dropTargetID === f.id;
            const folderRules = rulesByFolder.get(f.id) || [];
            return (
              <div
                key={f.id}
                onDragOver={(e) => {
                  if (isDuplicatesBucket) return;
                  e.preventDefault();
                  setDropTargetID(f.id);
                }}
                onDragLeave={() => setDropTargetID(null)}
                onDrop={(e) => {
                  if (isDuplicatesBucket) return;
                  e.preventDefault();
                  setDropTargetID(null);
                  const mid = draggedMediaID || e.dataTransfer.getData("text/plain");
                  if (mid) void handleAssignToFolder(mid, f.id);
                }}
                style={{ paddingLeft: `${8 + f.depth * 14}px` }}
                className={`group flex items-center justify-between rounded-lg pr-1.5 py-1.5 text-xs transition ${
                  isDrop
                    ? "border border-indigo-400 bg-indigo-600/30 text-white"
                    : active
                      ? "bg-indigo-600/20 text-indigo-200"
                      : "text-slate-300 hover:bg-slate-800/70"
                }`}
              >
                <button
                  onClick={() => setSelectedFolderID(f.id)}
                  className="flex min-w-0 flex-1 items-center gap-1.5 text-left"
                >
                  <Folder
                    className={`h-3.5 w-3.5 shrink-0 ${
                      isDuplicatesBucket ? "text-rose-400" : f.is_system ? "text-amber-400" : "text-indigo-400"
                    }`}
                  />
                  <span className="truncate font-medium">{f.name}</span>
                  {f.seed_count > 0 && (
                    <span title={`${f.seed_count} Mode B seed examples`} className="rounded bg-emerald-500/20 px-1 text-[10px] text-emerald-300">
                      {f.seed_count}s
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
                    <div className="hidden items-center gap-0.5 group-hover:flex">
                      <button
                        onClick={() => setRuleFolder(f)}
                        title="Attach deterministic rules"
                        className="rounded p-1 text-slate-400 hover:bg-slate-700 hover:text-sky-300"
                      >
                        <Filter className="h-3 w-3" />
                      </button>
                      <button
                        onClick={() => setNewFolderParent(f.id)}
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
                    {f.item_count}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </aside>

      {/* Right Pane: Controls + Virtualized Thumbnail Grid */}
      <section className="flex min-w-0 flex-1 flex-col overflow-hidden bg-slate-950">
        <div className="relative flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/40 px-4 py-2.5">
          <div className="flex flex-wrap items-center gap-1.5">
            {(["all", "rule", "ai", "manual", "review", "duplicate"] as const)
              .filter((src) => src !== "duplicate" || (view.by_source["duplicate"] || 0) > 0 || sourceFilter === "duplicate")
              .map((src) => (
                <button
                  key={src}
                  onClick={() => setSourceFilter(src)}
                  className={`rounded-lg px-2.5 py-1 text-xs font-medium capitalize ${
                    sourceFilter === src ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                  }`}
                >
                  {src === "review" ? "Review" : src === "duplicate" ? "Duplicates" : src}{" "}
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
              <Sparkles className="mb-2 h-7 w-7 text-slate-600" />
              <p className="text-sm">No media items match this filter.</p>
              <p className="mt-1 text-xs text-slate-500">Click Scan in the top bar or adjust filters.</p>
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
                placeholder="Folder name (e.g. Travel, Receipts, Pets)"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
              />
              <input
                value={newFolderDesc}
                onChange={(e) => setNewFolderDesc(e.target.value)}
                placeholder="Optional AI description (improves Mode A zero-shot matching)"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white"
              />
            </div>
            <div className="mt-4 flex justify-end gap-2">
              <button onClick={() => setNewFolderParent(null)} className="rounded-lg px-3 py-1.5 text-sm text-slate-300">
                Cancel
              </button>
              <button onClick={handleCreateFolder} className="rounded-lg bg-indigo-600 px-3 py-1.5 text-sm font-medium text-white">
                Create Folder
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
        onClose={() => setShowAutoDiscover(false)}
        onApplied={(next) => onViewChange(next)}
      />

      <MediaPreviewModal
        open={previewIndex !== null}
        items={previewItems}
        index={previewIndex ?? 0}
        onIndexChange={setPreviewIndex}
        onClose={() => setPreviewIndex(null)}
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
};

function MediaCard({
  item,
  onPreview,
  onDragStart,
  onDragEnd,
}: {
  item: OrganizerItemDTO;
  onPreview: () => void;
  onDragStart: () => void;
  onDragEnd: () => void;
}) {
  const isDuplicate = item.source === "duplicate";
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
      className="group flex h-[242px] cursor-pointer flex-col overflow-hidden rounded-xl border border-slate-800 bg-slate-900 transition hover:border-slate-600 active:cursor-grabbing"
    >
      <div className="relative h-36 bg-slate-950">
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
        {item.is_locked && (
          <span title="Locked manual assignment" className="absolute bottom-2 right-2 rounded bg-black/70 p-1 text-emerald-300">
            <Lock className="h-3 w-3" />
          </span>
        )}
      </div>

      <div className="flex flex-1 flex-col justify-between p-2.5 text-xs">
        <div>
          <p className="truncate font-medium text-white" title={item.filename}>
            {item.filename}
          </p>
          <p className="mt-0.5 truncate text-[11px] text-indigo-300" title={item.proposed_rel_path}>
            → {item.proposed_rel_path || "Unassigned"}
          </p>
        </div>
        <div className="flex items-center justify-between text-[10px] text-slate-500">
          <span>{item.width && item.height ? `${item.width}×${item.height}` : item.media_type}</span>
          <span>{formatBytes(item.size_bytes)}</span>
        </div>
      </div>
    </div>
  );
}
