import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  FileText,
  FolderCheck,
  Loader2,
  Maximize2,
  Search,
  Sparkles,
  Video,
  X,
} from "lucide-react";
import { backend, formatBytes } from "../lib/bridge";
import { MediaPreviewModal, type PreviewMediaItem } from "./MediaPreviewModal";
import { PaginationBar } from "./PaginationBar";
import type {
  FolderDTO,
  SemanticSearchResultDTO,
  WorkspaceDTO,
  WorkspaceViewDTO,
} from "../types/api";

export interface FindSimilarTrigger {
  mediaID: string;
  filename: string;
  hasEmbedding: boolean;
  nonce: number;
}

interface Props {
  workspace: WorkspaceDTO;
  folders: FolderDTO[];
  embeddedCount: number;
  loadedModel?: string;
  similarTrigger: FindSimilarTrigger | null;
  onEnsureEmbeddings: () => Promise<boolean>;
  onViewChange: (next: WorkspaceViewDTO) => void;
  onRefresh: () => void;
  selectedIDs: string[];
  onToggleSelection: (mediaID: string) => void;
  onSetSelection: (mediaIDs: string[]) => void;
  onClearSelection: () => void;
}

const DEFAULT_MIN_MATCH_PCT = 18;
const SEARCH_LIMIT = 5000;
const FALLBACK_SUGGESTIONS = ["screenshots", "receipts", "outdoor sunset"];

export function SemanticSearchTab({
  workspace,
  folders,
  embeddedCount,
  loadedModel = "",
  similarTrigger,
  onEnsureEmbeddings,
  onViewChange,
  onRefresh,
  selectedIDs,
  onToggleSelection,
  onSetSelection,
  onClearSelection,
}: Props) {
  const [query, setQuery] = useState("");
  const [minMatchPct, setMinMatchPct] = useState(DEFAULT_MIN_MATCH_PCT);
  const [results, setResults] = useState<SemanticSearchResultDTO[]>([]);
  const [totalMatches, setTotalMatches] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");
  const [hasSearched, setHasSearched] = useState(false);

  const [activeMode, setActiveMode] = useState<"text" | "similar">("text");
  const [submittedQuery, setSubmittedQuery] = useState("");
  const [similarTarget, setSimilarTarget] = useState<{ mediaID: string; filename: string } | null>(null);

  const [targetFolderID, setTargetFolderID] = useState("");
  const [assignBusy, setAssignBusy] = useState(false);
  const [previewIndex, setPreviewIndex] = useState<number | null>(null);
  const [suggestions, setSuggestions] = useState<string[]>(FALLBACK_SUGGESTIONS);
  const [page, setPage] = useState(1);
  const pageSize = 100;

  const requestSeqRef = useRef(0);
  const lastSimilarNonceRef = useRef(0);
  const sliderDebounceRef = useRef<number | null>(null);

  const assignableFolders = useMemo(
    () => folders.filter((f) => !f.is_system || ["Review", "Quarantined", "Skipped"].includes(f.name)),
    [folders],
  );

  const effectiveTargetFolderID = useMemo(() => {
    if (targetFolderID && assignableFolders.some((f) => f.id === targetFolderID)) {
      return targetFolderID;
    }
    const firstNonSystem = assignableFolders.find((f) => !f.is_system);
    return firstNonSystem?.id || assignableFolders[0]?.id || "";
  }, [assignableFolders, targetFolderID]);

  // Populate 3-4 workspace-adaptive suggestion pills (user folders + embedding-matched CLIP tags).
  useEffect(() => {
    let cancelled = false;
    const folderPills = folders
      .filter((f) => {
        const lower = f.name.trim().toLowerCase();
        return !f.is_system && lower !== "";
      })
      .sort((a, b) => b.item_count - a.item_count || a.depth - b.depth || a.sort_order - b.sort_order)
      .slice(0, 3)
      .map((f) => f.name.trim());

    if (folderPills.length >= 3) {
      setSuggestions(folderPills);
    } else if (embeddedCount === 0) {
      const next = [...folderPills];
      for (const fb of FALLBACK_SUGGESTIONS) {
        if (next.length >= 3) break;
        if (!next.some((x) => x.toLowerCase() === fb.toLowerCase())) {
          next.push(fb);
        }
      }
      setSuggestions(next);
    }

    void backend()
      .GetSearchSuggestions(workspace.id)
      .then((res) => {
        if (!cancelled && res && res.length > 0) {
          setSuggestions(res);
        }
      })
      .catch(() => {
        // Keep optimistic folder/fallback pills silently if sidecar is unavailable.
      });

    return () => {
      cancelled = true;
    };
  }, [workspace.id, folders, embeddedCount, loadedModel]);

  // Reset tab state cleanly when switching workspaces.
  useEffect(() => {
    requestSeqRef.current += 1;
    setQuery("");
    setMinMatchPct(DEFAULT_MIN_MATCH_PCT);
    setResults([]);
    setLoading(false);
    setError("");
    setNotice("");
    setHasSearched(false);
    setActiveMode("text");
    setSubmittedQuery("");
    setSimilarTarget(null);
    setPreviewIndex(null);
  }, [workspace.id]);

  const executeTextSearch = useCallback(
    async (rawQuery: string, pct: number, ensureReadyFirst: boolean) => {
      const trimmed = rawQuery.trim();
      if (!trimmed) {
        setResults([]);
        setHasSearched(false);
        setError("");
        return;
      }

      const seq = ++requestSeqRef.current;
      setError("");
      setNotice("");
      setActiveMode("text");
      setSimilarTarget(null);
      setSubmittedQuery(trimmed);

      if (ensureReadyFirst) {
        setLoading(true);
        const ready = await onEnsureEmbeddings();
        if (seq !== requestSeqRef.current) return;
        if (!ready) {
          setLoading(false);
          return;
        }
      } else {
        setLoading(true);
      }

      try {
        const response = await backend().SearchSemanticWithMinScore(
          workspace.id,
          trimmed,
          SEARCH_LIMIT,
          pct / 100,
        );
        if (seq !== requestSeqRef.current) return;
        setResults(response?.results || []);
        setTotalMatches(response?.total_matches ?? response?.results?.length ?? 0);
        setHasSearched(true);
      } catch (e) {
        if (seq !== requestSeqRef.current) return;
        setError(`Semantic search failed: ${String(e)}`);
      } finally {
        if (seq === requestSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [onEnsureEmbeddings, workspace.id],
  );

  const executeFindSimilar = useCallback(
    async (mediaID: string, filename: string, hasEmbedding: boolean, pct: number) => {
      const seq = ++requestSeqRef.current;
      setError("");
      setNotice("");
      setActiveMode("similar");
      setSimilarTarget({ mediaID, filename });
      setLoading(true);

      if (!hasEmbedding) {
        const ready = await onEnsureEmbeddings();
        if (seq !== requestSeqRef.current) return;
        if (!ready) {
          setLoading(false);
          return;
        }
      }

      try {
        const rows = await backend().FindSimilarWithMinScore(
          workspace.id,
          mediaID,
          SEARCH_LIMIT,
          pct / 100,
        );
        if (seq !== requestSeqRef.current) return;
        setResults(rows || []);
        setTotalMatches(rows?.length ?? 0);
        setHasSearched(true);
      } catch (e) {
        if (seq !== requestSeqRef.current) return;
        setError(`Find Similar failed: ${String(e)}`);
      } finally {
        if (seq === requestSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [onEnsureEmbeddings, workspace.id],
  );

  // Trigger Find Similar automatically when navigated here from Virtual Organizer.
  useEffect(() => {
    if (!similarTrigger || similarTrigger.nonce === lastSimilarNonceRef.current) {
      return;
    }
    lastSimilarNonceRef.current = similarTrigger.nonce;
    void executeFindSimilar(
      similarTrigger.mediaID,
      similarTrigger.filename,
      similarTrigger.hasEmbedding,
      minMatchPct,
    );
  }, [similarTrigger, executeFindSimilar, minMatchPct]);

  // Re-query backend smoothly when Min Match % slider changes so cached vectors
  // widen or narrow results without requiring a manual re-submit.
  const handleMinMatchChange = (nextPct: number) => {
    setMinMatchPct(nextPct);
    if (sliderDebounceRef.current !== null) {
      window.clearTimeout(sliderDebounceRef.current);
      sliderDebounceRef.current = null;
    }
    if (!hasSearched) return;
    sliderDebounceRef.current = window.setTimeout(() => {
      sliderDebounceRef.current = null;
      if (activeMode === "similar" && similarTarget) {
        void executeFindSimilar(similarTarget.mediaID, similarTarget.filename, true, nextPct);
      } else if (activeMode === "text" && submittedQuery) {
        void executeTextSearch(submittedQuery, nextPct, false);
      }
    }, 120);
  };

  useEffect(() => {
    return () => {
      if (sliderDebounceRef.current !== null) {
        window.clearTimeout(sliderDebounceRef.current);
      }
    };
  }, []);

  // Apply immediate threshold filtering in-memory while debounce refreshes backend results.
  const visibleResults = useMemo(() => {
    const threshold = minMatchPct / 100;
    return results.filter((r) => r.score >= threshold);
  }, [results, minMatchPct]);
  useEffect(() => { setPage(1); }, [query, submittedQuery, activeMode, minMatchPct, similarTrigger?.nonce]);
  const pageCount = Math.max(1, Math.ceil(visibleResults.length / pageSize));
  useEffect(() => { if (page > pageCount) setPage(pageCount); }, [page, pageCount]);
  const pageResults = visibleResults.slice((page - 1) * pageSize, page * pageSize);

  const handleAssignSelectedToFolder = async () => {
    if (!effectiveTargetFolderID || selectedIDs.length === 0) return;
    setAssignBusy(true);
    setError("");
    setNotice("");
    const req = {
      w_img: workspace.w_img,
      w_text: workspace.w_text,
      min_confidence: workspace.min_confidence,
      min_margin: workspace.min_margin,
      max_depth: workspace.max_depth || 4,
    };
    try {
      let latestView: WorkspaceViewDTO | null = null;
      for (const mediaID of selectedIDs) {
        latestView = await backend().AssignManual(
          workspace.id,
          mediaID,
          effectiveTargetFolderID,
          false,
          req,
        );
      }
      if (latestView) {
        onViewChange(latestView);
        const byID = new Map(latestView.items.map((it) => [it.media_id, it]));
        const folderMap = new Map(latestView.folders.map((f) => [f.id, f]));
        setResults((prev) =>
          prev.map((row) => {
            const updated = byID.get(row.media_id);
            if (!updated) return row;
            const fld = updated.folder_id ? folderMap.get(updated.folder_id) : undefined;
            return {
              ...row,
              folder_id: updated.folder_id,
              folder_name: fld?.name || "Unassigned",
              folder_rel_path: fld?.rel_path || "",
              source: updated.source,
              proposed_rel_path: updated.proposed_rel_path,
            };
          }),
        );
        const targetFolder = folderMap.get(effectiveTargetFolderID);
        setNotice(
          `Assigned ${selectedIDs.length} item(s) to "${targetFolder?.rel_path || targetFolder?.name || "Folder"}" in Virtual Organizer (no files moved on disk).`,
        );
      }
      onClearSelection();
    } catch (e) {
      setError(`Assign failed: ${String(e)}`);
    } finally {
      setAssignBusy(false);
    }
  };

  const previewItems = useMemo<PreviewMediaItem[]>(
    () =>
      visibleResults.map((r) => ({
        id: r.media_id,
        filename: r.filename,
        media_url: r.media_url,
        thumb_url: r.thumb_url,
        source_path: r.source_path,
        media_type: r.media_type,
        size_bytes: r.size_bytes,
        width: r.width,
        height: r.height,
        date_iso: r.date_iso,
        badge: `${r.similarity_pct}% match`,
        badgeColorClass: "bg-indigo-600 text-white",
        subtitle: `Virtual folder: ${r.folder_rel_path || r.folder_name || "Unassigned"}`,
      })),
    [visibleResults],
  );

  return (
    <div className="flex h-full flex-col overflow-hidden">
      {/* Search Header */}
      <div className="border-b border-slate-800 bg-slate-900/60 px-4 py-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void executeTextSearch(query, minMatchPct, true);
          }}
          className="flex flex-wrap items-center gap-3"
        >
          <div className="relative flex min-w-[280px] flex-1 items-center">
            <Search className="pointer-events-none absolute left-3 h-4 w-4 text-slate-400" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Search by description: e.g., 'receipts', 'outdoor sunset', 'screenshots'..."
              className="w-full rounded-lg border border-slate-700 bg-slate-950 py-2 pl-9 pr-8 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
            />
            {query && (
              <button
                type="button"
                onClick={() => setQuery("")}
                title="Clear search text"
                className="absolute right-2.5 text-slate-400 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            )}
          </div>

          <button
            type="submit"
            disabled={loading || !query.trim()}
            className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />}
            Search
          </button>

          <div
            title="Minimum CLIP/SigLIP cosine similarity percentage required to display matches. Text queries typically match between 18% and 40%; visual Find Similar matches often score 55%+."
            className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-950/70 px-3 py-1.5 text-xs"
          >
            <span className="text-slate-300">
              Min Match <span className="font-mono font-semibold text-indigo-300">{minMatchPct}%</span>
            </span>
            <input
              type="range"
              min={0}
              max={90}
              step={1}
              value={minMatchPct}
              onChange={(e) => handleMinMatchChange(Number(e.target.value))}
              className="w-28 accent-indigo-500"
            />
          </div>
        </form>

        {/* Sub-bar: mode indicator + read-only note + embedding index status */}
        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-2">
            {activeMode === "similar" && similarTarget ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-indigo-600/60 bg-indigo-950/40 px-2.5 py-0.5 text-indigo-200">
                <Sparkles className="h-3 w-3 text-indigo-400" />
                Similar to: <strong className="font-semibold text-white">{similarTarget.filename}</strong>
                <button
                  type="button"
                  onClick={() => {
                    setActiveMode("text");
                    setSimilarTarget(null);
                    setResults([]);
                    setHasSearched(false);
                  }}
                  title="Clear visual similarity filter"
                  className="ml-1 rounded p-0.5 text-indigo-300 hover:bg-indigo-800/60 hover:text-white"
                >
                  <X className="h-3 w-3" />
                </button>
              </span>
            ) : (
              <div className="flex flex-wrap items-center gap-1.5 text-slate-400">
                <span>Try:</span>
                {suggestions.map((suggestion) => (
                  <button
                    key={suggestion}
                    type="button"
                    onClick={() => {
                      setQuery(suggestion);
                      void executeTextSearch(suggestion, minMatchPct, true);
                    }}
                    className="rounded-full border border-slate-700/80 bg-slate-800/70 px-2 py-0.5 text-[11px] text-slate-300 hover:border-indigo-500/60 hover:text-white"
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="flex items-center gap-3 text-[11px] text-slate-400">
            <span>
              <strong className="font-mono text-slate-200">{embeddedCount}</strong> embedded item(s) indexed
            </span>
            {embeddedCount === 0 && (
              <button
                type="button"
                onClick={() => {
                  void onEnsureEmbeddings().then((ok) => {
                    if (ok) onRefresh();
                  });
                }}
                className="rounded border border-indigo-600/60 bg-indigo-950/50 px-2 py-0.5 font-medium text-indigo-300 hover:bg-indigo-900/60"
              >
                Generate AI Embeddings
              </button>
            )}
            <span className="hidden text-slate-500 sm:inline">
              Read-only search — virtual assignment only, no files moved on disk.
            </span>
          </div>
        </div>

        {/* Optional Multi-Select Virtual Assignment Bar */}
        {(visibleResults.length > 0 || selectedIDs.length > 0) && (
          <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-emerald-700/60 bg-emerald-950/35 px-3.5 py-2 text-xs">
            <div className="flex flex-wrap items-center gap-2">
              <select
                value={effectiveTargetFolderID}
                onChange={(e) => setTargetFolderID(e.target.value)}
                className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-white"
              >
                {assignableFolders.length === 0 ? (
                  <option value="">Create a folder in Virtual Organizer first</option>
                ) : (
                  assignableFolders.map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.rel_path || f.name}
                    </option>
                  ))
                )}
              </select>
              <button
                type="button"
                disabled={assignBusy || !effectiveTargetFolderID}
                onClick={() => void handleAssignSelectedToFolder()}
                className="rounded bg-emerald-600 px-2.5 py-1 font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
              >
                {assignBusy ? "Assigning..." : <><FolderCheck className="mr-1 inline h-3.5 w-3.5" />Assign ({selectedIDs.length})</>}
              </button>
              <button
                type="button"
                disabled={visibleResults.length === 0 || visibleResults.every((item) => selectedIDs.includes(item.media_id))}
                onClick={() => onSetSelection(visibleResults.map((item) => item.media_id))}
                className="rounded px-2 py-1 text-emerald-200 hover:bg-emerald-900/60 hover:text-white disabled:opacity-40"
              >
                Select All {visibleResults.length} Matches
              </button>
              <button
                type="button"
                onClick={onClearSelection}
                className="rounded px-2 py-1 text-slate-300 hover:bg-slate-800 hover:text-white"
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

      {/* Banners */}
      {error && (
        <div className="border-b border-rose-800/60 bg-rose-950/50 px-4 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}
      {notice && (
        <div className="border-b border-emerald-800/60 bg-emerald-950/40 px-4 py-2 text-xs text-emerald-200">
          {notice}
        </div>
      )}

      {/* Results Area */}
      <div className="flex-1 overflow-y-auto p-4">
        {loading && !hasSearched ? (
          <div className="flex h-64 flex-col items-center justify-center text-slate-400">
            <Loader2 className="mb-2 h-8 w-8 animate-spin text-indigo-400" />
            <p className="text-sm font-medium text-slate-200">Searching media embeddings...</p>
          </div>
        ) : !hasSearched ? (
          <div className="flex h-72 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/30 p-6 text-center">
            <Search className="mb-3 h-10 w-10 text-indigo-400/70" />
            <p className="text-sm font-medium text-slate-200">
              Search your workspace by visual meaning or click &ldquo;Find Similar&rdquo; on any item
            </p>
            <p className="mt-1 max-w-md text-xs text-slate-400">
              Reuses CLIP/SigLIP embeddings stored in SQLite. Nothing is moved or modified on disk.
            </p>
          </div>
        ) : visibleResults.length === 0 ? (
          <div className="flex h-64 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 text-center">
            <p className="text-sm font-medium text-slate-300">
              No items matched at {minMatchPct}% minimum similarity
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Try lowering the Min Match % slider or searching with a different description.
            </p>
          </div>
        ) : (
          <>
            <div className="mb-3 flex items-center justify-between text-xs text-slate-400">
              <span>
                {activeMode === "text" && totalMatches > results.length ? (
                  <>Showing top <strong className="text-slate-200">{results.length}</strong> of <strong className="text-slate-200">{totalMatches}</strong> matches (raise Min Match to narrow)</>
                ) : (
                  <>Showing <strong className="text-slate-200">{visibleResults.length}</strong> match(es)</>
                )}
                {activeMode === "similar" && similarTarget
                  ? ` visually similar to "${similarTarget.filename}"`
                  : submittedQuery
                    ? ` for "${submittedQuery}"`
                    : ""}
              </span>
              {loading && (
                <span className="inline-flex items-center gap-1 text-indigo-300">
                  <Loader2 className="h-3 w-3 animate-spin" /> Updating...
                </span>
              )}
            </div>

            <div className="mb-3"><PaginationBar total={visibleResults.length} page={page} pageSize={pageSize} onPageChange={setPage} /></div>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5 xl:grid-cols-6">
              {pageResults.map((item, pageIdx) => {
                const idx = (page - 1) * pageSize + pageIdx;
                const selected = selectedIDs.includes(item.media_id);
                const folderLabel = item.folder_rel_path || item.folder_name || "Unassigned";
                const folderBadgeClass =
                  item.source === "review" || item.folder_name === "Review"
                    ? "bg-amber-600/90 text-white"
                    : item.folder_id
                      ? "bg-slate-800/95 text-indigo-200 border border-indigo-500/40"
                      : "bg-slate-800/90 text-slate-300";

                return (
                  <div
                    key={item.media_id}
                    onClick={() => setPreviewIndex(idx)}
                    title="Click to inspect full resolution"
                    className={`group flex cursor-pointer flex-col overflow-hidden rounded-xl border bg-slate-900 transition ${
                      selected
                        ? "border-emerald-500 ring-1 ring-emerald-500/60"
                        : "border-slate-800 hover:border-slate-600"
                    }`}
                  >
                    <div className="relative h-36 bg-slate-950">
                      {item.thumb_url ? (
                        <img
                          src={item.thumb_url}
                          alt={item.filename}
                          className="h-full w-full object-contain"
                          loading="lazy"
                        />
                      ) : (
                        <div className="flex h-full flex-col items-center justify-center text-slate-500">
                          {item.media_type === "video" ? (
                            <Video className="h-7 w-7" />
                          ) : (
                            <FileText className="h-7 w-7" />
                          )}
                          <span className="mt-1 text-[10px] uppercase">
                            {item.extension || item.media_type}
                          </span>
                        </div>
                      )}

                      {/* Current Virtual Folder Badge */}
                      <span
                        title={item.proposed_rel_path || folderLabel}
                        className={`absolute left-2 top-2 max-w-[68%] truncate rounded px-1.5 py-0.5 text-[10px] font-semibold ${folderBadgeClass}`}
                      >
                        {folderLabel}
                      </span>

                      {/* Cosine Similarity % Badge */}
                      <span className="absolute right-2 top-2 rounded bg-black/80 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-300">
                        {item.similarity_pct}%
                      </span>

                      <span className="pointer-events-none absolute bottom-2 left-2 rounded bg-black/70 p-1 text-slate-300 opacity-0 transition group-hover:opacity-100">
                        <Maximize2 className="h-3 w-3" />
                      </span>

                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          onToggleSelection(item.media_id);
                        }}
                        title="Select result to assign to a virtual folder"
                        className={`absolute bottom-2 right-2 rounded border p-1 transition ${
                          selected
                            ? "border-emerald-400 bg-emerald-600 text-white"
                            : "border-slate-600 bg-black/75 text-slate-300 hover:border-emerald-400 hover:text-white"
                        }`}
                      >
                        <Check className="h-3 w-3" />
                      </button>
                    </div>

                    <div className="flex flex-1 flex-col justify-between gap-2 p-2.5 text-xs">
                      <div>
                        <p className="truncate font-medium text-white" title={item.filename}>
                          {item.filename}
                        </p>
                        <p className="mt-0.5 text-[10px] text-slate-500">
                          {item.width && item.height ? `${item.width}×${item.height}` : item.media_type} •{" "}
                          {formatBytes(item.size_bytes)}
                        </p>
                      </div>

                      <button
                        type="button"
                        onClick={(e) => {
                          e.stopPropagation();
                          void executeFindSimilar(item.media_id, item.filename, true, minMatchPct);
                        }}
                        className="flex w-full items-center justify-center gap-1 rounded-md border border-slate-700 bg-slate-800/80 px-2 py-1 text-[11px] font-medium text-slate-200 transition hover:border-indigo-500/70 hover:bg-indigo-600/20 hover:text-white"
                      >
                        <Search className="h-3 w-3 text-indigo-400" />
                        Find Similar
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="mt-3"><PaginationBar total={visibleResults.length} page={page} pageSize={pageSize} onPageChange={setPage} /></div>
          </>
        )}
      </div>

      <MediaPreviewModal
        open={previewIndex !== null}
        items={previewItems}
        index={previewIndex ?? 0}
        onIndexChange={setPreviewIndex}
        onClose={() => setPreviewIndex(null)}
        onFindSimilar={(item) => {
          setPreviewIndex(null);
          void executeFindSimilar(item.id, item.filename, true, minMatchPct);
        }}
      />
    </div>
  );
}
