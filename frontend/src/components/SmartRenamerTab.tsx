import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  FileText,
  FolderOpen,
  Loader2,
  Maximize2,
  PenLine,
  Sparkles,
  Video,
} from "lucide-react";
import { backend } from "../lib/bridge";
import { MediaPreviewModal, type PreviewMediaItem } from "./MediaPreviewModal";
import { PaginationBar } from "./PaginationBar";
import type {
  BatchRenamePreview,
  FolderDTO,
  RenamePatternRequest,
  WorkspaceDTO,
} from "../types/api";

interface Props {
  workspace: WorkspaceDTO;
  folders: FolderDTO[];
  totalItems: number;
  embeddedCount: number;
  loadedModel?: string;
  onEnsureEmbeddings: () => Promise<boolean>;
  onRefresh: () => void;
}

const PATTERN_PRESETS = [
  { id: "date_cat_seq", label: "Date + Category + Counter", pattern: "{date}_{category}_{seq}" },
  { id: "date_tag_seq", label: "Date + AI Tag + Counter", pattern: "{date}_{tag}_{seq}" },
  { id: "date_orig", label: "Clean Original + Date", pattern: "{date}_{orig}" },
] as const;

const TOKEN_CHIPS = [
  { token: "{date}", hint: "YYYY-MM-DD (EXIF or modified date)" },
  { token: "{datetime}", hint: "YYYY-MM-DD_HH-MM-SS" },
  { token: "{category}", hint: "Assigned folder (or Unsorted)" },
  { token: "{tag}", hint: "Top CLIP tag from cached embedding" },
  { token: "{seq}", hint: "Zero-padded counter (001, 002...)" },
  { token: "{orig}", hint: "Sanitized original filename stem" },
] as const;

export function SmartRenamerTab({
  workspace,
  folders,
  totalItems,
  embeddedCount,
  loadedModel = "",
  onEnsureEmbeddings,
  onRefresh,
}: Props) {
  const [pattern, setPattern] = useState("{date}_{category}_{seq}");
  const [spaceReplacer, setSpaceReplacer] = useState<"_" | "-" | "keep">("_");
  const [scope, setScope] = useState<"all" | "assigned" | "folder">("all");
  const [selectedFolderID, setSelectedFolderID] = useState("");
  const [sortOrder, setSortOrder] = useState<"date" | "filename">("date");

  const [preview, setPreview] = useState<BatchRenamePreview | null>(null);
  const [loading, setLoading] = useState(false);
  const [applying, setApplying] = useState(false);
  const [stagedCount, setStagedCount] = useState(0);
  const [error, setError] = useState("");
  const [applyMessage, setApplyMessage] = useState("");
  const [previewIndex, setPreviewIndex] = useState<number | null>(null);
  const [page, setPage] = useState(1);
  const pageSize = 100;

  const inputRef = useRef<HTMLInputElement | null>(null);
  const reqSeqRef = useRef(0);

  const userFolders = useMemo(
    () =>
      folders.filter((f) => {
        const lower = f.name.trim().toLowerCase();
        return !f.is_system && lower !== "review" && lower !== "quarantined" && lower !== "skipped";
      }),
    [folders],
  );

  const effectiveFolderID = useMemo(() => {
    if (selectedFolderID && userFolders.some((f) => f.id === selectedFolderID)) {
      return selectedFolderID;
    }
    return userFolders[0]?.id || "";
  }, [selectedFolderID, userFolders]);

  useEffect(() => {
    setError("");
    setApplyMessage("");
    setPreviewIndex(null);
    setStagedCount(0);
    void backend().GetStagedRenameCount(workspace.id).then(setStagedCount).catch((e) => setError(String(e)));
  }, [workspace.id]);

  useEffect(() => { setPage(1); }, [pattern, scope, effectiveFolderID, sortOrder, spaceReplacer]);

  const previewItems = useMemo<PreviewMediaItem[]>(
    () =>
      (preview?.rows || []).map((r) => ({
        id: r.media_id,
        filename: r.current_name,
        media_url: r.media_url,
        thumb_url: r.thumb_url,
        source_path: r.src_path,
        media_type: r.media_type,
        size_bytes: r.size_bytes,
        width: r.width,
        height: r.height,
        date_iso: r.date_taken_iso,
        badge: r.collision ? "Collision -> _1" : r.category,
        badgeColorClass: r.collision ? "bg-amber-600 text-white" : "bg-indigo-600 text-white",
        subtitle: `${r.current_name} → ${r.new_name}`,
      })),
    [preview],
  );

  const currentReq = useMemo<RenamePatternRequest>(
    () => ({
      pattern,
      space_replacer: spaceReplacer,
      scope,
      folder_id: scope === "folder" ? effectiveFolderID : "",
      sort_order: sortOrder,
      seq_start: 1,
      seq_pad_width: 3,
    }),
    [pattern, spaceReplacer, scope, effectiveFolderID, sortOrder],
  );

  const fetchPreview = useCallback(
    async (req: RenamePatternRequest) => {
      const seq = ++reqSeqRef.current;
      setLoading(true);
      setError("");
      try {
        const res = await backend().PreviewBatchRename(workspace.id, req);
        if (seq !== reqSeqRef.current) return;
        setPreview(res);
      } catch (e) {
        if (seq !== reqSeqRef.current) return;
        setError(`Preview error: ${String(e)}`);
      } finally {
        if (seq === reqSeqRef.current) {
          setLoading(false);
        }
      }
    },
    [workspace.id],
  );

  // Live debounced preview update as user edits pattern/presets/scope/options or workspace state updates.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      void fetchPreview(currentReq);
    }, 120);
    return () => window.clearTimeout(timer);
  }, [currentReq, totalItems, folders, embeddedCount, loadedModel, fetchPreview]);

  const insertToken = (token: string) => {
    const el = inputRef.current;
    if (!el) {
      setPattern((prev) => (prev ? `${prev}_${token}` : token));
      return;
    }
    const start = el.selectionStart ?? pattern.length;
    const end = el.selectionEnd ?? pattern.length;
    const before = pattern.slice(0, start);
    const after = pattern.slice(end);
    const needLeadingSep = before.length > 0 && !before.endsWith("_") && !before.endsWith("-");
    const inserted = (needLeadingSep ? "_" : "") + token;
    const next = before + inserted + after;
    setPattern(next);
    window.requestAnimationFrame(() => {
      el.focus();
      const pos = before.length + inserted.length;
      el.setSelectionRange(pos, pos);
    });
  };

  const handleStageRenames = async () => {
    if (!preview || preview.rename_count === 0) return;
    setApplying(true);
    setError("");
    setApplyMessage("");
    try {
      const count = await backend().StageBatchRename(workspace.id, currentReq);
      setStagedCount(count);
      setApplyMessage(`Virtual Preview updated: staged ${count} rename(s) (no disk changes yet).`);
      onRefresh();
      await fetchPreview(currentReq);
    } catch (e) {
      setError(`Rename failed: ${String(e)}`);
    } finally {
      setApplying(false);
    }
  };

  const handleClearStagedRenames = async () => {
    setApplying(true);
    setError("");
    setApplyMessage("");
    try {
      await backend().ClearStagedRenames(workspace.id);
      setStagedCount(0);
      setApplyMessage(`Virtual Preview updated: cleared ${stagedCount} staged rename(s) (no disk changes).`);
      onRefresh();
    } catch (e) {
      setError(`Could not clear staged renames: ${String(e)}`);
    } finally {
      setApplying(false);
    }
  };

  const usesTagToken = pattern.includes("{tag}");
  const tagNeedsEmbeddingsOrModel = usesTagToken && (embeddedCount === 0 || !loadedModel);
  const renameCount = preview?.rename_count ?? 0;
  const pageCount = Math.max(1, Math.ceil((preview?.rows.length ?? 0) / pageSize));
  useEffect(() => { if (page > pageCount) setPage(pageCount); }, [page, pageCount]);

  return (
    <div className="flex h-full flex-col overflow-hidden">
      {/* Controls Header */}
      <div className="space-y-3 border-b border-slate-800 bg-slate-900/60 px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Presets:
            </span>
            {PATTERN_PRESETS.map((preset) => {
              const active = pattern.trim() === preset.pattern;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => setPattern(preset.pattern)}
                  className={`rounded-full border px-3 py-1 text-xs font-medium transition ${
                    active
                      ? "border-indigo-500 bg-indigo-600 text-white"
                      : "border-slate-700 bg-slate-800/80 text-slate-300 hover:border-indigo-500/60 hover:text-white"
                  }`}
                >
                  {preset.label}
                </button>
              );
            })}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={applying || loading || renameCount === 0}
              onClick={() => void handleStageRenames()}
              className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {applying ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin" />
              ) : (
                <PenLine className="h-3.5 w-3.5" />
              )}
              {applying ? "Updating Preview..." : "Stage Renames in Virtual Preview"}
            </button>
            {stagedCount > 0 && <button
              type="button"
              disabled={applying}
              onClick={() => void handleClearStagedRenames()}
              className="rounded-lg border border-slate-600 bg-slate-800 px-3 py-1.5 text-xs font-semibold text-slate-200 hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-50"
            >Clear Staged Renames</button>}
          </div>
        </div>

        {/* Pattern Input + Scope + Formatting Options */}
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex min-w-[280px] flex-1 items-center gap-2">
            <label className="shrink-0 text-xs font-medium text-slate-300">Pattern</label>
            <input
              ref={inputRef}
              value={pattern}
              onChange={(e) => setPattern(e.target.value)}
              placeholder="{date}_{category}_{seq}"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 font-mono text-xs text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div className="flex items-center gap-2 text-xs">
            <label className="text-slate-400">Scope</label>
            <select
              value={scope}
              onChange={(e) => setScope(e.target.value as "all" | "assigned" | "folder")}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
            >
              <option value="all">All Workspace Files</option>
              <option value="assigned">Assigned Categories Only</option>
              <option value="folder">Selected Folder</option>
            </select>

            {scope === "folder" && (
              <div className="flex items-center gap-1">
                <FolderOpen className="h-3.5 w-3.5 text-indigo-400" />
                <select
                  value={effectiveFolderID}
                  onChange={(e) => setSelectedFolderID(e.target.value)}
                  className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-white"
                >
                  {userFolders.length === 0 ? (
                    <option value="">No category folders</option>
                  ) : (
                    userFolders.map((f) => (
                      <option key={f.id} value={f.id}>
                        {f.rel_path || f.name}
                      </option>
                    ))
                  )}
                </select>
              </div>
            )}
          </div>

          <div className="flex items-center gap-2 text-xs">
            <label className="text-slate-400">Spaces</label>
            <select
              value={spaceReplacer}
              onChange={(e) => setSpaceReplacer(e.target.value as "_" | "-" | "keep")}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-white"
            >
              <option value="_">Underscores (_)</option>
              <option value="-">Hyphens (-)</option>
              <option value="keep">Keep Spaces</option>
            </select>

            <label className="text-slate-400">Order</label>
            <select
              value={sortOrder}
              onChange={(e) => setSortOrder(e.target.value as "date" | "filename")}
              className="rounded-lg border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-white"
            >
              <option value="date">Chronological</option>
              <option value="filename">Original Filename</option>
            </select>
          </div>
        </div>

        {/* Clickable Token Chips */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-slate-400">Insert token:</span>
            {TOKEN_CHIPS.map((chip) => (
              <button
                key={chip.token}
                type="button"
                title={chip.hint}
                onClick={() => insertToken(chip.token)}
                className="rounded-md border border-slate-700 bg-slate-800/80 px-2 py-0.5 font-mono text-[11px] text-indigo-300 transition hover:border-indigo-500 hover:bg-indigo-600/20 hover:text-white"
              >
                + {chip.token}
              </button>
            ))}
          </div>

          {preview && (
            <div className="flex flex-wrap items-center gap-3 text-[11px] text-slate-400">
              <span>
                <strong className="font-mono text-slate-200">{preview.total_files}</strong> in scope
              </span>
              <span>
                <strong className="font-mono text-emerald-300">{preview.rename_count}</strong> to rename
              </span>
              {preview.collision_count > 0 && (
                <span className="text-amber-300">
                  <strong className="font-mono">{preview.collision_count}</strong> collision(s) auto-numbered
                </span>
              )}
              {preview.companion_count > 0 && (
                <span className="text-indigo-300">
                  +<strong className="font-mono">{preview.companion_count}</strong> sidecar (.xmp/.aae)
                </span>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Banners */}
      {tagNeedsEmbeddingsOrModel && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-indigo-800/60 bg-indigo-950/35 px-4 py-2 text-xs text-indigo-200">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-indigo-400" />
            <span>
              <strong>{`{tag}`}</strong> uses cached CLIP/SigLIP embeddings plus a loaded text encoder. Items without embeddings or a loaded model show <code className="rounded bg-slate-900 px-1 py-0.5">Untagged</code>.
            </span>
          </div>
          <button
            type="button"
            onClick={() => {
              void onEnsureEmbeddings().then((ok) => {
                if (ok) {
                  onRefresh();
                  void fetchPreview(currentReq);
                }
              });
            }}
            className="rounded-md border border-indigo-500/60 bg-indigo-600/25 px-2.5 py-1 font-medium text-indigo-100 hover:bg-indigo-600 hover:text-white"
          >
            Load AI Model / Embed
          </button>
        </div>
      )}

      {error && (
        <div className="border-b border-rose-800/60 bg-rose-950/50 px-4 py-2 text-xs text-rose-200">
          {error}
        </div>
      )}

      {applyMessage && (
        <div className="flex items-center gap-2 border-b border-emerald-800/60 bg-emerald-950/40 px-4 py-2 text-xs text-emerald-200">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
          <span>{applyMessage}</span>
        </div>
      )}

      {/* Live Preview Table */}
      <div className="flex-1 overflow-auto p-4">
        {!preview || preview.rows.length === 0 ? (
          <div className="flex h-64 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 text-center text-slate-400">
            <PenLine className="mb-2 h-8 w-8 text-slate-600" />
            <p className="text-sm font-medium text-slate-300">No files match the selected scope</p>
            <p className="mt-1 text-xs text-slate-500">
              Switch Scope to All Workspace Files or scan files first.
            </p>
          </div>
        ) : (
          <>
          <div className="mb-3"><PaginationBar total={preview.rows.length} page={page} pageSize={pageSize} onPageChange={setPage} /></div>
          <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-900/50">
            <table className="w-full table-fixed border-collapse text-left text-xs">
              <thead className="sticky top-0 z-10 border-b border-slate-800 bg-slate-900 text-[11px] uppercase tracking-wider text-slate-400">
                <tr>
                  <th className="w-[104px] px-3 py-2.5">Thumb</th>
                  <th className="px-3 py-2.5">Current Filename</th>
                  <th className="w-9 px-1 py-2.5 text-center"></th>
                  <th className="px-3 py-2.5">New Filename</th>
                  <th className="w-[215px] px-3 py-2.5">Status / Collision Check</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {preview.rows.slice((page - 1) * pageSize, page * pageSize).map((row, pageIdx) => {
                  const idx = (page - 1) * pageSize + pageIdx;
                  const isCollision = row.collision || row.status === "collision_resolved";
                  const isMissing = row.status === "missing_source" || row.status === "error";
                  const isUnchanged = row.status === "unchanged";

                  return (
                    <tr
                      key={row.media_id}
                      className={
                        isCollision
                          ? "bg-amber-950/20 hover:bg-amber-950/30"
                          : isMissing
                            ? "bg-rose-950/15 hover:bg-rose-950/25"
                            : "hover:bg-slate-800/40"
                      }
                    >
                      <td className="px-3 py-2">
                        <button
                          type="button"
                          onClick={() => setPreviewIndex(idx)}
                          title="Click to inspect full-resolution preview"
                          className="group relative flex h-20 w-20 items-center justify-center overflow-hidden rounded-lg border border-slate-800 bg-slate-950 transition hover:border-indigo-500"
                        >
                          {row.thumb_url ? (
                            <img
                              src={row.thumb_url}
                              alt={row.current_name}
                              className="h-full w-full rounded-lg object-cover"
                              loading="lazy"
                            />
                          ) : row.media_type === "video" ? (
                            <Video className="h-6 w-6 text-slate-500" />
                          ) : (
                            <FileText className="h-6 w-6 text-slate-500" />
                          )}
                          <span className="pointer-events-none absolute bottom-1 right-1 rounded bg-black/75 p-1 text-slate-200 opacity-0 transition group-hover:opacity-100">
                            <Maximize2 className="h-3 w-3" />
                          </span>
                        </button>
                      </td>

                      <td className="px-3 py-2 align-middle">
                        <p className="truncate font-mono text-slate-200" title={row.src_path}>
                          {row.current_name}
                        </p>
                        <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[11px] text-slate-500">
                          <span>{row.date_taken_iso}</span>
                          <span>•</span>
                          <span>{row.category}</span>
                          {usesTagToken && (
                            <>
                              <span>•</span>
                              <span className="rounded bg-indigo-950/70 px-1.5 py-0.5 text-indigo-300">
                                tag: {row.ai_tag}
                              </span>
                            </>
                          )}
                        </div>
                      </td>

                      <td className="px-1 py-2 text-center align-middle text-slate-500">
                        <ArrowRight className="inline h-3.5 w-3.5" />
                      </td>

                      <td className="px-3 py-2 align-middle">
                        <p
                          title={row.dst_path}
                          className={`truncate font-mono font-medium ${
                            isCollision
                              ? "text-amber-300"
                              : isUnchanged
                                ? "text-slate-400"
                                : isMissing
                                  ? "text-rose-300 line-through"
                                  : "text-emerald-300"
                          }`}
                        >
                          {row.new_name}
                        </p>
                        {row.companion_exts && row.companion_exts.length > 0 && (
                          <p className="mt-1 text-[11px] text-indigo-300/80">
                            Co-renames {row.companion_exts.join(", ")} sidecar
                          </p>
                        )}
                      </td>

                      <td className="px-3 py-2 align-middle whitespace-nowrap">
                        {isCollision ? (
                          <span
                            title={row.collided_from ? `Resolved collision from ${row.collided_from}` : row.status_note}
                            className="inline-flex items-center gap-1 rounded-full border border-amber-600/60 bg-amber-950/60 px-2 py-0.5 text-[11px] font-medium text-amber-200"
                          >
                            <AlertTriangle className="h-3 w-3 text-amber-400" />
                            Collision Auto-Numbered
                          </span>
                        ) : isMissing ? (
                          <span className="inline-flex items-center gap-1 rounded-full border border-rose-700/60 bg-rose-950/60 px-2 py-0.5 text-[11px] font-medium text-rose-200">
                            {row.status_note || "Missing source"}
                          </span>
                        ) : isUnchanged ? (
                          <span className="inline-flex items-center rounded-full border border-slate-700 bg-slate-800 px-2 py-0.5 text-[11px] text-slate-400">
                            Unchanged
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded-full border border-emerald-700/60 bg-emerald-950/40 px-2 py-0.5 text-[11px] font-medium text-emerald-300">
                            <CheckCircle2 className="h-3 w-3" />
                            {row.status_note || "Ready"}
                          </span>
                        )}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          </>
        )}
      </div>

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
