import { useMemo, useState } from "react";
import { AlertTriangle, Check, Maximize2, ShieldAlert, Trash2 } from "lucide-react";
import { backend, formatBytes } from "../lib/bridge";
import { MediaPreviewModal, type PreviewMediaItem } from "./MediaPreviewModal";
import type { DuplicateGroupDTO } from "../types/api";

interface Props {
  workspaceID: string;
  groups: DuplicateGroupDTO[];
  similarityPercent: number;
  onRefresh: () => void;
  onSimilarityChange: (pct: number) => void;
}

const PRESETS = [
  { label: "Exact Visual (100%)", pct: 100 },
  { label: "Strict (90%)", pct: 90 },
  { label: "Balanced (85%)", pct: 85 },
  { label: "Loose (75%)", pct: 75 },
];

export function DuplicatesTab({
  workspaceID,
  groups,
  similarityPercent,
  onRefresh,
  onSimilarityChange,
}: Props) {
  const [filterType, setFilterType] = useState<"all" | "exact" | "perceptual">("all");
  const [busy, setBusy] = useState(false);
  const [banner, setBanner] = useState("");
  const [confirmPurge, setConfirmPurge] = useState(false);
  const [previewIndex, setPreviewIndex] = useState<number | null>(null);

  const visibleGroups = useMemo(() => {
    return groups.filter((g) => filterType === "all" || g.group_type === filterType);
  }, [groups, filterType]);

  const previewItems = useMemo<PreviewMediaItem[]>(() => {
    const items: PreviewMediaItem[] = [];
    for (const g of visibleGroups) {
      for (const m of g.members) {
        items.push({
          id: `${g.id}:${m.media_id}`,
          filename: m.filename,
          media_url: m.media_url,
          thumb_url: m.thumb_url,
          source_path: m.source_path,
          media_type: m.media_type,
          size_bytes: m.size_bytes,
          width: m.width,
          height: m.height,
          date_iso: m.date_iso,
          badge: m.decision === "keep" ? "Keep" : "Quarantine",
          badgeColorClass: m.decision === "keep" ? "bg-emerald-600 text-white" : "bg-amber-600 text-white",
          subtitle: m.is_destination_existing
            ? "Existing destination file"
            : g.group_type === "perceptual" && m.distance_to_keeper > 0
              ? `${m.distance_to_keeper} bit perceptual difference`
              : `${g.group_type} duplicate (${g.members.length} files)`,
        });
      }
    }
    return items;
  }, [visibleGroups]);

  const quarantineCandidates = useMemo(() => {
    const ids: string[] = [];
    for (const g of visibleGroups) {
      for (const m of g.members) {
        if (m.decision === "quarantine" && !m.is_destination_existing) {
          ids.push(m.media_id);
        }
      }
    }
    return ids;
  }, [visibleGroups]);

  const toggleDecision = async (groupID: string, mediaID: string, current: string) => {
    const next = current === "keep" ? "quarantine" : "keep";
    await backend().SetDuplicateMemberDecision(groupID, mediaID, next);
    onRefresh();
  };

  const handleQuarantine = async () => {
    if (quarantineCandidates.length === 0) return;
    setBusy(true);
    setBanner("");
    try {
      const res = await backend().QuarantineDuplicates(workspaceID, quarantineCandidates);
      setBanner(`Moved ${res.succeeded} duplicate/companion file(s) to _Duplicates/. Undoable from History.`);
      onRefresh();
    } catch (e) {
      setBanner(`Error: ${String(e)}`);
    } finally {
      setBusy(false);
    }
  };

  const handlePurge = async () => {
    setBusy(true);
    setBanner("");
    try {
      const res = await backend().PurgeQuarantine(workspaceID, true);
      setConfirmPurge(false);
      setBanner(`Permanently purged ${res.purged_files} file(s), freeing ${formatBytes(res.freed_bytes)}.`);
      onRefresh();
    } catch (e) {
      setBanner(`Purge error: ${String(e)}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/60 px-5 py-3">
        <div className="flex items-center gap-2">
          {(["all", "exact", "perceptual"] as const).map((t) => (
            <button
              key={t}
              onClick={() => setFilterType(t)}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium capitalize ${
                filterType === t ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            >
              {t} ({groups.filter((g) => t === "all" || g.group_type === t).length})
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-950 px-3 py-1.5">
            <span className="text-xs text-slate-400">Perceptual Similarity:</span>
            <input
              type="range"
              min={60}
              max={100}
              value={similarityPercent}
              onChange={(e) => onSimilarityChange(Number(e.target.value))}
              className="w-28 accent-indigo-500"
            />
            <span className="w-10 text-right font-mono text-xs text-indigo-300">{similarityPercent}%</span>
            <div className="hidden gap-1 xl:flex">
              {PRESETS.map((p) => (
                <button
                  key={p.pct}
                  onClick={() => onSimilarityChange(p.pct)}
                  className={`rounded px-2 py-0.5 text-[11px] ${
                    similarityPercent === p.pct ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                  }`}
                >
                  {p.label.split(" ")[0]}
                </button>
              ))}
            </div>
          </div>

          <button
            disabled={busy || quarantineCandidates.length === 0}
            onClick={handleQuarantine}
            className="flex items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-amber-500 disabled:opacity-40"
          >
            <ShieldAlert className="h-4 w-4" />
            Quarantine Marked ({quarantineCandidates.length})
          </button>

          {!confirmPurge ? (
            <button
              disabled={busy}
              onClick={() => setConfirmPurge(true)}
              className="flex items-center gap-1.5 rounded-lg border border-rose-700/60 bg-rose-950/40 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-900/50"
            >
              <Trash2 className="h-4 w-4" /> Purge Quarantine
            </button>
          ) : (
            <div className="flex items-center gap-1.5 rounded-lg border border-rose-600 bg-rose-950 px-2.5 py-1">
              <span className="text-xs text-rose-200">Delete permanently?</span>
              <button onClick={handlePurge} className="rounded bg-rose-600 px-2 py-0.5 text-xs font-semibold text-white">
                Confirm
              </button>
              <button onClick={() => setConfirmPurge(false)} className="rounded px-2 py-0.5 text-xs text-slate-300">
                Cancel
              </button>
            </div>
          )}
        </div>
      </div>

      {banner && (
        <div className="border-b border-slate-800 bg-indigo-950/40 px-5 py-2 text-xs text-indigo-200">{banner}</div>
      )}

      <div className="flex-1 space-y-4 overflow-y-auto p-5">
        {visibleGroups.length === 0 ? (
          <div className="flex h-64 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 text-slate-400">
            <Check className="mb-2 h-8 w-8 text-emerald-500" />
            <p className="text-sm font-medium text-slate-200">No duplicate groups detected at {similarityPercent}% similarity.</p>
            <p className="mt-1 text-xs">Scan a workspace or lower the perceptual similarity slider to review near-duplicates.</p>
          </div>
        ) : (
          visibleGroups.map((g) => (
            <div key={g.id} className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
              <div className="mb-3 flex items-center justify-between text-xs">
                <div className="flex items-center gap-2">
                  <span
                    className={`rounded-full px-2.5 py-0.5 font-medium uppercase ${
                      g.group_type === "exact" ? "bg-rose-500/20 text-rose-300" : "bg-amber-500/20 text-amber-300"
                    }`}
                  >
                    {g.group_type}
                  </span>
                  <span className="font-mono text-slate-400">{g.signature_key}</span>
                </div>
                <span className="text-slate-400">{g.members.length} files</span>
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
                {g.members.map((m) => {
                  const keep = m.decision === "keep";
                  return (
                    <div
                      key={m.media_id}
                      onClick={() => !m.is_destination_existing && toggleDecision(g.id, m.media_id, m.decision)}
                      className={`cursor-pointer overflow-hidden rounded-lg border transition ${
                        keep
                          ? "border-emerald-500/70 bg-emerald-950/20"
                          : "border-amber-600/60 bg-amber-950/15 opacity-90"
                      }`}
                    >
                      <div className="relative aspect-video bg-slate-950">
                        {m.thumb_url ? (
                          <img src={m.thumb_url} alt={m.filename} className="h-full w-full object-contain" loading="lazy" />
                        ) : (
                          <div className="flex h-full items-center justify-center text-xs text-slate-500">{m.media_type}</div>
                        )}
                        <span
                          className={`absolute left-2 top-2 rounded px-2 py-0.5 text-[10px] font-bold uppercase ${
                            keep ? "bg-emerald-600 text-white" : "bg-amber-600 text-white"
                          }`}
                        >
                          {keep ? "Keep" : "Quarantine"}
                        </span>
                        {m.is_destination_existing && (
                          <span className="absolute right-2 top-2 rounded bg-sky-600 px-2 py-0.5 text-[10px] font-semibold text-white">
                            In Library
                          </span>
                        )}
                        <button
                          type="button"
                          onClick={(e) => {
                            e.stopPropagation();
                            const idx = previewItems.findIndex((p) => p.id === `${g.id}:${m.media_id}`);
                            if (idx >= 0) setPreviewIndex(idx);
                          }}
                          title="Open full-resolution preview"
                          className="absolute bottom-2 right-2 rounded-md border border-slate-700/80 bg-black/75 p-1.5 text-slate-200 transition hover:border-slate-500 hover:bg-slate-900 hover:text-white"
                        >
                          <Maximize2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                      <div className="space-y-1 p-2.5 text-xs">
                        <p className="truncate font-medium text-white" title={m.source_path}>
                          {m.filename}
                        </p>
                        <div className="flex items-center justify-between text-[11px] text-slate-400">
                          <span>{m.width && m.height ? `${m.width}×${m.height}` : m.media_type}</span>
                          <span>{formatBytes(m.size_bytes)}</span>
                        </div>
                        <p className="truncate text-[10px] text-slate-500" title={m.source_path}>
                          {m.source_path}
                        </p>
                        {g.group_type === "perceptual" && m.distance_to_keeper > 0 && (
                          <p className="flex items-center gap-1 text-[10px] text-amber-300">
                            <AlertTriangle className="h-3 w-3" /> {m.distance_to_keeper} bit diff
                          </p>
                        )}
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          ))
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
