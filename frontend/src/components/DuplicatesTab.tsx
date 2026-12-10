import { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, Check, Maximize2, ShieldAlert } from "lucide-react";
import { backend, formatBytes } from "../lib/bridge";
import { MediaPreviewModal, type PreviewMediaItem } from "./MediaPreviewModal";
import { PaginationBar } from "./PaginationBar";
import type { DuplicateGroupDTO } from "../types/api";

interface Props {
  workspaceID: string;
  groups: DuplicateGroupDTO[];
  similarityPercent: number;
  onRefresh: () => void | Promise<void>;
  onRefreshGroups: () => Promise<void>;
  onSimilarityChange: (pct: number, keepRule: "best_visual_quality" | "highest_pixel_resolution") => Promise<void>;
}

const PRESETS = [
  { label: "Exact Visual (100%)", pct: 100 },
  { label: "Strict (90%)", pct: 90 },
  { label: "Balanced (85%)", pct: 85 },
];
const MIN_SIMILARITY_PERCENT = 80;

export function DuplicatesTab({
  groups,
  workspaceID,
  similarityPercent,
  onRefresh,
  onRefreshGroups,
  onSimilarityChange,
}: Props) {
  const normalizedSimilarityPercent = Math.max(MIN_SIMILARITY_PERCENT, Math.min(100, similarityPercent));
  const [filterType, setFilterType] = useState<"all" | "exact" | "perceptual">("all");
  const [busy, setBusy] = useState(false);
  const [recomputing, setRecomputing] = useState(false);
  const [keepRule, setKeepRule] = useState<"best_visual_quality" | "highest_pixel_resolution">("best_visual_quality");
  const [banner, setBanner] = useState("");
  const [queue, setQueue] = useState<"needs_review" | "skipped" | "quarantined">("needs_review");
  const [selected, setSelected] = useState<string[]>([]);
  const [previewIndex, setPreviewIndex] = useState<number | null>(null);
  const [page, setPage] = useState(1);
  const [expandedMembers, setExpandedMembers] = useState<Record<string, number>>({});
  const [draftSimilarity, setDraftSimilarity] = useState(normalizedSimilarityPercent);
  const pageSize = 25;
  const memberPageSize = 24;
  const decisionQueues = useRef(new Map<string, Promise<void>>());
  const triageInFlight = useRef(false);
  const similarityStartRef = useRef(normalizedSimilarityPercent);
  const draftSimilarityRef = useRef(normalizedSimilarityPercent);
  const similarityKeyAdjustingRef = useRef(false);
  const [keepOverrideGroups, setKeepOverrideGroups] = useState<Set<string>>(() => new Set());
  const [decisionOverrides, setDecisionOverrides] = useState<Record<string, DuplicateGroupDTO["members"][number]["decision"]>>({});

  const effectiveGroups = useMemo(() => groups.map((g) => ({
    ...g,
    members: g.members.map((m) => {
      const decision = decisionOverrides[`${g.id}:${m.media_id}`];
      return decision ? { ...m, decision } : m;
    }),
  })), [groups, decisionOverrides]);

  useEffect(() => {
    setDecisionOverrides((current) => {
      let changed = false;
      const next = { ...current };
      for (const [key, decision] of Object.entries(current)) {
        const [groupID, mediaID] = key.split(":");
        const member = groups.find((group) => group.id === groupID)?.members.find((item) => item.media_id === mediaID);
        if (member?.decision === decision) {
          delete next[key];
          changed = true;
        }
      }
      return changed ? next : current;
    });
  }, [groups]);

  useEffect(() => { setExpandedMembers({}); }, [workspaceID]);
  useEffect(() => {
    setDraftSimilarity(normalizedSimilarityPercent);
    draftSimilarityRef.current = normalizedSimilarityPercent;
    similarityStartRef.current = normalizedSimilarityPercent;
  }, [workspaceID, normalizedSimilarityPercent]);

  const statusCounts = useMemo(() => {
    const count = (matches: (decision: string) => boolean) => new Set(
      effectiveGroups.flatMap((g) => g.members
        .filter((m) => matches(m.decision))
        .map((m) => m.media_id)),
    ).size;
    return {
      needs_review: count((decision) => decision !== "keep" && decision !== "skip_on_apply" && decision !== "quarantine"),
      skipped: count((decision) => decision === "skip_on_apply"),
      quarantined: count((decision) => decision === "quarantine"),
    };
  }, [effectiveGroups]);

  const statusGroups = useMemo(
    () => effectiveGroups
      .map((g) => {
        const members = g.members;
        return {
          ...g,
          allKeep: members.length > 0 && members.every((m) => m.decision === "keep"),
          members: members.filter((m) => queue === "needs_review"
          ? m.decision !== "skip_on_apply" && m.decision !== "quarantine"
          : m.decision === (queue === "skipped" ? "skip_on_apply" : "quarantine")),
        };
      })
      .filter((g) => g.members.length > 0 && (queue !== "needs_review"
        || g.members.some((m) => m.decision !== "keep")
        || g.allKeep
        || (keepOverrideGroups.has(g.id) && g.members.every((m) => m.decision === "keep")))),
    [effectiveGroups, queue, keepOverrideGroups],
  );

  const visibleGroups = useMemo(
    () => statusGroups.filter((g) => filterType === "all" || g.group_type === filterType),
    [statusGroups, filterType],
  );
  useEffect(() => { setPage(1); }, [queue, filterType, similarityPercent]);
  const pageCount = Math.max(1, Math.ceil(visibleGroups.length / pageSize));
  useEffect(() => { if (page > pageCount) setPage(pageCount); }, [page, pageCount]);
  const pageGroups = visibleGroups.slice((page - 1) * pageSize, page * pageSize);
  const renderedMembers = (group: DuplicateGroupDTO) => {
    const limit = expandedMembers[group.id] ?? memberPageSize;
    const keeperIndex = group.members.findIndex(member => member.media_id === group.keeper_media_id);
    if (keeperIndex < 0) return group.members.slice(0, limit);
    const members = [group.members[keeperIndex]];
    for (let index = 0; index < group.members.length && members.length < limit; index++) {
      if (index !== keeperIndex) members.push(group.members[index]);
    }
    return members;
  };

  const commitSimilarity = async (pct = draftSimilarityRef.current) => {
    pct = Math.max(MIN_SIMILARITY_PERCENT, Math.min(100, pct));
    if (busy || pct === similarityStartRef.current) return;
    similarityStartRef.current = pct;
    draftSimilarityRef.current = pct;
    setDraftSimilarity(pct);
    setBusy(true);
    setRecomputing(true);
    setBanner("");
    try {
      await onSimilarityChange(pct, keepRule);
    } catch (error) {
      setBanner(`Could not recalculate perceptual duplicates: ${String(error)}`);
    } finally {
      setRecomputing(false);
      setBusy(false);
    }
  };

  const applySimilarityPreset = (pct: number) => {
    if (busy) return;
    draftSimilarityRef.current = pct;
    setDraftSimilarity(pct);
    void commitSimilarity(pct);
  };

  const previewItems = useMemo<PreviewMediaItem[]>(() => {
    const items: PreviewMediaItem[] = [];
    for (const g of pageGroups) {
      for (const m of renderedMembers(g)) {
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
          badge: m.decision === "keep" ? "KEEP" : m.decision === "skip_on_apply" ? "Skipped" : m.decision === "quarantine" ? "Quarantined" : "DUPLICATE",
          badgeColorClass: m.decision === "keep" ? "bg-emerald-600 text-white" : "bg-amber-600 text-white",
          subtitle: m.duplicate_of_filename && m.duplicate_of_media_id !== m.media_id ? `Duplicate of ${m.duplicate_of_filename} (${m.duplicate_similarity_pct}%)` : m.is_destination_existing
            ? "Existing destination file"
            : g.group_type === "perceptual" && m.distance_to_keeper > 0
              ? `${m.distance_to_keeper} bit perceptual difference`
              : `${g.group_type} duplicate (${g.members.length} files)`,
        });
      }
    }
    return items;
  }, [pageGroups, expandedMembers]);

  const queuedGroups = visibleGroups;

  const restorableSelectionKeys = useMemo(
    () => queue === "needs_review" ? [] : queuedGroups.flatMap((g) => g.members.map((m) => `${g.id}:${m.media_id}`)),
    [queue, queuedGroups],
  );
  const allRestorableSelected = restorableSelectionKeys.length > 0
    && restorableSelectionKeys.every((key) => selected.includes(key));

  const duplicateCandidates = useMemo(() => {
    if (queue !== "needs_review") return [];
    const seen = new Set<string>();
    return queuedGroups.flatMap((g) => g.members
      .filter((m) => m.decision !== "keep" && !m.is_destination_existing && !seen.has(m.media_id))
      .map((m) => { seen.add(m.media_id); return { groupID: g.id, mediaID: m.media_id }; }));
  }, [queuedGroups, queue]);

  const toggleKeep = async (groupID: string, mediaID: string, isKeep: boolean) => {
    if (busy || triageInFlight.current) return;
    const key = `${groupID}:${mediaID}`;
    const decision = isKeep ? "undecided" : "keep";
    setDecisionOverrides((current) => ({ ...current, [key]: decision }));
    if (!isKeep) {
      setKeepOverrideGroups((current) => new Set(current).add(groupID));
    }
    const previous = decisionQueues.current.get(key) || Promise.resolve();
    let saved = false;
    const update = previous.catch(() => undefined).then(async () => {
      await backend().SetDuplicateMemberDecision(groupID, mediaID, decision);
      saved = true;
      await onRefreshGroups();
    });
    decisionQueues.current.set(key, update);
    try {
      setBanner("");
      await update;
    } catch (e) {
      if (!saved) {
        setDecisionOverrides((current) => {
          if (current[key] !== decision) return current;
          const next = { ...current };
          delete next[key];
          return next;
        });
        setBanner(`Error: ${String(e)}`);
      } else {
        setBanner(`Decision saved, but the review list could not refresh: ${String(e)}`);
      }
    } finally {
      if (decisionQueues.current.get(key) === update) decisionQueues.current.delete(key);
    }
  };

  const triageSelected = async (decision: "skip_on_apply" | "quarantine" | "undecided") => {
    if (busy || triageInFlight.current) return;
    const targets = queue === "needs_review"
      ? duplicateCandidates
      : selected.map((key) => {
        const [groupID, mediaID] = key.split(":");
        return { groupID, mediaID };
      });
    if (!targets.length) return;
    triageInFlight.current = true;
    setBusy(true);
    try {
      await Promise.all([...decisionQueues.current.values()]);
      for (const { groupID, mediaID } of targets) await backend().SetDuplicateMemberDecision(groupID, mediaID, decision);
      setKeepOverrideGroups((current) => {
        const next = new Set(current);
        for (const { groupID } of targets) next.delete(groupID);
        return next;
      });
      setDecisionOverrides((current) => {
        const next = { ...current };
        for (const { groupID, mediaID } of targets) delete next[`${groupID}:${mediaID}`];
        return next;
      });
      setSelected([]); setBanner(decision === "skip_on_apply" ? "Selected duplicates will be skipped during Apply; source files remain untouched." : decision === "quarantine" ? "Selected duplicates are queued for Quarantined/ during Review & Apply." : "Selected duplicates restored to Needs Review.");
      await onRefresh();
    } catch (e) {
      setBanner(`Error: ${String(e)}`);
    } finally {
      triageInFlight.current = false;
      setBusy(false);
    }
  };

  const changeKeepRule = async (rule: typeof keepRule) => {
    if (busy || rule === keepRule) return;
    setBusy(true);
    try {
      await backend().SetDuplicateKeepRule(workspaceID, rule);
      setKeepRule(rule);
      setBanner("");
      await onRefreshGroups();
    } catch (e) {
      setBanner(`Could not update the suggested keepers: ${String(e)}`);
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 bg-slate-900/60 px-5 py-3">
        <div className="flex items-center gap-2">
          {(["needs_review", "skipped", "quarantined"] as const).map(q => <button key={q} onClick={() => { setQueue(q); setSelected([]); }} className={`rounded-lg px-3 py-1.5 text-xs font-medium ${queue === q ? "bg-emerald-700 text-white" : "bg-slate-800 text-slate-300"}`}>{q === "needs_review" ? "Needs Review" : q === "skipped" ? "Skipped" : "Quarantined"} ({statusCounts[q]})</button>)}
          <span aria-hidden="true" className="mx-1 h-6 border-l border-slate-700" />
          {(["all", "exact", "perceptual"] as const).map((t) => (
            <button
              key={t}
              onClick={() => setFilterType(t)}
              className={`rounded-lg px-3 py-1.5 text-xs font-medium capitalize ${
                filterType === t ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
              }`}
            >
              {t === "all" ? "All Types" : `${t === "exact" ? "Exact" : "Perceptual"} (${statusGroups.filter((g) => g.group_type === t).length})`}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-slate-950 p-1">
            <span className="px-2 text-xs text-slate-400">Keep Rule:</span>
            {([[
              "best_visual_quality", "Best Visual Quality",
            ], ["highest_pixel_resolution", "Highest Pixel Resolution"]] as const).map(([rule, label]) => (
              <button key={rule} type="button" disabled={busy} onClick={() => void changeKeepRule(rule)}
                className={`rounded-md px-2.5 py-1.5 text-xs font-medium transition disabled:opacity-50 ${keepRule === rule ? "bg-emerald-700 text-white" : "text-slate-300 hover:bg-slate-800"}`}>
                {label}
              </button>
            ))}
          </div>
          <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-slate-950 px-3 py-1.5">
            <span className="text-xs text-slate-400">Perceptual Similarity:</span>
            <input
              type="range"
              min={MIN_SIMILARITY_PERCENT}
              max={100}
              value={draftSimilarity}
              disabled={busy || recomputing}
              onPointerDown={() => { similarityStartRef.current = draftSimilarityRef.current; }}
              onPointerUp={() => void commitSimilarity()}
              onPointerCancel={() => void commitSimilarity()}
              onKeyDown={(e) => {
                if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown"].includes(e.key) && !similarityKeyAdjustingRef.current) {
                  similarityStartRef.current = draftSimilarityRef.current;
                  similarityKeyAdjustingRef.current = true;
                }
              }}
              onKeyUp={(e) => {
                if (["ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Home", "End", "PageUp", "PageDown"].includes(e.key) && similarityKeyAdjustingRef.current) {
                  similarityKeyAdjustingRef.current = false;
                  void commitSimilarity();
                }
              }}
              onChange={(e) => {
                const value = Number(e.target.value);
                draftSimilarityRef.current = value;
                setDraftSimilarity(value);
              }}
              className="w-28 accent-indigo-500 disabled:opacity-50"
            />
            <span className="w-10 text-right font-mono text-xs text-indigo-300">{draftSimilarity}%</span>
            {recomputing && <span className="whitespace-nowrap text-xs text-indigo-300">Recalculating…</span>}
            <div className="flex shrink-0 gap-1">
              {PRESETS.map((p) => (
                <button
                  key={p.pct}
                  disabled={busy || recomputing}
                  onClick={() => applySimilarityPreset(p.pct)}
                  className={`rounded px-2 py-0.5 text-[11px] disabled:opacity-40 ${
                    normalizedSimilarityPercent === p.pct ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                  }`}
                >
                  {p.label.split(" ")[0]}
                </button>
              ))}
            </div>
          </div>

          {queue === "needs_review" ? <>
            <button disabled={busy || duplicateCandidates.length === 0} onClick={() => void triageSelected("skip_on_apply")} className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-40">
              Skip ({duplicateCandidates.length})
            </button>
            <button disabled={busy || duplicateCandidates.length === 0} onClick={() => void triageSelected("quarantine")} className="flex items-center gap-1.5 rounded-lg bg-amber-600 px-3 py-1.5 text-xs font-medium text-white disabled:opacity-40"><ShieldAlert className="h-4 w-4"/> Quarantine ({duplicateCandidates.length})</button>
          </> : <>
            <button
              disabled={busy || restorableSelectionKeys.length === 0 || allRestorableSelected}
              onClick={() => setSelected(restorableSelectionKeys)}
              className="rounded-lg border border-slate-700 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800 disabled:opacity-40"
            >
              Select All
            </button>
            <button disabled={busy || !selected.length} onClick={() => void triageSelected("undecided")} className={`rounded-lg px-3 py-1.5 text-xs font-medium disabled:opacity-40 ${selected.length ? "bg-emerald-600 text-white hover:bg-emerald-500" : "border border-slate-700 text-slate-200"}`}>Restore to Review ({selected.length})</button>
          </>}
        </div>
      </div>

      {banner && (
        <div className="border-b border-slate-800 bg-indigo-950/40 px-5 py-2 text-xs text-indigo-200">{banner}</div>
      )}

      <div className="flex-1 space-y-4 overflow-y-auto p-5">
        {queuedGroups.length === 0 ? (
          <div className="flex h-64 flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 text-slate-400">
            <Check className="mb-2 h-8 w-8 text-emerald-500" />
            <p className="text-sm font-medium text-slate-200">No duplicate groups detected at {similarityPercent}% similarity.</p>
            <p className="mt-1 text-xs">Scan a workspace or lower the perceptual similarity slider to review near-duplicates.</p>
          </div>
        ) : (
          <>
          <PaginationBar total={queuedGroups.length} page={page} pageSize={pageSize} onPageChange={setPage} />
          {pageGroups.map((g) => (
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
                {(() => {
                  const keeperMember = g.members.find(member => member.media_id === g.keeper_media_id);
                  return renderedMembers(g).map((m) => {
                  const keep = m.decision === "keep";
                  const selectionKey = `${g.id}:${m.media_id}`;
                  const keeper = keeperMember?.media_id !== m.media_id ? keeperMember : undefined;
                  const duplicateOf = m.duplicate_of_media_id !== m.media_id
                    ? m.duplicate_of_filename || keeper?.filename
                    : keeper?.filename;
                  return (
                    <div
                      key={m.media_id}
                      onClick={() => m.is_destination_existing
                        ? undefined
                        : queue === "needs_review"
                        ? void toggleKeep(g.id, m.media_id, keep)
                        : setSelected(s => s.includes(selectionKey) ? s.filter(x => x !== selectionKey) : [...s, selectionKey])}
                      className={`${m.is_destination_existing ? "cursor-default" : "cursor-pointer"} overflow-hidden rounded-lg border transition ${
                        selected.includes(selectionKey)
                          ? queue === "needs_review"
                            ? "border-indigo-400 ring-1 ring-indigo-400/60"
                            : "border-emerald-400 ring-1 ring-emerald-400/60"
                          : keep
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
                          {keep ? "KEEP" : m.decision === "skip_on_apply" ? "SKIPPED" : m.decision === "quarantine" ? "QUARANTINED" : "DUPLICATE"}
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
                        {m.decision === "keep" ? <p className="text-[10px] text-emerald-300">Keeper</p> : duplicateOf ? <p className="text-[10px] text-indigo-300">Duplicate of {duplicateOf} ({m.duplicate_similarity_pct || 100}%)</p> : <p className="text-[10px] text-slate-400">Duplicate candidate</p>}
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
                  });
                })()}
              </div>
              {(expandedMembers[g.id] ?? memberPageSize) < g.members.length && (
                <button type="button" onClick={() => setExpandedMembers(current => ({ ...current, [g.id]: (current[g.id] ?? memberPageSize) + memberPageSize }))} className="mt-3 rounded-md border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800">
                  Show more ({g.members.length - (expandedMembers[g.id] ?? memberPageSize)} remaining)
                </button>
              )}
            </div>
          ))}
          <PaginationBar total={queuedGroups.length} page={page} pageSize={pageSize} onPageChange={setPage} />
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
