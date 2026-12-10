import { useEffect, useState } from "react";
import { AlertCircle, AlertTriangle, CheckCircle2, History, Play, RotateCcw, X } from "lucide-react";
import { backend, formatBytes, subscribeEvent } from "../lib/bridge";
import type { ApplyBatch, BatchErrorSummary, BatchResult, DryRunPlan, ExecProgress, UndoSummary } from "../types/api";

interface Props {
  open: boolean;
  initialTab: "apply" | "history";
  workspaceID: string;
  defaultMode: "move" | "copy";
  onClose: () => void;
  onAppliedOrUndone: () => void;
}

export function DryRunAndHistoryModal({
  open,
  initialTab,
  workspaceID,
  defaultMode,
  onClose,
  onAppliedOrUndone,
}: Props) {
  const [tab, setTab] = useState<"apply" | "history">(initialTab);
  const [mode, setMode] = useState<"move" | "copy">(defaultMode);
  const [skipReview, setSkipReview] = useState(false);
  const [plan, setPlan] = useState<DryRunPlan | null>(null);
  const [batches, setBatches] = useState<ApplyBatch[]>([]);
  const [undoReport, setUndoReport] = useState<UndoSummary | null>(null);
  const [appliedResult, setAppliedResult] = useState<BatchResult | null>(null);
  const [execProg, setExecProg] = useState<ExecProgress | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const [messageTone, setMessageTone] = useState<"info" | "error">("info");
  const [bannerErrors, setBannerErrors] = useState<BatchErrorSummary[]>([]);
  const [confirmUnclassifiedReview, setConfirmUnclassifiedReview] = useState(false);

  useEffect(() => {
    setTab(initialTab);
  }, [initialTab]);

  useEffect(() => {
    if (open) {
      setMode(defaultMode);
    }
  }, [open, defaultMode]);

  useEffect(() => {
    if (!open) {
      setExecProg(null);
      return;
    }
    const u1 = subscribeEvent<ExecProgress>("apply:progress", (p) => {
      setExecProg(p.phase === "done" ? null : p);
    });
    const u2 = subscribeEvent<ExecProgress>("undo:progress", (p) => {
      setExecProg(p.phase === "done" ? null : p);
    });
    return () => {
      u1();
      u2();
    };
  }, [open]);

  useEffect(() => {
    if (!open || !workspaceID) return;
    setMessage("");
    setMessageTone("info");
    setBannerErrors([]);
    setUndoReport(null);
    setAppliedResult(null);
    setConfirmUnclassifiedReview(false);
    void (async () => {
      try {
        const [p, b] = await Promise.all([
          backend().PlanApply(workspaceID, mode, skipReview),
          backend().ListBatches(workspaceID),
        ]);
        setPlan(p);
        setBatches(b || []);
      } catch (e) {
        setMessageTone("error");
        setMessage(String(e));
      }
    })();
  }, [open, workspaceID, mode, skipReview]);

  if (!open) return null;

  const handleApply = async () => {
    setBusy(true);
    setMessage("");
    setBannerErrors([]);
    setAppliedResult(null);
    setExecProg({
      phase: "apply",
      processed: 0,
      total: plan?.total_files || 0,
      current: "Preparing operations...",
    });
    try {
      const res = await backend().ExecuteApply(workspaceID, mode, skipReview);
      const topErrors: BatchErrorSummary[] = res.batch.top_errors?.length
        ? res.batch.top_errors
        : summarizeOpErrors(res.errors || []);
      setAppliedResult(res);
      if (res.failed > 0) {
        setMessageTone("error");
        setMessage(`Applied ${res.primary_succeeded} file(s) (+ ${res.sidecar_succeeded} sidecar(s)); ${res.failed} operation(s) failed. Batch ${res.batch.ID.slice(0, 8)} logged.`);
      } else {
        setMessage("");
      }
      setBannerErrors(topErrors);
      const [p, b] = await Promise.all([
        backend().PlanApply(workspaceID, mode, skipReview),
        backend().ListBatches(workspaceID),
      ]);
      setPlan(p);
      setBatches(b || []);
      setConfirmUnclassifiedReview(false);
      onAppliedOrUndone();
    } catch (e) {
      setMessageTone("error");
      setMessage(String(e));
    } finally {
      setBusy(false);
      setExecProg(null);
    }
  };

  const handleUndo = async (batchID: string) => {
    setBusy(true);
    setMessage("");
    setBannerErrors([]);
    setAppliedResult(null);
    setExecProg({
      phase: "undo",
      processed: 0,
      total: 0,
      current: "Reverting batch...",
    });
    try {
      const sum = await backend().UndoBatch(workspaceID, batchID);
      setUndoReport(sum);
      const [p, b] = await Promise.all([
        backend().PlanApply(workspaceID, mode, skipReview),
        backend().ListBatches(workspaceID),
      ]);
      setPlan(p);
      setBatches(b || []);
      onAppliedOrUndone();
    } catch (e) {
      setMessageTone("error");
      setMessage(String(e));
    } finally {
      setBusy(false);
      setExecProg(null);
    }
  };

  const applyBlockedByGuardrail = Boolean(plan?.all_review_unclassified && !confirmUnclassifiedReview);
  const canUndoBatch = (b: ApplyBatch) =>
    b.BatchType !== "purge" && b.Status !== "undone" && b.SucceededOps > 0 && b.undoable_ops > 0;
  const newestActiveBatch = batches.find(canUndoBatch);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="flex max-h-[85vh] w-full max-w-3xl flex-col rounded-xl border border-slate-700 bg-slate-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <button
              onClick={() => setTab("apply")}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold ${
                tab === "apply" ? "bg-indigo-600 text-white" : "text-slate-300 hover:bg-slate-800"
              }`}
            >
              <Play className="h-3.5 w-3.5" /> Review &amp; Apply to Disk
            </button>
            <button
              onClick={() => setTab("history")}
              className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold ${
                tab === "history" ? "bg-indigo-600 text-white" : "text-slate-300 hover:bg-slate-800"
              }`}
            >
              <History className="h-3.5 w-3.5" /> Batch Undo History ({batches.length})
            </button>
          </div>
          <button onClick={onClose} className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white">
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-5 text-sm">
          {busy && execProg && (
            <div className="rounded-lg border border-indigo-700/60 bg-indigo-950/40 p-3 text-xs text-indigo-100">
              <div className="mb-1.5 flex items-center justify-between gap-3">
                <span className="font-semibold">
                  {execProg.phase === "undo" ? "Reverting operations..." : "Applying file operations to disk..."}
                </span>
                <span className="font-mono text-indigo-300">
                  {execProg.total > 0
                    ? `${Math.min(execProg.processed + (execProg.processed < execProg.total ? 1 : 0), execProg.total)} / ${execProg.total}`
                    : "Working..."}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className="h-full bg-indigo-500 transition-all duration-150"
                  style={{
                    width:
                      execProg.total > 0
                        ? `${Math.min(100, Math.round(((execProg.processed + (execProg.processed < execProg.total ? 0.5 : 0)) / execProg.total) * 100))}%`
                        : "100%",
                  }}
                />
              </div>
              {execProg.current && (
                <p className="mt-1.5 truncate font-mono text-[11px] text-indigo-300/90" title={execProg.current}>
                  {execProg.current}
                </p>
              )}
            </div>
          )}

          {message && (
            <div
              className={`rounded-lg border px-3 py-2 text-xs ${
                messageTone === "error"
                  ? "border-rose-700/60 bg-rose-950/40 text-rose-200"
                  : "border-indigo-700/60 bg-indigo-950/40 text-indigo-200"
              }`}
            >
              <p className="font-medium">{message}</p>
              {bannerErrors.length > 0 && (
                <ul className="mt-1.5 space-y-1 border-t border-rose-800/50 pt-1.5 font-mono text-[11px] text-rose-200">
                  {bannerErrors.map((err, idx) => (
                    <li key={idx} className="break-all">
                      [{err.count}×] {err.message}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}

          {tab === "apply" && plan && (
            <>
              {appliedResult && appliedResult.failed === 0 && (
                <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-emerald-700/60 bg-emerald-950/35 p-3.5 text-xs text-emerald-100">
                  <div className="flex items-start gap-2.5">
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                    <div>
                      <p className="font-semibold text-emerald-200">
                        Apply Complete — Batch #{appliedResult.batch.ID.slice(0, 8)}
                      </p>
                      <p className="mt-0.5 text-emerald-200/80">
                        {appliedResult.batch.operation_label?.includes("rename") ? (appliedResult.batch.ApplyMode === "move" ? "Moved/renamed" : "Copied/renamed") : appliedResult.batch.ApplyMode === "move" ? "Moved" : "Copied"} {appliedResult.primary_succeeded} file(s) (+ {appliedResult.sidecar_succeeded} sidecar(s)) cleanly on disk.
                      </p>
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => setTab("history")}
                    className="rounded-lg border border-emerald-700/70 bg-emerald-900/40 px-2.5 py-1 font-medium text-emerald-200 hover:bg-emerald-800/50"
                  >
                    View Batch History
                  </button>
                </div>
              )}

              <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950 p-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2.5">
                    <span className="text-slate-400">Source → Destination:</span>
                    <button
                      onClick={() => setMode("copy")}
                      className={`rounded px-2.5 py-1 font-medium ${mode === "copy" ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300"}`}
                    >
                      Copy (Default)
                    </button>
                    <button
                      onClick={() => setMode("move")}
                      className={`rounded px-2.5 py-1 font-medium ${mode === "move" ? "bg-indigo-600 text-white" : "bg-slate-800 text-slate-300"}`}
                    >
                      Move
                    </button>
                  </div>

                  <label className="flex items-center gap-2 text-slate-300">
                    <input
                      type="checkbox"
                      checked={skipReview}
                      onChange={(e) => setSkipReview(e.target.checked)}
                      className="h-3.5 w-3.5 accent-indigo-500"
                    />
                    Leave Review items in source
                  </label>
                </div>

                <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 pt-2 text-[11px] text-slate-400">
                  <span>
                    Files already inside the Destination folder always <strong>Move</strong> when reorganized.
                  </span>
                  {plan.total_files > 0 && (
                    <span className="font-mono text-slate-300">
                      {plan.copy_count} copy • {plan.move_count} move
                      {plan.dest_to_dest_move_count > 0 && ` (${plan.dest_to_dest_move_count} dest→dest)`}
                    </span>
                  )}
                </div>
              </div>

              {plan.all_review_unclassified && (
                <div className="space-y-2 rounded-lg border border-amber-600/70 bg-amber-950/35 p-3 text-xs text-amber-100">
                  <div className="flex items-start gap-2">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                    <div>
                      <p className="font-semibold text-amber-200">
                        AI classification has not been run yet — run Classify / Auto-Discover first
                      </p>
                      <p className="mt-0.5 text-amber-200/80">
                        All {plan.review_count} file(s) are currently assigned to <span className="font-mono">Review</span> (embeddings computed: {plan.embedded_count}). Close this dialog and run{" "}
                        <strong>AI Embed &amp; Sort</strong> or <strong>Auto-Discover</strong> before applying, or confirm below if you intentionally want everything moved to <span className="font-mono">Review</span>.
                      </p>
                    </div>
                  </div>
                  <label className="flex items-center gap-2 pl-6 font-medium text-amber-200">
                    <input
                      type="checkbox"
                      checked={confirmUnclassifiedReview}
                      onChange={(e) => setConfirmUnclassifiedReview(e.target.checked)}
                      className="h-3.5 w-3.5 accent-amber-500"
                    />
                    Proceed anyway and move all {plan.review_count} unclassified file(s) into Review
                  </label>
                </div>
              )}

              {!plan.all_review_unclassified && plan.total_files > 0 && plan.review_count === plan.total_files && (
                <div className="flex items-start gap-2 rounded-lg border border-amber-700/50 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
                  <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                  <span>
                    All {plan.review_count} planned file(s) are routed to <span className="font-mono">Review</span>. Consider lowering <strong>Min Match</strong> or running <strong>Auto-Discover</strong> before applying.
                  </span>
                </div>
              )}

              {plan.missing_sources && plan.missing_sources.length > 0 && (
                <div className="rounded-lg border border-rose-700/60 bg-rose-950/30 p-3 text-xs text-rose-200">
                  <div className="mb-1.5 flex items-center gap-1.5 font-semibold text-rose-200">
                    <AlertCircle className="h-4 w-4 shrink-0 text-rose-400" />
                    {plan.missing_sources.length} source file(s) no longer exist on disk (already moved, deleted, or offline) and were excluded from Apply. Re-scan the workspace to refresh paths.
                  </div>
                  <div className="max-h-28 space-y-1 overflow-y-auto font-mono text-[11px] text-rose-300">
                    {plan.missing_sources.slice(0, 50).map((ms) => (
                      <div key={ms.media_id} className="truncate" title={`${ms.source_path}: ${ms.error}`}>
                        {ms.source_path} — {ms.error}
                      </div>
                    ))}
                    {plan.missing_sources.length > 50 && (
                      <div className="text-rose-400">...and {plan.missing_sources.length - 50} more</div>
                    )}
                  </div>
                </div>
              )}

              {!appliedResult && plan.total_files === 0 && plan.already_synced_count > 0 && (
                <div className="flex items-start gap-2 rounded-lg border border-emerald-800/50 bg-emerald-950/25 px-3 py-2.5 text-xs text-emerald-200">
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-400" />
                  <span>
                    All {plan.already_synced_count} file(s) are already copied to their target destination folders with identical content — nothing new to apply.
                  </span>
                </div>
              )}

              {(plan.total_files > 0 || !appliedResult) && (
                <div className="grid grid-cols-2 gap-3 text-center sm:grid-cols-3 lg:grid-cols-6">
                  <StatBox label="Media Files" value={String(plan.total_files)} />
                  <StatBox label="Quarantined" value={String(plan.quarantine_count)} highlight={plan.quarantine_count > 0} />
                  <StatBox label="Skipped" value={String(plan.skipped_count)} />
                  <StatBox label="Companions (.xmp/.aae)" value={String(plan.total_companions)} />
                  <StatBox label="Total Size" value={formatBytes(plan.total_bytes)} />
                  <StatBox label="Auto-Renames" value={String(plan.collisions?.length || 0)} highlight={(plan.collisions?.length || 0) > 0} />
                </div>
              )}

              {plan.cross_volume_count > 0 && (
                <div className="flex items-center gap-2 rounded-lg border border-amber-700/50 bg-amber-950/30 px-3 py-2 text-xs text-amber-200">
                  <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
                  {plan.cross_volume_count} file(s) cross drive/volume boundaries and will use copy + xxHash64 verify + remove.
                </div>
              )}

              {Object.keys(plan.by_folder).length > 0 && (
                <div>
                  <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">Destination Breakdown</h4>
                  <div className="max-h-44 overflow-y-auto rounded-lg border border-slate-800">
                    <table className="w-full text-left text-xs">
                      <thead className="bg-slate-950 text-slate-400">
                        <tr>
                          <th className="px-3 py-2">Folder</th>
                          <th className="px-3 py-2 text-right">Files</th>
                          <th className="px-3 py-2 text-right">Size</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-800">
                        {Object.values(plan.by_folder).map((row) => (
                          <tr key={row.rel_folder}>
                            <td className="px-3 py-1.5 font-mono text-slate-200">{row.rel_folder}</td>
                            <td className="px-3 py-1.5 text-right text-slate-300">{row.file_count}</td>
                            <td className="px-3 py-1.5 text-right text-slate-400">{formatBytes(row.total_bytes)}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {plan.collisions && plan.collisions.length > 0 && (
                <div>
                  <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-amber-300">
                    Filename Collisions (Auto-Renamed)
                  </h4>
                  <div className="max-h-44 space-y-1.5 overflow-y-auto rounded-lg border border-amber-800/50 bg-amber-950/20 p-2.5 text-xs">
                    {plan.collisions.map((c, idx) => {
                      const orig = splitPathForDisplay(c.original_dst, plan.destination_path);
                      const resolved = splitPathForDisplay(c.resolved_dst, plan.destination_path);
                      return (
                        <div
                          key={idx}
                          title={`${c.original_dst} → ${c.resolved_dst}`}
                          className="rounded border border-amber-900/40 bg-amber-950/35 px-2.5 py-1.5 font-mono text-amber-200"
                        >
                          <div className="truncate text-[10px] text-amber-300/75" title={orig.relDir}>
                            {orig.relDir}
                          </div>
                          <div className="mt-0.5 flex flex-wrap items-center gap-1.5 break-all">
                            <span>{orig.base}</span>
                            <span className="text-amber-400">→</span>
                            <strong className="text-white">{resolved.base}</strong>
                            {c.is_companion && (
                              <span className="rounded bg-amber-900/60 px-1 py-0.5 text-[10px] text-amber-200">
                                companion
                              </span>
                            )}
                          </div>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
            </>
          )}

          {tab === "history" && (
            <div className="space-y-3">
              {undoReport && (
                <div className="rounded-lg border border-emerald-700/60 bg-emerald-950/30 p-3 text-xs text-emerald-200">
                  <div className="mb-1 flex items-center gap-1.5 font-semibold">
                    <CheckCircle2 className="h-4 w-4 text-emerald-400" />
                    Undo Summary ({undoReport.status}): {undoReport.undone_ops} reverted
                  </div>
                  {(undoReport.skipped_missing > 0 || undoReport.skipped_modified > 0 || undoReport.skipped_conflict > 0) && (
                    <p className="text-amber-300">
                      Skipped safely — Missing: {undoReport.skipped_missing}, Modified externally: {undoReport.skipped_modified}, Source conflict: {undoReport.skipped_conflict}
                    </p>
                  )}
                </div>
              )}

              {batches.length === 0 ? (
                <p className="py-10 text-center text-xs text-slate-500">No batches have been executed yet.</p>
              ) : (
                <>
                {batches.map((b) => {
                  const canUndo = canUndoBatch(b) && b.ID === newestActiveBatch?.ID;
                  const topErrs = b.top_errors || [];
                  return (
                    <div key={b.ID} className="rounded-lg border border-slate-800 bg-slate-950 px-3.5 py-2.5 text-xs">
                      <div className="flex items-center justify-between gap-3">
                        <div>
                          <div className="flex items-center gap-2">
                            <span className="font-semibold uppercase text-white">{b.operation_label || b.BatchType}</span>
                            {!b.operation_label && <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] uppercase text-slate-300">{b.ApplyMode}</span>}
                            <span
                              className={`rounded px-1.5 py-0.5 text-[10px] font-medium uppercase ${
                                b.Status === "undone"
                                  ? "bg-slate-700 text-slate-300"
                                  : b.Status === "partial"
                                    ? "bg-amber-600/30 text-amber-300"
                                    : "bg-emerald-600/30 text-emerald-300"
                              }`}
                            >
                              {b.Status}
                            </span>
                          </div>
                          <p className="mt-1 text-[11px] text-slate-400">
                            {new Date(b.CreatedAt).toLocaleString()} • {b.SucceededOps}/{b.TotalOps} ops
                            {b.FailedOps > 0 && <span className="ml-1.5 font-medium text-rose-400">({b.FailedOps} failed)</span>}
                          </p>
                        </div>
                        <button
                          disabled={busy || !canUndo}
                          onClick={() => handleUndo(b.ID)}
                          title={canUndoBatch(b) && b.ID !== newestActiveBatch?.ID ? "Undo newer batches first" : undefined}
                          className="flex shrink-0 items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-40"
                        >
                          <RotateCcw className="h-3.5 w-3.5" />
                          {b.Status === "undone"
                            ? "Undone"
                            : b.BatchType === "purge"
                              ? "Cannot Undo"
                              : b.SucceededOps === 0 || b.undoable_ops === 0
                                ? "No Undoable Ops"
                                : b.ID === newestActiveBatch?.ID
                                  ? "Undo Batch"
                                  : "Undo Newer First"}
                        </button>
                      </div>
                      {topErrs.length > 0 && (
                        <div className="mt-2 space-y-0.5 rounded border border-rose-800/50 bg-rose-950/25 px-2.5 py-1.5 font-mono text-[11px] text-rose-200">
                          {topErrs.map((err, idx) => (
                            <div key={idx} className="break-all">
                              [{err.count}×] {err.message}
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  );
                })}
                </>
              )}
            </div>
          )}
        </div>

        <div className="flex justify-end gap-2 border-t border-slate-800 px-5 py-3">
          <button
            disabled={busy}
            onClick={onClose}
            className={`rounded-lg px-4 py-2 text-xs disabled:opacity-40 ${
              tab === "apply" && plan && plan.total_files === 0
                ? "bg-slate-800 font-semibold text-white hover:bg-slate-700"
                : "text-slate-300 hover:bg-slate-800"
            }`}
          >
            {tab === "apply" && appliedResult && plan?.total_files === 0 ? "Done" : "Close"}
          </button>
          {tab === "apply" && ((plan?.total_files || 0) > 0 || busy) && (
            <button
              disabled={busy || !plan || plan.total_files === 0 || applyBlockedByGuardrail}
              onClick={handleApply}
              className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
            >
              <Play className="h-3.5 w-3.5" />
              {busy ? "Applying..." : `Apply Changes (${plan?.total_files || 0} files)`}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

function splitPathForDisplay(fullPath: string, destRoot: string): { relDir: string; base: string } {
  const normFull = fullPath.replace(/\\/g, "/");
  const normRoot = destRoot.replace(/\\/g, "/").replace(/\/+$/, "");
  let rel = normFull;
  if (normRoot && normFull.toLowerCase().startsWith(`${normRoot.toLowerCase()}/`)) {
    rel = normFull.slice(normRoot.length + 1);
  }
  const idx = rel.lastIndexOf("/");
  if (idx < 0) {
    return { relDir: ".", base: rel };
  }
  return {
    relDir: rel.slice(0, idx) || ".",
    base: rel.slice(idx + 1),
  };
}

function summarizeOpErrors(errors: Array<{ path: string; error: string }>): BatchErrorSummary[] {
  const counts = new Map<string, number>();
  for (const e of errors) {
    if (!e.error) continue;
    counts.set(e.error, (counts.get(e.error) || 0) + 1);
  }
  return Array.from(counts.entries())
    .map(([message, count]) => ({ message, count }))
    .sort((a, b) => b.count - a.count || a.message.localeCompare(b.message))
    .slice(0, 5);
}

function StatBox({ label, value, highlight }: { label: string; value: string; highlight?: boolean }) {
  return (
    <div className={`rounded-lg border p-2.5 ${highlight ? "border-amber-700/60 bg-amber-950/30" : "border-slate-800 bg-slate-950"}`}>
      <p className="text-[11px] text-slate-400">{label}</p>
      <p className={`mt-0.5 text-base font-semibold ${highlight ? "text-amber-300" : "text-white"}`}>{value}</p>
    </div>
  );
}
