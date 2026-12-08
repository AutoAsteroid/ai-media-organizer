import { useEffect, useState } from "react";
import { Check, FileText, Image as ImageIcon, Merge, Sparkles, Video, Wand2, X } from "lucide-react";
import { backend, subscribeEvent } from "../lib/bridge";
import type {
  AutoDiscoverPreviewDTO,
  AutoDiscoverRequest,
  ClusterDraftDTO,
  ExecProgress,
  OllamaStatusDTO,
  WorkspaceViewDTO,
} from "../types/api";

interface Props {
  open: boolean;
  workspaceID: string;
  initialRequest?: AutoDiscoverRequest | null;
  initialPreview?: AutoDiscoverPreviewDTO | null;
  onEnsureEmbeddings?: () => Promise<boolean>;
  onClose: () => void;
  onApplied: (next: WorkspaceViewDTO) => void;
}

export function AutoDiscoverModal({
  open,
  workspaceID,
  initialRequest,
  initialPreview,
  onEnsureEmbeddings,
  onClose,
  onApplied,
}: Props) {
  const [method, setMethod] = useState<"kmeans" | "hdbscan">("kmeans");
  const [nClusters, setNClusters] = useState(6);
  const [minClusterSize, setMinClusterSize] = useState(4);
  const [onlyUnassigned, setOnlyUnassigned] = useState(false);
  const [replaceExisting, setReplaceExisting] = useState(false);
  const [ollamaStatus, setOllamaStatus] = useState<OllamaStatusDTO | null>(null);
  const [discoverProg, setDiscoverProg] = useState<ExecProgress | null>(null);

  const [preview, setPreview] = useState<AutoDiscoverPreviewDTO | null>(null);
  const [enabledIds, setEnabledIds] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!open) {
      setDiscoverProg(null);
      return;
    }
    let cancelled = false;
    void backend()
      .DetectOllamaNaming()
      .then((res) => {
        if (!cancelled) setOllamaStatus(res);
      })
      .catch(() => {
        if (!cancelled) setOllamaStatus({ available: false, endpoint: "http://localhost:11434" });
      });
    const unsub = subscribeEvent<ExecProgress>("discover:progress", (p) => {
      setDiscoverProg(p.phase === "done" ? null : p);
    });
    return () => {
      cancelled = true;
      unsub();
    };
  }, [open, workspaceID]);

  useEffect(() => {
    if (!open) return;
    if (initialRequest) {
      setMethod(initialRequest.method);
      setNClusters(initialRequest.n_clusters);
      setMinClusterSize(initialRequest.min_cluster_size);
      setOnlyUnassigned(initialRequest.only_unassigned);
    }
    if (initialPreview) {
      setPreview(initialPreview);
      const flags: Record<string, boolean> = {};
      for (const c of initialPreview.clusters || []) {
        flags[c.cluster_id] = true;
      }
      setEnabledIds(flags);
      setError("");
    }
  }, [open, initialRequest, initialPreview]);

  if (!open) return null;

  const runClustering = async () => {
    setError("");
    if (onEnsureEmbeddings) {
      const ready = await onEnsureEmbeddings();
      if (!ready) return;
    }
    setBusy(true);
    setDiscoverProg({
      phase: "probing",
      processed: 0,
      total: 0,
      current: "Checking local Ollama & clustering media items...",
    });
    try {
      const res = await backend().DiscoverCategories(workspaceID, {
        method,
        n_clusters: nClusters,
        min_cluster_size: minClusterSize,
        only_unassigned: onlyUnassigned,
      });
      setPreview(res);
      if (res.naming_mode === "ollama" && res.naming_model) {
        setOllamaStatus({ available: true, endpoint: "http://localhost:11434", model: res.naming_model });
      }
      const flags: Record<string, boolean> = {};
      for (const c of res.clusters || []) {
        flags[c.cluster_id] = true;
      }
      setEnabledIds(flags);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
      setDiscoverProg(null);
    }
  };

  const updateClusterName = (clusterID: string, name: string) => {
    if (!preview) return;
    setPreview({
      ...preview,
      clusters: preview.clusters.map((c) => (c.cluster_id === clusterID ? { ...c, suggested_name: name } : c)),
    });
  };

  const applyTree = async () => {
    if (!preview) return;
    setError("");
    setBusy(true);
    try {
      const selected: ClusterDraftDTO[] = preview.clusters.filter((c) => enabledIds[c.cluster_id]);
      const nextView = await backend().ApplyDiscoveredCategories({
        workspace_id: workspaceID,
        clusters: selected,
        noise_media_ids: preview.noise_media_ids || [],
        replace_existing: replaceExisting,
      });
      onApplied(nextView);
      onClose();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="flex max-h-[88vh] w-full max-w-4xl flex-col rounded-xl border border-slate-700 bg-slate-900 shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <Wand2 className="h-5 w-5 text-indigo-400" />
            <div>
              <h2 className="text-base font-semibold text-white">Auto-Discover Categories</h2>
              <p className="text-xs text-slate-400">
                Cluster embedded media vectors, preview suggested names, and edit or merge folders before creating your tree.
              </p>
            </div>
          </div>
          <button onClick={onClose} className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white">
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto p-5 text-xs">
          <div className="grid grid-cols-1 gap-3 rounded-lg border border-slate-800 bg-slate-950 p-3.5 md:grid-cols-3">
            <div>
              <label className="mb-1 block font-medium text-slate-300">Clustering Algorithm</label>
              <select
                value={method}
                onChange={(e) => setMethod(e.target.value as "kmeans" | "hdbscan")}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-white"
              >
                <option value="kmeans">K-Means (Fixed Folder Count)</option>
                <option value="hdbscan">HDBSCAN (Auto Folder Count)</option>
              </select>
            </div>

            {method === "kmeans" ? (
              <div>
                <label className="mb-1 flex justify-between font-medium text-slate-300">
                  <span>Target Folders</span>
                  <span className="font-mono text-indigo-300">{nClusters}</span>
                </label>
                <input
                  type="range"
                  min={2}
                  max={24}
                  value={nClusters}
                  onChange={(e) => setNClusters(Number(e.target.value))}
                  className="mt-1.5 w-full accent-indigo-500"
                />
                <p className="mt-1 text-[10px] text-slate-400">
                  Always splits your items into this exact number of folders.
                </p>
              </div>
            ) : (
              <div>
                <label
                  className="mb-1 flex justify-between font-medium text-slate-300"
                  title="Smallest group of similar items required to form a folder (not the folder count). Smaller = more folders; larger = fewer, bigger folders."
                >
                  <span>Min Items per Folder</span>
                  <span className="font-mono text-indigo-300">{minClusterSize}</span>
                </label>
                <input
                  type="range"
                  min={2}
                  max={25}
                  value={minClusterSize}
                  onChange={(e) => setMinClusterSize(Number(e.target.value))}
                  className="mt-1.5 w-full accent-indigo-500"
                />
                <p className="mt-1 text-[10px] text-slate-400">
                  Smallest group size to form a folder (not folder count). Smaller = more folders; larger = fewer, bigger folders + outliers to Review.
                </p>
              </div>
            )}

            <div className="flex flex-col justify-between gap-2">
              <label className="flex items-center gap-2 text-slate-300">
                <input
                  type="checkbox"
                  checked={onlyUnassigned}
                  onChange={(e) => setOnlyUnassigned(e.target.checked)}
                  className="h-3.5 w-3.5 accent-indigo-500"
                />
                Only cluster unassigned / Review items
              </label>

              <button
                disabled={busy}
                onClick={runClustering}
                className="flex items-center justify-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                <Sparkles className="h-3.5 w-3.5" />
                {busy ? "Clustering..." : "Discover Categories"}
              </button>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-950/60 px-3.5 py-2.5">
            {(preview?.naming_mode === "ollama" && preview.naming_model) || (ollamaStatus?.available && ollamaStatus.model) ? (
              <span
                title={`Local Ollama vision model "${preview?.naming_model || ollamaStatus?.model}" detected at http://localhost:11434 and used automatically for folder naming.`}
                className="inline-flex items-center gap-1.5 rounded-full border border-emerald-700/60 bg-emerald-950/35 px-2.5 py-1 text-[11px] font-medium text-emerald-200"
              >
                <Sparkles className="h-3.5 w-3.5 text-emerald-400" />
                Folder Naming: Smart AI (Ollama • {preview?.naming_model || ollamaStatus?.model})
              </span>
            ) : (
              <span
                title="Uses your loaded CLIP/SigLIP model to pick the best folder name from built-in visual categories. If you run Ollama locally with a vision model, the app will automatically use it for richer custom names."
                className="inline-flex items-center gap-1.5 rounded-full border border-slate-700 bg-slate-900 px-2.5 py-1 text-[11px] font-medium text-slate-300"
              >
                <Sparkles className="h-3.5 w-3.5 text-indigo-400" />
                Folder Naming: Built-in Keyword Matching
              </span>
            )}
            <span className="text-[11px] text-slate-400">
              Scroll any group below to inspect all media before creating folders.
            </span>
          </div>

          {busy && discoverProg && (
            <div className="space-y-1.5 rounded-lg border border-indigo-700/50 bg-indigo-950/35 p-3 text-xs">
              <div className="flex items-center justify-between gap-2 text-indigo-200">
                <span className="font-medium">{discoverProg.current || "Clustering visual similarities..."}</span>
                <span className="font-mono text-[11px] text-indigo-300">
                  {discoverProg.total > 0
                    ? discoverProg.phase === "labeling"
                      ? `${Math.min(discoverProg.processed + 1, discoverProg.total)} / ${discoverProg.total} groups`
                      : `${discoverProg.total} items`
                    : "Working..."}
                </span>
              </div>
              <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full bg-indigo-500 transition-all duration-150 ${
                    discoverProg.phase !== "labeling" || discoverProg.total === 0 ? "animate-pulse" : ""
                  }`}
                  style={{
                    width:
                      discoverProg.phase === "labeling" && discoverProg.total > 0
                        ? `${Math.min(100, Math.round(((discoverProg.processed + 0.5) / discoverProg.total) * 100))}%`
                        : "35%",
                  }}
                />
              </div>
            </div>
          )}

          {error && <p className="rounded-lg bg-rose-950/60 px-3 py-2 text-rose-300">{error}</p>}

          {preview && preview.total_embedded === 0 && (
            <div className="rounded-lg border border-amber-700/60 bg-amber-950/30 p-4 text-center text-amber-200">
              No media embeddings found yet. Run <strong>AI Preview</strong> or set up your AI model first to embed your scanned images and videos.
            </div>
          )}

          {preview && preview.clusters.length > 0 && (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-slate-300">
                <span className="flex items-center gap-1.5">
                  <Merge className="h-3.5 w-3.5 text-indigo-400" />
                  Tip: Give two clusters the <strong>exact same folder name</strong> to merge them automatically.
                </span>
                <label className="flex items-center gap-2 text-slate-300">
                  <input
                    type="checkbox"
                    checked={replaceExisting}
                    onChange={(e) => setReplaceExisting(e.target.checked)}
                    className="h-3.5 w-3.5 accent-rose-500"
                  />
                  Replace existing non-system folders
                </label>
              </div>

              <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                {preview.clusters.map((c) => {
                  const checked = Boolean(enabledIds[c.cluster_id]);
                  return (
                    <div
                      key={c.cluster_id}
                      className={`rounded-lg border p-3 transition ${
                        checked ? "border-slate-700 bg-slate-950" : "border-slate-800 bg-slate-950/40 opacity-55"
                      }`}
                    >
                      <div className="mb-2 flex items-center gap-2">
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={(e) => setEnabledIds({ ...enabledIds, [c.cluster_id]: e.target.checked })}
                          className="h-4 w-4 accent-indigo-500"
                          title="Include this folder"
                        />
                        <div className="flex-1">
                          <label className="mb-0.5 block text-[10px] font-medium uppercase tracking-wider text-slate-400">
                            Suggested Folder Name (edit to rename or merge)
                          </label>
                          <input
                            value={c.suggested_name}
                            onChange={(e) => updateClusterName(c.cluster_id, e.target.value)}
                            placeholder="Folder name..."
                            className="w-full rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-sm font-medium text-white focus:border-indigo-500 focus:outline-none"
                          />
                        </div>
                        <span className="self-end rounded bg-slate-800 px-2 py-1 font-mono text-[11px] text-slate-300">
                          {c.item_count} items
                        </span>
                      </div>

                      {c.media_items && c.media_items.length > 0 ? (
                        <div className="mb-2 max-h-48 overflow-y-auto rounded-lg border border-slate-800/80 bg-slate-900/50 p-1.5">
                          <div className="grid grid-cols-4 gap-1.5">
                            {c.media_items.map((item) => (
                              <div
                                key={item.media_id}
                                title={item.filename}
                                className="overflow-hidden rounded border border-slate-800/80 bg-slate-950"
                              >
                                <div className="flex h-14 items-center justify-center bg-slate-950">
                                  {item.thumb_url ? (
                                    <img src={item.thumb_url} alt={item.filename} className="h-full w-full object-contain" />
                                  ) : item.media_type === "video" ? (
                                    <Video className="h-4 w-4 text-slate-500" />
                                  ) : item.media_type === "document" ? (
                                    <FileText className="h-4 w-4 text-slate-500" />
                                  ) : (
                                    <ImageIcon className="h-4 w-4 text-slate-500" />
                                  )}
                                </div>
                                <p className="truncate px-1 py-0.5 text-[10px] text-slate-400">{item.filename}</p>
                              </div>
                            ))}
                          </div>
                        </div>
                      ) : (
                        c.sample_thumb_urls &&
                        c.sample_thumb_urls.length > 0 && (
                          <div className="mb-2 max-h-40 overflow-y-auto rounded-lg border border-slate-800/80 bg-slate-900/50 p-1.5">
                            <div className="grid grid-cols-3 gap-1.5">
                              {c.sample_thumb_urls.map((u, idx) => (
                                <img key={idx} src={u} alt="" className="h-16 w-full rounded bg-slate-950 object-contain" />
                              ))}
                            </div>
                          </div>
                        )
                      )}

                      {c.candidates && c.candidates.length > 0 && (
                        <div className="flex flex-wrap gap-1">
                          {c.candidates.slice(0, 4).map((cand, i) => (
                            <button
                              key={i}
                              type="button"
                              onClick={() => updateClusterName(c.cluster_id, cand.label)}
                              className={`rounded-full px-2 py-0.5 text-[10px] transition ${
                                c.suggested_name === cand.label
                                  ? "bg-indigo-600 text-white"
                                  : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                              }`}
                            >
                              {cand.label} ({Math.round(cand.score * 100)}%)
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>

        <div className="flex items-center justify-between border-t border-slate-800 px-5 py-3 text-xs">
          <span className="text-slate-400">
            {preview ? `${preview.total_embedded} embedded item(s) analyzed` : "Run clustering to preview category suggestions"}
          </span>
          <div className="flex gap-2">
            <button onClick={onClose} className="rounded-lg px-4 py-2 text-slate-300 hover:bg-slate-800">
              Cancel
            </button>
            <button
              disabled={busy || !preview || preview.clusters.length === 0}
              onClick={applyTree}
              className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 font-semibold text-white hover:bg-emerald-500 disabled:opacity-40"
            >
              <Check className="h-3.5 w-3.5" /> Create Folders &amp; Preview
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
