import { useEffect, useState } from "react";
import { Check, Merge, Sparkles, Wand2, X } from "lucide-react";
import { backend } from "../lib/bridge";
import type { AutoDiscoverPreviewDTO, AutoDiscoverRequest, ClusterDraftDTO, WorkspaceViewDTO } from "../types/api";

interface Props {
  open: boolean;
  workspaceID: string;
  initialRequest?: AutoDiscoverRequest | null;
  initialPreview?: AutoDiscoverPreviewDTO | null;
  onClose: () => void;
  onApplied: (next: WorkspaceViewDTO) => void;
}

export function AutoDiscoverModal({
  open,
  workspaceID,
  initialRequest,
  initialPreview,
  onClose,
  onApplied,
}: Props) {
  const [method, setMethod] = useState<"kmeans" | "hdbscan">("kmeans");
  const [nClusters, setNClusters] = useState(6);
  const [minClusterSize, setMinClusterSize] = useState(4);
  const [onlyUnassigned, setOnlyUnassigned] = useState(false);
  const [vlmEnabled, setVlmEnabled] = useState(false);
  const [vlmEndpoint, setVlmEndpoint] = useState("http://127.0.0.1:11434");
  const [vlmModel, setVlmModel] = useState("qwen2.5vl");
  const [replaceExisting, setReplaceExisting] = useState(false);

  const [preview, setPreview] = useState<AutoDiscoverPreviewDTO | null>(null);
  const [enabledIds, setEnabledIds] = useState<Record<string, boolean>>({});
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!open) return;
    if (initialRequest) {
      setMethod(initialRequest.method);
      setNClusters(initialRequest.n_clusters);
      setMinClusterSize(initialRequest.min_cluster_size);
      setOnlyUnassigned(initialRequest.only_unassigned);
      setVlmEnabled(initialRequest.vlm_enabled);
      if (initialRequest.vlm_endpoint) setVlmEndpoint(initialRequest.vlm_endpoint);
      if (initialRequest.vlm_model) setVlmModel(initialRequest.vlm_model);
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
    setBusy(true);
    try {
      const res = await backend().DiscoverCategories(workspaceID, {
        method,
        n_clusters: nClusters,
        min_cluster_size: minClusterSize,
        only_unassigned: onlyUnassigned,
        vlm_enabled: vlmEnabled,
        vlm_endpoint: vlmEndpoint,
        vlm_model: vlmModel,
      });
      setPreview(res);
      const flags: Record<string, boolean> = {};
      for (const c of res.clusters || []) {
        flags[c.cluster_id] = true;
      }
      setEnabledIds(flags);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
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
              <h2 className="text-base font-semibold text-white">Mode C — Auto-Discover Categories</h2>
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
                <option value="kmeans">K-Means (Fixed Count)</option>
                <option value="hdbscan">HDBSCAN (Density / Auto Count)</option>
              </select>
            </div>

            {method === "kmeans" ? (
              <div>
                <label className="mb-1 flex justify-between font-medium text-slate-300">
                  <span>Target Clusters</span>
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
              </div>
            ) : (
              <div>
                <label className="mb-1 flex justify-between font-medium text-slate-300">
                  <span>Min Cluster Size</span>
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

          <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3">
            <label className="flex items-center gap-2 font-medium text-slate-200">
              <input
                type="checkbox"
                checked={vlmEnabled}
                onChange={(e) => setVlmEnabled(e.target.checked)}
                className="h-3.5 w-3.5 accent-indigo-500"
              />
              Use optional local VLM (Ollama) for richer folder names alongside CLIP vocabulary matching
            </label>
            {vlmEnabled && (
              <div className="mt-2.5 grid grid-cols-2 gap-2">
                <input
                  value={vlmEndpoint}
                  onChange={(e) => setVlmEndpoint(e.target.value)}
                  placeholder="http://127.0.0.1:11434"
                  className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-white"
                />
                <input
                  value={vlmModel}
                  onChange={(e) => setVlmModel(e.target.value)}
                  placeholder="Ollama vision model (e.g. qwen2.5vl, llava)"
                  className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1.5 text-white"
                />
              </div>
            )}
          </div>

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
                        />
                        <input
                          value={c.suggested_name}
                          onChange={(e) => updateClusterName(c.cluster_id, e.target.value)}
                          className="flex-1 rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-sm font-medium text-white focus:border-indigo-500 focus:outline-none"
                        />
                        <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                          {c.item_count} items
                        </span>
                      </div>

                      {c.sample_thumb_urls && c.sample_thumb_urls.length > 0 && (
                        <div className="mb-2 grid grid-cols-3 gap-1.5">
                          {c.sample_thumb_urls.map((u, idx) => (
                            <img key={idx} src={u} alt="" className="h-16 w-full rounded bg-slate-950 object-contain" />
                          ))}
                        </div>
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
              <Check className="h-3.5 w-3.5" /> Apply Category Tree
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
