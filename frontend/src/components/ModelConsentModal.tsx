import { useEffect, useRef, useState } from "react";
import { CheckCircle2, Cpu, Download, Terminal, X } from "lucide-react";
import { backend, formatBytes, subscribeEvent } from "../lib/bridge";
import type { ModelDownloadProgress, ModelSpec, SystemHealth } from "../types/api";

interface Props {
  open: boolean;
  health: SystemHealth | null;
  selectedModelId: string;
  autoResumePending?: boolean;
  onSelectModel: (modelID: string) => void;
  onModelLoaded?: (modelID: string) => void;
  onModelReady: () => Promise<void> | void;
  onClose: () => void;
}

export function ModelConsentModal({
  open,
  health,
  selectedModelId,
  autoResumePending = false,
  onSelectModel,
  onModelLoaded,
  onModelReady,
  onClose,
}: Props) {
  const [progress, setProgress] = useState<ModelDownloadProgress | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [error, setError] = useState("");
  const [needsSigLIPRuntimeRepair, setNeedsSigLIPRuntimeRepair] = useState(false);
  const autoCloseTimerRef = useRef<number | null>(null);

  const clearAutoClose = () => {
    if (autoCloseTimerRef.current !== null) {
      window.clearTimeout(autoCloseTimerRef.current);
      autoCloseTimerRef.current = null;
    }
  };

  useEffect(() => {
    if (!open) {
      clearAutoClose();
      setProgress(null);
      setDownloading(false);
      setError("");
      setNeedsSigLIPRuntimeRepair(false);
    }
    return clearAutoClose;
  }, [open]);

  useEffect(() => {
    const unsub = subscribeEvent<ModelDownloadProgress>("model:download", (ev) => {
      setProgress((prev) => {
        if (
          prev &&
          prev.model_id === ev.model_id &&
          prev.phase === "downloading" &&
          ev.phase === "downloading" &&
          ev.percent < prev.percent
        ) {
          return { ...ev, percent: prev.percent };
        }
        return ev;
      });
      if (ev.phase === "ready") {
        setDownloading(false);
        void onModelReady();
      } else if (ev.phase === "cancelled") {
        setDownloading(false);
      } else if (ev.phase === "error") {
        setDownloading(false);
        setError(ev.message || "Download failed");
      }
    });
    return unsub;
  }, [onModelReady]);

  if (!open || !health) return null;

  const catalog: ModelSpec[] = health.catalog || [];
  const selected = catalog.find((m) => m.id === selectedModelId) ?? catalog[0];

  const handleLoadOrDownload = async (allowDownload: boolean) => {
    if (!selected || downloading) return;
    if (selected.loaded && health.sidecar_available && !allowDownload) {
      onModelLoaded?.(selected.id);
      onClose();
      return;
    }
    clearAutoClose();
    setError("");
    setDownloading(true);
    setProgress({
      phase: !health.sidecar_available ? "bootstrapping" : allowDownload ? "downloading" : "checking",
      model_id: selected.id,
      downloaded_bytes: 0,
      total_bytes: health.sidecar_available ? selected.approx_size_mb * 1024 * 1024 : 0,
      percent: 2,
      message: !health.sidecar_available
        ? "Preparing the local AI runtime..."
        : allowDownload
          ? `Preparing download for ${selected.display_name} (~${selected.approx_size_mb} MB)...`
          : `Loading ${selected.display_name} from local cache...`,
    });

    try {
      if (!health.sidecar_available) {
        // Do not call model HTTP endpoints until uv has installed dependencies
        // and the sidecar has started. Cached cards load weights from disk after setup.
        await backend().BootstrapSidecar(true);
        setProgress({
          phase: selected.cached ? "loading" : "downloading",
          model_id: selected.id,
          downloaded_bytes: 0,
          total_bytes: selected.cached ? 0 : selected.approx_size_mb * 1024 * 1024,
          percent: selected.cached ? 92 : 10,
          message: selected.cached
            ? `Loading cached ${selected.display_name}...`
            : `Downloading ${selected.display_name} (~${selected.approx_size_mb} MB)...`,
        });
        await backend().EnsureModel(selected.id, !selected.cached);
      } else {
        await backend().EnsureModel(selected.id, allowDownload);
      }
      setDownloading(false);
      onModelLoaded?.(selected.id);
      await onModelReady();
      autoCloseTimerRef.current = window.setTimeout(() => {
        onClose();
      }, 400);
    } catch (e) {
      setDownloading(false);
      const message = String(e);
      if (selected.id === "ViT-B-16-SigLIP" && message.includes("requires Python packages")) {
        setNeedsSigLIPRuntimeRepair(true);
        setError("SigLIP support packages are missing from the local AI runtime. Install them to load the cached model.");
      } else {
        setError(message);
      }
    }
  };

  const handleRepairSigLIPRuntime = async () => {
    if (!selected || downloading) return;
    clearAutoClose();
    setError("");
    setDownloading(true);
    setProgress({
      phase: "bootstrapping",
      model_id: selected.id,
      downloaded_bytes: 0,
      total_bytes: 0,
      percent: 3,
      message: "Installing SigLIP support packages...",
    });
    try {
      await backend().BootstrapSidecar(true);
      setProgress({
        phase: "loading",
        model_id: selected.id,
        downloaded_bytes: 0,
        total_bytes: 0,
        percent: 96,
        message: "Loading SigLIP from local cache...",
      });
      await backend().EnsureModel(selected.id, false);
      setDownloading(false);
      setNeedsSigLIPRuntimeRepair(false);
      onModelLoaded?.(selected.id);
      await onModelReady();
      autoCloseTimerRef.current = window.setTimeout(() => onClose(), 400);
    } catch (e) {
      setDownloading(false);
      setError(String(e));
    }
  };

  const handleUpgradeCUDA = async () => {
    clearAutoClose();
    setError("");
    setDownloading(true);
    setProgress({
      phase: "bootstrapping",
      model_id: "sidecar-runtime",
      downloaded_bytes: 0,
      total_bytes: 2800 * 1024 * 1024,
      percent: 5,
      message: "Upgrading PyTorch to CUDA 12.8 (Blackwell / RTX 50-series)...",
    });
    try {
      await backend().BootstrapSidecar(true);
      setDownloading(false);
      await onModelReady();
    } catch (e) {
      setDownloading(false);
      setError(String(e));
    }
  };

  return (
    <div className="fixed inset-0 z-[60] flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
      <div className="w-full max-w-2xl rounded-xl border border-slate-700 bg-slate-900 p-6 shadow-2xl">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold text-white">Local AI Sidecar &amp; Public Models</h2>
            <p className="text-slate-300 text-xs">
              Load a cached AI model or consent to download a public model to your local cache before running AI sorting or discovery.
            </p>
            {autoResumePending && (
              <p className="mt-1 text-xs font-medium text-indigo-300">
                Your selected AI task will resume automatically as soon as the model is ready.
              </p>
            )}
          </div>
          <button onClick={onClose} className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white">
            <X className="h-5 w-5" />
          </button>
        </div>

        {!health.sidecar_available && (
          <div className="mb-4 rounded-lg border border-indigo-700/60 bg-indigo-950/30 p-3.5 text-xs text-indigo-100">
            <div className="mb-1 flex items-center gap-1.5 font-semibold text-indigo-300">
              <Download className="h-4 w-4" /> One-Click Local AI Setup Ready
            </div>
            <p className="text-slate-300">
              Click below to automatically download the standalone <code className="text-indigo-300">uv</code> Python runtime, install AI dependencies (auto-detecting NVIDIA CUDA / Apple Silicon), and fetch your selected model—no terminal required.
            </p>
            {health.setup_guide && (
              <details className="mt-2">
                <summary className="cursor-pointer text-[11px] text-slate-400 hover:text-slate-200">
                  <span className="inline-flex items-center gap-1">
                    <Terminal className="h-3 w-3" /> Advanced: Manual CLI setup details
                  </span>
                </summary>
                <pre className="mt-2 overflow-x-auto rounded bg-slate-950 p-2.5 font-mono text-[11px] text-slate-300">
                  {health.setup_guide}
                </pre>
              </details>
            )}
          </div>
        )}

        {health.sidecar_available && (
          <div className="mb-4 space-y-2">
            <div className="flex items-center justify-between rounded-lg border border-emerald-800/50 bg-emerald-950/30 px-3 py-2 text-xs text-emerald-200">
              <span className="flex items-center gap-1.5">
                <Cpu className="h-4 w-4 text-emerald-400" />
                Sidecar connected • Device: <strong className="uppercase">{health.sidecar_status.device}</strong>
              </span>
              {health.sidecar_status.loaded_model && (
                <span>
                  Loaded: <strong>{health.sidecar_status.loaded_model}</strong>
                </span>
              )}
            </div>
            {health.sidecar_status.cuda_warning && (
              <div className="flex items-center justify-between gap-2 rounded-lg border border-amber-700/60 bg-amber-950/40 px-3 py-2 text-xs text-amber-200">
                <span className="min-w-0 truncate" title={health.sidecar_status.cuda_warning}>
                  {health.sidecar_status.cuda_warning}
                </span>
                <button
                  type="button"
                  disabled={downloading}
                  onClick={handleUpgradeCUDA}
                  className="shrink-0 rounded bg-amber-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-amber-500 disabled:opacity-50"
                >
                  Upgrade to CUDA 12.8
                </button>
              </div>
            )}
          </div>
        )}

        <div className="space-y-2">
          {catalog.map((m) => {
            const active = selected?.id === m.id;
            return (
              <button
                key={m.id}
                type="button"
                onClick={() => {
                  onSelectModel(m.id);
                  if (!downloading) {
                    clearAutoClose();
                    setError("");
                    setNeedsSigLIPRuntimeRepair(false);
                    setProgress(null);
                  }
                }}
                className={`w-full rounded-lg border p-3 text-left transition ${
                  active
                    ? "border-indigo-500 bg-indigo-950/30"
                    : "border-slate-800 bg-slate-950/60 hover:border-slate-700"
                }`}
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span className="font-medium text-white">{m.display_name}</span>
                    {m.recommended && (
                      <span className="rounded-full bg-indigo-500/20 px-2 py-0.5 text-[10px] font-medium text-indigo-300">
                        Recommended
                      </span>
                    )}
                  </div>
                  <div className="flex items-center gap-2 text-xs">
                    <span className="text-slate-400">~{m.approx_size_mb} MB</span>
                    {m.loaded ? (
                      <span className="flex items-center gap-1 rounded-full bg-emerald-500/20 px-2 py-0.5 text-emerald-300">
                        <CheckCircle2 className="h-3 w-3" /> Loaded
                      </span>
                    ) : m.cached ? (
                      <span className="rounded-full bg-sky-500/20 px-2 py-0.5 text-sky-300">Cached</span>
                    ) : (
                      <span className="rounded-full bg-slate-800 px-2 py-0.5 text-slate-300">Not downloaded</span>
                    )}
                  </div>
                </div>
                <p className="mt-1 text-xs text-slate-400">{m.description}</p>
              </button>
            );
          })}
        </div>

        {(downloading || (progress && progress.phase !== "idle")) && (
          <div className="mt-4 rounded-lg border border-slate-800 bg-slate-950 p-3">
            <div className="mb-1.5 flex items-center justify-between gap-2 text-xs">
              <span className="truncate text-slate-200">{progress?.message || "Preparing model..."}</span>
              <div className="flex shrink-0 items-center gap-2">
                <span className="font-mono text-indigo-300">{Math.round(progress?.percent ?? 0)}%</span>
                {downloading && (
                  <button
                    type="button"
                    onClick={() => void backend().CancelModelSetup()}
                    className="rounded border border-rose-700/60 bg-rose-950/50 px-2 py-0.5 text-[11px] font-medium text-rose-300 hover:bg-rose-900/60"
                  >
                    Cancel
                  </button>
                )}
              </div>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-indigo-500 transition-all duration-300"
                style={{ width: `${Math.min(100, Math.max(4, progress?.percent ?? 0))}%` }}
              />
            </div>
            {progress && (progress.total_bytes > 0 || progress.downloaded_bytes > 0 || (progress.speed_mbps ?? 0) > 0) && (
              <div className="mt-1 flex items-center justify-between text-[11px] text-slate-400">
                <span>
                  {formatBytes(progress.downloaded_bytes)}
                  {progress.total_bytes > 0 ? ` / ${formatBytes(progress.total_bytes)}` : ""}
                </span>
                {(progress.speed_mbps ?? 0) > 0.01 && (
                  <span className="font-mono text-emerald-300">{progress.speed_mbps!.toFixed(1)} MB/s</span>
                )}
              </div>
            )}
          </div>
        )}

        {error && <p className="mt-3 rounded-lg bg-rose-950/60 px-3 py-2 text-xs text-rose-300">{error}</p>}

        <div className="mt-6 flex items-center justify-end gap-2">
          <button onClick={onClose} className="rounded-lg px-4 py-2 text-sm text-slate-300 hover:bg-slate-800">
            Close
          </button>
          {needsSigLIPRuntimeRepair && selected ? (
            <button
              disabled={downloading}
              onClick={() => void handleRepairSigLIPRuntime()}
              className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              <Download className="h-4 w-4" />
              {downloading ? "Installing SigLIP Support..." : "I Consent - Install SigLIP Support & Load"}
            </button>
          ) : selected && (!health.sidecar_available || (!selected.cached && !selected.loaded)) ? (
            <button
              disabled={downloading}
              onClick={() => handleLoadOrDownload(true)}
              className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
            >
              <Download className="h-4 w-4" />
              {downloading
                ? "Setting up AI..."
                : !health.sidecar_available
                  ? selected.cached
                    ? "I Consent — Auto-Setup AI & Load Cached Model"
                    : `I Consent — Auto-Setup AI & Download (~${selected.approx_size_mb} MB)`
                  : `I Consent — Download & Load (~${selected.approx_size_mb} MB)`}
            </button>
          ) : selected?.loaded && !downloading ? (
            <button
              onClick={() => {
                onModelLoaded?.(selected.id);
                onClose();
              }}
              className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-500"
            >
              <CheckCircle2 className="h-4 w-4" />
              Done (Model Ready)
            </button>
          ) : (
            <button
              disabled={downloading || !health.sidecar_available}
              onClick={() => handleLoadOrDownload(false)}
              className="rounded-lg bg-emerald-600 px-4 py-2 text-sm font-medium text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              {downloading ? "Loading Model..." : "Load from Local Cache"}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
