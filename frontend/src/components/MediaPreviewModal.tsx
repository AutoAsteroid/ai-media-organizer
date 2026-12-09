import { useEffect, useState } from "react";
import { ChevronLeft, ChevronRight, FileText, Search, Video, X } from "lucide-react";
import { formatBytes } from "../lib/bridge";

export interface PreviewMediaItem {
  id: string;
  filename: string;
  media_url?: string;
  thumb_url?: string;
  source_path: string;
  media_type: string;
  size_bytes: number;
  width: number;
  height: number;
  date_iso?: string;
  badge?: string;
  badgeColorClass?: string;
  subtitle?: string;
}

interface Props {
  open: boolean;
  items: PreviewMediaItem[];
  index: number;
  onIndexChange: (nextIndex: number) => void;
  onClose: () => void;
  onFindSimilar?: (item: PreviewMediaItem) => void;
}

const VIDEO_PREVIEW_EXTS = [".mp4", ".webm", ".mov", ".m4v"];

function isPlayableVideo(item: PreviewMediaItem): boolean {
  if (item.media_type !== "video" || !item.media_url) return false;
  const lower = item.filename.toLowerCase();
  return VIDEO_PREVIEW_EXTS.some((ext) => lower.endsWith(ext));
}

export function MediaPreviewModal({ open, items, index, onIndexChange, onClose, onFindSimilar }: Props) {
  const [useThumbFallback, setUseThumbFallback] = useState(false);
  const [videoFailed, setVideoFailed] = useState(false);

  const safeIndex = items.length > 0 ? Math.max(0, Math.min(index, items.length - 1)) : -1;
  const current = safeIndex >= 0 ? items[safeIndex] : null;

  useEffect(() => {
    setUseThumbFallback(false);
    setVideoFailed(false);
  }, [current?.id, safeIndex]);

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      } else if (e.key === "ArrowLeft" && safeIndex > 0) {
        onIndexChange(safeIndex - 1);
      } else if (e.key === "ArrowRight" && safeIndex >= 0 && safeIndex < items.length - 1) {
        onIndexChange(safeIndex + 1);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, safeIndex, items.length, onIndexChange, onClose]);

  if (!open || !current) return null;

  const canPrev = safeIndex > 0;
  const canNext = safeIndex < items.length - 1;
  const showVideo = isPlayableVideo(current) && !videoFailed;
  const imgSrc = !useThumbFallback && current.media_url ? current.media_url : current.thumb_url || "";

  return (
    <div
      className="fixed inset-0 z-50 flex flex-col bg-black/90 backdrop-blur-sm"
      onClick={onClose}
      role="dialog"
      aria-modal="true"
      aria-label={`Preview ${current.filename}`}
    >
      {/* Top Bar */}
      <div
        className="flex items-center justify-between border-b border-slate-800/80 bg-slate-950/90 px-4 py-3 text-sm"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex min-w-0 items-center gap-3">
          {current.badge && (
            <span
              className={`shrink-0 rounded px-2 py-0.5 text-[10px] font-bold uppercase ${
                current.badgeColorClass || "bg-slate-700 text-slate-200"
              }`}
            >
              {current.badge}
            </span>
          )}
          <span className="truncate font-semibold text-white" title={current.filename}>
            {current.filename}
          </span>
          <span className="shrink-0 rounded bg-slate-800 px-2 py-0.5 font-mono text-xs text-slate-300">
            {safeIndex + 1} / {items.length}
          </span>
        </div>

        <div className="ml-4 flex items-center gap-2">
          {onFindSimilar && (current.media_type === "image" || current.media_type === "gif" || current.media_type === "video") && (
            <button
              type="button"
              onClick={() => onFindSimilar(current)}
              className="flex items-center gap-1.5 rounded-lg border border-indigo-500/60 bg-indigo-600/20 px-2.5 py-1 text-xs font-medium text-indigo-200 transition hover:bg-indigo-600 hover:text-white"
              title="Find visually similar items in Semantic Search"
            >
              <Search className="h-3.5 w-3.5" /> Find Similar
            </button>
          )}
          <button
            onClick={onClose}
            className="rounded-lg border border-slate-700 bg-slate-900 p-1.5 text-slate-300 transition hover:border-slate-500 hover:text-white"
            title="Close preview (Esc)"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
      </div>

      {/* Main Media Viewport */}
      <div className="relative flex min-h-0 flex-1 items-center justify-center p-4 sm:p-8" onClick={(e) => e.stopPropagation()}>
        {canPrev && (
          <button
            onClick={() => onIndexChange(safeIndex - 1)}
            className="absolute left-4 top-1/2 z-10 -translate-y-1/2 rounded-full border border-slate-700 bg-slate-950/80 p-2.5 text-slate-200 transition hover:border-slate-500 hover:bg-slate-900 hover:text-white"
            title="Previous (Left Arrow)"
          >
            <ChevronLeft className="h-6 w-6" />
          </button>
        )}

        <div className="flex h-full w-full items-center justify-center">
          {showVideo ? (
            <video
              key={current.id}
              src={current.media_url}
              controls
              autoPlay={false}
              onError={() => setVideoFailed(true)}
              className="max-h-full max-w-full rounded-lg bg-black object-contain shadow-2xl"
            />
          ) : imgSrc ? (
            <img
              key={`${current.id}-${useThumbFallback ? "thumb" : "full"}`}
              src={imgSrc}
              alt={current.filename}
              onError={() => {
                if (!useThumbFallback && current.thumb_url && imgSrc !== current.thumb_url) {
                  setUseThumbFallback(true);
                }
              }}
              className="max-h-full max-w-full rounded-lg object-contain shadow-2xl"
            />
          ) : (
            <div className="flex flex-col items-center justify-center rounded-xl border border-slate-800 bg-slate-900/90 px-10 py-12 text-slate-400">
              {current.media_type === "video" ? <Video className="h-12 w-12" /> : <FileText className="h-12 w-12" />}
              <p className="mt-3 text-sm font-medium text-slate-200">{current.filename}</p>
              <p className="mt-1 text-xs uppercase text-slate-500">{current.media_type} preview unavailable</p>
            </div>
          )}
        </div>

        {canNext && (
          <button
            onClick={() => onIndexChange(safeIndex + 1)}
            className="absolute right-4 top-1/2 z-10 -translate-y-1/2 rounded-full border border-slate-700 bg-slate-950/80 p-2.5 text-slate-200 transition hover:border-slate-500 hover:bg-slate-900 hover:text-white"
            title="Next (Right Arrow)"
          >
            <ChevronRight className="h-6 w-6" />
          </button>
        )}
      </div>

      {/* Bottom Metadata Bar */}
      <div
        className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/80 bg-slate-950/90 px-4 py-2.5 text-xs text-slate-300"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex min-w-0 flex-col gap-0.5">
          {current.subtitle ? (
            <>
              <span className="truncate font-medium text-indigo-300">{current.subtitle}</span>
              <span className="truncate font-mono text-[11px] text-slate-400" title={current.source_path}>
                {current.source_path}
              </span>
            </>
          ) : (
            <span className="truncate font-mono text-[11px] text-indigo-300" title={current.source_path}>
              {current.source_path}
            </span>
          )}
        </div>
        <div className="flex shrink-0 items-center gap-4 text-[11px] text-slate-400">
          <span>{current.width && current.height ? `${current.width} × ${current.height}` : current.media_type}</span>
          <span>{formatBytes(current.size_bytes)}</span>
          {current.date_iso && <span>{current.date_iso}</span>}
        </div>
      </div>
    </div>
  );
}
