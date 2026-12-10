import { useState } from "react";
import {
  Check,
  Cpu,
  FolderInput,
  FolderOutput,
  FolderPlus,
  Pencil,
  Play,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import type { WorkspaceDTO } from "../types/api";
import type { UpdateCheckResult } from "../lib/bridge";

interface Props {
  updateCheck: UpdateCheckResult | null;
  updateBusy: boolean;
  updateStatus: "" | "up-to-date" | "failed";
  updateError: string;
  onCheckForUpdates: () => void;
  onOpenUpdate: (url: string) => void;
  workspaces: WorkspaceDTO[];
  onOpenWorkspace: (ws: WorkspaceDTO) => void;
  onNewWorkspace: () => void;
  onEditWorkspace: (ws: WorkspaceDTO) => void;
  onCheckModels: () => void;
  onRenameWorkspace: (workspaceID: string, newName: string) => Promise<void>;
  onDeleteWorkspace: (workspaceID: string) => Promise<void>;
}

export function WorkspaceHome({
  updateCheck,
  updateBusy,
  updateStatus,
  updateError,
  onCheckForUpdates,
  onOpenUpdate,
  workspaces,
  onOpenWorkspace,
  onNewWorkspace,
  onEditWorkspace,
  onCheckModels,
  onRenameWorkspace,
  onDeleteWorkspace,
}: Props) {
  const [editingID, setEditingID] = useState<string | null>(null);
  const [draftName, setDraftName] = useState("");
  const [confirmDeleteID, setConfirmDeleteID] = useState<string | null>(null);
  const [busyID, setBusyID] = useState<string | null>(null);
  const [error, setError] = useState("");

  const updateControls = (
    <div className="flex items-center gap-2 text-[11px] text-slate-500">
      <span className="font-mono">{updateCheck?.appVersion ?? ""}</span>
      {updateCheck?.updateAvailable && updateCheck.releaseUrl ? (
        <button
          onClick={() => onOpenUpdate(updateCheck.releaseUrl)}
          className="rounded-full border border-indigo-500/30 bg-indigo-500/10 px-2.5 py-1 font-medium text-indigo-300 hover:bg-indigo-500/20"
        >
          Update {updateCheck.latestVersion}
        </button>
      ) : updateBusy ? (
        <button disabled className="rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-1 font-medium text-emerald-300 opacity-70">
          Checking…
        </button>
      ) : updateStatus === "up-to-date" ? (
        <span aria-live="polite" className="rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-1 font-medium text-emerald-300">
          Up to Date
        </span>
      ) : updateStatus === "failed" ? (
        <span title={updateError} aria-live="polite" className="rounded-full border border-rose-500/35 bg-rose-500/15 px-2.5 py-1 font-medium text-rose-300">
          Check Failed
        </span>
      ) : (
        <button
          onClick={onCheckForUpdates}
          className="rounded-full border border-emerald-500/35 bg-emerald-500/15 px-2.5 py-1 font-medium text-emerald-300 hover:bg-emerald-500/25"
        >
          Check for Updates
        </button>
      )}
    </div>
  );

  const startRename = (ws: WorkspaceDTO) => {
    setError("");
    setConfirmDeleteID(null);
    setEditingID(ws.id);
    setDraftName(ws.name);
  };

  const commitRename = async (wsID: string) => {
    const trimmed = draftName.trim();
    if (!trimmed) {
      setError("Workspace name cannot be empty.");
      return;
    }
    setBusyID(wsID);
    setError("");
    try {
      await onRenameWorkspace(wsID, trimmed);
      setEditingID(null);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusyID(null);
    }
  };

  const commitDelete = async (wsID: string) => {
    setBusyID(wsID);
    setError("");
    try {
      await onDeleteWorkspace(wsID);
      setConfirmDeleteID(null);
    } catch (e) {
      setError(String(e));
    } finally {
      setBusyID(null);
    }
  };

  if (workspaces.length === 0) {
    return (
      <div className="relative flex h-full flex-col items-center justify-center p-8 text-center">
        <Sparkles className="mb-3 h-10 w-10 text-indigo-400" />
        <h1 className="text-xl font-semibold text-white">Welcome to Local AI Media Organizer</h1>
        <p className="mt-2 max-w-md text-sm text-slate-400">
          Create a workspace to scan messy folders, deduplicate exact &amp; perceptual matches, and preview AI sorting safely before touching disk.
        </p>
        <div className="mt-5 flex gap-3">
          <button
            onClick={onNewWorkspace}
            className="flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500"
          >
            <FolderPlus className="h-4 w-4" /> Create First Workspace
          </button>
          <button
            onClick={onCheckModels}
            className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-4 py-2 text-sm text-slate-200 hover:bg-slate-800"
          >
            <Cpu className="h-4 w-4" /> Check AI Models
          </button>
        </div>
        <div className="absolute bottom-4 right-5 rounded-md bg-slate-950/90 px-2.5 py-1 backdrop-blur-sm">{updateControls}</div>
      </div>
    );
  }

  return (
    <div className="relative h-full overflow-y-auto p-6">
      <div className="mx-auto max-w-6xl space-y-6">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
          <div>
            <h1 className="text-xl font-semibold text-white">Workspaces ({workspaces.length})</h1>
            <p className="mt-1 text-xs text-slate-400">
              Select a workspace to inspect &amp; organize media, rename saved configurations, or remove old workspaces from your local database.
            </p>
          </div>
          <div className="flex items-center gap-2.5">
            <button
              onClick={onCheckModels}
              className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-2 text-xs font-medium text-slate-200 hover:bg-slate-800"
            >
              <Cpu className="h-3.5 w-3.5" /> Check AI Models
            </button>
            <button
              onClick={onNewWorkspace}
              className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3.5 py-2 text-xs font-semibold text-white hover:bg-indigo-500"
            >
              <FolderPlus className="h-3.5 w-3.5" /> New Workspace
            </button>
          </div>
        </div>

        {error && (
          <div className="rounded-lg border border-rose-700/60 bg-rose-950/40 px-3.5 py-2 text-xs text-rose-200">
            {error}
          </div>
        )}

        <div className="grid grid-cols-1 gap-4 pb-14 md:grid-cols-2 xl:grid-cols-3">
          {workspaces.map((ws) => {
            const isEditing = editingID === ws.id;
            const isConfirmingDelete = confirmDeleteID === ws.id;
            const isBusy = busyID === ws.id;

            return (
              <div
                key={ws.id}
                className="flex flex-col justify-between rounded-xl border border-slate-800 bg-slate-900 p-4 shadow-sm transition hover:border-slate-700"
              >
                <div className="space-y-3">
                  {/* Title / Inline Rename */}
                  {isEditing ? (
                    <div className="flex items-center gap-1.5">
                      <input
                        autoFocus
                        value={draftName}
                        onChange={(e) => setDraftName(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") void commitRename(ws.id);
                          if (e.key === "Escape") setEditingID(null);
                        }}
                        disabled={isBusy}
                        className="min-w-0 flex-1 rounded-lg border border-indigo-500 bg-slate-950 px-2.5 py-1.5 text-sm font-medium text-white focus:outline-none"
                      />
                      <button
                        disabled={isBusy}
                        onClick={() => void commitRename(ws.id)}
                        title="Save name"
                        className="rounded-lg bg-emerald-600 p-1.5 text-white hover:bg-emerald-500 disabled:opacity-50"
                      >
                        <Check className="h-4 w-4" />
                      </button>
                      <button
                        disabled={isBusy}
                        onClick={() => setEditingID(null)}
                        title="Cancel"
                        className="rounded-lg bg-slate-800 p-1.5 text-slate-300 hover:bg-slate-700"
                      >
                        <X className="h-4 w-4" />
                      </button>
                    </div>
                  ) : (
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <h2 className="truncate text-base font-semibold text-white" title={ws.name}>
                          {ws.name}
                        </h2>
                        {ws.created_at && (
                          <p className="mt-0.5 text-[11px] text-slate-500">
                            Created {new Date(ws.created_at).toLocaleDateString()}
                          </p>
                        )}
                      </div>
                      <div className="flex shrink-0 items-center gap-1">
                        <button
                          onClick={() => startRename(ws)}
                          title="Rename workspace"
                          className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-white"
                        >
                          <Pencil className="h-3.5 w-3.5" />
                        </button>
                        <button
                          onClick={() => {
                            setEditingID(null);
                            setConfirmDeleteID(isConfirmingDelete ? null : ws.id);
                          }}
                          title="Delete workspace"
                          className="rounded-lg p-1.5 text-slate-400 hover:bg-rose-950/60 hover:text-rose-400"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Source & Destination Paths */}
                  <div className="space-y-1.5 rounded-lg border border-slate-800/80 bg-slate-950/80 p-2.5 text-xs">
                    <div className="flex items-start gap-2 text-slate-300">
                      <FolderInput className="mt-0.5 h-3.5 w-3.5 shrink-0 text-sky-400" />
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                            Sources ({ws.source_paths.length})
                          </span>
                          <button
                            type="button"
                            onClick={() => onEditWorkspace(ws)}
                            className="text-[10px] font-medium text-indigo-400 hover:text-indigo-300"
                          >
                            Edit folders
                          </button>
                        </div>
                        {ws.source_paths.map((p, i) => (
                          <p key={i} className="truncate font-mono text-[11px] text-slate-300" title={p}>
                            {p}
                          </p>
                        ))}
                      </div>
                    </div>
                    <div className="flex items-start gap-2 border-t border-slate-800/70 pt-1.5 text-slate-300">
                      <FolderOutput className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                      <div className="min-w-0 flex-1">
                        <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                          Destination
                        </span>
                        <p className="truncate font-mono text-[11px] text-slate-300" title={ws.destination_path}>
                          {ws.destination_path}
                        </p>
                      </div>
                    </div>
                  </div>
                </div>

                {/* Inline Delete Confirmation OR Open Button */}
                {isConfirmingDelete ? (
                  <div className="mt-4 space-y-2 rounded-lg border border-rose-700/60 bg-rose-950/30 p-2.5 text-xs">
                    <p className="text-rose-200">
                      Remove <strong>{ws.name}</strong> from the app database? Your media files on disk are not deleted.
                    </p>
                    <div className="flex justify-end gap-2">
                      <button
                        disabled={isBusy}
                        onClick={() => setConfirmDeleteID(null)}
                        className="rounded px-2.5 py-1 text-slate-300 hover:bg-slate-800"
                      >
                        Cancel
                      </button>
                      <button
                        disabled={isBusy}
                        onClick={() => void commitDelete(ws.id)}
                        className="rounded bg-rose-600 px-2.5 py-1 font-semibold text-white hover:bg-rose-500 disabled:opacity-50"
                      >
                        {isBusy ? "Deleting..." : "Confirm Delete"}
                      </button>
                    </div>
                  </div>
                ) : (
                  <button
                    onClick={() => onOpenWorkspace(ws)}
                    className="mt-4 flex w-full items-center justify-center gap-1.5 rounded-lg bg-indigo-600/90 px-3 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500"
                  >
                    <Play className="h-3.5 w-3.5" /> Open Workspace
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </div>
      <div className="fixed bottom-4 right-5 rounded-md bg-slate-950/90 px-2.5 py-1 backdrop-blur-sm">{updateControls}</div>
    </div>
  );
}
