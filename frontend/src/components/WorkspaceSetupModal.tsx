import { useEffect, useState } from "react";
import { FolderPlus, Plus, Trash2, X } from "lucide-react";
import { backend, hasWailsBridge } from "../lib/bridge";
import type { CreateWorkspaceRequest, WorkspaceDTO } from "../types/api";

interface Props {
  open: boolean;
  workspace?: WorkspaceDTO | null;
  onClose: () => void;
  onCreated: (ws: WorkspaceDTO) => void;
  onUpdated?: (ws: WorkspaceDTO, pathsChanged: boolean) => void;
}

function normalizePathList(paths: string[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const p of paths) {
    const trimmed = p.trim();
    if (!trimmed || seen.has(trimmed)) continue;
    seen.add(trimmed);
    out.push(trimmed);
  }
  return out;
}

export function WorkspaceSetupModal({ open, workspace = null, onClose, onCreated, onUpdated }: Props) {
  const isEditing = Boolean(workspace);
  const [name, setName] = useState("My Media Library");
  const [sourceInput, setSourceInput] = useState("");
  const [sources, setSources] = useState<string[]>([]);
  const [destPath, setDestPath] = useState("");
  const [indexDest, setIndexDest] = useState(true);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    if (!open) return;
    if (workspace) {
      setName(workspace.name);
      setSources(workspace.source_paths || []);
      setDestPath(workspace.destination_path || "");
      setIndexDest(workspace.index_existing_dest);
    } else {
      setName("My Media Library");
      setSources([]);
      setDestPath("");
      setIndexDest(true);
    }
    setSourceInput("");
    setError("");
  }, [open, workspace]);

  if (!open) return null;

  const addSourceManual = () => {
    const trimmed = sourceInput.trim();
    if (trimmed && !sources.includes(trimmed)) {
      setSources([...sources, trimmed]);
      setSourceInput("");
    }
  };

  const pickSource = async () => {
    if (!hasWailsBridge()) return;
    try {
      const picked = await backend().PickDirectory("Select Source Media Folder");
      if (picked && !sources.includes(picked)) {
        setSources([...sources, picked]);
      }
    } catch (e) {
      setError(String(e));
    }
  };

  const pickReplaceSource = async (index: number) => {
    if (!hasWailsBridge()) return;
    try {
      const picked = await backend().PickDirectory("Choose Source Media Folder");
      if (picked) {
        setSources((prev) => prev.map((item, i) => (i === index ? picked : item)));
      }
    } catch (e) {
      setError(String(e));
    }
  };

  const pickDest = async () => {
    if (!hasWailsBridge()) return;
    try {
      const picked = await backend().PickDirectory("Select Destination Library Folder");
      if (picked) setDestPath(picked);
    } catch (e) {
      setError(String(e));
    }
  };

  const submit = async () => {
    setError("");
    const finalSources = normalizePathList(
      sourceInput.trim() ? [...sources, sourceInput.trim()] : sources,
    );
    const trimmedName = name.trim();
    const trimmedDest = destPath.trim();
    if (!trimmedName) return setError("Workspace name is required.");
    if (finalSources.length === 0) return setError("Add at least one source directory.");
    if (!trimmedDest) return setError("Destination directory is required.");

    setSaving(true);
    try {
      if (workspace) {
        const oldSources = normalizePathList(workspace.source_paths || []);
        const pathsChanged =
          oldSources.join("\n") !== finalSources.join("\n") ||
          workspace.destination_path.trim() !== trimmedDest ||
          workspace.index_existing_dest !== indexDest;
        const updated = await backend().UpdateWorkspace({
          ...workspace,
          name: trimmedName,
          source_paths: finalSources,
          destination_path: trimmedDest,
          index_existing_dest: indexDest,
        });
        onUpdated?.(updated, pathsChanged);
        onClose();
      } else {
        const req: CreateWorkspaceRequest = {
          name: trimmedName,
          source_paths: finalSources,
          destination_path: trimmedDest,
          index_existing_dest: indexDest,
        };
        const ws = await backend().CreateWorkspace(req);
        onCreated(ws);
        onClose();
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
      <div className="w-full max-w-xl rounded-xl border border-slate-700 bg-slate-900 p-6 shadow-2xl">
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-lg font-semibold text-white">
            {isEditing ? "Edit Workspace & Folders" : "New Organizing Workspace"}
          </h2>
          <button onClick={onClose} className="rounded p-1 text-slate-400 hover:bg-slate-800 hover:text-white">
            <X className="h-5 w-5" />
          </button>
        </div>

        <div className="space-y-4 text-sm">
          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">Workspace Name</label>
            <input
              value={name}
              onChange={(e) => setName(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white focus:border-indigo-500 focus:outline-none"
            />
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">Messy Source Directories</label>
            {sources.length > 0 && (
              <ul className="mb-2 space-y-1.5">
                {sources.map((s, idx) => (
                  <li key={`${idx}-${s}`} className="flex items-center gap-1.5">
                    <input
                      value={s}
                      onChange={(e) => {
                        const val = e.target.value;
                        setSources((prev) => prev.map((item, i) => (i === idx ? val : item)));
                      }}
                      className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 font-mono text-xs text-slate-200 focus:border-indigo-500 focus:outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => void pickReplaceSource(idx)}
                      title="Browse to change this source folder"
                      className="rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs text-slate-200 hover:bg-slate-700"
                    >
                      Browse
                    </button>
                    <button
                      type="button"
                      onClick={() => setSources((prev) => prev.filter((_, i) => i !== idx))}
                      title="Remove source folder"
                      className="rounded-lg p-1.5 text-rose-400 hover:bg-rose-950/60 hover:text-rose-300"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
            <div className="flex gap-2">
              <input
                value={sourceInput}
                onChange={(e) => setSourceInput(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && addSourceManual()}
                placeholder="Paste folder path or click Browse..."
                className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white focus:border-indigo-500 focus:outline-none"
              />
              <button
                type="button"
                onClick={addSourceManual}
                title="Add typed source folder"
                className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-slate-200 hover:bg-slate-700"
              >
                <Plus className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={pickSource}
                className="flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-2 text-slate-200 hover:bg-slate-700"
              >
                <FolderPlus className="h-4 w-4" /> Browse
              </button>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">Destination Organized Library</label>
            <div className="flex gap-2">
              <input
                value={destPath}
                onChange={(e) => setDestPath(e.target.value)}
                placeholder="Target root directory..."
                className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-white focus:border-indigo-500 focus:outline-none"
              />
              <button
                type="button"
                onClick={pickDest}
                className="flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-2 text-slate-200 hover:bg-slate-700"
              >
                <FolderPlus className="h-4 w-4" /> Browse
              </button>
            </div>
          </div>

          <label className="flex items-center gap-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={indexDest}
              onChange={(e) => setIndexDest(e.target.checked)}
              className="h-4 w-4 rounded border-slate-700 bg-slate-950 text-indigo-500"
            />
            Index existing destination files (read-only) to flag duplicates already in library
          </label>

          {error && <p className="rounded-lg bg-rose-950/60 px-3 py-2 text-xs text-rose-300">{error}</p>}
        </div>

        <div className="mt-6 flex justify-end gap-2">
          <button onClick={onClose} className="rounded-lg px-4 py-2 text-sm text-slate-300 hover:bg-slate-800">
            Cancel
          </button>
          <button
            disabled={saving}
            onClick={submit}
            className="rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:opacity-50"
          >
            {saving ? "Saving..." : isEditing ? "Save Changes" : "Create Workspace"}
          </button>
        </div>
      </div>
    </div>
  );
}
