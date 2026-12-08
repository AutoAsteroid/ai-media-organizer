import { useState } from "react";
import { FolderPlus, Plus, Trash2, X } from "lucide-react";
import { backend, hasWailsBridge } from "../lib/bridge";
import type { CreateWorkspaceRequest, ModelSpec, WorkspaceDTO } from "../types/api";

interface Props {
  open: boolean;
  catalog: ModelSpec[];
  onClose: () => void;
  onCreated: (ws: WorkspaceDTO) => void;
}

export function WorkspaceSetupModal({ open, catalog, onClose, onCreated }: Props) {
  const [name, setName] = useState("My Media Library");
  const [sourceInput, setSourceInput] = useState("");
  const [sources, setSources] = useState<string[]>([]);
  const [destPath, setDestPath] = useState("");
  const [indexDest, setIndexDest] = useState(true);
  const [applyMode, setApplyMode] = useState<"move" | "copy">("move");
  const [maxDepth, setMaxDepth] = useState(4);
  const [aiModel, setAiModel] = useState("ViT-B-32");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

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
    const finalSources = sourceInput.trim() && !sources.includes(sourceInput.trim())
      ? [...sources, sourceInput.trim()]
      : sources;
    if (!name.trim()) return setError("Workspace name is required.");
    if (finalSources.length === 0) return setError("Add at least one source directory.");
    if (!destPath.trim()) return setError("Destination directory is required.");

    setSaving(true);
    try {
      const req: CreateWorkspaceRequest = {
        name: name.trim(),
        source_paths: finalSources,
        destination_path: destPath.trim(),
        index_existing_dest: indexDest,
        apply_mode: applyMode,
        max_depth: maxDepth,
        ai_model: aiModel,
      };
      const ws = await backend().CreateWorkspace(req);
      onCreated(ws);
      onClose();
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
          <h2 className="text-lg font-semibold text-white">New Organizing Workspace</h2>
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
            {sources.length > 0 && (
              <ul className="mt-2 space-y-1">
                {sources.map((s) => (
                  <li key={s} className="flex items-center justify-between rounded bg-slate-950 px-2.5 py-1.5 text-xs text-slate-300">
                    <span className="truncate">{s}</span>
                    <button onClick={() => setSources(sources.filter((x) => x !== s))} className="text-rose-400 hover:text-rose-300">
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </div>

          <div>
            <label className="mb-1 block text-xs font-medium text-slate-300">Destination Organized Library</label>
            <div className="flex gap-2">
              <input
                value={destPath}
                onChange={(e) => setDestPath(e.target.value)}
                placeholder="Target root directory..."
                className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white focus:border-indigo-500 focus:outline-none"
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

          <div className="grid grid-cols-3 gap-3">
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">Default Apply Mode</label>
              <select
                value={applyMode}
                onChange={(e) => setApplyMode(e.target.value as "move" | "copy")}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-white"
              >
                <option value="move">Move (Default)</option>
                <option value="copy">Copy</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">Max Tree Depth</label>
              <input
                type="number"
                min={1}
                max={8}
                value={maxDepth}
                onChange={(e) => setMaxDepth(Number(e.target.value) || 4)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-white"
              />
            </div>
            <div>
              <label className="mb-1 block text-xs font-medium text-slate-300">AI Model</label>
              <select
                value={aiModel}
                onChange={(e) => setAiModel(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-2 text-white"
              >
                {catalog.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id} (~{m.approx_size_mb} MB)
                  </option>
                ))}
              </select>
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
            {saving ? "Creating..." : "Create Workspace"}
          </button>
        </div>
      </div>
    </div>
  );
}
