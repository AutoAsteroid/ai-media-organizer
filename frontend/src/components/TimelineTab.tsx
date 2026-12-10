import { useCallback, useEffect, useMemo, useState } from "react";
import { backend } from "../lib/bridge";
import type { FolderDTO, TimelineClusterDTO, WorkspaceDTO } from "../types/api";
import { PaginationBar } from "./PaginationBar";

interface Props {
  workspace: WorkspaceDTO;
  folders: FolderDTO[];
  onRefresh: () => void;
  onEnsureEmbeddings: () => Promise<boolean>;
}

interface ClusterDestination {
  folderID: string;
  newName: string;
}

export function TimelineTab({ workspace, folders, onRefresh, onEnsureEmbeddings }: Props) {
  const [gap, setGap] = useState(8);
  const [includeResolved, setIncludeResolved] = useState(false);
  const [hideAssigned, setHideAssigned] = useState(true);
  const [query, setQuery] = useState("");
  const [clusters, setClusters] = useState<TimelineClusterDTO[]>([]);
  const [selected, setSelected] = useState<Record<string, Set<string>>>({});
  const [destinations, setDestinations] = useState<Record<string, ClusterDestination>>({});
  const [editing, setEditing] = useState<string | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [page, setPage] = useState(1);
  const [expandedCounts, setExpandedCounts] = useState<Record<string, number>>({});
  const pageSize = 25;

  const load = useCallback(async () => {
    try {
      setClusters(await backend().GetTimeline(workspace.id, gap, includeResolved));
      setError("");
    } catch (e) {
      setError(String(e));
    }
  }, [workspace.id, gap, includeResolved]);

  useEffect(() => { void load(); }, [load]);

  const userFolders = useMemo(() => folders.filter(folder => !folder.is_system), [folders]);
  const shown = useMemo(() => clusters.filter(cluster => {
    if (hideAssigned && cluster.items.every(item => item.assigned)) return false;
    const search = query.trim().toLowerCase();
    return !search || cluster.title.toLowerCase().includes(search) || cluster.label.toLowerCase().includes(search) ||
      cluster.items.some(item => item.filename.toLowerCase().includes(search) || item.date_iso.toLowerCase().includes(search));
  }), [clusters, hideAssigned, query]);
  useEffect(() => { setPage(1); }, [query, hideAssigned, includeResolved, gap]);
  const pageCount = Math.max(1, Math.ceil(shown.length / pageSize));
  useEffect(() => { if (page > pageCount) setPage(pageCount); }, [page, pageCount]);
  const pageClusters = shown.slice((page - 1) * pageSize, page * pageSize);

  const destinationFor = (clusterID: string): ClusterDestination => destinations[clusterID] ?? { folderID: "", newName: "" };
  const updateDestination = (clusterID: string, update: Partial<ClusterDestination>) => {
    setDestinations(previous => {
      const current = previous[clusterID] ?? { folderID: "", newName: "" };
      return { ...previous, [clusterID]: { ...current, ...update } };
    });
  };

  const toggle = (cluster: TimelineClusterDTO, mediaID: string) => setSelected(previous => {
    const next = new Set(previous[cluster.id] || []);
    next.has(mediaID) ? next.delete(mediaID) : next.add(mediaID);
    return { ...previous, [cluster.id]: next };
  });

  const rename = async (cluster: TimelineClusterDTO, title: string) => {
    if (title.trim() && title !== cluster.title) {
      try {
        await backend().RenameTimelineCluster(workspace.id, cluster.id, title.trim());
        await load();
      } catch (e) {
        setError(String(e));
      }
    }
    setEditing(null);
  };

  const ensureTimelineAI = async () => {
    if (await onEnsureEmbeddings()) await load();
  };

  const assign = async (cluster: TimelineClusterDTO) => {
    const destination = destinationFor(cluster.id);
    const chosen = selected[cluster.id];
    const ids = cluster.items
      .filter(item => !item.assigned && (chosen?.size ? chosen.has(item.media_id) : true))
      .map(item => item.media_id);
    if (!ids.length || (!destination.folderID && !destination.newName.trim())) return;

    setBusy(true);
    try {
      await backend().AssignTimelineCluster(workspace.id, ids, destination.folderID, destination.folderID ? "" : destination.newName);
      updateDestination(cluster.id, { newName: "" });
      setSelected(previous => ({ ...previous, [cluster.id]: new Set() }));
      onRefresh();
      await load();
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(false);
    }
  };

  return <div className="h-full overflow-auto bg-slate-950 p-5 text-slate-100">
    <div className="mx-auto max-w-7xl space-y-4">
      <header className="flex flex-wrap items-center gap-3">
        <h1 className="shrink-0 text-xl font-semibold">Timeline &amp; Trips</h1>
        <label className="shrink-0 text-xs text-slate-400">Cluster Gap
          <select className="ml-2 rounded bg-slate-800 p-2 text-slate-100" value={gap} onChange={event => setGap(Number(event.target.value))}>
            <option value={4}>4h · Single Event</option><option value={8}>8h · Day / Trip</option><option value={24}>24h · Multi-Day Trip</option>
          </select>
        </label>
        <input className="min-w-[280px] flex-1 rounded bg-slate-800 px-3 py-2 text-sm" placeholder="Search dates, labels, filenames…" value={query} onChange={event => setQuery(event.target.value)} />
        <label className="shrink-0 text-xs"><input type="checkbox" checked={hideAssigned} onChange={event => setHideAssigned(event.target.checked)} className="mr-2" />Hide fully assigned</label>
        <label className="shrink-0 text-xs"><input type="checkbox" checked={includeResolved} onChange={event => setIncludeResolved(event.target.checked)} className="mr-2" />Include skipped / quarantined</label>
      </header>
      {error && <p className="rounded bg-red-950 p-3 text-sm text-red-300">{error}</p>}

      <PaginationBar total={shown.length} page={page} pageSize={pageSize} onPageChange={setPage} />
      {pageClusters.map(cluster => <details key={cluster.id} className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
        <summary className="flex cursor-pointer list-none items-center gap-3 text-sm text-slate-400">
          {editing === cluster.id ? <input
            autoFocus
            className="min-w-0 flex-1 rounded bg-slate-800 px-2 py-1 text-sm text-slate-100"
            defaultValue={cluster.title}
            aria-label="Edit trip title"
            onClick={event => event.stopPropagation()}
            onBlur={event => void rename(cluster, event.currentTarget.value)}
            onKeyDown={event => { if (event.key === "Enter") event.currentTarget.blur(); }}
          /> : <span className="min-w-0 flex-1 truncate text-base font-semibold text-slate-100">{cluster.undated ? `Undated / File-Date Fallback (${cluster.items.length} items)` : cluster.title}</span>}
          {!cluster.undated && editing !== cluster.id && <button
            type="button"
            title="Edit trip title"
            aria-label="Edit trip title"
            className="ml-auto inline-flex shrink-0 items-center gap-1.5 rounded-md border border-emerald-500/50 bg-emerald-700 px-3 py-1.5 font-medium text-white shadow-sm hover:bg-emerald-600"
            onClick={event => { event.preventDefault(); event.stopPropagation(); setEditing(cluster.id); }}
          ><span aria-hidden="true">✎</span><span>Edit</span></button>}
        </summary>
        <section className="pt-3">
          <div className="mb-3 flex flex-wrap items-center gap-3">
            <span className="rounded-full bg-slate-800 px-2.5 py-1 text-xs text-slate-300">{cluster.items.length} items</span>
            {cluster.place && <span className="rounded-full bg-sky-950 px-2.5 py-1 text-xs text-sky-200">GPS coordinates: {cluster.place}</span>}
            {cluster.label_available
              ? <span className="rounded-full bg-indigo-950 px-2.5 py-1 text-xs text-indigo-200">AI suggestion · {cluster.label}</span>
              : <button onClick={() => void ensureTimelineAI()} className="rounded-full bg-slate-800 px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-700">Load model and generate event labels</button>}
          </div>
          <div className="mb-3 flex flex-wrap gap-2">{cluster.items.slice(0, expandedCounts[cluster.id] ?? 48).map(item => <button
            key={item.media_id}
            onClick={() => toggle(cluster, item.media_id)}
            title={`${item.filename}${item.assigned ? " · Assigned" : ""}`}
            className={`relative h-24 w-24 overflow-hidden rounded-lg border ${selected[cluster.id]?.has(item.media_id) ? "border-sky-400 ring-2 ring-sky-500/50" : "border-slate-700"} ${item.assigned ? "opacity-50" : ""}`}
          >
            <img src={item.thumb_url} className="h-full w-full object-cover" />
            <span className="absolute left-1 top-1 rounded bg-black/70 px-1 text-[9px] uppercase">{item.assigned ? (item.source || "assigned") : "unassigned"}</span>
            <span className="absolute inset-x-0 bottom-0 truncate bg-black/70 px-1 text-[10px]">{item.filename}</span>
          </button>)}</div>
          {(expandedCounts[cluster.id] ?? 48) < cluster.items.length && <button type="button" onClick={() => setExpandedCounts(current => ({ ...current, [cluster.id]: (current[cluster.id] ?? 48) + 48 }))} className="mb-3 rounded-md border border-slate-700 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-800">Show more ({cluster.items.length - (expandedCounts[cluster.id] ?? 48)} remaining)</button>}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap items-center gap-2">
              <select className="rounded bg-slate-800 p-2 text-sm" value={destinationFor(cluster.id).newName ? "__new" : destinationFor(cluster.id).folderID} onChange={event => {
                if (event.target.value === "__new") {
                  updateDestination(cluster.id, { folderID: "", newName: cluster.title.replace(/\s\(\d+ items\)$/, "") });
                } else {
                  updateDestination(cluster.id, { folderID: event.target.value, newName: "" });
                }
              }}>
                <option value="">Choose destination folder</option>
                {userFolders.map(folder => <option key={folder.id} value={folder.id}>{folder.rel_path || folder.name}</option>)}
                <option value="__new">+ New Folder</option>
              </select>
              {destinationFor(cluster.id).newName && <input className="w-80 rounded bg-slate-800 px-3 py-2 text-sm" aria-label="New folder name" value={destinationFor(cluster.id).newName} onChange={event => updateDestination(cluster.id, { newName: event.target.value })} />}
            </div>
            <button disabled={busy || (!destinationFor(cluster.id).folderID && !destinationFor(cluster.id).newName.trim())} onClick={() => void assign(cluster)} className="ml-auto rounded bg-sky-700 px-3 py-2 text-sm font-medium hover:bg-sky-600 disabled:opacity-40">{busy ? "Assigning…" : `Assign Cluster to Folder${selected[cluster.id]?.size ? ` (${selected[cluster.id].size})` : ""}`}</button>
          </div>
        </section>
      </details>)}
      {shown.length === 0 && <p className="py-12 text-center text-sm text-slate-500">No timeline events match these filters.</p>}
      <PaginationBar total={shown.length} page={page} pageSize={pageSize} onPageChange={setPage} />
    </div>
  </div>;
}
