CREATE TABLE IF NOT EXISTS timeline_cluster_labels (
    workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    cluster_id TEXT NOT NULL,
    title TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(workspace_id, cluster_id)
);

ALTER TABLE apply_batches
    ADD COLUMN operation_label TEXT NOT NULL DEFAULT '';

ALTER TABLE media_items
    ADD COLUMN target_filename TEXT NOT NULL DEFAULT '';

ALTER TABLE assignments
    ADD COLUMN applied_output_path TEXT;

ALTER TABLE operations_log
    ADD COLUMN is_output_relocation INTEGER NOT NULL DEFAULT 0;
