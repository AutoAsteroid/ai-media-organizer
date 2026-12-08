-- Initial schema for Local AI Media Organizer.
-- Connection pragmas (foreign_keys = ON, journal_mode = WAL, synchronous = NORMAL)
-- are enforced by internal/db at connection initialization time.

-- 1. Workspaces & sorting configuration
CREATE TABLE IF NOT EXISTS workspaces (
    id                   TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    source_paths_json    TEXT NOT NULL,               -- JSON array of absolute source directory paths
    destination_path     TEXT NOT NULL,               -- Root directory where organized folders are written on Apply
    index_existing_dest  INTEGER NOT NULL DEFAULT 1,  -- 1 = scan destination read-only to detect existing duplicates
    apply_mode           TEXT NOT NULL DEFAULT 'move' CHECK (apply_mode IN ('move', 'copy')),
    max_depth            INTEGER NOT NULL DEFAULT 4,  -- Maximum category tree depth (0-indexed)
    w_img                REAL NOT NULL DEFAULT 0.5,   -- Weight for image centroid cosine similarity
    w_text               REAL NOT NULL DEFAULT 0.5,   -- Weight for folder text vector cosine similarity
    min_confidence       REAL NOT NULL DEFAULT 0.20,  -- Minimum top-1 score required to accept a category match
    min_margin           REAL NOT NULL DEFAULT 0.02,  -- Minimum gap (top1 - top2) required to avoid tie fallback
    perceptual_threshold INTEGER NOT NULL DEFAULT 6,  -- Max Hamming distance for pHash/dHash clustering
    ai_model             TEXT NOT NULL DEFAULT 'ViT-B-32',
    vlm_enabled          INTEGER NOT NULL DEFAULT 0,  -- Optional Mode C VLM naming toggle
    vlm_endpoint         TEXT NOT NULL DEFAULT 'http://127.0.0.1:11434',
    vlm_model            TEXT NOT NULL DEFAULT '',
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);

-- 2. Scanned media files (source candidates + optional read-only destination index)
CREATE TABLE IF NOT EXISTS media_items (
    id                      TEXT PRIMARY KEY,
    workspace_id            TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    source_path             TEXT NOT NULL,
    filename                TEXT NOT NULL,
    extension               TEXT NOT NULL,            -- Lowercase extension with leading dot (e.g. '.jpg')
    media_type              TEXT NOT NULL CHECK (media_type IN ('image', 'gif', 'video', 'document', 'other')),
    is_destination_existing INTEGER NOT NULL DEFAULT 0, -- 1 = already in organized destination; read-only dupe anchor
    size_bytes              INTEGER NOT NULL,
    width                   INTEGER,
    height                  INTEGER,
    duration_ms             INTEGER,
    xxhash64                TEXT NOT NULL,            -- 16-char hex digest used for exact dedup and Undo verification
    phash64                 INTEGER,                  -- 64-bit perceptual hash stored as signed INTEGER (images/GIFs only)
    dhash64                 INTEGER,                  -- 64-bit difference hash stored as signed INTEGER (images/GIFs only)
    exif_taken_at           TEXT,
    file_created_at         TEXT,
    file_modified_at        TEXT NOT NULL,
    thumb_path              TEXT,                     -- Disk-cached WebP/JPEG thumbnail path
    status                  TEXT NOT NULL DEFAULT 'active'
                            CHECK (status IN ('active', 'quarantined', 'purged', 'missing')),
    scan_error              TEXT,
    created_at              TEXT NOT NULL,
    updated_at              TEXT NOT NULL,
    UNIQUE (workspace_id, source_path)
);

CREATE INDEX IF NOT EXISTS idx_media_ws_xxhash ON media_items(workspace_id, xxhash64);
CREATE INDEX IF NOT EXISTS idx_media_ws_type_status ON media_items(workspace_id, media_type, status);
CREATE INDEX IF NOT EXISTS idx_media_ws_phash ON media_items(workspace_id, phash64) WHERE phash64 IS NOT NULL;

-- 3. Joint image+text embeddings (L2-normalized little-endian float32 BLOB)
CREATE TABLE IF NOT EXISTS media_embeddings (
    media_id    TEXT PRIMARY KEY REFERENCES media_items(id) ON DELETE CASCADE,
    model_name  TEXT NOT NULL,
    dim         INTEGER NOT NULL,
    vector      BLOB NOT NULL,
    created_at  TEXT NOT NULL
);

-- 4. Duplicate clusters & per-member resolution decisions
CREATE TABLE IF NOT EXISTS duplicate_groups (
    id              TEXT PRIMARY KEY,
    workspace_id    TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    group_type      TEXT NOT NULL CHECK (group_type IN ('exact', 'perceptual')),
    signature_key   TEXT NOT NULL,                -- xxhash64 for exact groups; anchor hash for perceptual groups
    keeper_media_id TEXT REFERENCES media_items(id) ON DELETE SET NULL,
    resolved        INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dupgroups_ws ON duplicate_groups(workspace_id, group_type, resolved);

CREATE TABLE IF NOT EXISTS duplicate_members (
    group_id           TEXT NOT NULL REFERENCES duplicate_groups(id) ON DELETE CASCADE,
    media_id           TEXT NOT NULL REFERENCES media_items(id) ON DELETE CASCADE,
    distance_to_keeper INTEGER NOT NULL DEFAULT 0,
    decision           TEXT NOT NULL DEFAULT 'undecided'
                       CHECK (decision IN ('keep', 'quarantine', 'undecided')),
    PRIMARY KEY (group_id, media_id)
);

-- 5. Hierarchical virtual folder tree (Mode A text_vector, Mode B image_centroid, Mode C draft/merged)
CREATE TABLE IF NOT EXISTS folders (
    id                  TEXT PRIMARY KEY,
    workspace_id        TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    parent_id           TEXT REFERENCES folders(id) ON DELETE CASCADE,
    name                TEXT NOT NULL,
    description         TEXT NOT NULL DEFAULT '',
    depth               INTEGER NOT NULL DEFAULT 0,
    sort_order          INTEGER NOT NULL DEFAULT 0,
    is_system           INTEGER NOT NULL DEFAULT 0, -- 1 for top-level 'Review' and 'Duplicates' system buckets
    text_vector         BLOB,
    text_vector_model   TEXT,
    image_centroid      BLOB,
    seed_count          INTEGER NOT NULL DEFAULT 0,
    centroid_updated_at TEXT,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    UNIQUE (workspace_id, parent_id, name)
);

-- SQLite treats NULLs as distinct in standard UNIQUE constraints, so a partial
-- unique index is required to prevent duplicate root folders (parent_id IS NULL).
CREATE UNIQUE INDEX IF NOT EXISTS idx_folders_root_unique
    ON folders(workspace_id, name) WHERE parent_id IS NULL;
CREATE INDEX IF NOT EXISTS idx_folders_ws_parent ON folders(workspace_id, parent_id);

-- 6. Deterministic fast-path rules evaluated before AI classification
CREATE TABLE IF NOT EXISTS folder_rules (
    id                  TEXT PRIMARY KEY,
    folder_id           TEXT NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    workspace_id        TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    priority            INTEGER NOT NULL DEFAULT 100, -- Lower number runs first
    enabled             INTEGER NOT NULL DEFAULT 1,
    extensions_json     TEXT,                         -- JSON array e.g. [".pdf", ".docx"]
    filename_regex      TEXT,
    min_width           INTEGER,
    max_width           INTEGER,
    min_height          INTEGER,
    max_height          INTEGER,
    aspect_ratio_min    REAL,
    aspect_ratio_max    REAL,
    date_after          TEXT,
    date_before         TEXT,
    date_subfolder_fmt  TEXT,                         -- e.g. 'YYYY/MM' -> auto date subfolders under folder
    created_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rules_ws_priority ON folder_rules(workspace_id, enabled, priority);

-- 7. Virtual preview assignments (source of truth before disk Apply)
CREATE TABLE IF NOT EXISTS assignments (
    media_id          TEXT PRIMARY KEY REFERENCES media_items(id) ON DELETE CASCADE,
    workspace_id      TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    folder_id         TEXT REFERENCES folders(id) ON DELETE SET NULL,
    source            TEXT NOT NULL CHECK (source IN ('rule', 'ai', 'manual', 'review')),
    confidence        REAL NOT NULL DEFAULT 0.0,
    margin            REAL NOT NULL DEFAULT 0.0,
    matched_rule_id   TEXT REFERENCES folder_rules(id) ON DELETE SET NULL,
    is_seed           INTEGER NOT NULL DEFAULT 0, -- 1 = contributes to parent folder's image_centroid
    is_locked         INTEGER NOT NULL DEFAULT 0, -- 1 = protected from slider/auto re-scoring overwrites
    proposed_rel_path TEXT,                       -- Relative destination path preview for Dry-Run
    updated_at        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_assign_ws_folder ON assignments(workspace_id, folder_id);
CREATE INDEX IF NOT EXISTS idx_assign_ws_source ON assignments(workspace_id, source);

-- 8. Multi-batch Apply / Quarantine / Purge journal for safe Undo
CREATE TABLE IF NOT EXISTS apply_batches (
    id             TEXT PRIMARY KEY,
    workspace_id   TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    batch_type     TEXT NOT NULL CHECK (batch_type IN ('apply', 'quarantine', 'purge')),
    apply_mode     TEXT NOT NULL CHECK (apply_mode IN ('move', 'copy', 'quarantine', 'purge')),
    status         TEXT NOT NULL CHECK (status IN ('in_progress', 'applied', 'undone', 'partial')),
    total_ops      INTEGER NOT NULL DEFAULT 0,
    succeeded_ops  INTEGER NOT NULL DEFAULT 0,
    failed_ops     INTEGER NOT NULL DEFAULT 0,
    created_at     TEXT NOT NULL,
    undone_at      TEXT
);

CREATE TABLE IF NOT EXISTS operations_log (
    id                 TEXT PRIMARY KEY,
    batch_id           TEXT NOT NULL REFERENCES apply_batches(id) ON DELETE CASCADE,
    workspace_id       TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    media_id           TEXT REFERENCES media_items(id) ON DELETE SET NULL,
    seq_no             INTEGER NOT NULL,             -- Monotonic execution order; replayed DESC on Undo
    op_type            TEXT NOT NULL CHECK (op_type IN ('move', 'copy', 'quarantine_dup', 'mkdir', 'purge')),
    is_companion       INTEGER NOT NULL DEFAULT 0,   -- 1 = sidecar companion file (e.g. .xmp, .aae)
    src_path           TEXT NOT NULL,
    dst_path           TEXT NOT NULL,
    expected_xxhash    TEXT,                         -- Verified against dst_path before reverting on Undo
    collided_from_path TEXT,                         -- Original path before auto-rename on collision
    status             TEXT NOT NULL CHECK (
                           status IN ('applied', 'undone', 'skipped_missing', 'skipped_modified', 'skipped_conflict', 'failed')
                       ),
    error_message      TEXT,
    created_at         TEXT NOT NULL,
    undone_at          TEXT
);

CREATE INDEX IF NOT EXISTS idx_oplog_batch_seq ON operations_log(batch_id, seq_no);
