# Local AI Media Organizer — Architecture & Schema

> **Status:** Phase 2 Design Document (awaiting sign-off before Phase 3 implementation)  
> **Build Order:** `db` → `scanner` → `ai` → `classifier` → `fsops` → `Wails UI`

---

## 1. System Overview

Local AI Media Organizer is a cross-platform desktop application built with **Go + Wails v2 + React/TypeScript + Tailwind CSS**, backed by **pure-Go SQLite (`modernc.org/sqlite`)** and a **managed Python FastAPI AI sidecar**.

### Design Principles
1. **Safety-First Staging:** Disk files are never moved, copied, or quarantined during scanning or classification. All sorting happens inside a virtual preview tree in SQLite until the user reviews the Dry-Run summary and clicks **Apply**.
2. **Recoverability by Default:** Non-kept duplicates move to a workspace `_Duplicates/` quarantine folder (not OS-deleted until the user explicitly runs **Purge Quarantine**). All disk mutations are journaled in `operations_log` across multiple undoable batches.
3. **10k–50k Scale Readiness:**
   - Disk-backed WebP/JPEG thumbnail cache served over Wails `AssetServer` HTTP handler (no base64 IPC blobs).
   - Virtualized React grid rendering (`@tanstack/react-virtual`).
   - Embeddings stored as compact little-endian `float32` `BLOB`s in SQLite and kept in an in-memory Go vector index during active workspace sessions for sub-50ms slider re-scoring.

---

## 2. High-Level Component Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                          Wails Desktop App (Go)                         │
│                                                                         │
│  ┌───────────────────────┐        ┌──────────────────────────────────┐  │
│  │  React + TS + Tailwind│◄──IPC──┤       Wails App Services         │  │
│  │  - Virtualized Grid   │        │  - Workspace / Scan / Dedup      │  │
│  │  - Split-Pane Tree    │◄─HTTP──┤  - AssetServer (Cached Thumbs)   │  │
│  │  - Rules & Undo UI    │        └───────────┬──────────────────────┘  │
│  └───────────────────────┘                    │                         │
│                                               ▼                         │
│  ┌─────────┐   ┌──────────┐   ┌────────────┐   ┌────────┐   ┌────────┐ │
│  │   db    │──►│ scanner  │──►│     ai     │──►│classif.│◄─►│ fsops  │ │
│  │(modernc │   │(xxhash,  │   │(Embedder   │   │(Rules +│   │(DryRun,│ │
│  │ sqlite) │   │ pHash,   │   │ interface) │   │ Tree   │   │ Apply, │ │
│  └─────────┘   │ ffmpeg)  │   └─────┬──────┘   │ Scorer)│   │ Undo)  │ │
│                └──────────┘         │          └────────┘   └────────┘ │
└─────────────────────────────────────┼───────────────────────────────────┘
                                      │ localhost HTTP (127.0.0.1:<port>)
                                      ▼
                     ┌─────────────────────────────────┐
                     │   Managed Python FastAPI Sidecar │
                     │  - CLIP / SigLIP (CPU/CUDA/MPS) │
                     │  - Mode C: HDBSCAN / K-Means    │
                     │  - Optional Ollama VLM Adapter  │
                     └─────────────────────────────────┘
```

---

## 3. Module Responsibilities (Build Order)

### Module 1: `internal/db`
- Pure-Go SQLite via `modernc.org/sqlite` (zero CGO; straightforward cross-compilation for Windows & macOS Apple Silicon).
- Opens per-app DB in `os.UserConfigDir()/ai-media-organizer/app.db` with:
  - `PRAGMA foreign_keys = ON;`
  - `PRAGMA journal_mode = WAL;`
  - `PRAGMA synchronous = NORMAL;`
  - `PRAGMA busy_timeout = 5000;`
- Embedded versioned SQL migrations (`embed.FS`), typed repository methods, and batched write transactions for high-throughput scans.

### Module 2: `internal/scanner`
- **Discovery:** Recursively walks selected source folders and (optionally) the destination folder as a read-only index (`is_destination_existing = 1`) so duplicates already in the organized library are detected.
- **Media Typing:**
  - `image`: `.jpg`, `.jpeg`, `.png`, `.webp`, `.bmp`, `.tiff`, `.heic` (where decodable)
  - `gif`: `.gif`
  - `video`: `.mp4`, `.mov`, `.mkv`, `.avi`, `.webm`, `.m4v`
  - `document`: `.pdf`, `.txt`, `.md`, `.docx`, `.xlsx`, `.csv`, etc.
- **Hashing & Metadata:**
  - `xxhash64` computed for **all** scanned files (exact deduplication + undo integrity check).
  - EXIF date (`exif_taken_at`), file timestamps, width/height, duration.
  - **Perceptual hashes (`pHash` + `dHash`, `uint64`)** computed for `image` and `gif` (first/middle frame). Videos use `xxhash64` only for dedup.
- **Thumbnails & Video Keyframes:**
  - Disk cache at `os.UserCacheDir()/ai-media-organizer/thumbs/<workspace_id>/<xxhash64>.webp` (fallback JPEG).
  - Video handling: checks `ffmpeg` on `PATH` at startup (`ffmpeg:status` banner in UI if missing). Extracts 3 keyframes (15%, 50%, 85% duration) into a temp/cache directory; middle frame produces the UI thumbnail, and all 3 frames are sent to `ai` for embedding averaging.
- **Duplicate Grouping:**
  - Exact groups keyed by `xxhash64`.
  - Perceptual groups clustered in Go via Hamming distance on `pHash`/`dHash` (`<= perceptual_threshold`, default `6`, adjustable live via UI slider).
  - **Auto-Keep Tie-Breaker Priority:**
    1. Existing destination file (`is_destination_existing = 1`)
    2. Highest resolution (`width * height`)
    3. Largest file size (`size_bytes`)
    4. Oldest date (`COALESCE(exif_taken_at, file_created_at, file_modified_at)`)
    5. Shortest `source_path` (lexicographical tie-break)

### Module 3: `internal/ai`
- Defines clean Go interfaces so providers remain swappable:
  ```go
  type Embedder interface {
      Health(ctx context.Context) (SidecarStatus, error)
      EmbedImages(ctx context.Context, paths []string) ([][]float32, error)
      EmbedTexts(ctx context.Context, texts []string) ([][]float32, error)
  }

  // Added for Mode C (post-MVP milestone):
  type ClusterLabeler interface {
      Cluster(ctx context.Context, req ClusterRequest) (ClusterResponse, error)
      SuggestLabels(ctx context.Context, req LabelRequest) ([]LabelSuggestion, error)
  }
  ```
- **Sidecar Lifecycle Manager:** Spawns the local Python FastAPI (`uvicorn`) process on `127.0.0.1:<ephemeral_port>`, polls `/health`, reports detected compute device (`cuda`, `mps`, or `cpu`) to the UI, and terminates cleanly on app shutdown.
- **Python FastAPI Sidecar:**
  - Loads a shared image+text multimodal model (default: **SigLIP** or **OpenCLIP ViT-B/32**; auto-selects `cuda` on Windows NVIDIA, `mps` on Apple Silicon, `cpu` fallback).
  - Returns L2-normalized `float32` vectors.
  - **Videos:** Go sends the 3 keyframe paths to `EmbedImages`, averages the 3 vectors in Go, and re-normalizes to unit length before persisting in `media_embeddings`.
  - **Documents:** Not embedded in v1 (handled strictly by deterministic rules).
  - **Mode C (Next Milestone):** HDBSCAN / k-means clustering endpoint + fast label suggestion via CLIP/SigLIP text matching against a built-in/custom vocabulary, with an optional toggle to call a local VLM endpoint (e.g., Ollama) on representative cluster thumbnails.

### Module 4: `internal/classifier`
All sorting evaluates into the virtual `assignments` table without touching disk.

1. **Deterministic Rules Fast-Path (Pre-AI):**
   - Evaluates active `folder_rules` ordered by `priority ASC`.
   - Conditions: `extensions`, `filename_regex`, `min/max width/height`, `aspect_ratio`, `date_after/before`, and optional `date_subfolder_fmt` (e.g. `YYYY/MM` resolved from `exif_taken_at` / file date).
   - Documents *only* pass through rules; unmatched documents route to `_Review`.
2. **Virtual Hierarchy & Existing Tree Import:**
   - Supports importing an existing destination directory tree (up to `max_depth`, default `4`) into `folders`, optionally seeding `image_centroid` from existing files inside those folders.
3. **Unified Top-Down Scorer (Mode A & Mode B):**
   - At any sibling level, each candidate folder computes:
     - If both vectors exist: `Score = w_img * cos(media_vec, image_centroid) + w_text * cos(media_vec, text_vector)` (normalized so `w_img + w_text = 1`).
     - If only `text_vector` exists (**Mode A**): effective `w_text = 1.0`.
     - If only `image_centroid` exists (**Mode B**): effective `w_img = 1.0`.
   - Threshold checks: `top1_score >= min_confidence` and `(top1_score - top2_score) >= min_margin` (when `>= 2` siblings exist).
   - **Tie / Low-Confidence Behavior:**
     - **Root level failure:** assign to top-level `_Review` system folder.
     - **Subfolder level failure:** stop at the **parent folder** (never force a weak child pick or create nested `_Review` folders).
   - **Live Centroid Feedback (Mode B):**
     - Manual reassignment/seed drop locks the item (`is_locked = 1`, `is_seed = 1`), recomputes that folder's `image_centroid` from its seed vectors, and re-scores unlocked items in memory in milliseconds.

### Module 5: `internal/fsops`
- **Dry-Run Planner:**
  - Resolves every `active` non-existing-destination item's `proposed_rel_path` from its assigned folder path (+ rule date subfolder if configured).
  - Detects filename collisions against both existing destination files and sibling queued items; auto-renames (`IMG_001 (1).jpg`) and flags collisions in the Dry-Run summary.
  - Also plans `_Duplicates/` quarantine moves for user-marked duplicate items.
- **Apply Engine (`Move` default or `Copy` toggle):**
  - Creates target directories (`op_type = 'mkdir'`).
  - Executes `move` (`os.Rename`, falling back to `copy + xxhash64 verify + remove` across volumes/drives) or `copy`.
  - Records every step sequentially in `operations_log` under an `apply_batches` row.
- **Multi-Batch Undo & Quarantine Purge:**
  - Reverts a batch's operations in reverse `seq_no` order.
  - Before reverting each file, checks that `dst_path` still exists, matches `expected_xxhash`, and `src_path` is free; if externally altered/missing/conflicted, **skips safely** and reports detailed `skipped_*` counts in the Undo summary.
  - **Purge Quarantine:** Permanently removes (or OS-trashes) files inside `_Duplicates/` for a batch/workspace and marks them `purged`.

### Module 6: `Wails UI` (`frontend/` + Go bindings)
- **MVP Milestone Scope:**
  1. **Workspace Setup & Health Bar:** Source/destination pickers, optional "Index existing destination for duplicates" toggle, `ffmpeg` missing warning banner, AI sidecar status badge (`CPU` / `CUDA` / `MPS`), scan & embed progress bars.
  2. **Duplicates Review Tab:** Exact + perceptual similarity Hamming slider, grouped comparison cards with auto-keep badges (res/size/date/path), bulk select + "Move Non-Keepers to `_Duplicates`" + "Purge Quarantine".
  3. **Split-Pane Virtual Organizer (Mode A + Mode B):**
     - Left pane: Editable nested folder tree (create/rename/delete/merge, import destination tree, attach deterministic rules modal, drop seed examples).
     - Right pane: Virtualized thumbnail grid (`@tanstack/react-virtual`), filter tabs (`All`, `Rule`, `AI`, `Manual`, `_Review`), live `min_confidence` & `min_margin` sliders, drag-and-drop reassignment.
  4. **Dry-Run & Apply / Undo Drawer:** Collision highlights, Move/Copy toggle, Apply progress, and Multi-Batch Undo history with per-batch status & skipped-file report.
- **Immediate Next Milestone (Mode C):**
  - "Auto-Discover Categories" flow inside the same split-pane UI: run sidecar clustering, preview/edit/merge suggested folder names (CLIP label match or optional Ollama VLM), then review/apply identically.

---

## 4. SQLite Schema (`schema.sql`)

```sql
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

-- 1. Workspaces & configuration
CREATE TABLE IF NOT EXISTS workspaces (
    id                   TEXT PRIMARY KEY,
    name                 TEXT NOT NULL,
    source_paths_json    TEXT NOT NULL,               -- JSON array of absolute source dirs
    destination_path     TEXT NOT NULL,
    index_existing_dest  INTEGER NOT NULL DEFAULT 1,  -- 1 = scan destination read-only for dupes
    apply_mode           TEXT NOT NULL DEFAULT 'move' CHECK (apply_mode IN ('move', 'copy')),
    max_depth            INTEGER NOT NULL DEFAULT 4,
    w_img                REAL NOT NULL DEFAULT 0.5,
    w_text               REAL NOT NULL DEFAULT 0.5,
    min_confidence       REAL NOT NULL DEFAULT 0.25,
    min_margin           REAL NOT NULL DEFAULT 0.05,
    perceptual_threshold INTEGER NOT NULL DEFAULT 6,  -- Max Hamming distance for pHash/dHash
    ai_model             TEXT NOT NULL DEFAULT 'ViT-B-32',
    vlm_enabled          INTEGER NOT NULL DEFAULT 0,
    vlm_endpoint         TEXT NOT NULL DEFAULT 'http://127.0.0.1:11434',
    vlm_model            TEXT NOT NULL DEFAULT '',
    created_at           TEXT NOT NULL,
    updated_at           TEXT NOT NULL
);

-- 2. Scanned files (sources + optional read-only destination index)
CREATE TABLE IF NOT EXISTS media_items (
    id                      TEXT PRIMARY KEY,
    workspace_id            TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    source_path             TEXT NOT NULL,
    filename                TEXT NOT NULL,
    extension               TEXT NOT NULL,            -- lowercase with leading dot, e.g. '.jpg'
    media_type              TEXT NOT NULL CHECK (media_type IN ('image', 'gif', 'video', 'document', 'other')),
    is_destination_existing INTEGER NOT NULL DEFAULT 0,
    size_bytes              INTEGER NOT NULL,
    width                   INTEGER,
    height                  INTEGER,
    duration_ms             INTEGER,
    xxhash64                TEXT NOT NULL,            -- 16-char hex
    phash64                 INTEGER,                  -- signed 64-bit bit-pattern (images/GIFs only)
    dhash64                 INTEGER,                  -- signed 64-bit bit-pattern (images/GIFs only)
    exif_taken_at           TEXT,
    file_created_at         TEXT,
    file_modified_at        TEXT NOT NULL,
    thumb_path              TEXT,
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

-- 3. Vector embeddings (L2-normalized little-endian float32 BLOB)
CREATE TABLE IF NOT EXISTS media_embeddings (
    media_id    TEXT PRIMARY KEY REFERENCES media_items(id) ON DELETE CASCADE,
    model_name  TEXT NOT NULL,
    dim         INTEGER NOT NULL,
    vector      BLOB NOT NULL,
    created_at  TEXT NOT NULL
);

-- 4. Duplicate groups & member decisions
CREATE TABLE IF NOT EXISTS duplicate_groups (
    id              TEXT PRIMARY KEY,
    workspace_id    TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    group_type      TEXT NOT NULL CHECK (group_type IN ('exact', 'perceptual')),
    signature_key   TEXT NOT NULL,                -- xxhash64 or cluster anchor hash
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

-- 5. Hierarchical folder tree (virtual preview + Mode A/B/C vectors)
CREATE TABLE IF NOT EXISTS folders (
    id                  TEXT PRIMARY KEY,
    workspace_id        TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    parent_id           TEXT REFERENCES folders(id) ON DELETE CASCADE,
    name                TEXT NOT NULL,
    description         TEXT NOT NULL DEFAULT '',
    depth               INTEGER NOT NULL DEFAULT 0,
    sort_order          INTEGER NOT NULL DEFAULT 0,
    is_system           INTEGER NOT NULL DEFAULT 0, -- 1 for top-level '_Review'
    text_vector         BLOB,
    text_vector_model   TEXT,
    image_centroid      BLOB,
    seed_count          INTEGER NOT NULL DEFAULT 0,
    centroid_updated_at TEXT,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    UNIQUE (workspace_id, parent_id, name)
);

-- Enforce unique root folder names where parent_id IS NULL
CREATE UNIQUE INDEX IF NOT EXISTS idx_folders_root_unique
    ON folders(workspace_id, name) WHERE parent_id IS NULL;
CREATE INDEX IF NOT EXISTS idx_folders_ws_parent ON folders(workspace_id, parent_id);

-- 6. Deterministic fast-path rules attached to folders
CREATE TABLE IF NOT EXISTS folder_rules (
    id                  TEXT PRIMARY KEY,
    folder_id           TEXT NOT NULL REFERENCES folders(id) ON DELETE CASCADE,
    workspace_id        TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    priority            INTEGER NOT NULL DEFAULT 100,
    enabled             INTEGER NOT NULL DEFAULT 1,
    extensions_json     TEXT,                     -- JSON array e.g. [".pdf", ".docx"]
    filename_regex      TEXT,
    min_width           INTEGER,
    max_width           INTEGER,
    min_height          INTEGER,
    max_height          INTEGER,
    aspect_ratio_min    REAL,
    aspect_ratio_max    REAL,
    date_after          TEXT,
    date_before         TEXT,
    date_subfolder_fmt  TEXT,                     -- e.g. 'YYYY/MM' -> creates year/month subfolders
    created_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rules_ws_priority ON folder_rules(workspace_id, enabled, priority);

-- 7. Virtual media-to-folder assignments
CREATE TABLE IF NOT EXISTS assignments (
    media_id         TEXT PRIMARY KEY REFERENCES media_items(id) ON DELETE CASCADE,
    workspace_id     TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    folder_id        TEXT REFERENCES folders(id) ON DELETE SET NULL,
    source           TEXT NOT NULL CHECK (source IN ('rule', 'ai', 'manual', 'review')),
    confidence       REAL NOT NULL DEFAULT 0.0,
    margin           REAL NOT NULL DEFAULT 0.0,
    matched_rule_id  TEXT REFERENCES folder_rules(id) ON DELETE SET NULL,
    is_seed          INTEGER NOT NULL DEFAULT 0,  -- 1 = included in folder image_centroid
    is_locked        INTEGER NOT NULL DEFAULT 0,  -- 1 = preserved across slider/re-score runs
    proposed_rel_path TEXT,                       -- relative destination path preview
    updated_at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_assign_ws_folder ON assignments(workspace_id, folder_id);
CREATE INDEX IF NOT EXISTS idx_assign_ws_source ON assignments(workspace_id, source);

-- 8. Multi-batch apply / quarantine / undo journal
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
    seq_no             INTEGER NOT NULL,
    op_type            TEXT NOT NULL CHECK (op_type IN ('move', 'copy', 'quarantine_dup', 'mkdir', 'purge')),
    src_path           TEXT NOT NULL,
    dst_path           TEXT NOT NULL,
    expected_xxhash    TEXT,
    collided_from_path TEXT,
    status             TEXT NOT NULL CHECK (
                           status IN ('applied', 'undone', 'skipped_missing', 'skipped_modified', 'skipped_conflict', 'failed')
                       ),
    error_message      TEXT,
    created_at         TEXT NOT NULL,
    undone_at          TEXT
);

CREATE INDEX IF NOT EXISTS idx_oplog_batch_seq ON operations_log(batch_id, seq_no);
```

---

## 5. Planned Repository Layout (For Phase 3+)

```text
ai-media-organizer/
├── ARCHITECTURE.md
├── go.mod
├── main.go                       # Wails entrypoint + AssetServer
├── internal/
│   ├── db/                       # modernc.org/sqlite, migrations, repositories
│   ├── scanner/                  # walker, xxhash, pHash/dHash, EXIF, thumbs, ffmpeg
│   ├── ai/                       # Embedder interface, Python sidecar manager & HTTP client
│   ├── classifier/               # rules engine, vector store, hierarchical scorer
│   └── fsops/                    # dry-run planner, move/copy apply, multi-batch undo
├── sidecar/                      # Python FastAPI service (CLIP/SigLIP, clustering, VLM)
└── frontend/                     # React + TypeScript + Tailwind + @tanstack/react-virtual
```
