# Local AI Media Organizer

**100% Local AI · No Cloud · No Accounts**

A local desktop organizer for photos, videos, GIFs, and documents. Sort messy folders with local vision models, catch exact and visual duplicates, batch-rename with live collision checks, and group photos into trips—all in a safe virtual preview before a single file is touched on disk.

<p align="center">
  <img src=".github/assets/preview.gif" alt="Local AI Media Organizer Preview" />
  <br />
  <em>Preview using 30,000+ sample images from the <a href="https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset">Flickr Image Dataset</a> on Kaggle.</em>
</p>

## Download

Download the latest release for **Windows** or **macOS** from the [GitHub Releases page](https://github.com/AutoAsteroid/ai-media-organizer/releases/latest).

- **Local AI models:** Managed right inside the app and downloaded only with your consent.
- **Video support (FFmpeg):** If FFmpeg isn't already installed, the app offers a one-click download of official static builds into its own local app data folder.
- **Built-in update check:** Check for new GitHub releases directly from the Workspaces home screen.

## Features

### Virtual Organizer (3 AI Sorting Modes)
Everything happens in an interactive virtual preview—no files move on disk until you review and apply:

- **Method 1 — Your Folders (AI Matches Names):** Create your own category tree or load an existing output folder structure, then run AI Preview to match files by folder name and description.
- **Method 2 — Sort by Manual (Assign a Few, AI Finishes):** Manually drop a few examples into folders and let the AI classify the rest.
- **Method 3 — Auto-Discover (AI Creates Folders):** Let the AI group your library and suggest folders automatically.

**Tunable confidence controls:** Switch between **Lenient**, **Balanced**, and **Strict** presets (or fine-tune **Min Match** and **Lead Margin** sliders) so uncertain items route cleanly to **Review** instead of getting misfiled.

---

### Duplicates Review
- Detects both **Exact** (hash-matched) and **Perceptual** (visually similar) duplicates, with an adjustable similarity slider (**Exact**, **Strict**, **Balanced**).
- Automatically picks a keeper using either **Best Visual Quality** (structural image & EXIF signals) or **Highest Pixel Resolution**, while flagging files already **In Library** as read-only anchors.
- Move unwanted copies to **Quarantine** or **Skip** them without permanent deletion.

### Semantic Search & Visual Similarity
- Search your indexed photos and videos in plain English with an adjustable **Min Match** threshold.
- Click **Find Similar** on any item to surface visually related media across your workspace.
- Select search results and assign them straight into virtual folders.

### Smart Renamer
- Token-based batch renaming (`{date}`, `{datetime}`, `{category}`, `{tag}`, `{seq}`, `{orig}`) with quick presets like **Date + Category + Counter**, **Date + AI Tag + Counter**, and **Clean Original + Date**.
- Configure scope, spacing style, and chronological ordering with a live before/after table and collision status before staging changes.

### Timeline & Trips
- Automatically clusters media chronologically using configurable time gaps (such as `8h · Day / Trip`).
- Displays EXIF GPS coordinates alongside AI-suggested event and landmark labels (e.g., trips, pets, outdoors, documents) so you can assign entire clusters to a folder in one click.

### Selectable Local AI Models (GPU & CPU)
Choose the speed/accuracy tradeoff that fits your hardware (supports **CUDA**, **Apple Silicon**, and **CPU**):
- **CLIP ViT-B/32** *(~350 MB, Recommended)* — Fast startup and low memory use for large libraries.
- **CLIP ViT-B/16** *(~590 MB)* — Balanced detail and speed.
- **SigLIP ViT-B/16** *(~820 MB)* — High zero-shot text-to-image category accuracy.
- **CLIP ViT-L/14** *(~1.7 GB)* — Highest semantic precision for GPU-equipped machines.

### Safety-First Disk Execution & Undo
- **Copy mode by default:** Leaves your original source folders untouched unless you explicitly choose Move mode.
- **Review & Apply to Disk:** Inspect every planned move, rename, and deterministic collision resolution in a Dry Run preview first.
- **Batch Undo History:** Reverts applied copy, move, rename, and quarantine batches in strict reverse order (LIFO) with pre-flight file verification to prevent overwriting externally modified files.

## Note on AI-Assisted Development

This application was built using AI-assisted development ("vibe coded"). While it includes automated tests and non-destructive defaults (**Copy mode**, **Dry Run** previews, **Quarantine**, and **Batch Undo**), you should still review Dry Run previews before applying large changes in Move mode and keep backups of irreplaceable files.

## License

This project is licensed under the [Apache License 2.0](LICENSE).
