# ProCull AI

**ProCull AI** is a 100% offline, production-ready desktop photo culling application built in Python for professional photographers. It covers the complete pre-editing workflow: **Smart Ingest & Dual Backup** from SD cards, **Fast RAW Embedded Preview & EXIF Extraction**, **Local AI Quality Scoring & Blink Detection**, **Chronological & Visual Burst Clustering**, an interactive **AI Cull List & Synchronized Compare View**, and **Non-Destructive Adobe `.xmp` Sidecar Export** for Adobe Lightroom and Capture One.

---

## Key Features

- **100% Offline & Color-Neutral UI**: Zero cloud uploads, zero subscriptions, and a neutral `#18181B` / `#27272A` PySide6 dark interface calibrated for accurate exposure and color judgment.
- **Smart Ingest & Dual-Drive Backup (`core/ingester.py`)**:
  - Copies `.ARW`, `.CR2`, `.CR3`, `.NEF`, `.RAF`, `.DNG`, `.ORF`, `.RW2`, `.JPG`, and `.JPEG` files to a primary drive and optional secondary backup drive.
  - Chronologically renames files to `YYYY-MM-DD_<ShootName>_<0001>.<ext>` (keeping RAW+JPG pairs synchronized), preserves original timestamps, and verifies file sizes.
- **Ultra-Fast RAW Preview & EXIF Loader (`core/raw_loader.py`)**:
  - Extracts embedded JPEG previews in milliseconds via `rawpy.extract_thumb()` (falling back to half-size RAW demosaicing only when needed).
  - Parses `DateTimeOriginal` (including subseconds), `ISO`, `FNumber`, `ExposureTime`, `FocalLength`, camera make/model, and EXIF orientation.
- **Local AI Scoring Engine (`core/ai_scorer.py`)**:
  - **Face & Eye Analysis**: Uses MediaPipe FaceMesh (with automatic OpenCV Haar cascade fallback on newer Python runtimes) to compute Eye Aspect Ratio (EAR), flag `"Eyes Closed"` (`EAR < 0.20`), and weight localized eye sharpness **2x higher** than global sharpness.
  - **Global Sharpness & Exposure**: Adaptive Laplacian variance (`"Motion Blur"` detection) and luminance histogram clipping (`"Overexposed"` / `"Underexposed"` when `> 15%` of pixels clip at 255 or 0).
  - **Non-Portrait Seamless Scoring**: Landscapes, architecture, and product photography without faces seamlessly score on global sharpness and exposure.
- **Burst Clustering & Winner Ranking (`core/cluster.py`)**:
  - Groups consecutive shots taken within the adjustable burst window (default `1.5s`) and/or visually similar `dHash` frames into a `BurstGroup`.
  - Promotes the sharpest valid frame to `TOP_PICK` and marks inferior near-duplicates as `"Burst Duplicate"`.
- **Interactive AI Cull List & Synchronized Compare View (`ui/`)**:
  - Filter tabs with live counts (`All`, `Top Picks ★5`, `Review ★3`, `Auto Reject X`), search box, thumbnails, score bars, status pills, and reason badges.
  - Single high-res viewer with click/`Z` **100% Eye-Loupe Zoom** (auto-centered on detected eyes) + EXIF & AI metric breakdown bars.
  - **2x / 4x Side-by-Side Compare View** with synchronized zoom & pan across burst frames.
- **Non-Destructive XMP & Report Export (`core/exporter.py`)**:
  - Never modifies original RAW files.
  - Writes or updates `<filename>.xmp` sidecars (`<xmp:Rating>` = `5`/`3`/`0`, `<xmp:Label>` = `Green`/`Yellow`/`Red`) while preserving any existing XMP metadata.
  - Generates `ai_cull_list.csv` and `ai_cull_list.json` summaries.

---

## Setup & Installation

### Requirements
- Python **3.11+** (tested on Python 3.11 and 3.12)
- macOS, Windows, or Linux desktop environment

### Install Dependencies

```bash
cd procull-ai
python3 -m venv .venv

# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install --upgrade pip
pip install -r requirements.txt
```

### Run ProCull AI (Desktop GUI — Auto AI Cull enabled by default)

```bash
python main.py
```

Open any shoot folder (or pass it on startup) and ProCull AI **automatically scans, scores, evaluates each photo, and ranks bursts** hands-free:

```bash
python main.py /path/to/your/shoot_folder
```

Once evaluated, click **Save Picks to Folder** in the top toolbar to copy all selected photos (`★5 Top Picks` or `★5 + ★3 Review`, flat or split into `Top_Picks/` & `Review/` subfolders) along with `.xmp` sidecars and `mobile_review.html` into a separate folder without modifying the originals.

### 100% Autonomous Headless CLI Mode (Zero-Click Batch)

```bash
# Automatically scan, evaluate every photo, write XMP/CSV/JSON/mobile_review.html,
# and copy all Top Picks (★5) into a separate folder:
python main.py --auto /path/to/shoot_folder --output /path/to/Selected_Picks

# Include Review (★3) photos and split into Top_Picks/ and Review/ subfolders:
python main.py --auto /path/to/shoot_folder --output /path/to/Selected_Picks --include-review --split-folders
```

---

## Lightroom-Style Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `↑` / `↓` | Navigate previous / next photo in the AI Cull List |
| `P` or `5` | Mark photo as **Top Pick** (5 Stars · Green XMP Label) |
| `U` or `3` | Mark photo as **Review** (3 Stars · Yellow XMP Label) |
| `X` or `0` | Mark photo as **Reject** (0 Stars · Red XMP Label) |
| `Z` (or Click image) | Toggle **100% Eye-Loupe Zoom** (auto-centers on detected eyes) |
| `C` | Toggle **Side-by-Side Compare View** (2x / 4x synchronized zoom & pan) |

---

## Auto-Classification Rules

| Status | Star Rating | XMP Label | Criteria |
| :--- | :---: | :---: | :--- |
| **Top Pick** | `★★★★★` (5) | `Green` | AI Score ≥ 75, eyes open, sharp focus, or best valid frame in a burst |
| **Review** | `★★★☆☆` (3) | `Yellow` | AI Score 45–74, acceptable sharpness, or distinct alternate burst angle |
| **Reject** | `✕` (0) | `Red` | AI Score < 45, `"Eyes Closed"`, `"Motion Blur"`, `"Overexposed"`/`"Underexposed"`, or `"Burst Duplicate"` |

---

## Importing Results into Adobe Lightroom / Capture One

1. Click **Export XMP & List** in the top toolbar.
2. ProCull AI writes `<filename>.xmp` sidecars alongside each photo without modifying the original RAW files.
3. In **Adobe Lightroom Classic**:
   - Import the folder normally (or select existing photos and choose **Metadata → Read Metadata from File**).
   - Filter by **5 Stars / Green** to jump straight into editing your Top Picks.
4. In **Capture One**:
   - Ensure **Auto Sync Sidecar XMP** is enabled in Preferences → Image → Metadata.
   - Filter by Rating (`5`) or Color Tag (`Green`).
