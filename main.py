"""ProCull AI — Entry point initializing PySide6 QApplication and color-neutral dark theme."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

from ui.main_window import MainWindow


DARK_STYLESHEET = """
QMainWindow, QDialog, QWidget {
    background-color: #18181B;
    color: #F4F4F5;
    font-family: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 12px;
}

#topToolbar {
    background-color: #27272A;
    border-bottom: 1px solid #3F3F46;
}

QPushButton {
    background-color: #27272A;
    color: #F4F4F5;
    border: 1px solid #3F3F46;
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #3F3F46;
    border-color: #52525B;
}

QPushButton:pressed {
    background-color: #18181B;
}

QPushButton:checked {
    background-color: #3F3F46;
    border-color: #A1A1AA;
}

QPushButton:disabled {
    background-color: #1F1F23;
    color: #71717A;
    border-color: #27272A;
}

QPushButton[accent="true"] {
    background-color: #2563EB;
    border-color: #3B82F6;
    color: #FFFFFF;
}

QPushButton[accent="true"]:hover {
    background-color: #1D4ED8;
}

QPushButton[accent="true"]:disabled {
    background-color: #1E3A5F;
    border-color: #1E3A5F;
    color: #93C5FD;
}

QPushButton[filterTab="all"]:checked {
    background-color: #3F3F46;
    border-color: #E4E4E7;
    color: #FFFFFF;
}

QPushButton[filterTab="top"]:checked {
    background-color: #14532D;
    border-color: #22C55E;
    color: #86EFAC;
}

QPushButton[filterTab="review"]:checked {
    background-color: #422006;
    border-color: #EAB308;
    color: #FDE047;
}

QPushButton[filterTab="reject"]:checked {
    background-color: #450A0A;
    border-color: #EF4444;
    color: #FCA5A5;
}

QLineEdit, QComboBox {
    background-color: #27272A;
    color: #F4F4F5;
    border: 1px solid #3F3F46;
    border-radius: 6px;
    padding: 5px 8px;
}

QLineEdit:focus, QComboBox:focus {
    border-color: #71717A;
}

QComboBox::drop-down {
    border: none;
    width: 18px;
}

QComboBox QAbstractItemView {
    background-color: #27272A;
    color: #F4F4F5;
    border: 1px solid #3F3F46;
    selection-background-color: #3F3F46;
}

QTableView {
    background-color: #18181B;
    alternate-background-color: #1E1E22;
    color: #F4F4F5;
    border: 1px solid #27272A;
    border-radius: 6px;
    selection-background-color: #3F3F46;
    selection-color: #FFFFFF;
    outline: none;
}

QTableView::item {
    padding: 4px;
    border-bottom: 1px solid #27272A;
}

QTableView::item:selected {
    background-color: #3F3F46;
}

QHeaderView::section {
    background-color: #27272A;
    color: #A1A1AA;
    padding: 6px 8px;
    border: none;
    border-bottom: 1px solid #3F3F46;
    font-weight: 700;
    font-size: 11px;
}

QProgressBar {
    background-color: #18181B;
    border: 1px solid #3F3F46;
    border-radius: 5px;
    text-align: center;
}

QProgressBar::chunk {
    background-color: #3B82F6;
    border-radius: 4px;
}

QSlider::groove:horizontal {
    height: 4px;
    background: #3F3F46;
    border-radius: 2px;
}

QSlider::handle:horizontal {
    background: #F4F4F5;
    border: 1px solid #52525B;
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 6px;
}

QSlider::sub-page:horizontal {
    background: #3B82F6;
    border-radius: 2px;
}

QSplitter::handle {
    background-color: #27272A;
}

QSplitter::handle:hover {
    background-color: #52525B;
}

QStatusBar {
    background-color: #27272A;
    color: #D4D4D8;
    border-top: 1px solid #3F3F46;
    font-size: 11px;
}

QCheckBox {
    spacing: 6px;
    color: #D4D4D8;
}

QCheckBox::indicator {
    width: 15px;
    height: 15px;
    border-radius: 3px;
    border: 1px solid #52525B;
    background-color: #27272A;
}

QCheckBox::indicator:checked {
    background-color: #2563EB;
    border-color: #3B82F6;
}

QScrollBar:vertical {
    background: #18181B;
    width: 10px;
    margin: 0;
}

QScrollBar::handle:vertical {
    background: #3F3F46;
    border-radius: 5px;
    min-height: 24px;
}

QScrollBar::handle:vertical:hover {
    background: #52525B;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    height: 0;
    width: 0;
}

QScrollBar:horizontal {
    background: #18181B;
    height: 10px;
    margin: 0;
}

QScrollBar::handle:horizontal {
    background: #3F3F46;
    border-radius: 5px;
    min-width: 24px;
}
"""


def apply_dark_theme(app: QApplication) -> None:
    """Apply color-neutral dark palette (#18181B / #27272A) calibrated for photo culling."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor("#18181B"))
    palette.setColor(QPalette.ColorRole.WindowText, QColor("#F4F4F5"))
    palette.setColor(QPalette.ColorRole.Base, QColor("#18181B"))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor("#27272A"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#27272A"))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#F4F4F5"))
    palette.setColor(QPalette.ColorRole.Text, QColor("#F4F4F5"))
    palette.setColor(QPalette.ColorRole.Button, QColor("#27272A"))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor("#F4F4F5"))
    palette.setColor(QPalette.ColorRole.BrightText, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#3F3F46"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    app.setPalette(palette)
    app.setStyleSheet(DARK_STYLESHEET)

    font = QFont()
    font.setPointSize(9)
    app.setFont(font)


def run_auto_cli(
    input_dir: Path,
    output_picks_dir: Optional[Path] = None,
    include_review: bool = False,
    split_folders: bool = False,
    settings: Optional["CullSettings"] = None,
) -> int:
    """
    100% autonomous headless mode:
    Automatically discovers all photos, scores & evaluates every image in parallel,
    clusters bursts, writes non-destructive XMP/CSV/JSON/mobile_review.html,
    and copies selected picks into output_picks_dir.
    """
    import os
    import time
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from core.ai_scorer import AIScorer
    from core.cluster import BurstClusterer
    from core.exporter import CullExporter
    from core.ingester import SmartIngester
    from core.models import CullSettings, CullStatus, PhotoItem
    from core.raw_loader import RawLoader

    if not input_dir.is_dir():
        print(f"[ProCull AI] Error: Input folder does not exist: {input_dir}", file=sys.stderr)
        return 1

    files = SmartIngester.discover_files(input_dir, recursive=False)
    if not files:
        files = SmartIngester.discover_files(input_dir, recursive=True)
    if not files:
        print(f"[ProCull AI] No supported RAW/JPEG files found in {input_dir}")
        return 0

    cfg = settings or CullSettings()
    loader = RawLoader()
    scorer = AIScorer(cfg)
    clusterer = BurstClusterer(cfg)
    exporter = CullExporter()

    photos = [PhotoItem(path=f) for f in files]
    workers = min(8, max(2, os.cpu_count() or 4))
    start = time.monotonic()

    print(
        f"[ProCull AI] Auto-scanning {len(photos)} photos in {input_dir} "
        f"(workers={workers}, face_engine={scorer.detector_backend})..."
    )

    def _process(photo: PhotoItem) -> PhotoItem:
        try:
            bgr, exif, thumb = loader.load_for_analysis(photo.path, max_dim=1440)
            photo.exif = exif
            photo.thumbnail_bytes = thumb
            scorer.score_photo_item(photo, bgr, cfg)
        except Exception as exc:
            photo.error_message = str(exc)
            photo.analyzed = True
            photo.ai_score = 0.0
            photo.reason_tags = ["Decode Error"]
            photo.set_status(CullStatus.REJECT, user_override=False)
            photo.evaluation_summary = AIScorer.build_evaluation_summary(photo)
        return photo

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_process, p) for p in photos]
        for idx, fut in enumerate(as_completed(futs), start=1):
            p = fut.result()
            if idx % 25 == 0 or idx == len(photos):
                print(f"  [{idx}/{len(photos)}] {p.filename} -> {p.status.display_name} (AI {p.ai_score:.0f})")

    burst_groups, _ = clusterer.cluster_and_rank(photos, cfg)
    export_summary = exporter.export_all(
        photos,
        report_dir=input_dir,
        burst_groups=burst_groups,
        settings=cfg,
    )

    top_n = sum(1 for p in photos if p.status == CullStatus.TOP_PICK)
    rev_n = sum(1 for p in photos if p.status == CullStatus.REVIEW)
    rej_n = sum(1 for p in photos if p.status == CullStatus.REJECT)
    elapsed = time.monotonic() - start

    print(
        f"[ProCull AI] Done in {elapsed:.1f}s — "
        f"Top Picks (★5): {top_n} | Review (★3): {rev_n} | Reject (✕): {rej_n} | Bursts: {len(burst_groups)}"
    )
    print(f"  XMP sidecars: {export_summary.xmp_written + export_summary.xmp_updated}")
    print(f"  Reports: {export_summary.csv_path}, {export_summary.json_path}, {export_summary.html_path}")

    if output_picks_dir is not None:
        statuses = (
            (CullStatus.TOP_PICK, CullStatus.REVIEW)
            if include_review
            else (CullStatus.TOP_PICK,)
        )
        copy_res = exporter.copy_selected_files(
            photos=photos,
            destination_dir=output_picks_dir,
            statuses=statuses,
            organize_by_status=split_folders,
            include_xmp=True,
            verify_size=True,
            generate_reports=True,
            burst_groups=burst_groups,
            settings=cfg,
        )
        print(
            f"[ProCull AI] Saved {copy_res.copied_files}/{copy_res.total_selected} selected photos "
            f"(+{copy_res.copied_xmp} XMP) -> {copy_res.destination_dir}"
        )

    return 0


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    from core.models import CULL_PRESETS, CullSettings

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        prog="ProCull AI",
        description="100% offline AI photo culling desktop app and automated batch pipeline.",
    )
    parser.add_argument(
        "folder",
        nargs="?",
        help="Optional shoot folder to open or process in --auto mode.",
    )
    parser.add_argument(
        "--auto",
        action="store_true",
        help="Run 100%% automatically without GUI: scan, evaluate every photo, write XMP/CSV/JSON/HTML, and optionally copy selected picks.",
    )
    parser.add_argument("--output", "-o", type=str, default=None, help="Destination folder for selected photos (--auto).")
    parser.add_argument("--include-review", action="store_true", help="Include Review (★3) alongside Top Picks (★5).")
    parser.add_argument("--split-folders", action="store_true", help="Split copied files into Top_Picks/ and Review/ subfolders.")
    parser.add_argument("--preset", choices=sorted(CULL_PRESETS.keys()), default=None, help="Apply a culling preset.")
    parser.add_argument("--top-score", type=float, default=None, help="Top Pick (★5) minimum score (default: 75).")
    parser.add_argument("--review-score", type=float, default=None, help="Review (★3) minimum score (default: 45).")
    parser.add_argument("--burst-window", type=float, default=None, help="Burst window in seconds (default: 1.5).")
    parser.add_argument("--blur-sensitivity", type=float, default=None, help="Blur sensitivity multiplier (default: 1.0).")
    parser.add_argument("--ear-threshold", type=float, default=None, help="Closed-eye EAR threshold (default: 0.20).")
    parser.add_argument("--clip-threshold", type=float, default=None, help="Exposure clipping %% threshold (default: 15.0).")
    parser.add_argument("--eye-weight", type=float, default=None, help="Eye sharpness weight multiplier (default: 2.0).")
    parser.add_argument("--no-reject-blink", action="store_true", help="Do not auto-reject closed eyes.")
    parser.add_argument("--no-reject-blur", action="store_true", help="Do not auto-reject motion blur.")
    parser.add_argument("--no-reject-exposure", action="store_true", help="Do not auto-reject over/underexposed frames.")
    parser.add_argument("--no-reject-duplicates", action="store_true", help="Keep inferior burst duplicates as Review instead of Reject.")

    parsed = parser.parse_args(argv if argv is not None else sys.argv[1:])
    initial_folder: Optional[Path] = (
        Path(parsed.folder).expanduser().resolve() if parsed.folder else None
    )

    cfg = CullSettings()
    if parsed.preset:
        p = CULL_PRESETS[parsed.preset]
        for k, v in p.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    if parsed.top_score is not None:
        cfg.top_pick_score_threshold = parsed.top_score
    if parsed.review_score is not None:
        cfg.review_score_threshold = parsed.review_score
    if parsed.burst_window is not None:
        cfg.burst_window_sec = parsed.burst_window
    if parsed.blur_sensitivity is not None:
        cfg.blur_sensitivity = parsed.blur_sensitivity
    if parsed.ear_threshold is not None:
        cfg.ear_closed_threshold = parsed.ear_threshold
    if parsed.clip_threshold is not None:
        cfg.exposure_clip_threshold_pct = parsed.clip_threshold
    if parsed.eye_weight is not None:
        cfg.eye_sharpness_weight = parsed.eye_weight
    if parsed.no_reject_blink:
        cfg.reject_closed_eyes = False
    if parsed.no_reject_blur:
        cfg.reject_motion_blur = False
    if parsed.no_reject_exposure:
        cfg.reject_bad_exposure = False
    if parsed.no_reject_duplicates:
        cfg.reject_burst_duplicates = False

    if parsed.auto:
        if initial_folder is None:
            parser.error("--auto requires a shoot folder path.")
        out_dir = Path(parsed.output).expanduser().resolve() if parsed.output else None
        return run_auto_cli(
            input_dir=initial_folder,
            output_picks_dir=out_dir,
            include_review=parsed.include_review,
            split_folders=parsed.split_folders,
            settings=cfg,
        )

    app = QApplication(sys.argv)
    app.setApplicationName("ProCull AI")
    app.setOrganizationName("ProCull")
    apply_dark_theme(app)

    from PySide6.QtGui import QIcon

    base_res = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    icon_file = base_res / "assets" / "icon.png"
    if icon_file.exists():
        app.setWindowIcon(QIcon(str(icon_file)))

    window = MainWindow(
        initial_folder=initial_folder if (initial_folder and initial_folder.is_dir()) else None
    )
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
