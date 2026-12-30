"""Main split-pane desktop window for ProCull AI with toolbar, Smart Ingest dialog, multithreaded AI Cull worker, and batch XMP export."""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from core.ai_scorer import AIScorer
from core.cluster import BurstClusterer
from core.exporter import CopySelectedSummary, CullExporter, ExportSummary
from core.ingester import SmartIngester, sanitize_shoot_name
from core.models import (
    BurstGroup,
    CULL_PRESETS,
    CullSettings,
    CullStatus,
    IngestConfig,
    IngestResult,
    PhotoItem,
)
from core.raw_loader import RawLoader
from .cull_list_panel import CullListPanel
from .preview_panel import PreviewPanel

logger = logging.getLogger(__name__)


class IngestWorker(QThread):
    """Background worker executing Smart Ingest dual-drive copy & verification."""

    progress = Signal(int, int, str)
    finished_ingest = Signal(object)  # IngestResult
    failed = Signal(str)

    def __init__(self, config: IngestConfig, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._config = config
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            ingester = SmartIngester()
            result = ingester.ingest(
                self._config,
                progress_callback=lambda cur, tot, msg: self.progress.emit(cur, tot, msg),
                cancel_check=self._cancel_event.is_set,
            )
            self.finished_ingest.emit(result)
        except Exception as exc:
            logger.exception("Smart Ingest failed")
            self.failed.emit(str(exc))


class FolderImportWorker(QThread):
    """Background worker discovering and importing photos from a folder with live per-file progress."""

    progress = Signal(int, int, str)  # current, total, filename
    finished_import = Signal(object, object)  # Path, List[PhotoItem]
    failed = Signal(str)

    def __init__(self, folder: Path, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._folder = folder
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    def run(self) -> None:
        try:
            files = SmartIngester.discover_files(self._folder, recursive=False)
            if not files:
                files = SmartIngester.discover_files(self._folder, recursive=True)

            total = len(files)
            items: List[PhotoItem] = []
            for idx, fpath in enumerate(files, start=1):
                if self._cancel_event.is_set():
                    break
                items.append(PhotoItem(path=fpath))
                if idx <= 25 or idx % 5 == 0 or idx == total:
                    self.progress.emit(idx, total, fpath.name)

            self.finished_import.emit(self._folder, items)
        except Exception as exc:
            logger.exception("Folder import failed")
            self.failed.emit(str(exc))


class AICullWorker(QThread):
    """
    Runs offline RAW preview extraction + local AI scoring inside a ThreadPoolExecutor
    so the PySide6 GUI remains 60fps responsive while scanning 1,000+ RAW files.
    """

    photo_starting = Signal(int, int, str)  # started_idx, total, filename
    photo_scored = Signal(object)  # PhotoItem
    progress = Signal(int, int, float, str)  # completed, total, imgs_per_sec, filename
    finished_cull = Signal(object, object, float, bool)  # burst_groups, burst_map, elapsed, cancelled

    def __init__(
        self,
        photos: List[PhotoItem],
        loader: RawLoader,
        scorer: AIScorer,
        clusterer: BurstClusterer,
        settings: CullSettings,
        max_workers: Optional[int] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._photos = list(photos)
        self._loader = loader
        self._scorer = scorer
        self._clusterer = clusterer
        self._settings = settings
        self._max_workers = max_workers or min(8, max(2, (os.cpu_count() or 4)))
        self._cancel_event = threading.Event()
        self._start_lock = threading.Lock()
        self._started_count = 0

    def cancel(self) -> None:
        self._cancel_event.set()

    def _analyze_single(self, photo: PhotoItem, total: int) -> PhotoItem:
        if self._cancel_event.is_set():
            return photo
        with self._start_lock:
            self._started_count += 1
            cur_started = self._started_count
        self.photo_starting.emit(cur_started, total, photo.filename)
        try:
            bgr, exif, thumb_bytes = self._loader.load_for_analysis(photo.path, max_dim=1440)
            photo.exif = exif
            photo.thumbnail_bytes = thumb_bytes
            photo.error_message = None
            self._scorer.score_photo_item(photo, bgr, self._settings)
        except Exception as exc:
            logger.warning("Error analyzing %s: %s", photo.filename, exc)
            photo.error_message = str(exc)
            photo.analyzed = True
            photo.ai_score = 0.0
            photo.reason_tags = ["Decode Error"]
            if not photo.user_override:
                photo.set_status(CullStatus.REJECT, user_override=False)
            photo.evaluation_summary = AIScorer.build_evaluation_summary(photo)
        return photo

    def run(self) -> None:
        total = len(self._photos)
        start = time.monotonic()
        completed = 0

        if total == 0:
            self.finished_cull.emit([], {}, 0.0, False)
            return

        with ThreadPoolExecutor(max_workers=self._max_workers, thread_name_prefix="procull-ai") as pool:
            future_map = {pool.submit(self._analyze_single, p, total): p for p in self._photos}
            for fut in as_completed(future_map):
                if self._cancel_event.is_set():
                    for pending in future_map:
                        pending.cancel()
                    break
                photo = fut.result()
                completed += 1
                elapsed = max(0.001, time.monotonic() - start)
                rate = completed / elapsed
                self.photo_scored.emit(photo)
                self.progress.emit(completed, total, rate, photo.filename)

        cancelled = self._cancel_event.is_set()
        burst_groups, burst_map = self._clusterer.cluster_and_rank(self._photos, self._settings)
        elapsed_total = time.monotonic() - start
        self.finished_cull.emit(burst_groups, burst_map, elapsed_total, cancelled)


class ExportWorker(QThread):
    """Background worker writing non-destructive XMP sidecars and CSV/JSON Cull Lists."""

    progress = Signal(int, int, str)
    finished_export = Signal(object)  # ExportSummary
    failed = Signal(str)

    def __init__(
        self,
        photos: List[PhotoItem],
        report_dir: Path,
        burst_groups: List[BurstGroup],
        settings: CullSettings,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._photos = list(photos)
        self._report_dir = report_dir
        self._burst_groups = list(burst_groups)
        self._settings = settings

    def run(self) -> None:
        try:
            exporter = CullExporter()
            summary = exporter.export_all(
                self._photos,
                self._report_dir,
                burst_groups=self._burst_groups,
                settings=self._settings,
                progress_callback=lambda c, t, m: self.progress.emit(c, t, m),
            )
            self.finished_export.emit(summary)
        except Exception as exc:
            logger.exception("Export failed")
            self.failed.emit(str(exc))


class CopySelectedWorker(QThread):
    """Background worker non-destructively copying selected photos to a separate folder."""

    progress = Signal(int, int, str)
    finished_copy = Signal(object)  # CopySelectedSummary
    failed = Signal(str)

    def __init__(
        self,
        photos: List[PhotoItem],
        destination_dir: Path,
        statuses: Sequence[CullStatus],
        organize_by_status: bool,
        include_xmp: bool,
        verify_size: bool,
        generate_reports: bool,
        burst_groups: List[BurstGroup],
        settings: CullSettings,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._photos = list(photos)
        self._destination_dir = destination_dir
        self._statuses = tuple(statuses)
        self._organize_by_status = organize_by_status
        self._include_xmp = include_xmp
        self._verify_size = verify_size
        self._generate_reports = generate_reports
        self._burst_groups = list(burst_groups)
        self._settings = settings

    def run(self) -> None:
        try:
            exporter = CullExporter()
            summary = exporter.copy_selected_files(
                photos=self._photos,
                destination_dir=self._destination_dir,
                statuses=self._statuses,
                organize_by_status=self._organize_by_status,
                include_xmp=self._include_xmp,
                verify_size=self._verify_size,
                generate_reports=self._generate_reports,
                burst_groups=self._burst_groups,
                settings=self._settings,
                progress_callback=lambda c, t, m: self.progress.emit(c, t, m),
            )
            self.finished_copy.emit(summary)
        except Exception as exc:
            logger.exception("Copy selected files failed")
            self.failed.emit(str(exc))


class SaveSelectedDialog(QDialog):
    """Dialog for saving/copying selected (picked) photos into a separate folder."""

    def __init__(
        self,
        photos: List[PhotoItem],
        default_dir: Optional[Path],
        burst_groups: List[BurstGroup],
        settings: CullSettings,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Save Selected Photos to Folder — ProCull AI")
        self.setMinimumWidth(540)
        self._photos = list(photos)
        self._burst_groups = list(burst_groups)
        self._settings = settings
        self._worker: Optional[CopySelectedWorker] = None

        self._build_ui(default_dir)

    def _build_ui(self, default_dir: Optional[Path]) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        top_count = sum(1 for p in self._photos if p.status == CullStatus.TOP_PICK)
        rev_count = sum(1 for p in self._photos if p.status == CullStatus.REVIEW)

        desc = QLabel(
            "Copy your selected photos into a separate output folder without modifying or moving the originals."
        )
        desc.setWordWrap(True)
        desc.setStyleSheet("color: #A1A1AA; font-size: 12px;")
        layout.addWidget(desc)

        form = QFormLayout()
        form.setSpacing(10)

        self._dest_edit = QLineEdit()
        if default_dir is not None:
            self._dest_edit.setText(str(default_dir.parent / f"{default_dir.name}_Selected"))
        self._dest_edit.setPlaceholderText("Choose destination folder for selected photos...")
        dest_row = QHBoxLayout()
        dest_row.setSpacing(6)
        browse_btn = QPushButton("Browse...")
        browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        browse_btn.clicked.connect(self._browse_dest)
        dest_row.addWidget(self._dest_edit, 1)
        dest_row.addWidget(browse_btn)
        form.addRow("Output Folder:", dest_row)

        self._scope_combo = QComboBox()
        self._scope_combo.addItem(f"Top Picks only (★5) — {top_count} files", "top")
        self._scope_combo.addItem(f"Top Picks + Review (★5 & ★3) — {top_count + rev_count} files", "top_review")
        form.addRow("Photos to Save:", self._scope_combo)
        layout.addLayout(form)

        self._chk_subfolders = QCheckBox("Organize into subfolders (Top_Picks/ and Review/)")
        self._chk_xmp = QCheckBox("Include .xmp sidecar files (Lightroom / Capture One ratings)")
        self._chk_xmp.setChecked(True)
        self._chk_verify = QCheckBox("Verify file sizes & preserve timestamps")
        self._chk_verify.setChecked(True)
        self._chk_reports = QCheckBox("Include mobile_review.html + CSV/JSON report")
        self._chk_reports.setChecked(True)

        for chk in (self._chk_subfolders, self._chk_xmp, self._chk_verify, self._chk_reports):
            layout.addWidget(chk)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._status_lbl = QLabel("Ready to copy selected photos.")
        self._status_lbl.setStyleSheet("color: #A1A1AA; font-size: 11px;")
        layout.addWidget(self._progress)
        layout.addWidget(self._status_lbl)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._btn_close = QPushButton("Close")
        self._btn_close.clicked.connect(self.reject)
        self._btn_save = QPushButton("Save Selected Files")
        self._btn_save.setProperty("accent", True)
        self._btn_save.clicked.connect(self._on_start_copy)
        btn_row.addWidget(self._btn_close)
        btn_row.addWidget(self._btn_save)
        layout.addLayout(btn_row)

    def _browse_dest(self) -> None:
        start = self._dest_edit.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "Choose Output Folder", start)
        if chosen:
            self._dest_edit.setText(chosen)

    def _on_start_copy(self) -> None:
        dest_txt = self._dest_edit.text().strip()
        if not dest_txt:
            QMessageBox.warning(self, "Missing Output Folder", "Please select a destination folder.")
            return

        scope = self._scope_combo.currentData()
        statuses = (
            (CullStatus.TOP_PICK,)
            if scope == "top"
            else (CullStatus.TOP_PICK, CullStatus.REVIEW)
        )
        matching = [p for p in self._photos if p.status in statuses]
        if not matching:
            QMessageBox.information(
                self,
                "No Matching Photos",
                "There are currently 0 photos matching the selected rating filter.",
            )
            return

        self._btn_save.setEnabled(False)
        self._progress.setRange(0, len(matching))
        self._progress.setValue(0)
        self._status_lbl.setText(f"Copying {len(matching)} selected files...")

        self._worker = CopySelectedWorker(
            photos=self._photos,
            destination_dir=Path(dest_txt),
            statuses=statuses,
            organize_by_status=self._chk_subfolders.isChecked(),
            include_xmp=self._chk_xmp.isChecked(),
            verify_size=self._chk_verify.isChecked(),
            generate_reports=self._chk_reports.isChecked(),
            burst_groups=self._burst_groups,
            settings=self._settings,
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_copy.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, current: int, total: int, msg: str) -> None:
        self._progress.setMaximum(max(1, total))
        self._progress.setValue(current)
        self._status_lbl.setText(msg)

    def _on_finished(self, summary: CopySelectedSummary) -> None:
        self._btn_save.setEnabled(True)
        self._status_lbl.setText(
            f"Saved {summary.copied_files}/{summary.total_selected} photos to {summary.destination_dir}"
        )
        report_lines = ""
        if summary.html_path:
            report_lines = (
                f"\nMobile Review HTML: {summary.html_path}\n"
                f"CSV Report: {summary.csv_path}\n"
                f"JSON Report: {summary.json_path}"
            )
        QMessageBox.information(
            self,
            "Selected Photos Saved",
            f"Copied {summary.copied_files} selected photos (originals untouched).\n\n"
            f"Destination: {summary.destination_dir}\n"
            f"XMP sidecars copied: {summary.copied_xmp}\n"
            f"Size-verified: {summary.verified_count}\n"
            f"Failures: {len(summary.failed_files)}"
            f"{report_lines}",
        )
        self.accept()

    def _on_failed(self, err: str) -> None:
        self._btn_save.setEnabled(True)
        self._status_lbl.setText(f"Error: {err}")
        QMessageBox.critical(self, "Save Failed", err)


class CullCriteriaDialog(QDialog):
    """Configuration dialog allowing photographers to customize all AI culling criteria & presets."""

    def __init__(self, settings: CullSettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Cấu Hình Tiêu Chí Lọc Ảnh — ProCull AI")
        self.setMinimumWidth(520)
        self._settings = settings
        self._build_ui()
        self._load_from_settings(settings)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        intro = QLabel(
            "Tuỳ chỉnh toàn bộ tiêu chí chấm điểm và lọc ảnh AI. Thay đổi sẽ áp dụng ngay lập tức "
            "cho danh sách ảnh đã quét mà không cần giải mã lại file RAW."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #A1A1AA; font-size: 12px;")
        layout.addWidget(intro)

        # Quick Presets Row
        preset_row = QHBoxLayout()
        preset_row.setSpacing(6)
        preset_lbl = QLabel("Preset nhanh:")
        preset_lbl.setStyleSheet("color: #D4D4D8; font-weight: 600;")
        preset_row.addWidget(preset_lbl)
        for key, data in CULL_PRESETS.items():
            btn = QPushButton(str(data["label"]))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _chk=False, k=key: self._apply_preset(k))
            preset_row.addWidget(btn)
        layout.addLayout(preset_row)

        form = QFormLayout()
        form.setSpacing(9)

        self._top_score = QDoubleSpinBox()
        self._top_score.setRange(50.0, 95.0)
        self._top_score.setSingleStep(1.0)
        self._top_score.setSuffix(" / 100")
        form.addRow("Ngưỡng điểm Top Pick (★5):", self._top_score)

        self._review_score = QDoubleSpinBox()
        self._review_score.setRange(20.0, 75.0)
        self._review_score.setSingleStep(1.0)
        self._review_score.setSuffix(" / 100")
        form.addRow("Ngưỡng điểm Review (★3):", self._review_score)

        self._blur_sens = QDoubleSpinBox()
        self._blur_sens.setRange(0.5, 2.0)
        self._blur_sens.setSingleStep(0.1)
        self._blur_sens.setSuffix("x")
        form.addRow("Độ nhạy Blur / Sharpness:", self._blur_sens)

        self._eye_weight = QDoubleSpinBox()
        self._eye_weight.setRange(1.0, 3.5)
        self._eye_weight.setSingleStep(0.5)
        self._eye_weight.setSuffix("x")
        form.addRow("Trọng số ưu tiên độ nét mắt:", self._eye_weight)

        self._ear_thresh = QDoubleSpinBox()
        self._ear_thresh.setRange(0.12, 0.30)
        self._ear_thresh.setDecimals(2)
        self._ear_thresh.setSingleStep(0.01)
        form.addRow("Ngưỡng nhắm mắt (EAR <):", self._ear_thresh)

        self._clip_pct = QDoubleSpinBox()
        self._clip_pct.setRange(5.0, 40.0)
        self._clip_pct.setSingleStep(1.0)
        self._clip_pct.setSuffix(" %")
        form.addRow("Ngưỡng cháy sáng / quá tối:", self._clip_pct)

        self._burst_win = QDoubleSpinBox()
        self._burst_win.setRange(0.2, 5.0)
        self._burst_win.setSingleStep(0.1)
        self._burst_win.setSuffix(" s")
        form.addRow("Cửa sổ gom nhóm Burst:", self._burst_win)

        self._dhash_thresh = QSpinBox()
        self._dhash_thresh.setRange(4, 22)
        self._dhash_thresh.setSuffix(" bits")
        form.addRow("Ngưỡng giống ảnh (dHash ≤):", self._dhash_thresh)

        layout.addLayout(form)

        # Toggleable rejection rules
        self._chk_reject_blink = QCheckBox("Tự động loại ảnh nhắm mắt (Eyes Closed)")
        self._chk_reject_blur = QCheckBox("Tự động loại ảnh rung / nhoè (Motion Blur)")
        self._chk_reject_exp = QCheckBox("Tự động loại ảnh cháy sáng / quá tối (Over/Underexposed)")
        self._chk_reject_dup = QCheckBox("Tự động loại ảnh trùng góc kém nét hơn trong Burst")
        self._chk_noise_comp = QCheckBox("Bù nhiễu ISO cao (tránh nhiễu hạt làm lệch điểm nét)")

        for chk in (
            self._chk_reject_blink,
            self._chk_reject_blur,
            self._chk_reject_exp,
            self._chk_reject_dup,
            self._chk_noise_comp,
        ):
            layout.addWidget(chk)

        btns = QHBoxLayout()
        btn_reset = QPushButton("Mặc định")
        btn_reset.clicked.connect(lambda: self._load_from_settings(CullSettings()))
        btns.addWidget(btn_reset)
        btns.addStretch(1)
        btn_cancel = QPushButton("Huỷ")
        btn_cancel.clicked.connect(self.reject)
        btn_apply = QPushButton("Áp Dụng Tiêu Chí")
        btn_apply.setProperty("accent", True)
        btn_apply.clicked.connect(self._apply_and_accept)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_apply)
        layout.addLayout(btns)

    def _load_from_settings(self, s: CullSettings) -> None:
        self._top_score.setValue(s.top_pick_score_threshold)
        self._review_score.setValue(s.review_score_threshold)
        self._blur_sens.setValue(s.blur_sensitivity)
        self._eye_weight.setValue(s.eye_sharpness_weight)
        self._ear_thresh.setValue(s.ear_closed_threshold)
        self._clip_pct.setValue(s.exposure_clip_threshold_pct)
        self._burst_win.setValue(s.burst_window_sec)
        self._dhash_thresh.setValue(s.dhash_similarity_threshold)
        self._chk_reject_blink.setChecked(s.reject_closed_eyes)
        self._chk_reject_blur.setChecked(s.reject_motion_blur)
        self._chk_reject_exp.setChecked(s.reject_bad_exposure)
        self._chk_reject_dup.setChecked(s.reject_burst_duplicates)
        self._chk_noise_comp.setChecked(s.noise_compensation)

    def _apply_preset(self, preset_key: str) -> None:
        p = CULL_PRESETS.get(preset_key)
        if not p:
            return
        tmp = CullSettings(
            burst_window_sec=float(p["burst_window_sec"]),
            dhash_similarity_threshold=int(p["dhash_similarity_threshold"]),
            blur_sensitivity=float(p["blur_sensitivity"]),
            ear_closed_threshold=float(p["ear_closed_threshold"]),
            exposure_clip_threshold_pct=float(p["exposure_clip_threshold_pct"]),
            top_pick_score_threshold=float(p["top_pick_score_threshold"]),
            review_score_threshold=float(p["review_score_threshold"]),
            eye_sharpness_weight=float(p["eye_sharpness_weight"]),
            reject_closed_eyes=bool(p["reject_closed_eyes"]),
            reject_motion_blur=bool(p["reject_motion_blur"]),
            reject_bad_exposure=bool(p["reject_bad_exposure"]),
            reject_burst_duplicates=bool(p["reject_burst_duplicates"]),
            noise_compensation=bool(p["noise_compensation"]),
        )
        self._load_from_settings(tmp)

    def _apply_and_accept(self) -> None:
        top_v = self._top_score.value()
        rev_v = min(self._review_score.value(), top_v - 5.0)
        self._settings.top_pick_score_threshold = top_v
        self._settings.review_score_threshold = max(10.0, rev_v)
        self._settings.blur_sensitivity = self._blur_sens.value()
        self._settings.eye_sharpness_weight = self._eye_weight.value()
        self._settings.ear_closed_threshold = self._ear_thresh.value()
        self._settings.exposure_clip_threshold_pct = self._clip_pct.value()
        self._settings.burst_window_sec = self._burst_win.value()
        self._settings.dhash_similarity_threshold = self._dhash_thresh.value()
        self._settings.reject_closed_eyes = self._chk_reject_blink.isChecked()
        self._settings.reject_motion_blur = self._chk_reject_blur.isChecked()
        self._settings.reject_bad_exposure = self._chk_reject_exp.isChecked()
        self._settings.reject_burst_duplicates = self._chk_reject_dup.isChecked()
        self._settings.noise_compensation = self._chk_noise_comp.isChecked()
        self.accept()


class SmartIngestDialog(QDialog):
    """Modal dialog for Smart Ingest & dual-drive backup from SD cards."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Smart Ingest & Dual Backup — ProCull AI")
        self.setMinimumWidth(560)
        self._worker: Optional[IngestWorker] = None
        self.ingested_primary_dir: Optional[Path] = None

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        subtitle = QLabel(
            "Safely copy RAW & JPEG files from an SD card to your primary drive and optional "
            "secondary backup drive with chronological naming, timestamp preservation, and size verification."
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: #A1A1AA; font-size: 12px;")
        layout.addWidget(subtitle)

        form = QFormLayout()
        form.setSpacing(10)

        self._src_edit = QLineEdit()
        self._src_edit.setPlaceholderText("/media/SD_CARD/DCIM or source folder...")
        form.addRow("Source / SD Card:", self._make_browse_row(self._src_edit))

        self._primary_edit = QLineEdit()
        self._primary_edit.setPlaceholderText("Primary working drive destination...")
        form.addRow("Primary Destination:", self._make_browse_row(self._primary_edit))

        self._chk_backup = QCheckBox("Enable Secondary Backup Drive")
        self._backup_edit = QLineEdit()
        self._backup_edit.setPlaceholderText("Optional external SSD / RAID backup folder...")
        self._backup_edit.setEnabled(False)
        backup_row = self._make_browse_row(self._backup_edit)
        self._backup_browse_btn = backup_row.itemAt(1).widget()
        self._backup_browse_btn.setEnabled(False)
        self._chk_backup.toggled.connect(self._on_backup_toggled)

        layout.addLayout(form)
        layout.addWidget(self._chk_backup)

        form2 = QFormLayout()
        form2.setSpacing(10)
        form2.addRow("Secondary Backup:", backup_row)

        self._shoot_edit = QLineEdit("Wedding_Shoot")
        self._shoot_edit.textChanged.connect(self._update_name_preview)
        form2.addRow("Shoot Name:", self._shoot_edit)

        self._preview_lbl = QLabel("")
        self._preview_lbl.setStyleSheet("color: #22C55E; font-family: monospace; font-size: 11px;")
        form2.addRow("Naming Preview:", self._preview_lbl)
        layout.addLayout(form2)

        opts_row = QHBoxLayout()
        self._chk_recursive = QCheckBox("Scan subfolders (DCIM)")
        self._chk_recursive.setChecked(True)
        self._chk_verify = QCheckBox("Verify file sizes")
        self._chk_verify.setChecked(True)
        self._chk_timestamps = QCheckBox("Preserve timestamps")
        self._chk_timestamps.setChecked(True)
        self._chk_auto_open = QCheckBox("Open folder after ingest")
        self._chk_auto_open.setChecked(True)
        for chk in (self._chk_recursive, self._chk_verify, self._chk_timestamps, self._chk_auto_open):
            opts_row.addWidget(chk)
        layout.addLayout(opts_row)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._status_lbl = QLabel("Ready to ingest.")
        self._status_lbl.setStyleSheet("color: #A1A1AA; font-size: 11px;")
        layout.addWidget(self._progress)
        layout.addWidget(self._status_lbl)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._btn_cancel = QPushButton("Close")
        self._btn_cancel.clicked.connect(self._on_cancel_or_close)
        self._btn_start = QPushButton("Start Smart Ingest")
        self._btn_start.setProperty("accent", True)
        self._btn_start.clicked.connect(self._on_start)
        btn_row.addWidget(self._btn_cancel)
        btn_row.addWidget(self._btn_start)
        layout.addLayout(btn_row)

        self._update_name_preview()

    def _make_browse_row(self, line_edit: QLineEdit) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(6)
        btn = QPushButton("Browse...")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda: self._browse_dir(line_edit))
        row.addWidget(line_edit, 1)
        row.addWidget(btn)
        return row

    def _browse_dir(self, target_edit: QLineEdit) -> None:
        start = target_edit.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "Select Folder", start)
        if chosen:
            target_edit.setText(chosen)

    def _on_backup_toggled(self, checked: bool) -> None:
        self._backup_edit.setEnabled(checked)
        self._backup_browse_btn.setEnabled(checked)

    def _update_name_preview(self) -> None:
        today = datetime.now().strftime("%Y-%m-%d")
        safe = sanitize_shoot_name(self._shoot_edit.text())
        self._preview_lbl.setText(f"{today}_{safe}_0001.ARW")

    def should_auto_open(self) -> bool:
        return self._chk_auto_open.isChecked() and self.ingested_primary_dir is not None

    def _on_start(self) -> None:
        src = Path(self._src_edit.text().strip())
        primary = Path(self._primary_edit.text().strip())
        backup = (
            Path(self._backup_edit.text().strip())
            if self._chk_backup.isChecked() and self._backup_edit.text().strip()
            else None
        )

        if not self._src_edit.text().strip() or not src.is_dir():
            QMessageBox.warning(self, "Invalid Source", "Please choose an existing source folder or SD card.")
            return
        if not self._primary_edit.text().strip():
            QMessageBox.warning(self, "Invalid Destination", "Please choose a primary destination folder.")
            return
        if self._chk_backup.isChecked() and backup is None:
            QMessageBox.warning(self, "Invalid Backup", "Please choose a secondary backup folder or disable backup.")
            return

        cfg = IngestConfig(
            source_dir=src,
            primary_dest_dir=primary,
            secondary_backup_dir=backup,
            shoot_name=self._shoot_edit.text().strip() or "Shoot",
            recursive=self._chk_recursive.isChecked(),
            verify_size=self._chk_verify.isChecked(),
            preserve_timestamps=self._chk_timestamps.isChecked(),
        )

        self._btn_start.setEnabled(False)
        self._btn_cancel.setText("Cancel")
        self._progress.setValue(0)
        self._status_lbl.setText("Scanning source folder...")

        self._worker = IngestWorker(cfg, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ingest.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_progress(self, current: int, total: int, msg: str) -> None:
        if total > 0:
            self._progress.setMaximum(total)
            self._progress.setValue(current)
        self._status_lbl.setText(msg)

    def _on_finished(self, result: IngestResult) -> None:
        self._btn_start.setEnabled(True)
        self._btn_cancel.setText("Close")
        if result.cancelled:
            self._status_lbl.setText(
                f"Ingest cancelled after copying {result.copied_primary}/{result.total_found} files."
            )
            return

        if result.total_found == 0:
            self._status_lbl.setText("No supported RAW or JPEG files found in source folder.")
            QMessageBox.information(self, "No Files Found", "No supported RAW/JPEG files were found.")
            return

        self.ingested_primary_dir = Path(self._primary_edit.text().strip())
        summary = (
            f"Ingest complete!\n\n"
            f"Files found: {result.total_found}\n"
            f"Copied to Primary: {result.copied_primary}\n"
            f"Copied to Backup: {result.copied_backup}\n"
            f"Size-verified: {result.verified_count}\n"
            f"Failures: {len(result.failed_files)}"
        )
        self._status_lbl.setText(
            f"Done: {result.copied_primary} copied (Backup: {result.copied_backup}, Errors: {len(result.failed_files)})"
        )
        QMessageBox.information(self, "Smart Ingest Complete", summary)
        self.accept()

    def _on_failed(self, err: str) -> None:
        self._btn_start.setEnabled(True)
        self._btn_cancel.setText("Close")
        self._status_lbl.setText(f"Error: {err}")
        QMessageBox.critical(self, "Ingest Failed", err)

    def _on_cancel_or_close(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._status_lbl.setText("Cancelling ingest...")
            self._worker.wait(5000)
        self.reject()


class MainWindow(QMainWindow):
    """Main ProCull AI desktop workspace."""

    def __init__(self, initial_folder: Optional[Path] = None) -> None:
        super().__init__()
        self.setWindowTitle("ProCull AI — Offline Photo Culling & Burst Suite")
        self.resize(1460, 880)
        self.setMinimumSize(1080, 680)

        self._settings = CullSettings()
        self._loader = RawLoader(preview_cache_size=48)
        self._scorer = AIScorer(self._settings)
        self._clusterer = BurstClusterer(self._settings)

        self._current_folder: Optional[Path] = None
        self._photos: List[PhotoItem] = []
        self._burst_groups: List[BurstGroup] = []
        self._burst_map: Dict[str, List[PhotoItem]] = {}

        self._import_worker: Optional[FolderImportWorker] = None
        self._cull_worker: Optional[AICullWorker] = None
        self._export_worker: Optional[ExportWorker] = None
        self._pending_auto_start: Optional[bool] = None

        self._build_ui()
        self._bind_shortcuts()
        self._update_status_bar()

        if initial_folder is not None and initial_folder.is_dir():
            self.load_folder(initial_folder)

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top Toolbar (Clean 2-row layout so no buttons clip on standard laptop/desktop widths)
        toolbar = QFrame(central)
        toolbar.setObjectName("topToolbar")
        tb_root = QVBoxLayout(toolbar)
        tb_root.setContentsMargins(10, 7, 10, 7)
        tb_root.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(8)

        self._btn_ingest = QPushButton("Smart Ingest")
        self._btn_open = QPushButton("Open Folder")
        self._btn_run_ai = QPushButton("▶ Auto Duyệt Ảnh")
        self._btn_run_ai.setProperty("accent", True)
        self._btn_run_ai.setEnabled(False)
        self._btn_run_ai.setToolTip("Click to automatically scan and evaluate every imported photo")

        self._chk_auto_cull = QCheckBox("Auto on open")
        self._chk_auto_cull.setChecked(False)
        self._chk_auto_cull.setToolTip("Automatically start AI culling immediately after folder import finishes")

        self._btn_ingest.clicked.connect(self._open_ingest_dialog)
        self._btn_open.clicked.connect(self._choose_folder)
        self._btn_run_ai.clicked.connect(self._toggle_ai_cull)

        row1.addWidget(self._btn_ingest)
        row1.addWidget(self._btn_open)
        row1.addWidget(self._btn_run_ai)
        row1.addWidget(self._chk_auto_cull)
        row1.addStretch(1)

        # Compare Mode toggle + 2x/4x selector + Save Picks + Export
        self._btn_compare = QPushButton("Compare (C)")
        self._btn_compare.setCheckable(True)
        self._btn_compare.clicked.connect(self._on_compare_toggled)

        self._compare_layout_combo = QComboBox()
        self._compare_layout_combo.addItems(["2x", "4x"])
        self._compare_layout_combo.setFixedWidth(56)
        self._compare_layout_combo.currentTextChanged.connect(self._on_compare_slots_changed)

        self._btn_save_picks = QPushButton("Save Picks to Folder")
        self._btn_save_picks.setEnabled(False)
        self._btn_save_picks.clicked.connect(self._open_save_selected_dialog)

        self._btn_export = QPushButton("Export XMP & List")
        self._btn_export.setEnabled(False)
        self._btn_export.clicked.connect(self._on_export_clicked)

        for btn in (
            self._btn_ingest,
            self._btn_open,
            self._btn_run_ai,
            self._btn_compare,
            self._btn_save_picks,
            self._btn_export,
        ):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)

        row1.addWidget(self._btn_compare)
        row1.addWidget(self._compare_layout_combo)
        row1.addWidget(self._make_vsep())
        row1.addWidget(self._btn_save_picks)
        row1.addWidget(self._btn_export)
        tb_root.addLayout(row1)

        # Row 2: Live Progress Bar + Burst/Blur Sliders + Criteria Button
        row2 = QHBoxLayout()
        row2.setSpacing(12)

        prog_box = QVBoxLayout()
        prog_box.setContentsMargins(0, 0, 0, 0)
        prog_box.setSpacing(2)
        self._progress_bar = QProgressBar()
        self._progress_bar.setMinimumWidth(260)
        self._progress_bar.setFixedHeight(9)
        self._progress_bar.setTextVisible(False)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_lbl = QLabel("Idle — Open a folder to import photos")
        self._progress_lbl.setStyleSheet("color: #A1A1AA; font-size: 11px;")
        prog_box.addWidget(self._progress_lbl)
        prog_box.addWidget(self._progress_bar)
        row2.addLayout(prog_box, 1)

        row2.addWidget(self._make_vsep())

        # Burst Window Slider (0.2s - 5.0s, default 1.5s)
        burst_box = QVBoxLayout()
        burst_box.setContentsMargins(0, 0, 0, 0)
        burst_box.setSpacing(1)
        self._burst_lbl = QLabel(f"Burst Window: {self._settings.burst_window_sec:.1f}s")
        self._burst_lbl.setStyleSheet("color: #D4D4D8; font-size: 11px; font-weight: 600;")
        self._burst_slider = QSlider(Qt.Orientation.Horizontal)
        self._burst_slider.setRange(2, 50)
        self._burst_slider.setValue(int(round(self._settings.burst_window_sec * 10)))
        self._burst_slider.setFixedWidth(135)
        self._burst_slider.valueChanged.connect(self._on_burst_slider_changed)
        burst_box.addWidget(self._burst_lbl)
        burst_box.addWidget(self._burst_slider)
        row2.addLayout(burst_box)

        # Blur Sensitivity Slider (0.5x - 2.0x, default 1.0x)
        blur_box = QVBoxLayout()
        blur_box.setContentsMargins(0, 0, 0, 0)
        blur_box.setSpacing(1)
        self._blur_lbl = QLabel(f"Blur Sensitivity: {self._settings.blur_sensitivity:.1f}x")
        self._blur_lbl.setStyleSheet("color: #D4D4D8; font-size: 11px; font-weight: 600;")
        self._blur_slider = QSlider(Qt.Orientation.Horizontal)
        self._blur_slider.setRange(5, 20)
        self._blur_slider.setValue(int(round(self._settings.blur_sensitivity * 10)))
        self._blur_slider.setFixedWidth(135)
        self._blur_slider.valueChanged.connect(self._on_blur_slider_changed)
        blur_box.addWidget(self._blur_lbl)
        blur_box.addWidget(self._blur_slider)
        row2.addLayout(blur_box)

        self._btn_criteria = QPushButton("⚙ Tiêu Chí Lọc")
        self._btn_criteria.setToolTip("Cấu hình chi tiết ngưỡng điểm, EAR nhắm mắt, cháy sáng, blur & preset lọc ảnh")
        self._btn_criteria.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_criteria.clicked.connect(self._open_criteria_dialog)
        row2.addWidget(self._btn_criteria)

        tb_root.addLayout(row2)
        root.addWidget(toolbar)

        # Live Progress & Completion Notification Banner
        self._notice_banner = QFrame(central)
        self._notice_banner.setObjectName("noticeBanner")
        self._notice_banner.setVisible(False)
        bn_layout = QHBoxLayout(self._notice_banner)
        bn_layout.setContentsMargins(12, 6, 12, 6)
        bn_layout.setSpacing(10)

        self._notice_lbl = QLabel("")
        self._notice_lbl.setStyleSheet("font-size: 12px; font-weight: 600;")
        self._notice_action_btn = QPushButton("Save Picks to Folder")
        self._notice_action_btn.setVisible(False)
        self._notice_action_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._notice_action_btn.clicked.connect(self._open_save_selected_dialog)
        self._notice_close_btn = QPushButton("✕")
        self._notice_close_btn.setFixedSize(28, 26)
        self._notice_close_btn.setStyleSheet(
            "QPushButton { padding: 0px; font-weight: 700; font-size: 12px; }"
        )
        self._notice_close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._notice_close_btn.clicked.connect(lambda: self._notice_banner.setVisible(False))

        bn_layout.addWidget(self._notice_lbl, 1)
        bn_layout.addWidget(self._notice_action_btn)
        bn_layout.addWidget(self._notice_close_btn)
        root.addWidget(self._notice_banner)

        # Split Pane: Cull List (Left/Center) + High-Res Preview / Compare View (Right)
        splitter = QSplitter(Qt.Orientation.Horizontal, central)
        splitter.setHandleWidth(2)

        self._cull_panel = CullListPanel(splitter)
        self._preview_panel = PreviewPanel(self._loader, splitter)

        splitter.addWidget(self._cull_panel)
        splitter.addWidget(self._preview_panel)
        splitter.setSizes([740, 720])
        splitter.setStretchFactor(0, 5)
        splitter.setStretchFactor(1, 5)

        root.addWidget(splitter, 1)

        # Wire signals
        self._cull_panel.photo_selected.connect(self._on_photo_selected)
        self._preview_panel.status_requested.connect(self._apply_manual_status)
        self._preview_panel.compare_photo_focused.connect(self._on_compare_photo_focused)
        self._preview_panel.compare_mode_changed.connect(self._on_preview_compare_state)

        # Status Bar
        status_bar = QStatusBar(self)
        self.setStatusBar(status_bar)
        self._status_left = QLabel("")
        self._status_right = QLabel(
            "Shortcuts: ↑/↓ Navigate  ·  P / 5 Top Pick  ·  U / 3 Review  ·  X / 0 Reject  ·  Z 100% Loupe  ·  C Compare"
        )
        self._status_right.setStyleSheet("color: #A1A1AA; font-size: 11px;")
        status_bar.addWidget(self._status_left, 1)
        status_bar.addPermanentWidget(self._status_right)

    def _show_banner(self, text: str, kind: str = "info", show_save_btn: bool = False) -> None:
        palettes = {
            "info": ("#1E293B", "#3B82F6", "#E2E8F0"),
            "success": ("#14532D", "#22C55E", "#DCFCE7"),
            "warning": ("#422006", "#EAB308", "#FEF08A"),
        }
        bg, border, fg = palettes.get(kind, palettes["info"])
        self._notice_banner.setStyleSheet(
            f"#noticeBanner {{ background: {bg}; border-bottom: 1px solid {border}; }}"
        )
        self._notice_lbl.setStyleSheet(f"color: {fg}; font-size: 12px; font-weight: 600;")
        self._notice_lbl.setText(text)
        self._notice_action_btn.setVisible(show_save_btn)
        self._notice_banner.setVisible(True)

    @staticmethod
    def _make_vsep() -> QFrame:
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.VLine)
        sep.setFixedHeight(26)
        sep.setStyleSheet("color: #3F3F46;")
        return sep

    def _bind_shortcuts(self) -> None:
        shortcuts = [
            ("Up", self._shortcut_prev),
            ("Down", self._shortcut_next),
            ("P", lambda: self._shortcut_mark(CullStatus.TOP_PICK)),
            ("5", lambda: self._shortcut_mark(CullStatus.TOP_PICK)),
            ("U", lambda: self._shortcut_mark(CullStatus.REVIEW)),
            ("3", lambda: self._shortcut_mark(CullStatus.REVIEW)),
            ("X", lambda: self._shortcut_mark(CullStatus.REJECT)),
            ("0", lambda: self._shortcut_mark(CullStatus.REJECT)),
            ("Z", self._shortcut_zoom),
            ("C", self._shortcut_compare),
        ]
        self._shortcuts: List[QShortcut] = []
        for seq, handler in shortcuts:
            sc = QShortcut(QKeySequence(seq), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(handler)
            self._shortcuts.append(sc)

    def _typing_in_text_field(self) -> bool:
        return self._cull_panel.has_search_focus()

    def _shortcut_prev(self) -> None:
        if not self._typing_in_text_field():
            self._cull_panel.select_previous()

    def _shortcut_next(self) -> None:
        if not self._typing_in_text_field():
            self._cull_panel.select_next()

    def _shortcut_mark(self, status: CullStatus) -> None:
        if self._typing_in_text_field():
            return
        photo = self._cull_panel.current_photo()
        if photo is not None:
            self._apply_manual_status(photo, status)

    def _shortcut_zoom(self) -> None:
        if not self._typing_in_text_field():
            self._preview_panel.toggle_loupe_zoom()

    def _shortcut_compare(self) -> None:
        if not self._typing_in_text_field():
            self._preview_panel.toggle_compare_mode()

    def _open_ingest_dialog(self) -> None:
        dlg = SmartIngestDialog(self)
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.should_auto_open():
            assert dlg.ingested_primary_dir is not None
            self.load_folder(dlg.ingested_primary_dir)

    def _choose_folder(self) -> None:
        start = str(self._current_folder) if self._current_folder else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "Open Photo Folder", start)
        if chosen:
            self.load_folder(Path(chosen))

    def load_folder(self, folder: Path, auto_start: Optional[bool] = None) -> None:
        if self._cull_worker is not None and self._cull_worker.isRunning():
            QMessageBox.information(
                self,
                "AI Cull Running",
                "Please wait for or stop the active AI Cull scan before opening another folder.",
            )
            return
        if self._import_worker is not None and self._import_worker.isRunning():
            return

        self._pending_auto_start = auto_start
        self._btn_open.setEnabled(False)
        self._btn_ingest.setEnabled(False)
        self._btn_run_ai.setEnabled(False)
        self._btn_save_picks.setEnabled(False)
        self._btn_export.setEnabled(False)
        self._progress_bar.setRange(0, 0)  # indeterminate until count known
        self._progress_lbl.setText(f"Đang quét thư mục {folder.name}...")
        self._show_banner(f"Đang import ảnh từ thư mục: {folder}", kind="info")

        self._import_worker = FolderImportWorker(folder, self)
        self._import_worker.progress.connect(self._on_import_progress)
        self._import_worker.finished_import.connect(self._on_import_finished)
        self._import_worker.failed.connect(self._on_import_failed)
        self._import_worker.start()

    def _on_import_progress(self, current: int, total: int, filename: str) -> None:
        self._progress_bar.setRange(0, max(1, total))
        self._progress_bar.setValue(current)
        pct = int(round((current / max(1, total)) * 100))
        self._progress_lbl.setText(f"Import {current:,}/{total:,} ({pct}%): {filename}")
        self._show_banner(
            f"Đang import ảnh [{current:,}/{total:,}] ({pct}%): {filename}",
            kind="info",
        )

    def _on_import_finished(self, folder: Path, items: List[PhotoItem]) -> None:
        self._current_folder = folder
        self._loader.clear_cache()
        self._burst_groups = []
        self._burst_map = {}
        self._photos = items

        self._cull_panel.set_photos(self._photos)
        self._btn_open.setEnabled(True)
        self._btn_ingest.setEnabled(True)
        self._btn_run_ai.setEnabled(len(self._photos) > 0)
        self._btn_save_picks.setEnabled(len(self._photos) > 0)
        self._btn_export.setEnabled(len(self._photos) > 0)

        should_auto = (
            self._chk_auto_cull.isChecked()
            if self._pending_auto_start is None
            else self._pending_auto_start
        )
        self._pending_auto_start = None

        if self._photos:
            self._progress_bar.setRange(0, len(self._photos))
            self._progress_bar.setValue(len(self._photos))
            self._progress_lbl.setText(
                f"Đã import {len(self._photos):,} ảnh — Nhấn 'Auto Duyệt Ảnh'"
            )
            self._show_banner(
                f"✓ Đã import xong {len(self._photos):,} ảnh từ '{folder.name}'. Nhấn nút 'Auto Duyệt Ảnh' để AI tự động đánh giá.",
                kind="info",
            )
        else:
            self._progress_bar.setRange(0, 100)
            self._progress_bar.setValue(0)
            self._progress_lbl.setText("Không tìm thấy file RAW/JPEG hợp lệ")
            self._show_banner("Không tìm thấy file RAW/JPEG trong thư mục đã chọn.", kind="warning")

        self._update_status_bar()

        if self._photos and should_auto:
            QTimer.singleShot(0, self._toggle_ai_cull)

    def _on_import_failed(self, err: str) -> None:
        self._btn_open.setEnabled(True)
        self._btn_ingest.setEnabled(True)
        self._progress_bar.setRange(0, 100)
        self._progress_bar.setValue(0)
        self._progress_lbl.setText(f"Import lỗi: {err}")
        self._show_banner(f"Import thất bại: {err}", kind="warning")

    def _toggle_ai_cull(self) -> None:
        if self._cull_worker is not None and self._cull_worker.isRunning():
            self._cull_worker.cancel()
            self._btn_run_ai.setEnabled(False)
            self._progress_lbl.setText("Đang dừng Auto Duyệt Ảnh...")
            return

        if not self._photos:
            return

        self._btn_run_ai.setText("Dừng Duyệt")
        self._btn_open.setEnabled(False)
        self._btn_ingest.setEnabled(False)
        self._btn_save_picks.setEnabled(False)
        self._btn_export.setEnabled(False)
        self._progress_bar.setRange(0, len(self._photos))
        self._progress_bar.setValue(0)
        self._progress_lbl.setText(f"Đang bắt đầu duyệt 0/{len(self._photos):,} ảnh...")
        self._show_banner(
            f"Đang chạy Auto Duyệt Ảnh [0/{len(self._photos):,}]...",
            kind="info",
        )

        self._cull_worker = AICullWorker(
            photos=self._photos,
            loader=self._loader,
            scorer=self._scorer,
            clusterer=self._clusterer,
            settings=self._settings,
            parent=self,
        )
        self._cull_worker.photo_starting.connect(self._on_photo_starting)
        self._cull_worker.photo_scored.connect(self._on_photo_scored)
        self._cull_worker.progress.connect(self._on_cull_progress)
        self._cull_worker.finished_cull.connect(self._on_cull_finished)
        self._cull_worker.start()

    def _on_photo_starting(self, started: int, total: int, filename: str) -> None:
        self._show_banner(
            f"Đang xử lý ảnh [{started:,}/{total:,}]: {filename}",
            kind="info",
        )

    def _on_photo_scored(self, photo: PhotoItem) -> None:
        self._cull_panel.refresh_photo(photo)
        if self._cull_panel.current_photo() is photo:
            self._preview_panel.refresh_metadata()

    def _on_cull_progress(self, completed: int, total: int, rate: float, filename: str) -> None:
        self._progress_bar.setMaximum(max(1, total))
        self._progress_bar.setValue(completed)
        pct = int(round((completed / max(1, total)) * 100))
        self._progress_lbl.setText(
            f"[{completed:,}/{total:,} · {pct}%] {filename} ({rate:.1f} img/s)"
        )
        self._show_banner(
            f"Đang duyệt ảnh [{completed:,}/{total:,} · {pct}%] — Vừa xong: {filename} ({rate:.1f} ảnh/giây)",
            kind="info",
        )

    def _on_cull_finished(
        self,
        burst_groups: List[BurstGroup],
        burst_map: Dict[str, List[PhotoItem]],
        elapsed: float,
        cancelled: bool,
    ) -> None:
        self._burst_groups = burst_groups
        self._burst_map = burst_map

        self._btn_run_ai.setText("Auto Duyệt Ảnh")
        self._btn_run_ai.setEnabled(len(self._photos) > 0)
        self._btn_open.setEnabled(True)
        self._btn_ingest.setEnabled(True)
        self._btn_save_picks.setEnabled(len(self._photos) > 0)
        self._btn_export.setEnabled(len(self._photos) > 0)

        self._cull_panel.refresh_all()
        curr = self._cull_panel.current_photo()
        self._on_photo_selected(curr)

        top = sum(1 for p in self._photos if p.status == CullStatus.TOP_PICK)
        rev = sum(1 for p in self._photos if p.status == CullStatus.REVIEW)
        rej = sum(1 for p in self._photos if p.status == CullStatus.REJECT)

        if cancelled:
            self._progress_lbl.setText(f"Đã dừng sau {elapsed:.1f}s")
            self._show_banner(
                f"Đã dừng Auto Duyệt Ảnh ({elapsed:.1f}s) — ★5 Chọn: {top} · ★3 Xem lại: {rev} · ✕ Loại: {rej}",
                kind="warning",
                show_save_btn=top + rev > 0,
            )
        else:
            self._progress_lbl.setText(
                f"Hoàn tất {len(self._photos):,} ảnh ({elapsed:.1f}s) · ★5:{top} ★3:{rev} ✕:{rej}"
            )
            self._show_banner(
                f"✓ Hoàn tất Auto Duyệt {len(self._photos):,} ảnh trong {elapsed:.1f}s — "
                f"★5 Top Picks: {top} · ★3 Review: {rev} · ✕ Reject: {rej} · Nhóm Burst: {len(burst_groups)}",
                kind="success",
                show_save_btn=True,
            )
            from PySide6.QtWidgets import QApplication

            app_inst = QApplication.instance()
            if app_inst is not None and app_inst.platformName() != "offscreen":
                QMessageBox.information(
                    self,
                    "Hoàn Tất Auto Duyệt Ảnh",
                    f"ProCull AI đã tự động duyệt xong {len(self._photos):,} ảnh trong {elapsed:.1f} giây.\n\n"
                    f"• ★5 Top Picks (Đạt chuẩn): {top}\n"
                    f"• ★3 Review (Cần xem lại): {rev}\n"
                    f"• ✕ Auto Reject (Loại): {rej}\n"
                    f"• Nhóm Burst phát hiện: {len(burst_groups)}\n\n"
                    f"Bạn có thể nhấn 'Save Picks to Folder' để lưu riêng các ảnh đã chọn sang thư mục mới.",
                )

        self._update_status_bar()

    def _open_save_selected_dialog(self) -> None:
        if not self._photos:
            return
        dlg = SaveSelectedDialog(
            photos=self._photos,
            default_dir=self._current_folder,
            burst_groups=self._burst_groups,
            settings=self._settings,
            parent=self,
        )
        dlg.exec()

    def _open_criteria_dialog(self) -> None:
        dlg = CullCriteriaDialog(self._settings, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self._burst_slider.blockSignals(True)
            self._burst_slider.setValue(int(round(self._settings.burst_window_sec * 10)))
            self._burst_slider.blockSignals(False)
            self._burst_lbl.setText(f"Burst Window: {self._settings.burst_window_sec:.1f}s")

            self._blur_slider.blockSignals(True)
            self._blur_slider.setValue(int(round(self._settings.blur_sensitivity * 10)))
            self._blur_slider.blockSignals(False)
            self._blur_lbl.setText(f"Blur Sensitivity: {self._settings.blur_sensitivity:.1f}x")

            self._reevaluate_and_recluster_live()
            self._show_banner(
                f"✓ Đã cập nhật tiêu chí lọc: Top Pick ≥ {self._settings.top_pick_score_threshold:.0f} · "
                f"Blur {self._settings.blur_sensitivity:.1f}x · EAR < {self._settings.ear_closed_threshold:.2f} · "
                f"Clip > {self._settings.exposure_clip_threshold_pct:.0f}% · Burst {self._settings.burst_window_sec:.1f}s",
                kind="info",
            )

    def _on_burst_slider_changed(self, raw_val: int) -> None:
        self._settings.burst_window_sec = raw_val / 10.0
        self._burst_lbl.setText(f"Burst Window: {self._settings.burst_window_sec:.1f}s")
        self._recluster_live()

    def _on_blur_slider_changed(self, raw_val: int) -> None:
        self._settings.blur_sensitivity = raw_val / 10.0
        self._blur_lbl.setText(f"Blur Sensitivity: {self._settings.blur_sensitivity:.1f}x")
        self._reevaluate_and_recluster_live()

    def _recluster_live(self) -> None:
        if not self._photos or (self._cull_worker and self._cull_worker.isRunning()):
            return
        analyzed = [p for p in self._photos if p.analyzed]
        if not analyzed:
            return
        self._burst_groups, self._burst_map = self._clusterer.cluster_and_rank(
            self._photos, self._settings
        )
        self._cull_panel.refresh_all()
        self._on_photo_selected(self._cull_panel.current_photo())
        self._update_status_bar()

    def _reevaluate_and_recluster_live(self) -> None:
        if not self._photos or (self._cull_worker and self._cull_worker.isRunning()):
            return
        analyzed = [p for p in self._photos if p.analyzed]
        if not analyzed:
            return
        for photo in analyzed:
            self._scorer.reevaluate_photo_item(photo, self._settings)
        self._recluster_live()

    def _get_compare_candidates(self, photo: Optional[PhotoItem]) -> List[PhotoItem]:
        if photo is None:
            return []
        if photo.burst_id and photo.burst_id in self._burst_map:
            return list(self._burst_map[photo.burst_id])
        # Fallback for single frames: show active photo + nearest visible neighbors
        visible = self._cull_panel.visible_photos()
        if not visible:
            return [photo]
        try:
            idx = visible.index(photo)
        except ValueError:
            return [photo]
        slots = self._preview_panel.compare_slots
        start = max(0, min(idx, len(visible) - slots))
        return visible[start : start + slots]

    def _on_photo_selected(self, photo: Optional[PhotoItem]) -> None:
        candidates = self._get_compare_candidates(photo)
        self._preview_panel.set_photo(photo, burst_candidates=candidates)

    def _on_compare_photo_focused(self, photo: PhotoItem) -> None:
        self._cull_panel.select_photo(photo)

    def _apply_manual_status(self, photo: PhotoItem, status: CullStatus) -> None:
        photo.set_status(status, user_override=True)
        self._cull_panel.refresh_photo(photo)
        self._preview_panel.refresh_metadata()
        self._update_status_bar()

    def _on_compare_toggled(self, checked: bool) -> None:
        self._preview_panel.set_compare_mode(checked)

    def _on_compare_slots_changed(self, text: str) -> None:
        slots = 4 if text == "4x" else 2
        self._preview_panel.set_compare_slots(slots)

    def _on_preview_compare_state(self, is_compare: bool, slots: int) -> None:
        self._btn_compare.blockSignals(True)
        self._btn_compare.setChecked(is_compare)
        self._btn_compare.blockSignals(False)

        target_txt = "4x" if slots == 4 else "2x"
        self._compare_layout_combo.blockSignals(True)
        self._compare_layout_combo.setCurrentText(target_txt)
        self._compare_layout_combo.blockSignals(False)

    def _on_export_clicked(self) -> None:
        if not self._photos or self._current_folder is None:
            return
        if self._export_worker is not None and self._export_worker.isRunning():
            return

        self._btn_export.setEnabled(False)
        self._progress_bar.setRange(0, len(self._photos))
        self._progress_bar.setValue(0)
        self._progress_lbl.setText("Writing non-destructive .xmp sidecars & reports...")

        self._export_worker = ExportWorker(
            photos=self._photos,
            report_dir=self._current_folder,
            burst_groups=self._burst_groups,
            settings=self._settings,
            parent=self,
        )
        self._export_worker.progress.connect(self._on_export_progress)
        self._export_worker.finished_export.connect(self._on_export_finished)
        self._export_worker.failed.connect(self._on_export_failed)
        self._export_worker.start()

    def _on_export_progress(self, current: int, total: int, msg: str) -> None:
        self._progress_bar.setMaximum(max(1, total))
        self._progress_bar.setValue(current)
        self._progress_lbl.setText(msg)

    def _on_export_finished(self, summary: ExportSummary) -> None:
        self._btn_export.setEnabled(True)
        self._progress_lbl.setText(
            f"Exported {summary.xmp_written + summary.xmp_updated} XMP sidecars + CSV/JSON/HTML"
        )
        QMessageBox.information(
            self,
            "Export Complete",
            f"Non-destructive export finished (original RAW files untouched).\n\n"
            f"New .xmp sidecars written: {summary.xmp_written}\n"
            f"Existing .xmp sidecars updated: {summary.xmp_updated}\n"
            f"XMP errors: {len(summary.xmp_failed)}\n\n"
            f"CSV Cull List: {summary.csv_path}\n"
            f"JSON Cull List: {summary.json_path}\n"
            f"Mobile Review HTML: {summary.html_path}",
        )

    def _on_export_failed(self, err: str) -> None:
        self._btn_export.setEnabled(True)
        self._progress_lbl.setText(f"Export failed: {err}")
        QMessageBox.critical(self, "Export Error", err)

    def _update_status_bar(self) -> None:
        backend = (
            "MediaPipe FaceMesh"
            if self._scorer.detector_backend == "mediapipe"
            else "OpenCV Haar Fallback"
        )
        folder_txt = str(self._current_folder) if self._current_folder else "No folder loaded"
        top = sum(1 for p in self._photos if p.status == CullStatus.TOP_PICK)
        rev = sum(1 for p in self._photos if p.status == CullStatus.REVIEW)
        rej = sum(1 for p in self._photos if p.status == CullStatus.REJECT)
        self._status_left.setText(
            f"Folder: {folder_txt}   |   Total: {len(self._photos)} "
            f"(★5: {top} · ★3: {rev} · ✕: {rej} · Bursts: {len(self._burst_groups)})   |   "
            f"Face Engine: {backend}"
        )

    def closeEvent(self, event) -> None:
        if self._import_worker is not None and self._import_worker.isRunning():
            self._import_worker.cancel()
            self._import_worker.wait(5000)
        if self._cull_worker is not None and self._cull_worker.isRunning():
            self._cull_worker.cancel()
            self._cull_worker.wait(5000)
        if self._export_worker is not None and self._export_worker.isRunning():
            self._export_worker.wait(5000)
        super().closeEvent(event)
