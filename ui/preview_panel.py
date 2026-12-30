"""High-resolution preview panel with 100% Eye-Loupe zoom, EXIF/AI breakdown, and 2x/4x synchronized Compare View."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from PySide6.QtCore import (
    QObject,
    QPoint,
    QPointF,
    QRectF,
    QRunnable,
    Qt,
    QThreadPool,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QImage,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from core.models import CullStatus, PhotoItem
from core.raw_loader import RawLoader

logger = logging.getLogger(__name__)


def _rgb_array_to_qimage(rgb: np.ndarray) -> QImage:
    """Convert contiguous uint8 RGB numpy array into a deep-copied QImage."""
    contig = np.ascontiguousarray(rgb, dtype=np.uint8)
    h, w, ch = contig.shape
    bytes_per_line = ch * w
    return QImage(contig.data, w, h, bytes_per_line, QImage.Format.Format_RGB888).copy()


class _PreviewLoadSignals(QObject):
    loaded = Signal(str, int, object, str)  # path_str, request_id, Optional[QImage], error_msg


class _PreviewLoadTask(QRunnable):
    """Loads full-resolution preview on a worker thread so UI stays 60fps."""

    def __init__(
        self,
        loader: RawLoader,
        photo_path_str: str,
        request_id: int,
        max_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self._loader = loader
        self._path_str = photo_path_str
        self._request_id = request_id
        self._max_dim = max_dim
        self.signals = _PreviewLoadSignals()

    def run(self) -> None:
        from pathlib import Path

        try:
            rgb = self._loader.load_full_preview(Path(self._path_str), max_dim=self._max_dim)
            qimg = _rgb_array_to_qimage(rgb)
            self.signals.loaded.emit(self._path_str, self._request_id, qimg, "")
        except Exception as exc:
            self.signals.loaded.emit(self._path_str, self._request_id, None, str(exc))


class ZoomableImageCanvas(QWidget):
    """
    Interactive photo viewport supporting:
    - Smooth fit-to-window scaling
    - Click or 'Z' toggle for 100% Loupe Zoom (auto-centered on detected face/eyes!)
    - Click-and-drag panning while zoomed + mouse-wheel zoom refinement
    - Optional face/eye AI bounding box overlay
    - Multi-pane synchronized zoom & pan for Compare View
    """

    view_state_changed = Signal(bool, float, float, float)  # is_zoomed, zoom_factor, norm_cx, norm_cy
    clicked_canvas = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._pixmap: Optional[QPixmap] = None
        self._placeholder_text: str = "Select a photo to preview"
        self._focus_point: Optional[Tuple[float, float]] = None
        self._face_boxes: List[Tuple[float, float, float, float]] = []
        self._eye_boxes: List[Tuple[float, float, float, float]] = []
        self._show_overlays: bool = False

        self._is_zoomed: bool = False
        self._zoom_factor: float = 1.0  # 1.0 = 100% native preview pixels
        self._norm_cx: float = 0.5
        self._norm_cy: float = 0.5

        self._dragging: bool = False
        self._moved_during_drag: bool = False
        self._drag_start_pos: QPoint = QPoint()
        self._drag_start_center: Tuple[float, float] = (0.5, 0.5)
        self._sync_guard: bool = False

        self.setMinimumSize(180, 140)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    @property
    def is_zoomed(self) -> bool:
        return self._is_zoomed

    def set_show_overlays(self, enabled: bool) -> None:
        self._show_overlays = enabled
        self.update()

    def set_loading(self, message: str = "Loading preview...") -> None:
        self._placeholder_text = message
        self.update()

    def clear_image(self, message: str = "Select a photo to preview") -> None:
        self._pixmap = None
        self._focus_point = None
        self._face_boxes = []
        self._eye_boxes = []
        self._placeholder_text = message
        self._is_zoomed = False
        self.update()

    def set_image(
        self,
        qimage: QImage,
        focus_point: Optional[Tuple[float, float]] = None,
        face_boxes: Optional[List[Tuple[float, float, float, float]]] = None,
        eye_boxes: Optional[List[Tuple[float, float, float, float]]] = None,
        preserve_zoom: bool = False,
    ) -> None:
        self._pixmap = QPixmap.fromImage(qimage)
        self._focus_point = focus_point
        self._face_boxes = list(face_boxes or [])
        self._eye_boxes = list(eye_boxes or [])
        if not preserve_zoom:
            self._is_zoomed = False
            self._zoom_factor = 1.0
            if focus_point is not None:
                self._norm_cx, self._norm_cy = focus_point
            else:
                self._norm_cx, self._norm_cy = 0.5, 0.5
        self.setCursor(
            Qt.CursorShape.OpenHandCursor if self._is_zoomed else Qt.CursorShape.PointingHandCursor
        )
        self.update()

    def toggle_loupe_zoom(self, click_norm: Optional[Tuple[float, float]] = None) -> None:
        """Toggle between Fit View and 100% Loupe Zoom (preferring detected eye focus point)."""
        if self._pixmap is None or self._pixmap.isNull():
            return

        if self._is_zoomed:
            self._is_zoomed = False
            self._zoom_factor = 1.0
            self.setCursor(Qt.CursorShape.PointingHandCursor)
        else:
            self._is_zoomed = True
            self._zoom_factor = 1.0
            if self._focus_point is not None:
                self._norm_cx, self._norm_cy = self._focus_point
            elif click_norm is not None:
                self._norm_cx, self._norm_cy = click_norm
            else:
                self._norm_cx, self._norm_cy = 0.5, 0.5
            self._clamp_center()
            self.setCursor(Qt.CursorShape.OpenHandCursor)

        self.update()
        self._emit_view_state()

    def set_loupe_zoom(self, zoomed: bool, zoom_factor: float = 1.0) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        self._is_zoomed = zoomed
        self._zoom_factor = max(0.5, min(4.0, zoom_factor))
        if zoomed and self._focus_point is not None:
            self._norm_cx, self._norm_cy = self._focus_point
        self._clamp_center()
        self.setCursor(
            Qt.CursorShape.OpenHandCursor if self._is_zoomed else Qt.CursorShape.PointingHandCursor
        )
        self.update()
        self._emit_view_state()

    def apply_sync_view(
        self,
        is_zoomed: bool,
        zoom_factor: float,
        norm_cx: float,
        norm_cy: float,
    ) -> None:
        """Synchronize zoom and pan state from a sibling Compare View pane."""
        self._sync_guard = True
        try:
            self._is_zoomed = is_zoomed
            self._zoom_factor = max(0.5, min(4.0, zoom_factor))
            self._norm_cx = max(0.0, min(1.0, norm_cx))
            self._norm_cy = max(0.0, min(1.0, norm_cy))
            self.setCursor(
                Qt.CursorShape.OpenHandCursor
                if self._is_zoomed
                else Qt.CursorShape.PointingHandCursor
            )
            self.update()
        finally:
            self._sync_guard = False

    def _emit_view_state(self) -> None:
        if not self._sync_guard:
            self.view_state_changed.emit(
                self._is_zoomed,
                self._zoom_factor,
                self._norm_cx,
                self._norm_cy,
            )

    def _fit_rect(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF()
        pw, ph = float(self._pixmap.width()), float(self._pixmap.height())
        vw, vh = float(self.width()), float(self.height())
        if pw <= 0 or ph <= 0 or vw <= 0 or vh <= 0:
            return QRectF()
        scale = min(vw / pw, vh / ph)
        dw, dh = pw * scale, ph * scale
        return QRectF((vw - dw) / 2.0, (vh - dh) / 2.0, dw, dh)

    def _effective_zoom_scale(self) -> float:
        """Scale multiplier in zoom mode (ensures 100% loupe is meaningfully zoomed even on smaller previews)."""
        if self._pixmap is None or self._pixmap.isNull():
            return 1.0
        fit = self._fit_rect()
        fit_scale = fit.width() / float(self._pixmap.width()) if self._pixmap.width() > 0 else 1.0
        base_100 = max(1.0, fit_scale * 2.2)
        return base_100 * self._zoom_factor

    def _clamp_center(self) -> None:
        self._norm_cx = max(0.0, min(1.0, self._norm_cx))
        self._norm_cy = max(0.0, min(1.0, self._norm_cy))

    def _target_image_rect(self) -> QRectF:
        if self._pixmap is None or self._pixmap.isNull():
            return QRectF()
        if not self._is_zoomed:
            return self._fit_rect()

        scale = self._effective_zoom_scale()
        dw = self._pixmap.width() * scale
        dh = self._pixmap.height() * scale
        vw, vh = float(self.width()), float(self.height())

        # Position image so (_norm_cx, _norm_cy) sits at viewport center
        left = vw / 2.0 - self._norm_cx * dw
        top = vh / 2.0 - self._norm_cy * dh

        # Keep image nicely bounded if larger than viewport
        if dw > vw:
            left = min(0.0, max(vw - dw, left))
        else:
            left = (vw - dw) / 2.0
        if dh > vh:
            top = min(0.0, max(vh - dh, top))
        else:
            top = (vh - dh) / 2.0

        return QRectF(left, top, dw, dh)

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#121215"))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#71717A"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._placeholder_text)
            return

        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        target = self._target_image_rect()
        source = QRectF(0, 0, self._pixmap.width(), self._pixmap.height())
        painter.drawPixmap(target, self._pixmap, source)

        # Draw optional Face / Eye AI inspection overlays
        if self._show_overlays and (self._face_boxes or self._eye_boxes):
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            face_pen = QPen(QColor("#38BDF8"), 1.5, Qt.PenStyle.DashLine)
            painter.setPen(face_pen)
            for fx, fy, fw, fh in self._face_boxes:
                r = QRectF(
                    target.left() + fx * target.width(),
                    target.top() + fy * target.height(),
                    fw * target.width(),
                    fh * target.height(),
                )
                painter.drawRect(r)

            eye_pen = QPen(QColor("#22C55E"), 2.0)
            painter.setPen(eye_pen)
            for ex, ey, ew, eh in self._eye_boxes:
                r = QRectF(
                    target.left() + ex * target.width(),
                    target.top() + ey * target.height(),
                    ew * target.width(),
                    eh * target.height(),
                )
                painter.drawRect(r)

        # Subtle loupe badge in top-right corner when zoomed
        if self._is_zoomed:
            badge_text = (
                f"100% EYE LOUPE ({int(round(self._zoom_factor * 100))}%)"
                if self._focus_point is not None
                else f"100% LOUPE ({int(round(self._zoom_factor * 100))}%)"
            )
            font = QFont()
            font.setPointSize(8)
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()
            bw = fm.horizontalAdvance(badge_text) + 16
            bh = 22
            brect = QRectF(self.width() - bw - 10, 10, bw, bh)
            painter.fillRect(brect, QColor(24, 24, 27, 210))
            painter.setPen(QColor("#22C55E"))
            painter.drawRect(brect)
            painter.setPen(QColor("#F4F4F5"))
            painter.drawText(brect, Qt.AlignmentFlag.AlignCenter, badge_text)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked_canvas.emit()
            self._dragging = True
            self._moved_during_drag = False
            self._drag_start_pos = event.position().toPoint()
            self._drag_start_center = (self._norm_cx, self._norm_cy)
            if self._is_zoomed:
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging and self._is_zoomed and self._pixmap is not None:
            delta = event.position().toPoint() - self._drag_start_pos
            if delta.manhattanLength() > 4:
                self._moved_during_drag = True
            scale = self._effective_zoom_scale()
            dw = max(1.0, self._pixmap.width() * scale)
            dh = max(1.0, self._pixmap.height() * scale)
            self._norm_cx = self._drag_start_center[0] - (delta.x() / dw)
            self._norm_cy = self._drag_start_center[1] - (delta.y() / dh)
            self._clamp_center()
            self.update()
            self._emit_view_state()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            if self._is_zoomed:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            if not self._moved_during_drag and self._pixmap is not None:
                # Single click toggles 100% Loupe Zoom
                click_norm: Optional[Tuple[float, float]] = None
                if not self._is_zoomed:
                    fit = self._fit_rect()
                    pos = event.position()
                    if fit.width() > 0 and fit.height() > 0 and fit.contains(pos):
                        click_norm = (
                            (pos.x() - fit.left()) / fit.width(),
                            (pos.y() - fit.top()) / fit.height(),
                        )
                self.toggle_loupe_zoom(click_norm=click_norm)
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        if not self._is_zoomed and delta > 0:
            self._is_zoomed = True
            self._zoom_factor = 1.0
            if self._focus_point is not None:
                self._norm_cx, self._norm_cy = self._focus_point
            self.setCursor(Qt.CursorShape.OpenHandCursor)
        elif self._is_zoomed:
            factor_step = 1.15 if delta > 0 else (1.0 / 1.15)
            new_factor = self._zoom_factor * factor_step
            if new_factor < 0.65:
                self._is_zoomed = False
                self._zoom_factor = 1.0
                self.setCursor(Qt.CursorShape.PointingHandCursor)
            else:
                self._zoom_factor = min(3.5, new_factor)
        self.update()
        self._emit_view_state()


class _MetricBarRow(QWidget):
    """Compact labeled progress bar for the AI metric breakdown panel."""

    def __init__(self, title: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self._label = QLabel(title)
        self._label.setFixedWidth(112)
        self._label.setStyleSheet("color: #A1A1AA; font-size: 11px;")

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(8)

        self._value = QLabel("—")
        self._value.setFixedWidth(74)
        self._value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._value.setStyleSheet("color: #F4F4F5; font-size: 11px; font-weight: 600;")

        layout.addWidget(self._label)
        layout.addWidget(self._bar, 1)
        layout.addWidget(self._value)

    def set_metric(self, score: Optional[float], text: Optional[str] = None) -> None:
        if score is None:
            self._bar.setValue(0)
            self._value.setText(text or "N/A")
            self._bar.setStyleSheet(
                "QProgressBar { background: #18181B; border-radius: 4px; }"
                "QProgressBar::chunk { background: #52525B; border-radius: 4px; }"
            )
            return

        clamped = int(round(max(0.0, min(100.0, score))))
        self._bar.setValue(clamped)
        self._value.setText(text if text is not None else f"{score:.1f}")
        color = "#22C55E" if clamped >= 75 else ("#EAB308" if clamped >= 45 else "#EF4444")
        self._bar.setStyleSheet(
            "QProgressBar { background: #18181B; border-radius: 4px; }"
            f"QProgressBar::chunk {{ background: {color}; border-radius: 4px; }}"
        )


class CompareCardWidget(QFrame):
    """Single slot inside the 2x/4x Side-by-Side Compare View."""

    status_clicked = Signal(object, object)  # PhotoItem, CullStatus
    card_focused = Signal(object)  # PhotoItem

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("compareCard")
        self._photo: Optional[PhotoItem] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(5)

        # Header
        header = QHBoxLayout()
        header.setSpacing(6)
        self._title_lbl = QLabel("Empty Slot")
        self._title_lbl.setStyleSheet("color: #F4F4F5; font-weight: 600; font-size: 11px;")
        self._score_lbl = QLabel("—")
        self._score_lbl.setStyleSheet("color: #A1A1AA; font-weight: 700; font-size: 11px;")
        self._status_lbl = QLabel("")
        self._status_lbl.setStyleSheet("font-weight: 700; font-size: 10px; padding: 2px 7px; border-radius: 8px;")
        header.addWidget(self._title_lbl, 1)
        header.addWidget(self._score_lbl)
        header.addWidget(self._status_lbl)
        layout.addLayout(header)

        # Syncable Image Canvas
        self.canvas = ZoomableImageCanvas(self)
        self.canvas.clicked_canvas.connect(self._on_canvas_clicked)
        layout.addWidget(self.canvas, 1)

        # Footer metrics + quick cull buttons
        footer = QHBoxLayout()
        footer.setSpacing(4)
        self._meta_lbl = QLabel("")
        self._meta_lbl.setStyleSheet("color: #A1A1AA; font-size: 10px;")
        footer.addWidget(self._meta_lbl, 1)

        self._btn_pick = QPushButton("★5")
        self._btn_review = QPushButton("★3")
        self._btn_reject = QPushButton("✕")
        for btn, color in (
            (self._btn_pick, "#22C55E"),
            (self._btn_review, "#EAB308"),
            (self._btn_reject, "#EF4444"),
        ):
            btn.setFixedHeight(22)
            btn.setFixedWidth(34)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                f"QPushButton {{ background: #18181B; color: {color}; border: 1px solid #3F3F46; "
                "border-radius: 4px; font-weight: 700; font-size: 10px; } "
                "QPushButton:hover { background: #3F3F46; }"
            )

        self._btn_pick.clicked.connect(lambda: self._emit_status(CullStatus.TOP_PICK))
        self._btn_review.clicked.connect(lambda: self._emit_status(CullStatus.REVIEW))
        self._btn_reject.clicked.connect(lambda: self._emit_status(CullStatus.REJECT))

        footer.addWidget(self._btn_pick)
        footer.addWidget(self._btn_review)
        footer.addWidget(self._btn_reject)
        layout.addLayout(footer)

    @property
    def photo(self) -> Optional[PhotoItem]:
        return self._photo

    def _on_canvas_clicked(self) -> None:
        if self._photo is not None:
            self.card_focused.emit(self._photo)

    def _emit_status(self, status: CullStatus) -> None:
        if self._photo is not None:
            self.status_clicked.emit(self._photo, status)

    def set_photo_metadata(self, photo: Optional[PhotoItem], highlighted: bool = False) -> None:
        self._photo = photo
        border_color = "#F4F4F5" if highlighted else "#3F3F46"
        self.setStyleSheet(
            f"#compareCard {{ background: #27272A; border: 1.5px solid {border_color}; border-radius: 6px; }}"
        )

        if photo is None:
            self._title_lbl.setText("—")
            self._score_lbl.setText("")
            self._status_lbl.setText("")
            self._meta_lbl.setText("")
            self.canvas.clear_image("No photo")
            return

        winner_prefix = "★ " if photo.is_burst_winner else ""
        self._title_lbl.setText(f"{winner_prefix}{photo.filename}")
        self._score_lbl.setText(f"AI {photo.ai_score:.0f}" if photo.analyzed else "Pending")
        self._status_lbl.setText(photo.status.display_name.upper())
        self._status_lbl.setStyleSheet(
            f"background: {photo.status.badge_bg_color}; color: {photo.status.badge_color}; "
            "font-weight: 700; font-size: 10px; padding: 2px 7px; border-radius: 8px;"
        )

        parts: List[str] = []
        if photo.metrics.eye_sharpness is not None:
            parts.append(f"Eye {photo.metrics.eye_sharpness:.0f}")
        parts.append(f"Sharp {photo.metrics.global_sharpness:.0f}")
        if photo.metrics.min_ear is not None:
            parts.append(f"EAR {photo.metrics.min_ear:.2f}")
        if photo.reason_tags:
            parts.append(" · ".join(photo.reason_tags[:2]))
        self._meta_lbl.setText("  |  ".join(parts))


class PreviewPanel(QWidget):
    """Right-hand panel providing Single High-Res Eye-Loupe View and 2x/4x Compare View."""

    status_requested = Signal(object, object)  # PhotoItem, CullStatus
    compare_photo_focused = Signal(object)  # PhotoItem
    compare_mode_changed = Signal(bool, int)  # is_compare, slots (2 or 4)

    def __init__(self, loader: RawLoader, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._loader = loader
        self._thread_pool = QThreadPool.globalInstance()
        self._request_counter = 0

        self._active_photo: Optional[PhotoItem] = None
        self._compare_photos: List[PhotoItem] = []
        self._compare_mode: bool = False
        self._compare_slots: int = 2
        self._compare_page: int = 0
        self._show_overlays: bool = False
        self._slot_request_ids: Dict[int, int] = {}

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        self._stack = QStackedWidget(self)
        root.addWidget(self._stack, 1)

        # Page 0: Single High-Res Viewer + EXIF & AI Inspector
        self._single_page = self._build_single_page()
        self._stack.addWidget(self._single_page)

        # Page 1: Side-by-Side Compare View (2x / 4x)
        self._compare_page_widget = self._build_compare_page()
        self._stack.addWidget(self._compare_page_widget)

    def _build_single_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        # Header strip
        header = QHBoxLayout()
        header.setSpacing(8)
        self._single_filename_lbl = QLabel("No photo selected")
        self._single_filename_lbl.setStyleSheet("color: #F4F4F5; font-size: 13px; font-weight: 700;")
        self._single_burst_lbl = QLabel("")
        self._single_burst_lbl.setStyleSheet("color: #A1A1AA; font-size: 11px;")

        self._btn_overlay = QPushButton("Face Overlay")
        self._btn_overlay.setCheckable(True)
        self._btn_overlay.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_overlay.toggled.connect(self._on_overlay_toggled)

        self._btn_loupe = QPushButton("100% Loupe (Z)")
        self._btn_loupe.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_loupe.clicked.connect(self.toggle_loupe_zoom)

        header.addWidget(self._single_filename_lbl)
        header.addWidget(self._single_burst_lbl)
        header.addStretch(1)
        header.addWidget(self._btn_overlay)
        header.addWidget(self._btn_loupe)
        layout.addLayout(header)

        # Main Zoomable Canvas
        self._single_canvas = ZoomableImageCanvas(page)
        layout.addWidget(self._single_canvas, 1)

        # Bottom EXIF & AI Breakdown Inspector Card
        inspector = QFrame(page)
        inspector.setObjectName("inspectorCard")
        inspector.setStyleSheet(
            "#inspectorCard { background: #27272A; border: 1px solid #3F3F46; border-radius: 8px; }"
        )
        insp_layout = QVBoxLayout(inspector)
        insp_layout.setContentsMargins(12, 10, 12, 10)
        insp_layout.setSpacing(8)

        # EXIF row
        self._exif_lbl = QLabel("EXIF: —")
        self._exif_lbl.setStyleSheet("color: #D4D4D8; font-size: 11px; font-weight: 500;")
        self._exif_lbl.setWordWrap(True)
        insp_layout.addWidget(self._exif_lbl)

        # AI Metric Bars (2-column grid)
        bars_grid = QGridLayout()
        bars_grid.setHorizontalSpacing(18)
        bars_grid.setVerticalSpacing(5)

        self._bar_overall = _MetricBarRow("AI Quality Score")
        self._bar_eye = _MetricBarRow("Eye Sharpness (2x)")
        self._bar_global = _MetricBarRow("Global Sharpness")
        self._bar_exposure = _MetricBarRow("Exposure Balance")

        bars_grid.addWidget(self._bar_overall, 0, 0)
        bars_grid.addWidget(self._bar_eye, 0, 1)
        bars_grid.addWidget(self._bar_global, 1, 0)
        bars_grid.addWidget(self._bar_exposure, 1, 1)
        insp_layout.addLayout(bars_grid)

        # Detail diagnostics & quick cull buttons
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(8)

        self._diag_lbl = QLabel("Tags: —")
        self._diag_lbl.setStyleSheet("color: #A1A1AA; font-size: 11px;")
        self._diag_lbl.setWordWrap(True)
        bottom_row.addWidget(self._diag_lbl, 1)

        self._btn_pick = self._make_action_btn("Top Pick (P/5)", "#14532D", "#22C55E")
        self._btn_review = self._make_action_btn("Review (U/3)", "#422006", "#EAB308")
        self._btn_reject = self._make_action_btn("Reject (X/0)", "#450A0A", "#EF4444")

        self._btn_pick.clicked.connect(lambda: self._emit_single_status(CullStatus.TOP_PICK))
        self._btn_review.clicked.connect(lambda: self._emit_single_status(CullStatus.REVIEW))
        self._btn_reject.clicked.connect(lambda: self._emit_single_status(CullStatus.REJECT))

        bottom_row.addWidget(self._btn_pick)
        bottom_row.addWidget(self._btn_review)
        bottom_row.addWidget(self._btn_reject)
        insp_layout.addLayout(bottom_row)

        layout.addWidget(inspector)
        return page

    def _build_compare_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        header = QHBoxLayout()
        header.setSpacing(6)

        self._compare_title_lbl = QLabel("Compare View — Synchronized Zoom & Pan")
        self._compare_title_lbl.setStyleSheet("color: #F4F4F5; font-size: 12px; font-weight: 700;")
        header.addWidget(self._compare_title_lbl)
        header.addStretch(1)

        self._btn_prev_page = QPushButton("◀")
        self._btn_prev_page.setFixedWidth(28)
        self._btn_prev_page.clicked.connect(lambda: self._step_compare_page(-1))
        self._btn_next_page = QPushButton("▶")
        self._btn_next_page.setFixedWidth(28)
        self._btn_next_page.clicked.connect(lambda: self._step_compare_page(1))

        self._btn_2x = QPushButton("2x")
        self._btn_2x.setCheckable(True)
        self._btn_2x.setChecked(True)
        self._btn_2x.clicked.connect(lambda: self.set_compare_slots(2))

        self._btn_4x = QPushButton("4x")
        self._btn_4x.setCheckable(True)
        self._btn_4x.clicked.connect(lambda: self.set_compare_slots(4))

        self._btn_sync_loupe = QPushButton("Sync 100% Loupe (Z)")
        self._btn_sync_loupe.clicked.connect(self.toggle_loupe_zoom)

        self._btn_exit_compare = QPushButton("Single View (C)")
        self._btn_exit_compare.clicked.connect(lambda: self.set_compare_mode(False))

        for btn in (
            self._btn_prev_page,
            self._btn_next_page,
            self._btn_2x,
            self._btn_4x,
            self._btn_sync_loupe,
            self._btn_exit_compare,
        ):
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            header.addWidget(btn)

        layout.addLayout(header)

        self._compare_grid = QGridLayout()
        self._compare_grid.setSpacing(8)
        self._compare_cards: List[CompareCardWidget] = []

        for idx in range(4):
            card = CompareCardWidget(page)
            card.status_clicked.connect(self.status_requested.emit)
            card.card_focused.connect(self.compare_photo_focused.emit)
            card.canvas.view_state_changed.connect(
                lambda z, f, cx, cy, src=idx: self._sync_compare_canvases(src, z, f, cx, cy)
            )
            self._compare_cards.append(card)

        self._compare_grid.addWidget(self._compare_cards[0], 0, 0)
        self._compare_grid.addWidget(self._compare_cards[1], 0, 1)
        self._compare_grid.addWidget(self._compare_cards[2], 1, 0)
        self._compare_grid.addWidget(self._compare_cards[3], 1, 1)

        layout.addLayout(self._compare_grid, 1)
        self._apply_compare_grid_visibility()
        return page

    @staticmethod
    def _make_action_btn(text: str, bg: str, fg: str) -> QPushButton:
        btn = QPushButton(text)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(
            f"QPushButton {{ background: {bg}; color: {fg}; border: 1px solid {fg}; "
            "border-radius: 5px; padding: 5px 10px; font-weight: 700; font-size: 11px; } "
            "QPushButton:hover { background: #3F3F46; }"
        )
        return btn

    def _emit_single_status(self, status: CullStatus) -> None:
        if self._active_photo is not None:
            self.status_requested.emit(self._active_photo, status)

    def _on_overlay_toggled(self, checked: bool) -> None:
        self._show_overlays = checked
        self._single_canvas.set_show_overlays(checked)
        for card in self._compare_cards:
            card.canvas.set_show_overlays(checked)

    @property
    def is_compare_mode(self) -> bool:
        return self._compare_mode

    @property
    def compare_slots(self) -> int:
        return self._compare_slots

    def set_compare_mode(self, enabled: bool) -> None:
        self._compare_mode = enabled
        self._stack.setCurrentIndex(1 if enabled else 0)
        self.compare_mode_changed.emit(self._compare_mode, self._compare_slots)
        if enabled:
            self._refresh_compare_view()
        elif self._active_photo is not None:
            self._load_single_photo(self._active_photo)

    def toggle_compare_mode(self) -> None:
        self.set_compare_mode(not self._compare_mode)

    def set_compare_slots(self, slots: int) -> None:
        self._compare_slots = 4 if slots >= 4 else 2
        self._btn_2x.setChecked(self._compare_slots == 2)
        self._btn_4x.setChecked(self._compare_slots == 4)
        self._compare_page = 0
        self._apply_compare_grid_visibility()
        self.compare_mode_changed.emit(self._compare_mode, self._compare_slots)
        if self._compare_mode:
            self._refresh_compare_view()

    def _apply_compare_grid_visibility(self) -> None:
        self._compare_cards[0].setVisible(True)
        self._compare_cards[1].setVisible(True)
        self._compare_cards[2].setVisible(self._compare_slots == 4)
        self._compare_cards[3].setVisible(self._compare_slots == 4)

    def _step_compare_page(self, delta: int) -> None:
        if not self._compare_photos:
            return
        max_page = max(0, (len(self._compare_photos) - 1) // self._compare_slots)
        new_page = max(0, min(max_page, self._compare_page + delta))
        if new_page != self._compare_page:
            self._compare_page = new_page
            self._refresh_compare_view()

    def toggle_loupe_zoom(self) -> None:
        if self._compare_mode:
            first = self._compare_cards[0].canvas
            first.toggle_loupe_zoom()
        else:
            self._single_canvas.toggle_loupe_zoom()

    def _sync_compare_canvases(
        self,
        source_idx: int,
        is_zoomed: bool,
        zoom_factor: float,
        norm_cx: float,
        norm_cy: float,
    ) -> None:
        for idx, card in enumerate(self._compare_cards[: self._compare_slots]):
            if idx != source_idx:
                card.canvas.apply_sync_view(is_zoomed, zoom_factor, norm_cx, norm_cy)

    def set_photo(
        self,
        photo: Optional[PhotoItem],
        burst_candidates: Optional[List[PhotoItem]] = None,
    ) -> None:
        self._active_photo = photo
        self._compare_photos = list(burst_candidates or ([photo] if photo else []))
        self._compare_page = 0

        # Ensure the active photo is visible on the initial compare page
        if photo is not None and self._compare_photos:
            try:
                pos = self._compare_photos.index(photo)
                self._compare_page = pos // self._compare_slots
            except ValueError:
                pass

        if photo is None:
            self._single_filename_lbl.setText("No photo selected")
            self._single_burst_lbl.setText("")
            self._exif_lbl.setText("EXIF: —")
            self._diag_lbl.setText("Tags: —")
            self._bar_overall.set_metric(None)
            self._bar_eye.set_metric(None)
            self._bar_global.set_metric(None)
            self._bar_exposure.set_metric(None)
            self._single_canvas.clear_image("Open a folder or run Smart Ingest to begin")
            for card in self._compare_cards:
                card.set_photo_metadata(None)
            return

        self.refresh_metadata()
        if self._compare_mode:
            self._refresh_compare_view()
        else:
            self._load_single_photo(photo)

    def refresh_metadata(self) -> None:
        """Update EXIF, AI score bars, badges, and compare card headers without reloading images."""
        photo = self._active_photo
        if photo is not None:
            self._update_single_inspector(photo)
        if self._compare_mode:
            start = self._compare_page * self._compare_slots
            slice_photos = self._compare_photos[start : start + self._compare_slots]
            for idx in range(self._compare_slots):
                item = slice_photos[idx] if idx < len(slice_photos) else None
                self._compare_cards[idx].set_photo_metadata(
                    item,
                    highlighted=(item is not None and item is self._active_photo),
                )

    def _update_single_inspector(self, photo: PhotoItem) -> None:
        status = photo.status
        self._single_filename_lbl.setText(photo.filename)
        if photo.burst_id:
            burst_count = len(self._compare_photos)
            win = " · Burst Winner" if photo.is_burst_winner else ""
            self._single_burst_lbl.setText(f"[{photo.burst_id} · {burst_count} shots{win}]")
        else:
            self._single_burst_lbl.setText("[Single Frame]")

        size_mb = photo.file_size / (1024.0 * 1024.0) if photo.file_size > 0 else 0.0
        dims = (
            f"{photo.exif.width}×{photo.exif.height}"
            if photo.exif.width > 0 and photo.exif.height > 0
            else "—"
        )
        cam = f"{photo.exif.camera_make} {photo.exif.camera_model}".strip()
        exif_parts = [
            photo.exif.format_timestamp(),
            photo.exif.summary_string(),
            dims,
            f"{size_mb:.1f} MB",
        ]
        if cam:
            exif_parts.append(cam)
        self._exif_lbl.setText("   |   ".join(p for p in exif_parts if p and p != "—"))

        if photo.analyzed:
            m = photo.metrics
            self._bar_overall.set_metric(photo.ai_score, f"{photo.ai_score:.1f} / 100")
            if m.eye_sharpness is not None:
                self._bar_eye.set_metric(m.eye_sharpness, f"{m.eye_sharpness:.1f}")
            else:
                self._bar_eye.set_metric(None, "No Face")
            self._bar_global.set_metric(m.global_sharpness, f"{m.global_sharpness:.1f}")
            self._bar_exposure.set_metric(
                m.exposure_score,
                f"{m.exposure_score:.0f} (H:{m.highlight_clip_pct:.0f}% S:{m.shadow_clip_pct:.0f}%)",
            )

            diag_parts = []
            if photo.evaluation_summary:
                diag_parts.append(photo.evaluation_summary)
            if m.face_count > 0:
                ear_txt = f"{m.min_ear:.3f}" if m.min_ear is not None else "—"
                eye_state = "CLOSED" if m.eyes_closed else "Open"
                diag_parts.append(f"Faces: {m.face_count} · Eyes: {eye_state} (EAR {ear_txt})")
            else:
                diag_parts.append("Scene: Non-Portrait (Global Focus Mode)")
            if photo.error_message:
                diag_parts.append(f"Error: {photo.error_message}")
            self._diag_lbl.setText("   |   ".join(diag_parts))
        else:
            self._bar_overall.set_metric(None, "Pending")
            self._bar_eye.set_metric(None, "Pending")
            self._bar_global.set_metric(None, "Pending")
            self._bar_exposure.set_metric(None, "Pending")
            self._diag_lbl.setText("Auto AI Cull is queued to evaluate sharpness, blink/EAR, exposure, and burst ranking...")

    def _load_single_photo(self, photo: PhotoItem) -> None:
        self._request_counter += 1
        req_id = self._request_counter
        self._slot_request_ids[-1] = req_id

        # Instant low-res thumbnail flash while full high-res preview decodes asynchronously
        if photo.thumbnail_bytes:
            qimg = QImage.fromData(photo.thumbnail_bytes, "JPG")
            if not qimg.isNull():
                self._single_canvas.set_image(
                    qimg,
                    focus_point=photo.metrics.face_focus_point,
                    face_boxes=photo.metrics.face_boxes,
                    eye_boxes=photo.metrics.eye_boxes,
                    preserve_zoom=False,
                )
        else:
            self._single_canvas.set_loading(f"Loading {photo.filename}...")

        task = _PreviewLoadTask(self._loader, str(photo.path), req_id, max_dim=None)
        task.signals.loaded.connect(
            lambda path_s, r_id, qimg, err, p=photo: self._on_single_loaded(p, r_id, qimg, err)
        )
        self._thread_pool.start(task)

    def _on_single_loaded(
        self,
        photo: PhotoItem,
        request_id: int,
        qimg: Optional[QImage],
        err: str,
    ) -> None:
        if self._slot_request_ids.get(-1) != request_id:
            return
        if qimg is None or qimg.isNull():
            self._single_canvas.clear_image(f"Preview unavailable: {err or 'Corrupted file'}")
            return
        self._single_canvas.set_image(
            qimg,
            focus_point=photo.metrics.face_focus_point,
            face_boxes=photo.metrics.face_boxes,
            eye_boxes=photo.metrics.eye_boxes,
            preserve_zoom=False,
        )

    def _refresh_compare_view(self) -> None:
        total = len(self._compare_photos)
        max_page = max(0, (total - 1) // self._compare_slots) if total > 0 else 0
        self._compare_page = min(self._compare_page, max_page)
        start = self._compare_page * self._compare_slots
        slice_photos = self._compare_photos[start : start + self._compare_slots]

        burst_label = (
            f"Burst {self._active_photo.burst_id}"
            if (self._active_photo and self._active_photo.burst_id)
            else "Side-by-Side Comparison"
        )
        page_txt = f"  (Page {self._compare_page + 1}/{max_page + 1})" if max_page > 0 else ""
        self._compare_title_lbl.setText(f"{burst_label} — {total} frames{page_txt}")
        self._btn_prev_page.setEnabled(self._compare_page > 0)
        self._btn_next_page.setEnabled(self._compare_page < max_page)

        for idx in range(self._compare_slots):
            card = self._compare_cards[idx]
            item = slice_photos[idx] if idx < len(slice_photos) else None
            card.set_photo_metadata(
                item,
                highlighted=(item is not None and item is self._active_photo),
            )
            if item is None:
                continue

            self._request_counter += 1
            req_id = self._request_counter
            self._slot_request_ids[idx] = req_id

            if item.thumbnail_bytes:
                thumb_img = QImage.fromData(item.thumbnail_bytes, "JPG")
                if not thumb_img.isNull():
                    card.canvas.set_image(
                        thumb_img,
                        focus_point=item.metrics.face_focus_point,
                        face_boxes=item.metrics.face_boxes,
                        eye_boxes=item.metrics.eye_boxes,
                        preserve_zoom=False,
                    )
            else:
                card.canvas.set_loading(f"Loading {item.filename}...")

            task = _PreviewLoadTask(self._loader, str(item.path), req_id, max_dim=2200)
            task.signals.loaded.connect(
                lambda _ps, r_id, qimg, err, slot=idx, p=item: self._on_compare_loaded(
                    slot, p, r_id, qimg, err
                )
            )
            self._thread_pool.start(task)

    def _on_compare_loaded(
        self,
        slot_idx: int,
        photo: PhotoItem,
        request_id: int,
        qimg: Optional[QImage],
        err: str,
    ) -> None:
        if self._slot_request_ids.get(slot_idx) != request_id:
            return
        card = self._compare_cards[slot_idx]
        if qimg is None or qimg.isNull():
            card.canvas.clear_image(f"Error: {err or 'Unreadable'}")
            return
        card.canvas.set_image(
            qimg,
            focus_point=photo.metrics.face_focus_point,
            face_boxes=photo.metrics.face_boxes,
            eye_boxes=photo.metrics.eye_boxes,
            preserve_zoom=card.canvas.is_zoomed,
        )
