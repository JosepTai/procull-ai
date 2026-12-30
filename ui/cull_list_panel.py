"""Filterable AI Cull List table panel with thumbnails, AI score bars, status pills, and reason badges."""

from __future__ import annotations

from typing import Dict, List, Optional

from PySide6.QtCore import (
    QAbstractTableModel,
    QModelIndex,
    QRect,
    QSize,
    QSortFilterProxyModel,
    Qt,
    Signal,
)
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QPushButton,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableView,
    QVBoxLayout,
    QWidget,
)

from core.models import CullStatus, PhotoItem


COL_THUMB = 0
COL_FILENAME = 1
COL_BURST = 2
COL_SCORE = 3
COL_STATUS = 4
COL_TAGS = 5
COL_RATING = 6

_HEADERS = [
    "Preview",
    "Filename",
    "Burst",
    "AI Score",
    "Status",
    "Reason Tags",
    "Rating",
]

PHOTO_ROLE = Qt.ItemDataRole.UserRole + 1
SORT_ROLE = Qt.ItemDataRole.UserRole + 2


def _tag_palette(tag: str) -> tuple[QColor, QColor]:
    """Return (bg_color, text_color) for a human-readable AI reason tag."""
    low = tag.lower()
    if any(k in low for k in ("closed", "blur", "overexposed", "underexposed", "error")):
        return QColor("#450A0A"), QColor("#FCA5A5")
    if any(k in low for k in ("duplicate", "soft", "alternate")):
        return QColor("#422006"), QColor("#FDE047")
    if any(k in low for k in ("winner", "sharp", "clean")):
        return QColor("#14532D"), QColor("#86EFAC")
    return QColor("#27272A"), QColor("#D4D4D8")


class _ScoreBarDelegate(QStyledItemDelegate):
    """Draws a crisp 0-100 AI quality score bar + numeric readout."""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        painter.save()
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor("#3F3F46"))

        photo: Optional[PhotoItem] = index.data(PHOTO_ROLE)
        if photo is None or not photo.analyzed:
            painter.setPen(QColor("#71717A"))
            painter.drawText(option.rect, Qt.AlignmentFlag.AlignCenter, "—")
            painter.restore()
            return

        score = max(0.0, min(100.0, photo.ai_score))
        if score >= 75.0:
            bar_color = QColor("#22C55E")
        elif score >= 45.0:
            bar_color = QColor("#EAB308")
        else:
            bar_color = QColor("#EF4444")

        rect = option.rect.adjusted(10, 14, -10, -14)
        bar_h = 6
        text_rect = QRect(rect.left(), option.rect.top() + 8, rect.width(), 20)
        bar_bg_rect = QRect(rect.left(), option.rect.bottom() - 18, rect.width(), bar_h)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        font = painter.font()
        font.setBold(True)
        font.setPointSize(10)
        painter.setFont(font)
        painter.setPen(QColor("#F4F4F5"))
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, f"{score:.0f}")

        # Track
        track_path = QPainterPath()
        track_path.addRoundedRect(bar_bg_rect, 3, 3)
        painter.fillPath(track_path, QColor("#27272A"))

        # Fill
        fill_w = max(4, int(round(bar_bg_rect.width() * (score / 100.0))))
        fill_rect = QRect(bar_bg_rect.left(), bar_bg_rect.top(), fill_w, bar_h)
        fill_path = QPainterPath()
        fill_path.addRoundedRect(fill_rect, 3, 3)
        painter.fillPath(fill_path, bar_color)

        painter.restore()


class _StatusBadgeDelegate(QStyledItemDelegate):
    """Draws a color-coded status pill badge (Top Pick / Review / Reject)."""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        painter.save()
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor("#3F3F46"))

        photo: Optional[PhotoItem] = index.data(PHOTO_ROLE)
        if photo is None:
            painter.restore()
            return

        status = photo.status
        label = status.display_name.upper()
        if photo.user_override:
            label += " •"

        bg = QColor(status.badge_bg_color)
        fg = QColor(status.badge_color)

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pill_w = min(option.rect.width() - 14, 96)
        pill_h = 24
        px = option.rect.center().x() - pill_w // 2
        py = option.rect.center().y() - pill_h // 2
        pill_rect = QRect(px, py, pill_w, pill_h)

        path = QPainterPath()
        path.addRoundedRect(pill_rect, 12, 12)
        painter.fillPath(path, bg)
        painter.setPen(QPen(fg, 1))
        painter.drawPath(path)

        font = painter.font()
        font.setBold(True)
        font.setPointSize(8)
        painter.setFont(font)
        painter.setPen(fg)
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label)
        painter.restore()


class _ReasonTagsDelegate(QStyledItemDelegate):
    """Renders compact pill chips for AI reason tags."""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        painter.save()
        if option.state & QStyle.StateFlag.State_Selected:
            painter.fillRect(option.rect, QColor("#3F3F46"))

        photo: Optional[PhotoItem] = index.data(PHOTO_ROLE)
        if photo is None or not photo.reason_tags:
            painter.setPen(QColor("#71717A"))
            painter.drawText(
                option.rect.adjusted(8, 0, -8, 0),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                "—" if (photo and photo.analyzed) else "Pending AI",
            )
            painter.restore()
            return

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        font = painter.font()
        font.setPointSize(8)
        font.setBold(False)
        painter.setFont(font)
        fm = painter.fontMetrics()

        x = option.rect.left() + 8
        y = option.rect.top() + (option.rect.height() - 20) // 2
        max_x = option.rect.right() - 8

        for tag in photo.reason_tags[:4]:
            text_w = fm.horizontalAdvance(tag) + 14
            if x + text_w > max_x and x > option.rect.left() + 8:
                break
            chip_w = min(text_w, max_x - x)
            if chip_w < 24:
                break
            chip_rect = QRect(x, y, chip_w, 20)
            bg, fg = _tag_palette(tag)
            path = QPainterPath()
            path.addRoundedRect(chip_rect, 6, 6)
            painter.fillPath(path, bg)
            painter.setPen(fg)
            painter.drawText(
                chip_rect.adjusted(4, 0, -4, 0),
                Qt.AlignmentFlag.AlignCenter,
                fm.elidedText(tag, Qt.TextElideMode.ElideRight, chip_w - 8),
            )
            x += chip_w + 5

        painter.restore()


class CullTableModel(QAbstractTableModel):
    """High-performance Qt model backing 1,000+ culled photos at 60fps."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._photos: List[PhotoItem] = []
        self._row_by_path: Dict[str, int] = {}
        self._thumb_cache: Dict[str, QPixmap] = {}

    def set_photos(self, photos: List[PhotoItem]) -> None:
        self.beginResetModel()
        self._photos = list(photos)
        self._row_by_path = {str(p.path): idx for idx, p in enumerate(self._photos)}
        self._thumb_cache.clear()
        self.endResetModel()

    def photos(self) -> List[PhotoItem]:
        return self._photos

    def photo_at(self, row: int) -> Optional[PhotoItem]:
        if 0 <= row < len(self._photos):
            return self._photos[row]
        return None

    def row_for_photo(self, photo: PhotoItem) -> int:
        return self._row_by_path.get(str(photo.path), -1)

    def notify_photo_updated(self, photo: PhotoItem) -> None:
        row = self._row_by_path.get(str(photo.path))
        if row is None:
            return
        self._thumb_cache.pop(str(photo.path), None)
        tl = self.index(row, 0)
        br = self.index(row, self.columnCount() - 1)
        self.dataChanged.emit(tl, br)

    def notify_all_updated(self) -> None:
        if not self._photos:
            return
        tl = self.index(0, 0)
        br = self.index(len(self._photos) - 1, self.columnCount() - 1)
        self.dataChanged.emit(tl, br)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._photos)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(_HEADERS)

    def headerData(
        self,
        section: int,
        orientation: Qt.Orientation,
        role: int = Qt.ItemDataRole.DisplayRole,
    ):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            if 0 <= section < len(_HEADERS):
                return _HEADERS[section]
        return None

    def _get_thumbnail(self, photo: PhotoItem) -> Optional[QPixmap]:
        key = str(photo.path)
        pix = self._thumb_cache.get(key)
        if pix is not None:
            return pix
        if not photo.thumbnail_bytes:
            return None
        loaded = QPixmap()
        if loaded.loadFromData(photo.thumbnail_bytes, "JPG"):
            scaled = loaded.scaled(
                QSize(72, 50),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            self._thumb_cache[key] = scaled
            return scaled
        return None

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        row = index.row()
        col = index.column()
        if row < 0 or row >= len(self._photos):
            return None
        photo = self._photos[row]

        if role == PHOTO_ROLE:
            return photo

        if role == Qt.ItemDataRole.DecorationRole and col == COL_THUMB:
            return self._get_thumbnail(photo)

        if role == Qt.ItemDataRole.DisplayRole:
            if col == COL_THUMB:
                return "" if photo.thumbnail_bytes else "RAW" if photo.is_raw else "IMG"
            if col == COL_FILENAME:
                return photo.filename
            if col == COL_BURST:
                if not photo.burst_id:
                    return "—"
                return f"{photo.burst_id} ★" if photo.is_burst_winner else photo.burst_id
            if col == COL_SCORE:
                return f"{photo.ai_score:.0f}" if photo.analyzed else "—"
            if col == COL_STATUS:
                return photo.status.display_name
            if col == COL_TAGS:
                return ", ".join(photo.reason_tags)
            if col == COL_RATING:
                if photo.status == CullStatus.TOP_PICK:
                    return "★★★★★"
                if photo.status == CullStatus.REVIEW:
                    return "★★★☆☆"
                return "✕"

        if role == SORT_ROLE:
            if col == COL_FILENAME:
                return photo.filename.lower()
            if col == COL_BURST:
                return photo.burst_id or "ZZZZ"
            if col == COL_SCORE:
                return photo.ai_score if photo.analyzed else -1.0
            if col == COL_STATUS:
                return {CullStatus.TOP_PICK: 2, CullStatus.REVIEW: 1, CullStatus.REJECT: 0}[photo.status]
            if col == COL_TAGS:
                return ", ".join(photo.reason_tags)
            if col == COL_RATING:
                return photo.star_rating
            return row

        if role == Qt.ItemDataRole.TextAlignmentRole:
            if col in (COL_THUMB, COL_BURST, COL_SCORE, COL_STATUS, COL_RATING):
                return int(Qt.AlignmentFlag.AlignCenter)
            return int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)

        if role == Qt.ItemDataRole.ForegroundRole:
            if col == COL_FILENAME:
                return QBrush(QColor("#F4F4F5"))
            if col == COL_BURST:
                if photo.is_burst_winner:
                    return QBrush(QColor("#22C55E"))
                return QBrush(QColor("#A1A1AA") if photo.burst_id else QColor("#52525B"))
            if col == COL_RATING:
                return QBrush(QColor(photo.status.badge_color))

        if role == Qt.ItemDataRole.FontRole:
            font = QFont()
            if col == COL_FILENAME:
                font.setBold(True)
                font.setPointSize(9)
            elif col == COL_BURST and photo.is_burst_winner:
                font.setBold(True)
            elif col == COL_RATING:
                font.setBold(True)
                font.setPointSize(10)
            return font

        if role == Qt.ItemDataRole.ToolTipRole:
            lines = [
                f"{photo.filename}",
                f"Status: {photo.status.display_name} ({photo.star_rating}★ · {photo.status.xmp_label})",
            ]
            if photo.analyzed:
                lines.append(f"AI Score: {photo.ai_score:.1f} / 100")
                if photo.metrics.eye_sharpness is not None:
                    lines.append(f"Eye Sharpness: {photo.metrics.eye_sharpness:.1f}")
                if photo.metrics.min_ear is not None:
                    lines.append(f"Min EAR: {photo.metrics.min_ear:.3f}")
            if photo.reason_tags:
                lines.append(f"Tags: {', '.join(photo.reason_tags)}")
            if photo.error_message:
                lines.append(f"Error: {photo.error_message}")
            return "\n".join(lines)

        return None


class CullFilterProxyModel(QSortFilterProxyModel):
    """Filters the Cull Table by CullStatus tab and free-text query."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._status_filter: Optional[CullStatus] = None
        self._search_text: str = ""
        self.setSortRole(SORT_ROLE)
        self.setDynamicSortFilter(True)

    def set_status_filter(self, status: Optional[CullStatus]) -> None:
        self._status_filter = status
        self.invalidateFilter()

    def set_search_text(self, text: str) -> None:
        self._search_text = text.strip().lower()
        self.invalidateFilter()

    def filterAcceptsRow(self, source_row: int, source_parent: QModelIndex) -> bool:
        model = self.sourceModel()
        if not isinstance(model, CullTableModel):
            return True
        photo = model.photo_at(source_row)
        if photo is None:
            return False

        if self._status_filter is not None and photo.status != self._status_filter:
            return False

        if self._search_text:
            haystack = " ".join(
                [
                    photo.filename.lower(),
                    (photo.burst_id or "").lower(),
                    " ".join(photo.reason_tags).lower(),
                    photo.status.display_name.lower(),
                ]
            )
            if self._search_text not in haystack:
                return False

        return True


class CullListPanel(QWidget):
    """Left/center panel displaying filter tabs and the interactive AI Cull List table."""

    photo_selected = Signal(object)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._model = CullTableModel(self)
        self._proxy = CullFilterProxyModel(self)
        self._proxy.setSourceModel(self._model)

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        # Filter Tabs Row
        tab_bar = QHBoxLayout()
        tab_bar.setSpacing(6)
        self._tab_group = QButtonGroup(self)
        self._tab_group.setExclusive(True)

        self._btn_all = self._make_tab_button("All (0)", "all")
        self._btn_top = self._make_tab_button("Top Picks ★5 (0)", "top")
        self._btn_review = self._make_tab_button("Review ★3 (0)", "review")
        self._btn_reject = self._make_tab_button("Auto Reject X (0)", "reject")

        self._btn_all.setChecked(True)
        for btn in (self._btn_all, self._btn_top, self._btn_review, self._btn_reject):
            self._tab_group.addButton(btn)
            tab_bar.addWidget(btn)

        tab_bar.addStretch(1)

        self._search_input = QLineEdit()
        self._search_input.setPlaceholderText("Filter filename, burst, tag...")
        self._search_input.setClearButtonEnabled(True)
        self._search_input.setFixedWidth(210)
        self._search_input.textChanged.connect(self._on_search_changed)
        tab_bar.addWidget(self._search_input)

        layout.addLayout(tab_bar)

        self._btn_all.clicked.connect(lambda: self._set_filter(None))
        self._btn_top.clicked.connect(lambda: self._set_filter(CullStatus.TOP_PICK))
        self._btn_review.clicked.connect(lambda: self._set_filter(CullStatus.REVIEW))
        self._btn_reject.clicked.connect(lambda: self._set_filter(CullStatus.REJECT))

        # Cull Table View
        self._table = QTableView(self)
        self._table.setModel(self._proxy)
        self._table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._table.setAlternatingRowColors(True)
        self._table.setSortingEnabled(True)
        self._table.setShowGrid(False)
        self._table.verticalHeader().setVisible(False)
        self._table.verticalHeader().setDefaultSectionSize(58)
        self._table.setIconSize(QSize(72, 50))
        self._table.setWordWrap(False)
        self._table.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._table.setItemDelegateForColumn(COL_SCORE, _ScoreBarDelegate(self._table))
        self._table.setItemDelegateForColumn(COL_STATUS, _StatusBadgeDelegate(self._table))
        self._table.setItemDelegateForColumn(COL_TAGS, _ReasonTagsDelegate(self._table))

        header = self._table.horizontalHeader()
        header.setHighlightSections(False)
        header.setSectionResizeMode(COL_THUMB, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(COL_FILENAME, QHeaderView.ResizeMode.Interactive)
        header.setSectionResizeMode(COL_BURST, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(COL_SCORE, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(COL_STATUS, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(COL_TAGS, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(COL_RATING, QHeaderView.ResizeMode.Fixed)

        self._table.setColumnWidth(COL_THUMB, 74)
        self._table.setColumnWidth(COL_FILENAME, 155)
        self._table.setColumnWidth(COL_BURST, 64)
        self._table.setColumnWidth(COL_SCORE, 68)
        self._table.setColumnWidth(COL_STATUS, 86)
        self._table.setColumnWidth(COL_RATING, 74)

        self._table.selectionModel().currentRowChanged.connect(self._on_current_row_changed)
        layout.addWidget(self._table, 1)

    @staticmethod
    def _make_tab_button(text: str, role_prop: str) -> QPushButton:
        btn = QPushButton(text)
        btn.setCheckable(True)
        btn.setProperty("filterTab", role_prop)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        return btn

    def has_search_focus(self) -> bool:
        return self._search_input.hasFocus()

    def _set_filter(self, status: Optional[CullStatus]) -> None:
        current = self.current_photo()
        self._proxy.set_status_filter(status)
        if current is not None and self.select_photo(current):
            return
        if self._proxy.rowCount() > 0:
            self._table.selectRow(0)
            self._emit_current_selection()
        else:
            self.photo_selected.emit(None)

    def _on_search_changed(self, text: str) -> None:
        self._proxy.set_search_text(text)
        if self._proxy.rowCount() > 0 and not self._table.currentIndex().isValid():
            self._table.selectRow(0)

    def _on_current_row_changed(self, current: QModelIndex, _previous: QModelIndex) -> None:
        self._emit_selection_for_index(current)

    def _emit_current_selection(self) -> None:
        self._emit_selection_for_index(self._table.currentIndex())

    def _emit_selection_for_index(self, proxy_index: QModelIndex) -> None:
        if not proxy_index.isValid():
            self.photo_selected.emit(None)
            return
        source_index = self._proxy.mapToSource(proxy_index)
        photo = self._model.photo_at(source_index.row())
        self.photo_selected.emit(photo)

    def set_photos(self, photos: List[PhotoItem]) -> None:
        self._model.set_photos(photos)
        self.update_counts()
        if self._proxy.rowCount() > 0:
            self._table.selectRow(0)
            self._emit_current_selection()
        else:
            self.photo_selected.emit(None)

    def refresh_photo(self, photo: PhotoItem) -> None:
        self._model.notify_photo_updated(photo)
        self.update_counts()

    def refresh_all(self) -> None:
        current = self.current_photo()
        self._model.notify_all_updated()
        self._proxy.invalidateFilter()
        self.update_counts()
        if current is not None:
            self.select_photo(current)

    def update_counts(self) -> None:
        photos = self._model.photos()
        total = len(photos)
        top = sum(1 for p in photos if p.status == CullStatus.TOP_PICK)
        review = sum(1 for p in photos if p.status == CullStatus.REVIEW)
        reject = sum(1 for p in photos if p.status == CullStatus.REJECT)

        self._btn_all.setText(f"All ({total})")
        self._btn_top.setText(f"Top Picks ★5 ({top})")
        self._btn_review.setText(f"Review ★3 ({review})")
        self._btn_reject.setText(f"Auto Reject X ({reject})")

    def current_photo(self) -> Optional[PhotoItem]:
        idx = self._table.currentIndex()
        if not idx.isValid():
            return None
        source_idx = self._proxy.mapToSource(idx)
        return self._model.photo_at(source_idx.row())

    def select_photo(self, photo: PhotoItem) -> bool:
        src_row = self._model.row_for_photo(photo)
        if src_row < 0:
            return False
        src_idx = self._model.index(src_row, 0)
        proxy_idx = self._proxy.mapFromSource(src_idx)
        if not proxy_idx.isValid():
            return False
        self._table.selectRow(proxy_idx.row())
        self._table.scrollTo(proxy_idx, QAbstractItemView.ScrollHint.EnsureVisible)
        return True

    def select_next(self) -> None:
        count = self._proxy.rowCount()
        if count == 0:
            return
        idx = self._table.currentIndex()
        next_row = 0 if not idx.isValid() else min(count - 1, idx.row() + 1)
        self._table.selectRow(next_row)
        self._table.scrollTo(self._proxy.index(next_row, 0))

    def select_previous(self) -> None:
        count = self._proxy.rowCount()
        if count == 0:
            return
        idx = self._table.currentIndex()
        prev_row = 0 if not idx.isValid() else max(0, idx.row() - 1)
        self._table.selectRow(prev_row)
        self._table.scrollTo(self._proxy.index(prev_row, 0))

    def visible_photos(self) -> List[PhotoItem]:
        out: List[PhotoItem] = []
        for r in range(self._proxy.rowCount()):
            src = self._proxy.mapToSource(self._proxy.index(r, 0))
            photo = self._model.photo_at(src.row())
            if photo is not None:
                out.append(photo)
        return out
