"""Data models and configuration structures for ProCull AI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


SUPPORTED_RAW_EXTENSIONS = frozenset({
    ".arw",
    ".cr2",
    ".cr3",
    ".nef",
    ".raf",
    ".dng",
    ".orf",
    ".rw2",
})

SUPPORTED_JPEG_EXTENSIONS = frozenset({
    ".jpg",
    ".jpeg",
})

SUPPORTED_EXTENSIONS = SUPPORTED_RAW_EXTENSIONS | SUPPORTED_JPEG_EXTENSIONS


class CullStatus(Enum):
    """Photo culling classification aligned with Adobe Lightroom / Capture One conventions."""

    TOP_PICK = "TOP_PICK"
    REVIEW = "REVIEW"
    REJECT = "REJECT"

    @property
    def display_name(self) -> str:
        return {
            CullStatus.TOP_PICK: "Top Pick",
            CullStatus.REVIEW: "Review",
            CullStatus.REJECT: "Reject",
        }[self]

    @property
    def star_rating(self) -> int:
        return {
            CullStatus.TOP_PICK: 5,
            CullStatus.REVIEW: 3,
            CullStatus.REJECT: 0,
        }[self]

    @property
    def xmp_label(self) -> str:
        return {
            CullStatus.TOP_PICK: "Green",
            CullStatus.REVIEW: "Yellow",
            CullStatus.REJECT: "Red",
        }[self]

    @property
    def badge_color(self) -> str:
        return {
            CullStatus.TOP_PICK: "#22C55E",
            CullStatus.REVIEW: "#EAB308",
            CullStatus.REJECT: "#EF4444",
        }[self]

    @property
    def badge_bg_color(self) -> str:
        return {
            CullStatus.TOP_PICK: "#14532D",
            CullStatus.REVIEW: "#422006",
            CullStatus.REJECT: "#450A0A",
        }[self]


@dataclass
class ExifMetadata:
    """Parsed camera EXIF metadata for a photo."""

    timestamp: Optional[datetime] = None
    iso: Optional[int] = None
    f_number: Optional[float] = None
    exposure_time: Optional[str] = None
    exposure_seconds: Optional[float] = None
    focal_length: Optional[float] = None
    camera_make: str = ""
    camera_model: str = ""
    orientation: int = 1
    width: int = 0
    height: int = 0

    def format_aperture(self) -> str:
        if self.f_number is None:
            return "—"
        if self.f_number.is_integer():
            return f"f/{int(self.f_number)}"
        return f"f/{self.f_number:.1f}"

    def format_shutter(self) -> str:
        return self.exposure_time if self.exposure_time else "—"

    def format_iso(self) -> str:
        return f"ISO {self.iso}" if self.iso is not None else "—"

    def format_focal_length(self) -> str:
        if self.focal_length is None:
            return "—"
        if float(self.focal_length).is_integer():
            return f"{int(self.focal_length)}mm"
        return f"{self.focal_length:.1f}mm"

    def format_timestamp(self) -> str:
        if self.timestamp is None:
            return "—"
        if self.timestamp.microsecond:
            ms = self.timestamp.microsecond // 1000
            return self.timestamp.strftime("%Y-%m-%d %H:%M:%S") + f".{ms:03d}"
        return self.timestamp.strftime("%Y-%m-%d %H:%M:%S")

    def summary_string(self) -> str:
        parts = [
            self.format_focal_length(),
            self.format_aperture(),
            self.format_shutter(),
            self.format_iso(),
        ]
        return "  ·  ".join(p for p in parts if p != "—") or "No EXIF metadata"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "iso": self.iso,
            "f_number": self.f_number,
            "exposure_time": self.exposure_time,
            "exposure_seconds": self.exposure_seconds,
            "focal_length": self.focal_length,
            "camera_make": self.camera_make,
            "camera_model": self.camera_model,
            "orientation": self.orientation,
            "width": self.width,
            "height": self.height,
        }


@dataclass
class AIMetrics:
    """Detailed computer vision and local AI quality metrics for a photo."""

    overall_score: float = 0.0
    global_sharpness: float = 0.0
    global_laplacian_var: float = 0.0
    tenengrad_energy: float = 0.0
    noise_sigma: float = 0.0
    eye_sharpness: Optional[float] = None
    eye_laplacian_var: Optional[float] = None
    exposure_score: float = 0.0
    highlight_clip_pct: float = 0.0
    shadow_clip_pct: float = 0.0
    face_count: int = 0
    eyes_detected: bool = False
    min_ear: Optional[float] = None
    eyes_closed: bool = False
    face_focus_point: Optional[Tuple[float, float]] = None
    face_boxes: List[Tuple[float, float, float, float]] = field(default_factory=list)
    eye_boxes: List[Tuple[float, float, float, float]] = field(default_factory=list)
    dhash: Optional[int] = None
    detector_backend: str = "none"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_score": round(self.overall_score, 2),
            "global_sharpness": round(self.global_sharpness, 2),
            "global_laplacian_var": round(self.global_laplacian_var, 2),
            "tenengrad_energy": round(self.tenengrad_energy, 2),
            "noise_sigma": round(self.noise_sigma, 2),
            "eye_sharpness": round(self.eye_sharpness, 2) if self.eye_sharpness is not None else None,
            "eye_laplacian_var": round(self.eye_laplacian_var, 2) if self.eye_laplacian_var is not None else None,
            "exposure_score": round(self.exposure_score, 2),
            "highlight_clip_pct": round(self.highlight_clip_pct, 2),
            "shadow_clip_pct": round(self.shadow_clip_pct, 2),
            "face_count": self.face_count,
            "eyes_detected": self.eyes_detected,
            "min_ear": round(self.min_ear, 4) if self.min_ear is not None else None,
            "eyes_closed": self.eyes_closed,
            "face_focus_point": list(self.face_focus_point) if self.face_focus_point else None,
            "dhash": f"{self.dhash:016x}" if self.dhash is not None else None,
            "detector_backend": self.detector_backend,
        }


@dataclass
class PhotoItem:
    """Represents a single RAW or JPEG photo in the ProCull AI workspace."""

    path: Path
    filename: str = ""
    file_size: int = 0
    is_raw: bool = False
    exif: ExifMetadata = field(default_factory=ExifMetadata)
    metrics: AIMetrics = field(default_factory=AIMetrics)
    ai_score: float = 0.0
    status: CullStatus = CullStatus.REVIEW
    auto_status: CullStatus = CullStatus.REVIEW
    user_override: bool = False
    star_rating: int = 3
    reason_tags: List[str] = field(default_factory=list)
    evaluation_summary: str = ""
    burst_id: Optional[str] = None
    is_burst_winner: bool = False
    thumbnail_bytes: Optional[bytes] = None
    analyzed: bool = False
    error_message: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, Path):
            self.path = Path(self.path)
        if not self.filename:
            self.filename = self.path.name
        self.is_raw = self.path.suffix.lower() in SUPPORTED_RAW_EXTENSIONS
        if self.file_size == 0 and self.path.exists():
            try:
                self.file_size = self.path.stat().st_size
            except OSError:
                self.file_size = 0

    def set_status(self, new_status: CullStatus, user_override: bool = False) -> None:
        self.status = new_status
        self.star_rating = new_status.star_rating
        if user_override:
            self.user_override = True
        else:
            self.auto_status = new_status

    def add_tag(self, tag: str) -> None:
        if tag and tag not in self.reason_tags:
            self.reason_tags.append(tag)

    def remove_tag(self, tag: str) -> None:
        if tag in self.reason_tags:
            self.reason_tags.remove(tag)

    def effective_timestamp(self) -> float:
        """Returns POSIX timestamp from EXIF or filesystem mtime fallback."""
        if self.exif.timestamp is not None:
            return self.exif.timestamp.timestamp()
        try:
            return self.path.stat().st_mtime
        except OSError:
            return 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "path": str(self.path),
            "file_size": self.file_size,
            "is_raw": self.is_raw,
            "status": self.status.value,
            "auto_status": self.auto_status.value,
            "user_override": self.user_override,
            "star_rating": self.star_rating,
            "xmp_label": self.status.xmp_label,
            "ai_score": round(self.ai_score, 2),
            "burst_id": self.burst_id,
            "is_burst_winner": self.is_burst_winner,
            "reason_tags": list(self.reason_tags),
            "evaluation_summary": self.evaluation_summary,
            "exif": self.exif.to_dict(),
            "metrics": self.metrics.to_dict(),
            "error_message": self.error_message,
        }


@dataclass
class BurstGroup:
    """A cluster of consecutive or visually similar burst frames."""

    burst_id: str
    photo_paths: List[Path] = field(default_factory=list)
    winner_path: Optional[Path] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None

    @property
    def size(self) -> int:
        return len(self.photo_paths)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "burst_id": self.burst_id,
            "count": self.size,
            "winner": str(self.winner_path) if self.winner_path else None,
            "start_time": self.start_time.isoformat() if self.start_time else None,
            "end_time": self.end_time.isoformat() if self.end_time else None,
            "photos": [p.name for p in self.photo_paths],
        }


@dataclass
class IngestConfig:
    """Configuration for Smart Ingest and dual-drive backup."""

    source_dir: Path
    primary_dest_dir: Path
    secondary_backup_dir: Optional[Path] = None
    shoot_name: str = "Shoot"
    recursive: bool = True
    verify_size: bool = True
    preserve_timestamps: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.source_dir, Path):
            self.source_dir = Path(self.source_dir)
        if not isinstance(self.primary_dest_dir, Path):
            self.primary_dest_dir = Path(self.primary_dest_dir)
        if self.secondary_backup_dir is not None and not isinstance(self.secondary_backup_dir, Path):
            self.secondary_backup_dir = Path(self.secondary_backup_dir)


@dataclass
class IngestResult:
    """Summary result of a Smart Ingest operation."""

    total_found: int = 0
    copied_primary: int = 0
    copied_backup: int = 0
    verified_count: int = 0
    failed_files: List[Tuple[str, str]] = field(default_factory=list)
    destination_files: List[Path] = field(default_factory=list)
    cancelled: bool = False


@dataclass
class CullSettings:
    """User-configurable criteria for local AI scoring and burst filtering."""

    burst_window_sec: float = 1.5
    dhash_similarity_threshold: int = 10
    blur_sensitivity: float = 1.0
    ear_closed_threshold: float = 0.20
    exposure_clip_threshold_pct: float = 15.0
    top_pick_score_threshold: float = 75.0
    review_score_threshold: float = 45.0
    eye_sharpness_weight: float = 2.0
    reject_closed_eyes: bool = True
    reject_motion_blur: bool = True
    reject_bad_exposure: bool = True
    reject_burst_duplicates: bool = True
    noise_compensation: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "burst_window_sec": self.burst_window_sec,
            "dhash_similarity_threshold": self.dhash_similarity_threshold,
            "blur_sensitivity": self.blur_sensitivity,
            "ear_closed_threshold": self.ear_closed_threshold,
            "exposure_clip_threshold_pct": self.exposure_clip_threshold_pct,
            "top_pick_score_threshold": self.top_pick_score_threshold,
            "review_score_threshold": self.review_score_threshold,
            "eye_sharpness_weight": self.eye_sharpness_weight,
            "reject_closed_eyes": self.reject_closed_eyes,
            "reject_motion_blur": self.reject_motion_blur,
            "reject_bad_exposure": self.reject_bad_exposure,
            "reject_burst_duplicates": self.reject_burst_duplicates,
            "noise_compensation": self.noise_compensation,
        }


CULL_PRESETS: Dict[str, Dict[str, Any]] = {
    "portrait": {
        "label": "Wedding / Chân Dung",
        "burst_window_sec": 1.5,
        "dhash_similarity_threshold": 10,
        "blur_sensitivity": 1.0,
        "ear_closed_threshold": 0.21,
        "exposure_clip_threshold_pct": 15.0,
        "top_pick_score_threshold": 75.0,
        "review_score_threshold": 45.0,
        "eye_sharpness_weight": 2.5,
        "reject_closed_eyes": True,
        "reject_motion_blur": True,
        "reject_bad_exposure": True,
        "reject_burst_duplicates": True,
        "noise_compensation": True,
    },
    "event": {
        "label": "Sự Kiện / Hành Động",
        "burst_window_sec": 2.0,
        "dhash_similarity_threshold": 12,
        "blur_sensitivity": 0.8,
        "ear_closed_threshold": 0.18,
        "exposure_clip_threshold_pct": 20.0,
        "top_pick_score_threshold": 70.0,
        "review_score_threshold": 40.0,
        "eye_sharpness_weight": 2.0,
        "reject_closed_eyes": True,
        "reject_motion_blur": True,
        "reject_bad_exposure": True,
        "reject_burst_duplicates": True,
        "noise_compensation": True,
    },
    "landscape": {
        "label": "Phong Cảnh / Sản Phẩm",
        "burst_window_sec": 1.0,
        "dhash_similarity_threshold": 8,
        "blur_sensitivity": 1.2,
        "ear_closed_threshold": 0.20,
        "exposure_clip_threshold_pct": 10.0,
        "top_pick_score_threshold": 76.0,
        "review_score_threshold": 48.0,
        "eye_sharpness_weight": 1.0,
        "reject_closed_eyes": False,
        "reject_motion_blur": True,
        "reject_bad_exposure": True,
        "reject_burst_duplicates": True,
        "noise_compensation": True,
    },
    "strict": {
        "label": "Lọc Khắt Khe (Top 10%)",
        "burst_window_sec": 2.0,
        "dhash_similarity_threshold": 12,
        "blur_sensitivity": 1.35,
        "ear_closed_threshold": 0.22,
        "exposure_clip_threshold_pct": 10.0,
        "top_pick_score_threshold": 82.0,
        "review_score_threshold": 55.0,
        "eye_sharpness_weight": 2.5,
        "reject_closed_eyes": True,
        "reject_motion_blur": True,
        "reject_bad_exposure": True,
        "reject_burst_duplicates": True,
        "noise_compensation": True,
    },
}
