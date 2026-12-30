"""Ultra-fast embedded RAW preview extraction and EXIF metadata parser."""

from __future__ import annotations

import io
import logging
import os
import re
import threading
from collections import OrderedDict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Tuple

import cv2
import numpy as np
import piexif
from PIL import Image, ImageOps

try:
    import rawpy
except ImportError:  # pragma: no cover - optional runtime guard
    rawpy = None  # type: ignore[assignment]

from .models import ExifMetadata, SUPPORTED_RAW_EXTENSIONS

logger = logging.getLogger(__name__)


def _decode_str(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore").strip("\x00 ").strip()
    return str(value).strip("\x00 ").strip()


def _rational_to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, tuple) and len(value) == 2:
        num, den = value
        if den == 0:
            return None
        return float(num) / float(den)
    # PIL IFDRational
    try:
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _format_exposure_time(value: Any) -> Tuple[Optional[str], Optional[float]]:
    """Convert EXIF ExposureTime rational into readable shutter speed string & seconds."""
    seconds = _rational_to_float(value)
    if seconds is None or seconds <= 0:
        return None, None

    if seconds >= 1.0:
        if abs(seconds - round(seconds)) < 0.05:
            return f"{int(round(seconds))}s", seconds
        return f"{seconds:.1f}s", seconds

    denom = round(1.0 / seconds)
    if denom >= 2:
        return f"1/{denom}s", seconds
    return f"{seconds:.2f}s", seconds


def _parse_exif_datetime(dt_str: str, subsec_str: str = "") -> Optional[datetime]:
    """Parse EXIF 'YYYY:MM:DD HH:MM:SS' with optional subseconds."""
    cleaned = _decode_str(dt_str)
    if not cleaned:
        return None
    # Normalize odd separators if present
    match = re.match(
        r"^(\d{4})[:\-](\d{2})[:\-](\d{2})[ T](\d{2}):(\d{2}):(\d{2})$",
        cleaned,
    )
    if not match:
        return None
    try:
        year, month, day, hour, minute, second = (int(g) for g in match.groups())
        microsecond = 0
        sub_digits = re.sub(r"\D", "", _decode_str(subsec_str))
        if sub_digits:
            sub_padded = (sub_digits[:6]).ljust(6, "0")
            microsecond = int(sub_padded)
        return datetime(year, month, day, hour, minute, second, microsecond)
    except ValueError:
        return None


def _apply_exif_orientation_bgr(image_bgr: np.ndarray, orientation: int) -> np.ndarray:
    """Apply EXIF orientation tag (1-8) to an OpenCV BGR image."""
    if orientation == 2:
        return cv2.flip(image_bgr, 1)
    if orientation == 3:
        return cv2.rotate(image_bgr, cv2.ROTATE_180)
    if orientation == 4:
        return cv2.flip(image_bgr, 0)
    if orientation == 5:
        return cv2.flip(cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE), 1)
    if orientation == 6:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    if orientation == 7:
        return cv2.flip(cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE), 1)
    if orientation == 8:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image_bgr


def _resize_max_dim(image_bgr: np.ndarray, max_dim: int) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim or longest == 0:
        return image_bgr
    scale = max_dim / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _encode_thumbnail_jpeg(image_bgr: np.ndarray, max_dim: int = 160, quality: int = 80) -> bytes:
    thumb = _resize_max_dim(image_bgr, max_dim)
    ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if ok:
        return buf.tobytes()
    return b""


class RawLoader:
    """Extracts embedded JPEG previews from RAW files and parses EXIF metadata."""

    def __init__(self, preview_cache_size: int = 48) -> None:
        self._cache_size = max(4, preview_cache_size)
        self._preview_cache: OrderedDict[Tuple[str, Optional[int]], np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._preview_cache.clear()

    @staticmethod
    def is_raw_file(path: Path) -> bool:
        return path.suffix.lower() in SUPPORTED_RAW_EXTENSIONS

    @staticmethod
    def _parse_piexif_dict(exif_dict: dict) -> ExifMetadata:
        meta = ExifMetadata()
        ifd_0th = exif_dict.get("0th", {}) or {}
        ifd_exif = exif_dict.get("Exif", {}) or {}

        meta.camera_make = _decode_str(ifd_0th.get(piexif.ImageIFD.Make))
        meta.camera_model = _decode_str(ifd_0th.get(piexif.ImageIFD.Model))

        orientation = ifd_0th.get(piexif.ImageIFD.Orientation)
        if isinstance(orientation, int) and 1 <= orientation <= 8:
            meta.orientation = orientation

        dt_orig = ifd_exif.get(piexif.ExifIFD.DateTimeOriginal)
        subsec_orig = ifd_exif.get(piexif.ExifIFD.SubSecTimeOriginal)
        dt_digitized = ifd_exif.get(piexif.ExifIFD.DateTimeDigitized)
        subsec_dig = ifd_exif.get(piexif.ExifIFD.SubSecTimeDigitized)
        dt_0th = ifd_0th.get(piexif.ImageIFD.DateTime)

        meta.timestamp = (
            _parse_exif_datetime(dt_orig, subsec_orig)
            or _parse_exif_datetime(dt_digitized, subsec_dig)
            or _parse_exif_datetime(dt_0th)
        )

        # ISO speed ratings
        iso_val = ifd_exif.get(piexif.ExifIFD.ISOSpeedRatings)
        if iso_val is None:
            iso_val = ifd_exif.get(piexif.ExifIFD.PhotographicSensitivity)
        if isinstance(iso_val, (tuple, list)) and iso_val:
            iso_val = iso_val[0]
        if isinstance(iso_val, int) and iso_val > 0:
            meta.iso = iso_val

        # Aperture (FNumber)
        f_num = _rational_to_float(ifd_exif.get(piexif.ExifIFD.FNumber))
        if f_num is not None and f_num > 0:
            meta.f_number = round(f_num, 2)

        # Shutter Speed (ExposureTime)
        shutter_str, shutter_sec = _format_exposure_time(
            ifd_exif.get(piexif.ExifIFD.ExposureTime)
        )
        meta.exposure_time = shutter_str
        meta.exposure_seconds = shutter_sec

        # Focal Length
        focal = _rational_to_float(ifd_exif.get(piexif.ExifIFD.FocalLength))
        if focal is not None and focal > 0:
            meta.focal_length = round(focal, 1)

        return meta

    @staticmethod
    def _parse_pillow_exif(pil_img: Image.Image) -> ExifMetadata:
        """Fallback EXIF parser via Pillow for files where piexif fails."""
        meta = ExifMetadata()
        try:
            exif = pil_img.getexif()
            if not exif:
                return meta
            meta.camera_make = _decode_str(exif.get(271))
            meta.camera_model = _decode_str(exif.get(272))
            orientation = exif.get(274)
            if isinstance(orientation, int) and 1 <= orientation <= 8:
                meta.orientation = orientation

            exif_ifd = {}
            try:
                exif_ifd = exif.get_ifd(0x8769) or {}
            except Exception:
                exif_ifd = {}

            dt_orig = exif_ifd.get(36867) or exif.get(36867)
            subsec_orig = exif_ifd.get(37521) or exif.get(37521) or ""
            dt_0th = exif.get(306)
            meta.timestamp = _parse_exif_datetime(dt_orig, subsec_orig) or _parse_exif_datetime(dt_0th)

            iso_val = exif_ifd.get(34855) or exif.get(34855)
            if isinstance(iso_val, (tuple, list)) and iso_val:
                iso_val = iso_val[0]
            if isinstance(iso_val, int) and iso_val > 0:
                meta.iso = iso_val

            f_num = _rational_to_float(exif_ifd.get(33437) or exif.get(33437))
            if f_num is not None and f_num > 0:
                meta.f_number = round(f_num, 2)

            shutter_str, shutter_sec = _format_exposure_time(
                exif_ifd.get(33434) or exif.get(33434)
            )
            meta.exposure_time = shutter_str
            meta.exposure_seconds = shutter_sec

            focal = _rational_to_float(exif_ifd.get(37386) or exif.get(37386))
            if focal is not None and focal > 0:
                meta.focal_length = round(focal, 1)
        except Exception as exc:
            logger.debug("Pillow EXIF fallback failed: %s", exc)
        return meta

    @staticmethod
    def _merge_exif(primary: ExifMetadata, secondary: ExifMetadata) -> ExifMetadata:
        """Fill missing fields in primary EXIF from secondary EXIF."""
        if primary.timestamp is None:
            primary.timestamp = secondary.timestamp
        if primary.iso is None:
            primary.iso = secondary.iso
        if primary.f_number is None:
            primary.f_number = secondary.f_number
        if primary.exposure_time is None:
            primary.exposure_time = secondary.exposure_time
            primary.exposure_seconds = secondary.exposure_seconds
        if primary.focal_length is None:
            primary.focal_length = secondary.focal_length
        if not primary.camera_make:
            primary.camera_make = secondary.camera_make
        if not primary.camera_model:
            primary.camera_model = secondary.camera_model
        if primary.orientation == 1 and secondary.orientation != 1:
            primary.orientation = secondary.orientation
        return primary

    def extract_exif(
        self,
        path: Path,
        embedded_jpeg_bytes: Optional[bytes] = None,
    ) -> ExifMetadata:
        """Parse EXIF from file and/or embedded JPEG preview, with graceful fallback."""
        meta = ExifMetadata()

        # 1. Try direct piexif load on original file (works for JPEG & TIFF-based RAWs)
        try:
            exif_dict = piexif.load(str(path))
            meta = self._parse_piexif_dict(exif_dict)
        except Exception:
            pass

        # 2. If embedded JPEG bytes exist (e.g. CR3/ARW/RAF/NEF thumb), extract missing EXIF from it
        if embedded_jpeg_bytes and (
            meta.timestamp is None
            or meta.iso is None
            or meta.f_number is None
            or meta.exposure_time is None
        ):
            try:
                emb_dict = piexif.load(embedded_jpeg_bytes)
                emb_meta = self._parse_piexif_dict(emb_dict)
                meta = self._merge_exif(meta, emb_meta)
            except Exception:
                try:
                    with Image.open(io.BytesIO(embedded_jpeg_bytes)) as pil_emb:
                        emb_meta = self._parse_pillow_exif(pil_emb)
                        meta = self._merge_exif(meta, emb_meta)
                except Exception:
                    pass

        # 3. Fallback to Pillow on original file (primarily for JPEGs / TIFFs)
        if not self.is_raw_file(path) and (meta.timestamp is None or meta.iso is None):
            try:
                with Image.open(path) as pil_img:
                    pil_meta = self._parse_pillow_exif(pil_img)
                    meta = self._merge_exif(meta, pil_meta)
            except Exception:
                pass

        # 4. Final timestamp fallback: filesystem modification time
        if meta.timestamp is None:
            try:
                meta.timestamp = datetime.fromtimestamp(os.path.getmtime(path))
            except OSError:
                meta.timestamp = None

        return meta

    def extract_capture_datetime(self, path: Path) -> datetime:
        """Fast capture datetime lookup used by SmartIngester."""
        embedded: Optional[bytes] = None
        if self.is_raw_file(path):
            # First try direct piexif (fast for TIFF-based RAWs without opening LibRaw)
            try:
                exif_dict = piexif.load(str(path))
                meta = self._parse_piexif_dict(exif_dict)
                if meta.timestamp is not None:
                    return meta.timestamp
            except Exception:
                pass
            # Fallback: extract embedded JPEG header via rawpy if available
            if rawpy is not None:
                try:
                    with rawpy.imread(str(path)) as raw:
                        thumb = raw.extract_thumb()
                        if thumb.format == rawpy.ThumbFormat.JPEG:
                            embedded = thumb.data
                except Exception:
                    embedded = None

        meta = self.extract_exif(path, embedded_jpeg_bytes=embedded)
        if meta.timestamp is not None:
            return meta.timestamp
        try:
            return datetime.fromtimestamp(os.path.getmtime(path))
        except OSError:
            return datetime.now()

    def _decode_raw_preview(self, path: Path) -> Tuple[np.ndarray, Optional[bytes], bool]:
        """
        Extract embedded JPEG preview from a RAW file in milliseconds.
        Returns (bgr_image, embedded_jpeg_bytes, orientation_already_applied).
        """
        if rawpy is None:
            raise RuntimeError("rawpy is not installed; cannot decode RAW files.")

        with rawpy.imread(str(path)) as raw:
            # Fast path: extract embedded JPEG or bitmap thumbnail
            try:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG and thumb.data:
                    arr = np.frombuffer(thumb.data, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if bgr is not None and bgr.size > 0:
                        return bgr, bytes(thumb.data), False
                    # Fallback decode via Pillow if cv2.imdecode fails
                    with Image.open(io.BytesIO(thumb.data)) as pil_img:
                        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
                        rgb = np.array(pil_img)
                        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), bytes(thumb.data), True

                if thumb.format == rawpy.ThumbFormat.BITMAP and thumb.data is not None:
                    rgb = np.asarray(thumb.data)
                    if rgb.ndim == 3 and rgb.shape[2] >= 3:
                        bgr = cv2.cvtColor(rgb[:, :, :3], cv2.COLOR_RGB2BGR)
                        return bgr, None, False
            except Exception as thumb_exc:
                logger.debug(
                    "Embedded thumbnail unavailable for %s (%s); falling back to half-size RAW decode.",
                    path.name,
                    thumb_exc,
                )

            # Fallback path: half-size fast RAW demosaic (rawpy auto-applies user_flip orientation)
            rgb = raw.postprocess(
                use_camera_wb=True,
                half_size=True,
                no_auto_bright=False,
                output_bps=8,
            )
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return bgr, None, True

    def _decode_jpeg_preview(self, path: Path) -> Tuple[np.ndarray, Optional[bytes], bool]:
        """Decode standard JPEG/image file reliably, handling unicode paths & EXIF orientation."""
        raw_bytes = path.read_bytes()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is not None and bgr.size > 0:
            return bgr, raw_bytes, False

        with Image.open(io.BytesIO(raw_bytes)) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
            rgb = np.array(pil_img)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), raw_bytes, True

    def load_for_analysis(
        self,
        path: Path,
        max_dim: int = 1600,
    ) -> Tuple[np.ndarray, ExifMetadata, bytes]:
        """
        Load preview image, EXIF metadata, and compact thumbnail bytes for AI scoring.
        Raises RuntimeError on unreadable or corrupted files.
        """
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

        try:
            if self.is_raw_file(path):
                bgr, embedded_jpeg, oriented = self._decode_raw_preview(path)
            else:
                bgr, embedded_jpeg, oriented = self._decode_jpeg_preview(path)
        except Exception as exc:
            raise RuntimeError(f"Failed to decode {path.name}: {exc}") from exc

        exif = self.extract_exif(path, embedded_jpeg_bytes=embedded_jpeg)
        if not oriented and exif.orientation != 1:
            bgr = _apply_exif_orientation_bgr(bgr, exif.orientation)

        exif.height, exif.width = bgr.shape[:2]
        analysis_bgr = _resize_max_dim(bgr, max_dim)
        thumb_bytes = _encode_thumbnail_jpeg(analysis_bgr, max_dim=160, quality=80)
        return analysis_bgr, exif, thumb_bytes

    def load_full_preview(
        self,
        path: Path,
        max_dim: Optional[int] = None,
    ) -> np.ndarray:
        """
        Load high-resolution RGB preview for Single View / 100% Loupe Zoom / Compare View.
        Uses a thread-safe LRU cache for instant navigation.
        """
        cache_key = (str(path), max_dim)
        with self._cache_lock:
            cached = self._preview_cache.get(cache_key)
            if cached is not None:
                self._preview_cache.move_to_end(cache_key)
                return cached

        if self.is_raw_file(path):
            bgr, embedded_jpeg, oriented = self._decode_raw_preview(path)
        else:
            bgr, embedded_jpeg, oriented = self._decode_jpeg_preview(path)

        if not oriented:
            exif = self.extract_exif(path, embedded_jpeg_bytes=embedded_jpeg)
            if exif.orientation != 1:
                bgr = _apply_exif_orientation_bgr(bgr, exif.orientation)

        if max_dim is not None:
            bgr = _resize_max_dim(bgr, max_dim)

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        with self._cache_lock:
            self._preview_cache[cache_key] = rgb
            self._preview_cache.move_to_end(cache_key)
            while len(self._preview_cache) > self._cache_size:
                self._preview_cache.popitem(last=False)

        return rgb
