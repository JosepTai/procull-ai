"""Smart Ingest engine: dual-drive copy, sequential renaming, timestamp preservation, and size verification."""

from __future__ import annotations

import logging
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .models import IngestConfig, IngestResult, SUPPORTED_EXTENSIONS
from .raw_loader import RawLoader

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[int, int, str], None]
CancelCheck = Callable[[], bool]


def sanitize_shoot_name(name: str) -> str:
    """Convert user-supplied shoot name into a clean filesystem-safe token."""
    cleaned = name.strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9_\-]", "", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_-")
    return cleaned or "Shoot"


class SmartIngester:
    """Copies and verifies RAW/JPEG files from SD cards to primary + optional backup folders."""

    CHUNK_SIZE = 4 * 1024 * 1024  # 4 MB streaming buffer for fast SD card throughput

    def __init__(self, loader: Optional[RawLoader] = None) -> None:
        self._loader = loader or RawLoader()

    @staticmethod
    def discover_files(source_dir: Path, recursive: bool = True) -> List[Path]:
        """Find all supported RAW and JPEG files inside source_dir."""
        if not source_dir.exists() or not source_dir.is_dir():
            return []

        iterator = source_dir.rglob("*") if recursive else source_dir.iterdir()
        files: List[Path] = []
        for entry in iterator:
            try:
                if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
                    # Skip hidden macOS resource forks like ._IMG_0001.ARW
                    if entry.name.startswith("._"):
                        continue
                    files.append(entry)
            except OSError:
                continue

        files.sort(key=lambda p: (p.name.lower(), str(p).lower()))
        return files

    @classmethod
    def _copy_and_verify(
        cls,
        src: Path,
        dst: Path,
        verify_size: bool = True,
        preserve_timestamps: bool = True,
    ) -> None:
        """Stream-copy src to dst, preserve timestamps, and verify byte count."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_stat = src.stat()

        with src.open("rb") as f_src, dst.open("wb") as f_dst:
            shutil.copyfileobj(f_src, f_dst, length=cls.CHUNK_SIZE)

        if preserve_timestamps:
            try:
                os.utime(dst, (src_stat.st_atime, src_stat.st_mtime))
            except OSError as exc:
                logger.warning("Could not preserve timestamps on %s: %s", dst, exc)

        if verify_size:
            dst_size = dst.stat().st_size
            if dst_size != src_stat.st_size:
                try:
                    dst.unlink(missing_ok=True)
                except OSError:
                    pass
                raise IOError(
                    f"Size verification failed for {dst.name}: "
                    f"expected {src_stat.st_size} bytes, got {dst_size} bytes"
                )

    def _next_available_name(
        self,
        date_str: str,
        safe_shoot: str,
        counter: int,
        ext: str,
        primary_dir: Path,
        backup_dir: Optional[Path],
    ) -> Tuple[str, int]:
        """Generate YYYY-MM-DD_<ShootName>_<0001>.<ext> without clobbering existing files."""
        while True:
            candidate = f"{date_str}_{safe_shoot}_{counter:04d}{ext}"
            primary_target = primary_dir / candidate
            backup_target = (backup_dir / candidate) if backup_dir else None
            if not primary_target.exists() and (backup_target is None or not backup_target.exists()):
                return candidate, counter + 1
            counter += 1

    def ingest(
        self,
        config: IngestConfig,
        progress_callback: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> IngestResult:
        """
        Execute Smart Ingest from source_dir to primary_dest_dir and optional secondary_backup_dir.
        Preserves RAW+JPG pairing numbers when a RAW and JPG share the same source stem in the same folder.
        """
        result = IngestResult()

        if not config.source_dir.exists() or not config.source_dir.is_dir():
            raise FileNotFoundError(f"Source directory does not exist: {config.source_dir}")

        files = self.discover_files(config.source_dir, recursive=config.recursive)
        result.total_found = len(files)
        if not files:
            return result

        config.primary_dest_dir.mkdir(parents=True, exist_ok=True)
        if config.secondary_backup_dir is not None:
            config.secondary_backup_dir.mkdir(parents=True, exist_ok=True)

        safe_shoot = sanitize_shoot_name(config.shoot_name)

        # Read capture datetimes so sequential numbering follows chronological shooting order
        stamped: List[Tuple[datetime, Path]] = []
        for idx, path in enumerate(files):
            if cancel_check and cancel_check():
                result.cancelled = True
                return result
            dt = self._loader.extract_capture_datetime(path)
            stamped.append((dt, path))
            if progress_callback and idx % 25 == 0:
                progress_callback(0, len(files), f"Reading dates ({idx + 1}/{len(files)})...")

        stamped.sort(key=lambda item: (item[0], item[1].stem.lower(), item[1].suffix.lower()))

        counter = 1
        # Keep RAW+JPG pairs that share (parent_dir, stem.lower()) on the same sequence number
        pair_base_map: Dict[Tuple[Path, str], str] = {}

        for idx, (capture_dt, src_path) in enumerate(stamped, start=1):
            if cancel_check and cancel_check():
                result.cancelled = True
                break

            date_str = capture_dt.strftime("%Y-%m-%d")
            ext = src_path.suffix  # Preserve original extension case (.ARW, .CR3, .JPG, etc.)
            pair_key = (src_path.parent, src_path.stem.lower())

            if pair_key in pair_base_map:
                paired_stem = pair_base_map[pair_key]
                target_name = f"{paired_stem}{ext}"
                if (config.primary_dest_dir / target_name).exists() or (
                    config.secondary_backup_dir is not None
                    and (config.secondary_backup_dir / target_name).exists()
                ):
                    target_name, counter = self._next_available_name(
                        date_str,
                        safe_shoot,
                        counter,
                        ext,
                        config.primary_dest_dir,
                        config.secondary_backup_dir,
                    )
            else:
                target_name, counter = self._next_available_name(
                    date_str,
                    safe_shoot,
                    counter,
                    ext,
                    config.primary_dest_dir,
                    config.secondary_backup_dir,
                )
                pair_base_map[pair_key] = Path(target_name).stem

            primary_dst = config.primary_dest_dir / target_name
            backup_dst = (
                config.secondary_backup_dir / target_name
                if config.secondary_backup_dir is not None
                else None
            )

            try:
                self._copy_and_verify(
                    src_path,
                    primary_dst,
                    verify_size=config.verify_size,
                    preserve_timestamps=config.preserve_timestamps,
                )
                result.copied_primary += 1
                result.destination_files.append(primary_dst)

                if backup_dst is not None:
                    self._copy_and_verify(
                        src_path,
                        backup_dst,
                        verify_size=config.verify_size,
                        preserve_timestamps=config.preserve_timestamps,
                    )
                    result.copied_backup += 1

                if config.verify_size:
                    result.verified_count += 1

            except Exception as exc:
                logger.error("Failed to ingest %s: %s", src_path, exc)
                result.failed_files.append((str(src_path), str(exc)))

            if progress_callback:
                progress_callback(
                    idx,
                    len(stamped),
                    f"Copied {src_path.name} → {target_name}",
                )

        return result
