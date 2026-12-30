"""Non-destructive Adobe XMP sidecar writer and CSV/JSON AI Cull List exporter."""

from __future__ import annotations

import base64
import csv
import html as html_lib
import json
import logging
import os
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .models import BurstGroup, CullSettings, CullStatus, PhotoItem

logger = logging.getLogger(__name__)

# Standard Adobe XMP namespace URIs
NS_X = "adobe:ns:meta/"
NS_RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
NS_XMP = "http://ns.adobe.com/xap/1.0/"
NS_DC = "http://purl.org/dc/elements/1.1/"
NS_PHOTOSHOP = "http://ns.adobe.com/photoshop/1.0/"
NS_CRS = "http://ns.adobe.com/camera-raw-settings/1.0/"
NS_AUX = "http://ns.adobe.com/exif/1.0/aux/"
NS_EXIF = "http://ns.adobe.com/exif/1.0/"
NS_TIFF = "http://ns.adobe.com/tiff/1.0/"
NS_XMPMM = "http://ns.adobe.com/xap/1.0/mm/"

_STANDARD_NAMESPACES = {
    "x": NS_X,
    "rdf": NS_RDF,
    "xmp": NS_XMP,
    "dc": NS_DC,
    "photoshop": NS_PHOTOSHOP,
    "crs": NS_CRS,
    "aux": NS_AUX,
    "exif": NS_EXIF,
    "tiff": NS_TIFF,
    "xmpMM": NS_XMPMM,
}

for _prefix, _uri in _STANDARD_NAMESPACES.items():
    ET.register_namespace(_prefix, _uri)

_XPACKET_HEADER = '<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>'
_XPACKET_TRAILER = '<?xpacket end="w"?>'

ProgressCallback = Callable[[int, int, str], None]


@dataclass
class ExportSummary:
    xmp_written: int = 0
    xmp_updated: int = 0
    xmp_failed: List[Tuple[str, str]] = None  # type: ignore[assignment]
    csv_path: Optional[Path] = None
    json_path: Optional[Path] = None
    html_path: Optional[Path] = None

    def __post_init__(self) -> None:
        if self.xmp_failed is None:
            self.xmp_failed = []


@dataclass
class CopySelectedSummary:
    destination_dir: Path
    total_selected: int = 0
    copied_files: int = 0
    copied_xmp: int = 0
    verified_count: int = 0
    failed_files: List[Tuple[str, str]] = None  # type: ignore[assignment]
    copied_paths: List[Path] = None  # type: ignore[assignment]
    html_path: Optional[Path] = None
    csv_path: Optional[Path] = None
    json_path: Optional[Path] = None

    def __post_init__(self) -> None:
        if self.failed_files is None:
            self.failed_files = []
        if self.copied_paths is None:
            self.copied_paths = []


class CullExporter:
    """Writes non-destructive .xmp sidecars next to RAW/JPEG files plus CSV & JSON reports."""

    @staticmethod
    def sidecar_path_for(photo_path: Path) -> Path:
        return photo_path.with_suffix(".xmp")

    @staticmethod
    def _register_existing_namespaces(raw_xml: str) -> None:
        """Preserve any custom XML namespace prefixes already declared in an existing XMP file."""
        for prefix, uri in re.findall(r'xmlns:([A-Za-z0-9_\-]+)="([^"]+)"', raw_xml):
            try:
                ET.register_namespace(prefix, uri)
            except ValueError:
                pass

    @classmethod
    def _build_fresh_xmp(cls, rating: int, label: str, modify_iso: str) -> str:
        """Create a clean, Adobe Lightroom & Capture One compatible XMP sidecar document."""
        return (
            f"{_XPACKET_HEADER}\n"
            f'<x:xmpmeta xmlns:x="{NS_X}" x:xmptk="ProCull AI 1.0">\n'
            f' <rdf:RDF xmlns:rdf="{NS_RDF}">\n'
            f'  <rdf:Description rdf:about=""\n'
            f'    xmlns:xmp="{NS_XMP}"\n'
            f'    xmp:Rating="{rating}"\n'
            f'    xmp:Label="{label}"\n'
            f'    xmp:CreatorTool="ProCull AI"\n'
            f'    xmp:MetadataDate="{modify_iso}">\n'
            f'   <xmp:Rating>{rating}</xmp:Rating>\n'
            f'   <xmp:Label>{label}</xmp:Label>\n'
            f'  </rdf:Description>\n'
            f' </rdf:RDF>\n'
            f'</x:xmpmeta>\n'
            f"{_XPACKET_TRAILER}\n"
        )

    @classmethod
    def write_xmp_sidecar(cls, photo: PhotoItem) -> Tuple[Path, bool]:
        """
        Write or update `<filename>.xmp` next to `photo.path` without touching the original file.
        Preserves all existing XMP tags/edits if a sidecar already exists.
        Returns (sidecar_path, was_existing_updated).
        """
        sidecar_path = cls.sidecar_path_for(photo.path)
        rating = photo.status.star_rating
        label = photo.status.xmp_label
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        if sidecar_path.exists():
            try:
                raw_text = sidecar_path.read_text(encoding="utf-8", errors="replace")
                cls._register_existing_namespaces(raw_text)

                # Strip xpacket processing instructions before ElementTree parsing
                xml_body = re.sub(r"<\?xpacket[^>]*\?>", "", raw_text).strip()
                root = ET.fromstring(xml_body)

                rdf_tag = f"{{{NS_RDF}}}RDF"
                desc_tag = f"{{{NS_RDF}}}Description"
                rating_tag = f"{{{NS_XMP}}}Rating"
                label_tag = f"{{{NS_XMP}}}Label"
                meta_date_tag = f"{{{NS_XMP}}}MetadataDate"

                rdf_el = root.find(rdf_tag) if root.tag != rdf_tag else root
                if rdf_el is None:
                    rdf_el = ET.SubElement(root, rdf_tag)

                desc_el = rdf_el.find(desc_tag)
                if desc_el is None:
                    desc_el = ET.SubElement(rdf_el, desc_tag)
                    desc_el.set(f"{{{NS_RDF}}}about", "")

                # Update attributes (standard Adobe Lightroom / Camera Raw convention)
                desc_el.set(rating_tag, str(rating))
                desc_el.set(label_tag, label)
                desc_el.set(meta_date_tag, now_iso)

                # Also update or create child elements if already present, keeping XML consistent
                rating_child = desc_el.find(rating_tag)
                if rating_child is not None:
                    rating_child.text = str(rating)

                label_child = desc_el.find(label_tag)
                if label_child is not None:
                    label_child.text = label

                ET.indent(root, space=" ")
                serialized = ET.tostring(root, encoding="unicode", xml_declaration=False)
                output = f"{_XPACKET_HEADER}\n{serialized}\n{_XPACKET_TRAILER}\n"
                sidecar_path.write_text(output, encoding="utf-8")
                return sidecar_path, True
            except Exception as exc:
                logger.warning(
                    "Existing XMP %s was malformed (%s); regenerating clean XMP sidecar.",
                    sidecar_path.name,
                    exc,
                )

        # Fresh XMP document (uses canonical attribute form without duplicate child conflicts)
        fresh_xml = (
            f"{_XPACKET_HEADER}\n"
            f'<x:xmpmeta xmlns:x="{NS_X}" x:xmptk="ProCull AI 1.0">\n'
            f' <rdf:RDF xmlns:rdf="{NS_RDF}">\n'
            f'  <rdf:Description rdf:about=""\n'
            f'    xmlns:xmp="{NS_XMP}"\n'
            f'    xmp:Rating="{rating}"\n'
            f'    xmp:Label="{label}"\n'
            f'    xmp:CreatorTool="ProCull AI"\n'
            f'    xmp:MetadataDate="{now_iso}"/>\n'
            f' </rdf:RDF>\n'
            f'</x:xmpmeta>\n'
            f"{_XPACKET_TRAILER}\n"
        )
        sidecar_path.write_text(fresh_xml, encoding="utf-8")
        return sidecar_path, False

    @staticmethod
    def write_csv_report(photos: List[PhotoItem], output_dir: Path) -> Path:
        """Generate ai_cull_list.csv summarizing all culled photos, scores, and tags."""
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "ai_cull_list.csv"

        fieldnames = [
            "filename",
            "path",
            "status",
            "star_rating",
            "xmp_label",
            "ai_score",
            "burst_id",
            "is_burst_winner",
            "reason_tags",
            "evaluation_summary",
            "timestamp",
            "focal_length",
            "aperture",
            "shutter_speed",
            "iso",
            "global_sharpness",
            "eye_sharpness",
            "min_ear",
            "eyes_closed",
            "highlight_clip_pct",
            "shadow_clip_pct",
            "user_override",
            "error_message",
        ]

        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for photo in photos:
                writer.writerow(
                    {
                        "filename": photo.filename,
                        "path": str(photo.path),
                        "status": photo.status.value,
                        "star_rating": photo.star_rating,
                        "xmp_label": photo.status.xmp_label,
                        "ai_score": round(photo.ai_score, 2),
                        "burst_id": photo.burst_id or "",
                        "is_burst_winner": photo.is_burst_winner,
                        "reason_tags": "; ".join(photo.reason_tags),
                        "evaluation_summary": photo.evaluation_summary,
                        "timestamp": photo.exif.format_timestamp(),
                        "focal_length": photo.exif.format_focal_length(),
                        "aperture": photo.exif.format_aperture(),
                        "shutter_speed": photo.exif.format_shutter(),
                        "iso": photo.exif.iso if photo.exif.iso is not None else "",
                        "global_sharpness": round(photo.metrics.global_sharpness, 2),
                        "eye_sharpness": (
                            round(photo.metrics.eye_sharpness, 2)
                            if photo.metrics.eye_sharpness is not None
                            else ""
                        ),
                        "min_ear": (
                            round(photo.metrics.min_ear, 4)
                            if photo.metrics.min_ear is not None
                            else ""
                        ),
                        "eyes_closed": photo.metrics.eyes_closed,
                        "highlight_clip_pct": round(photo.metrics.highlight_clip_pct, 2),
                        "shadow_clip_pct": round(photo.metrics.shadow_clip_pct, 2),
                        "user_override": photo.user_override,
                        "error_message": photo.error_message or "",
                    }
                )
        return csv_path

    @staticmethod
    def write_json_report(
        photos: List[PhotoItem],
        output_dir: Path,
        burst_groups: Optional[List[BurstGroup]] = None,
        settings: Optional[CullSettings] = None,
    ) -> Path:
        """Generate ai_cull_list.json summarizing kept/rejected files, burst groups, and metrics."""
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / "ai_cull_list.json"

        counts = {
            "total": len(photos),
            "top_picks": sum(1 for p in photos if p.status == CullStatus.TOP_PICK),
            "review": sum(1 for p in photos if p.status == CullStatus.REVIEW),
            "reject": sum(1 for p in photos if p.status == CullStatus.REJECT),
            "burst_groups": len(burst_groups) if burst_groups else 0,
        }

        payload: Dict[str, object] = {
            "generator": "ProCull AI",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "summary": counts,
            "settings": {
                "burst_window_sec": settings.burst_window_sec if settings else 1.5,
                "blur_sensitivity": settings.blur_sensitivity if settings else 1.0,
                "ear_closed_threshold": settings.ear_closed_threshold if settings else 0.20,
                "exposure_clip_threshold_pct": (
                    settings.exposure_clip_threshold_pct if settings else 15.0
                ),
            },
            "kept_files": [p.filename for p in photos if p.status == CullStatus.TOP_PICK],
            "review_files": [p.filename for p in photos if p.status == CullStatus.REVIEW],
            "rejected_files": [p.filename for p in photos if p.status == CullStatus.REJECT],
            "burst_groups": [g.to_dict() for g in (burst_groups or [])],
            "photos": [p.to_dict() for p in photos],
        }

        json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return json_path

    @staticmethod
    def write_mobile_html_report(
        photos: List[PhotoItem],
        output_dir: Path,
        burst_groups: Optional[List[BurstGroup]] = None,
    ) -> Path:
        """Generate a 100% offline, mobile-friendly HTML gallery with embedded thumbnails and AI verdicts."""
        output_dir.mkdir(parents=True, exist_ok=True)
        html_path = output_dir / "mobile_review.html"

        records = []
        for p in photos:
            thumb_b64 = (
                base64.b64encode(p.thumbnail_bytes).decode("ascii")
                if p.thumbnail_bytes
                else ""
            )
            records.append(
                {
                    "filename": p.filename,
                    "status": p.status.value,
                    "status_label": p.status.display_name,
                    "stars": p.star_rating,
                    "xmp_label": p.status.xmp_label,
                    "score": round(p.ai_score, 1),
                    "burst_id": p.burst_id or "",
                    "is_burst_winner": p.is_burst_winner,
                    "tags": list(p.reason_tags),
                    "summary": p.evaluation_summary or "",
                    "exif": p.exif.summary_string(),
                    "timestamp": p.exif.format_timestamp(),
                    "thumb": f"data:image/jpeg;base64,{thumb_b64}" if thumb_b64 else "",
                }
            )

        data_json = json.dumps(records, ensure_ascii=False).replace("</", "<\\/")
        title_esc = html_lib.escape(f"ProCull AI Review — {output_dir.name}")
        burst_count = len(burst_groups) if burst_groups else 0

        doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{title_esc}</title>
<style>
  :root {{ --bg:#18181b; --card:#27272a; --border:#3f3f46; --fg:#f4f4f5; --muted:#a1a1aa; --green:#22c55e; --yellow:#eab308; --red:#ef4444; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--fg); font-size:14px; }}
  .wrap {{ max-width:960px; margin:0 auto; padding:12px; }}
  header {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px; margin-bottom:12px; }}
  h1 {{ margin:0 0 4px; font-size:16px; }}
  .sub {{ color:var(--muted); font-size:12px; }}
  .tabs {{ display:flex; gap:6px; overflow-x:auto; margin-top:10px; padding-bottom:2px; }}
  .tab {{ background:#18181b; color:var(--muted); border:1px solid var(--border); border-radius:8px; padding:6px 10px; font-size:12px; font-weight:600; white-space:nowrap; cursor:pointer; }}
  .tab.active {{ background:#3f3f46; color:#fff; border-color:#71717a; }}
  .grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); gap:10px; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; overflow:hidden; display:flex; flex-direction:column; }}
  .thumb {{ width:100%; aspect-ratio:4/3; object-fit:cover; background:#121215; display:block; }}
  .body {{ padding:10px; display:flex; flex-direction:column; gap:6px; }}
  .row {{ display:flex; justify-content:space-between; align-items:center; gap:8px; }}
  .fname {{ font-weight:700; font-size:13px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }}
  .pill {{ font-size:11px; font-weight:700; padding:2px 8px; border-radius:999px; border:1px solid currentColor; white-space:nowrap; }}
  .TOP_PICK {{ color:var(--green); }} .REVIEW {{ color:var(--yellow); }} .REJECT {{ color:var(--red); }}
  .verdict {{ font-size:12px; line-height:1.4; color:#e4e4e7; }}
  .exif {{ font-size:11px; color:var(--muted); font-family:monospace; }}
  .tags {{ display:flex; flex-wrap:wrap; gap:4px; }}
  .tag {{ font-size:11px; padding:2px 6px; border-radius:6px; background:#18181b; border:1px solid var(--border); color:#d4d4d8; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{title_esc}</h1>
    <div class="sub">100% Offline Mobile Cull Report · {len(photos)} photos · {burst_count} burst groups</div>
    <div class="tabs" id="tabs"></div>
  </header>
  <div class="grid" id="grid"></div>
</div>
<script>
const PHOTOS = {data_json};
let activeFilter = "ALL";
function renderTabs() {{
  const counts = {{
    ALL: PHOTOS.length,
    TOP_PICK: PHOTOS.filter(p => p.status === "TOP_PICK").length,
    REVIEW: PHOTOS.filter(p => p.status === "REVIEW").length,
    REJECT: PHOTOS.filter(p => p.status === "REJECT").length
  }};
  const defs = [["ALL","All"],["TOP_PICK","★5 Top Picks"],["REVIEW","★3 Review"],["REJECT","✕ Reject"]];
  const el = document.getElementById("tabs");
  el.innerHTML = "";
  defs.forEach(([k, label]) => {{
    const b = document.createElement("button");
    b.className = "tab" + (activeFilter === k ? " active" : "");
    b.textContent = label + " (" + counts[k] + ")";
    b.onclick = () => {{ activeFilter = k; renderTabs(); renderGrid(); }};
    el.appendChild(b);
  }});
}}
function renderGrid() {{
  const list = activeFilter === "ALL" ? PHOTOS : PHOTOS.filter(p => p.status === activeFilter);
  const grid = document.getElementById("grid");
  grid.innerHTML = list.map(p => {{
    const img = p.thumb ? `<img class="thumb" src="${{p.thumb}}" alt="${{p.filename}}" loading="lazy" />` : `<div class="thumb"></div>`;
    const burst = p.burst_id ? ` · ${{p.burst_id}}${{p.is_burst_winner ? " ★" : ""}}` : "";
    const tags = (p.tags || []).map(t => `<span class="tag">${{t}}</span>`).join("");
    return `<article class="card">${{img}}<div class="body">
      <div class="row"><span class="fname">${{p.filename}}</span><span class="pill ${{p.status}}">AI ${{p.score}} · ${{p.status_label}}</span></div>
      <div class="exif">${{p.exif}}${{burst}}</div>
      <div class="verdict">${{p.summary || "Evaluated by ProCull AI."}}</div>
      <div class="tags">${{tags}}</div>
    </div></article>`;
  }}).join("");
}}
renderTabs();
renderGrid();
</script>
</body>
</html>
"""
        html_path.write_text(doc, encoding="utf-8")
        return html_path

    @classmethod
    def _copy_file_verified(cls, src: Path, dst: Path, verify_size: bool = True) -> None:
        """Stream-copy src to dst, preserve timestamps, and verify byte count."""
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_stat = src.stat()
        with src.open("rb") as f_src, dst.open("wb") as f_dst:
            shutil.copyfileobj(f_src, f_dst, length=4 * 1024 * 1024)
        try:
            os.utime(dst, (src_stat.st_atime, src_stat.st_mtime))
        except OSError:
            pass
        if verify_size and dst.stat().st_size != src_stat.st_size:
            dst.unlink(missing_ok=True)
            raise IOError(f"Size mismatch copying {src.name} -> {dst}")

    @staticmethod
    def _unique_dest_path(target_dir: Path, filename: str) -> Path:
        candidate = target_dir / filename
        if not candidate.exists():
            return candidate
        stem = Path(filename).stem
        suffix = Path(filename).suffix
        idx = 1
        while True:
            alt = target_dir / f"{stem}_{idx:02d}{suffix}"
            if not alt.exists():
                return alt
            idx += 1

    def copy_selected_files(
        self,
        photos: List[PhotoItem],
        destination_dir: Path,
        statuses: Sequence[CullStatus] = (CullStatus.TOP_PICK,),
        organize_by_status: bool = False,
        include_xmp: bool = True,
        verify_size: bool = True,
        generate_reports: bool = True,
        burst_groups: Optional[List[BurstGroup]] = None,
        settings: Optional[CullSettings] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> CopySelectedSummary:
        """
        Non-destructively copy selected photos (e.g. TOP_PICK or TOP_PICK+REVIEW) to a separate folder.
        Originals are never altered or deleted.
        """
        destination_dir.mkdir(parents=True, exist_ok=True)
        allowed = set(statuses)
        selected = [p for p in photos if p.status in allowed and p.path.exists()]

        summary = CopySelectedSummary(
            destination_dir=destination_dir,
            total_selected=len(selected),
        )
        folder_names = {
            CullStatus.TOP_PICK: "Top_Picks",
            CullStatus.REVIEW: "Review",
            CullStatus.REJECT: "Rejected",
        }

        total = len(selected)
        for idx, photo in enumerate(selected, start=1):
            sub_dir = (
                destination_dir / folder_names[photo.status]
                if organize_by_status
                else destination_dir
            )
            dst_path = self._unique_dest_path(sub_dir, photo.filename)
            try:
                self._copy_file_verified(photo.path, dst_path, verify_size=verify_size)
                summary.copied_files += 1
                summary.copied_paths.append(dst_path)
                if verify_size:
                    summary.verified_count += 1

                if include_xmp:
                    # Ensure an up-to-date XMP sidecar exists alongside the copied photo
                    src_xmp = self.sidecar_path_for(photo.path)
                    if not src_xmp.exists():
                        self.write_xmp_sidecar(photo)
                    if src_xmp.exists():
                        dst_xmp = dst_path.with_suffix(".xmp")
                        self._copy_file_verified(src_xmp, dst_xmp, verify_size=verify_size)
                        summary.copied_xmp += 1
            except Exception as exc:
                logger.error("Failed copying selected file %s: %s", photo.path, exc)
                summary.failed_files.append((photo.filename, str(exc)))

            if progress_callback and (idx % 5 == 0 or idx == total):
                progress_callback(idx, total, f"Copied {photo.filename} ({idx}/{total})")

        if generate_reports and selected:
            summary.csv_path = self.write_csv_report(selected, destination_dir)
            summary.json_path = self.write_json_report(
                selected,
                destination_dir,
                burst_groups=burst_groups,
                settings=settings,
            )
            summary.html_path = self.write_mobile_html_report(
                selected,
                destination_dir,
                burst_groups=burst_groups,
            )

        return summary

    def export_all(
        self,
        photos: List[PhotoItem],
        report_dir: Path,
        burst_groups: Optional[List[BurstGroup]] = None,
        settings: Optional[CullSettings] = None,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> ExportSummary:
        """Write XMP sidecars next to every photo and generate CSV, JSON & mobile HTML cull lists."""
        summary = ExportSummary()
        total = len(photos)

        for idx, photo in enumerate(photos, start=1):
            try:
                _, updated = self.write_xmp_sidecar(photo)
                if updated:
                    summary.xmp_updated += 1
                else:
                    summary.xmp_written += 1
            except Exception as exc:
                logger.error("Failed writing XMP for %s: %s", photo.path, exc)
                summary.xmp_failed.append((photo.filename, str(exc)))

            if progress_callback and (idx % 10 == 0 or idx == total):
                progress_callback(idx, total, f"Exported XMP ({idx}/{total})")

        summary.csv_path = self.write_csv_report(photos, report_dir)
        summary.json_path = self.write_json_report(
            photos,
            report_dir,
            burst_groups=burst_groups,
            settings=settings,
        )
        summary.html_path = self.write_mobile_html_report(
            photos,
            report_dir,
            burst_groups=burst_groups,
        )
        return summary
