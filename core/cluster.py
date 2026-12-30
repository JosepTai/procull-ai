"""Chronological burst clustering, visual similarity deduplication, and burst winner ranking."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .ai_scorer import hamming_distance
from .models import BurstGroup, CullSettings, CullStatus, PhotoItem

_BURST_TAGS = ("Burst Winner", "Burst Duplicate", "Burst Alternate")
_FATAL_TAGS = frozenset({"Eyes Closed", "Motion Blur", "Overexposed", "Underexposed", "Decode Error"})


class BurstClusterer:
    """
    Groups consecutive photos into BurstGroups by chronological window (<= 1.5s default)
    and/or visual similarity (dHash Hamming distance), then promotes the sharpest valid frame
    and tags inferior near-duplicates.
    """

    def __init__(self, settings: Optional[CullSettings] = None) -> None:
        self.settings = settings or CullSettings()

    @staticmethod
    def _has_fatal_flaw(item: PhotoItem, cfg: CullSettings) -> bool:
        if item.error_message:
            return True
        if item.metrics.eyes_closed and cfg.reject_closed_eyes:
            return True
        if cfg.reject_motion_blur and "Motion Blur" in item.reason_tags:
            return True
        if cfg.reject_bad_exposure and (
            "Overexposed" in item.reason_tags or "Underexposed" in item.reason_tags
        ):
            return True
        return "Decode Error" in item.reason_tags

    @staticmethod
    def _set_burst_status(photo: PhotoItem, new_status: CullStatus) -> None:
        """Apply burst winner/duplicate status without overwriting the base AI auto_status."""
        photo.status = new_status
        photo.star_rating = new_status.star_rating

    def cluster_and_rank(
        self,
        photos: List[PhotoItem],
        settings: Optional[CullSettings] = None,
    ) -> Tuple[List[BurstGroup], Dict[str, List[PhotoItem]]]:
        """
        Cluster photos in-place (updating burst_id, is_burst_winner, status, and reason_tags)
        and return (burst_groups, burst_map_by_id).
        """
        cfg = settings or self.settings
        if not photos:
            return [], {}

        # Reset prior burst annotations while respecting manual user overrides
        for photo in photos:
            photo.burst_id = None
            photo.is_burst_winner = False
            for tag in _BURST_TAGS:
                photo.remove_tag(tag)
            if photo.analyzed and not photo.user_override and not photo.error_message:
                self._set_burst_status(photo, photo.auto_status)

        # Sort chronologically by EXIF capture timestamp (fallback mtime, then filename)
        ordered = sorted(
            photos,
            key=lambda p: (p.effective_timestamp(), p.filename.lower()),
        )

        # Build raw clusters of consecutive photos
        raw_clusters: List[List[PhotoItem]] = [[ordered[0]]]
        for curr in ordered[1:]:
            prev = raw_clusters[-1][-1]

            prev_ts = prev.effective_timestamp()
            curr_ts = curr.effective_timestamp()
            dt = abs(curr_ts - prev_ts) if (prev_ts > 0 and curr_ts > 0) else float("inf")

            dhash_dist = hamming_distance(prev.metrics.dhash, curr.metrics.dhash)
            same_time_burst = dt <= cfg.burst_window_sec

            # Guard against degenerate near-uniform hashes (e.g. lens-cap black vs blown white)
            prev_bits = prev.metrics.dhash.bit_count() if prev.metrics.dhash is not None else 0
            curr_bits = curr.metrics.dhash.bit_count() if curr.metrics.dhash is not None else 0
            informative_hashes = (8 <= prev_bits <= 56) and (8 <= curr_bits <= 56)

            # Visually near-identical consecutive shots within a 60s window (or missing timestamps)
            same_visual_burst = (
                informative_hashes
                and dhash_dist <= cfg.dhash_similarity_threshold
                and (dt <= 60.0 or dt == float("inf"))
            )

            if same_time_burst or same_visual_burst:
                raw_clusters[-1].append(curr)
            else:
                raw_clusters.append([curr])

        burst_groups: List[BurstGroup] = []
        burst_map: Dict[str, List[PhotoItem]] = {}
        burst_counter = 1

        for cluster in raw_clusters:
            if len(cluster) < 2:
                continue

            burst_id = f"B{burst_counter:03d}"
            burst_counter += 1

            for item in cluster:
                item.burst_id = burst_id

            # Rank frames: valid (no fatal flaw) first, then highest AI score, then sharpest eye/global
            ranked = sorted(
                cluster,
                key=lambda p: (
                    0 if self._has_fatal_flaw(p, cfg) else 1,
                    p.ai_score,
                    p.metrics.eye_sharpness if p.metrics.eye_sharpness is not None else p.metrics.global_sharpness,
                ),
                reverse=True,
            )

            winner = ranked[0]
            winner_valid = (
                not self._has_fatal_flaw(winner, cfg)
                and winner.ai_score >= cfg.review_score_threshold
            )

            if winner_valid:
                winner.is_burst_winner = True
                winner.add_tag("Burst Winner")
                if not winner.user_override:
                    self._set_burst_status(winner, CullStatus.TOP_PICK)

                for other in ranked[1:]:
                    dist_to_winner = hamming_distance(winner.metrics.dhash, other.metrics.dhash)
                    other_fatal = self._has_fatal_flaw(other, cfg)
                    near_duplicate = dist_to_winner <= (cfg.dhash_similarity_threshold + 4)
                    if other_fatal or near_duplicate or (winner.ai_score - other.ai_score) >= 8.0:
                        other.add_tag("Burst Duplicate")
                        if not other.user_override:
                            if other_fatal or cfg.reject_burst_duplicates:
                                self._set_burst_status(other, CullStatus.REJECT)
                            elif other.status == CullStatus.TOP_PICK:
                                self._set_burst_status(other, CullStatus.REVIEW)
                    else:
                        other.add_tag("Burst Alternate")
                        if not other.user_override and other.status == CullStatus.TOP_PICK:
                            self._set_burst_status(other, CullStatus.REVIEW)
            else:
                for other in ranked[1:]:
                    other.add_tag("Burst Duplicate")
                    if not other.user_override and cfg.reject_burst_duplicates:
                        self._set_burst_status(other, CullStatus.REJECT)

            times = [p.exif.timestamp for p in cluster if p.exif.timestamp is not None]
            group = BurstGroup(
                burst_id=burst_id,
                photo_paths=[p.path for p in cluster],
                winner_path=winner.path if winner_valid else None,
                start_time=min(times) if times else None,
                end_time=max(times) if times else None,
            )
            burst_groups.append(group)
            burst_map[burst_id] = cluster

        from .ai_scorer import AIScorer

        for photo in photos:
            if photo.analyzed:
                photo.evaluation_summary = AIScorer.build_evaluation_summary(photo)

        return burst_groups, burst_map
