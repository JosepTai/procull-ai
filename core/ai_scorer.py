"""Local AI & Computer Vision scoring engine for ProCull AI.

Evaluates every photo offline using:
- MediaPipe FaceMesh (with automatic OpenCV Haar cascade fallback) for face/eye detection,
  Eye Aspect Ratio (EAR) blink detection, and localized eye sharpness (weighted 2x).
- Adaptive Laplacian variance for global sharpness / motion blur detection.
- Luminance histogram clipping analysis for over/underexposure detection.
- 64-bit perceptual difference hash (dHash) for visual duplicate detection.
"""

from __future__ import annotations

import logging
import math
import threading
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import cv2
import numpy as np

from .models import AIMetrics, CullSettings, CullStatus, PhotoItem

logger = logging.getLogger(__name__)

# MediaPipe FaceMesh 6-point eye landmark indices for EAR calculation
_MP_LEFT_EYE_IDX = (33, 160, 158, 133, 153, 144)
_MP_RIGHT_EYE_IDX = (362, 385, 387, 263, 373, 380)


def compute_dhash(image_bgr: np.ndarray, hash_size: int = 8) -> int:
    """Compute a 64-bit perceptual difference hash (dHash) for near-duplicate detection."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = diff.flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(hash_a: Optional[int], hash_b: Optional[int]) -> int:
    """Compute bitwise Hamming distance between two 64-bit dHash integers."""
    if hash_a is None or hash_b is None:
        return 64
    return (hash_a ^ hash_b).bit_count()


def _euclidean(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _compute_ear_6pt(pts: List[Tuple[float, float]]) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 ordered eye landmarks."""
    p1, p2, p3, p4, p5, p6 = pts
    horiz = _euclidean(p1, p4)
    if horiz <= 1e-6:
        return 0.0
    vert = _euclidean(p2, p6) + _euclidean(p3, p5)
    return vert / (2.0 * horiz)


def _normalize_laplacian_score(lap_var: float, reference_sharp: float = 420.0) -> float:
    """Map raw Laplacian variance onto a perceptual 0-100 sharpness score using log scaling."""
    if lap_var <= 0.0:
        return 0.0
    # Log curve separates subtle focus differences cleanly without saturating early
    norm = math.log1p(lap_var) / math.log1p(reference_sharp)
    return float(max(0.0, min(100.0, norm * 100.0)))


@dataclass
class _FaceEyeAnalysis:
    face_count: int = 0
    eyes_detected: bool = False
    min_ear: Optional[float] = None
    eye_laplacian_var: Optional[float] = None
    focus_point: Optional[Tuple[float, float]] = None
    face_boxes: List[Tuple[float, float, float, float]] = None  # type: ignore[assignment]
    eye_boxes: List[Tuple[float, float, float, float]] = None  # type: ignore[assignment]
    backend: str = "none"

    def __post_init__(self) -> None:
        if self.face_boxes is None:
            self.face_boxes = []
        if self.eye_boxes is None:
            self.eye_boxes = []


class _ThreadLocalFaceBackend:
    """Thread-safe wrapper managing MediaPipe FaceMesh with automatic OpenCV Haar fallback."""

    def __init__(self) -> None:
        self._local = threading.local()
        self._mediapipe_available = self._probe_mediapipe()

    @staticmethod
    def _probe_mediapipe() -> bool:
        try:
            import mediapipe as mp  # type: ignore

            solutions = getattr(mp, "solutions", None)
            if solutions is None or not hasattr(solutions, "face_mesh"):
                logger.info(
                    "MediaPipe legacy solutions.face_mesh API unavailable; "
                    "activating OpenCV Haar face & eye cascade fallback."
                )
                return False
            # Test instantiation once to confirm native runtime compatibility
            mesh = solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
            )
            mesh.close()
            return True
        except Exception as exc:
            logger.info(
                "MediaPipe FaceMesh initialization failed (%s); "
                "activating OpenCV Haar face & eye cascade fallback.",
                exc,
            )
            return False

    @property
    def backend_name(self) -> str:
        return "mediapipe" if self._mediapipe_available else "opencv_haar"

    def _get_mediapipe_mesh(self):
        mesh = getattr(self._local, "mp_mesh", None)
        if mesh is None and self._mediapipe_available:
            try:
                import mediapipe as mp  # type: ignore

                mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=5,
                    refine_landmarks=True,
                    min_detection_confidence=0.5,
                )
                self._local.mp_mesh = mesh
            except Exception as exc:
                logger.warning("MediaPipe worker init failed, falling back to Haar: %s", exc)
                self._mediapipe_available = False
                return None
        return mesh

    def _get_haar_cascades(
        self,
    ) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
        cascades = getattr(self._local, "haar_cascades", None)
        if cascades is None:
            if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
                cascades = (None, None, None)
            else:
                base = cv2.data.haarcascades
                face_cc = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
                eye_cc = cv2.CascadeClassifier(base + "haarcascade_eye.xml")
                eye_glass_path = base + "haarcascade_eye_tree_eyeglasses.xml"
                eye_glass_cc = cv2.CascadeClassifier(eye_glass_path)
                if eye_glass_cc.empty():
                    eye_glass_cc = None
                cascades = (face_cc, eye_cc, eye_glass_cc)
            self._local.haar_cascades = cascades
        return cascades

    def analyze(self, image_bgr: np.ndarray, gray: np.ndarray) -> _FaceEyeAnalysis:
        if self._mediapipe_available:
            mesh = self._get_mediapipe_mesh()
            if mesh is not None:
                try:
                    return self._analyze_mediapipe(mesh, image_bgr, gray)
                except Exception as exc:
                    logger.debug("MediaPipe inference error (%s); falling back to Haar.", exc)
        return self._analyze_opencv_haar(gray)

    def _analyze_mediapipe(
        self,
        mesh,
        image_bgr: np.ndarray,
        gray: np.ndarray,
    ) -> _FaceEyeAnalysis:
        h, w = image_bgr.shape[:2]
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        res = mesh.process(rgb)

        out = _FaceEyeAnalysis(backend="mediapipe")
        if not res.multi_face_landmarks:
            return out

        out.face_count = len(res.multi_face_landmarks)
        ears: List[float] = []
        eye_vars: List[float] = []
        primary_face_area = -1.0

        for face_lm in res.multi_face_landmarks:
            xs = [lm.x for lm in face_lm.landmark]
            ys = [lm.y for lm in face_lm.landmark]
            fx1, fy1 = max(0.0, min(xs)), max(0.0, min(ys))
            fx2, fy2 = min(1.0, max(xs)), min(1.0, max(ys))
            fw, fh = max(0.0, fx2 - fx1), max(0.0, fy2 - fy1)
            out.face_boxes.append((fx1, fy1, fw, fh))

            face_eye_centers: List[Tuple[float, float]] = []
            for eye_indices in (_MP_LEFT_EYE_IDX, _MP_RIGHT_EYE_IDX):
                pts_px = [
                    (face_lm.landmark[i].x * w, face_lm.landmark[i].y * h)
                    for i in eye_indices
                ]
                ear = _compute_ear_6pt(pts_px)
                ears.append(ear)

                ex_vals = [p[0] for p in pts_px]
                ey_vals = [p[1] for p in pts_px]
                ex1, ex2 = min(ex_vals), max(ex_vals)
                ey1, ey2 = min(ey_vals), max(ey_vals)
                eye_w = max(8.0, ex2 - ex1)
                eye_h = max(8.0, ey2 - ey1)
                pad_x = eye_w * 0.45
                pad_y = max(eye_h * 0.85, eye_w * 0.35)

                cx1 = max(0, int(round(ex1 - pad_x)))
                cy1 = max(0, int(round(ey1 - pad_y)))
                cx2 = min(w, int(round(ex2 + pad_x)))
                cy2 = min(h, int(round(ey2 + pad_y)))

                if cx2 - cx1 >= 8 and cy2 - cy1 >= 8:
                    crop = gray[cy1:cy2, cx1:cx2]
                    # Standardize crop width so eye sharpness is scale-invariant
                    if crop.shape[1] != 64:
                        scale = 64.0 / float(crop.shape[1])
                        target_h = max(16, int(round(crop.shape[0] * scale)))
                        crop_std = cv2.resize(crop, (64, target_h), interpolation=cv2.INTER_CUBIC)
                    else:
                        crop_std = crop
                    eye_vars.append(float(cv2.Laplacian(crop_std, cv2.CV_64F).var()))
                    out.eye_boxes.append((cx1 / w, cy1 / h, (cx2 - cx1) / w, (cy2 - cy1) / h))
                    face_eye_centers.append(((cx1 + cx2) / (2.0 * w), (cy1 + cy2) / (2.0 * h)))

            area = fw * fh
            if area > primary_face_area and face_eye_centers:
                primary_face_area = area
                avg_x = sum(c[0] for c in face_eye_centers) / len(face_eye_centers)
                avg_y = sum(c[1] for c in face_eye_centers) / len(face_eye_centers)
                out.focus_point = (avg_x, avg_y)

        if ears:
            out.eyes_detected = True
            out.min_ear = float(min(ears))
        if eye_vars:
            out.eye_laplacian_var = float(np.mean(eye_vars))

        return out

    def _analyze_opencv_haar(self, gray: np.ndarray) -> _FaceEyeAnalysis:
        """Fallback face & eye detector using OpenCV Haar cascades + geometric EAR heuristic."""
        h, w = gray.shape[:2]
        out = _FaceEyeAnalysis(backend="opencv_haar")

        face_cc, eye_cc, eye_glass_cc = self._get_haar_cascades()
        if face_cc is None or face_cc.empty():
            return out

        eq = cv2.equalizeHist(gray)
        min_face = max(40, int(min(h, w) * 0.06))
        faces = face_cc.detectMultiScale(
            eq,
            scaleFactor=1.12,
            minNeighbors=5,
            minSize=(min_face, min_face),
        )
        if len(faces) == 0:
            return out

        out.face_count = len(faces)
        ears: List[float] = []
        eye_vars: List[float] = []
        primary_area = -1

        for (fx, fy, fw, fh) in faces:
            out.face_boxes.append((fx / w, fy / h, fw / w, fh / h))

            # Restrict eye search to upper 55% of face ROI
            upper_h = max(16, int(fh * 0.55))
            roi_eq = eq[fy : fy + upper_h, fx : fx + fw]
            roi_gray = gray[fy : fy + upper_h, fx : fx + fw]

            min_eye = max(12, int(fw * 0.12))
            max_eye = max(min_eye + 4, int(fw * 0.45))

            eyes = eye_cc.detectMultiScale(
                roi_eq,
                scaleFactor=1.08,
                minNeighbors=4,
                minSize=(min_eye, min_eye),
                maxSize=(max_eye, max_eye),
            )
            if len(eyes) == 0 and eye_glass_cc is not None:
                eyes = eye_glass_cc.detectMultiScale(
                    roi_eq,
                    scaleFactor=1.08,
                    minNeighbors=4,
                    minSize=(min_eye, min_eye),
                    maxSize=(max_eye, max_eye),
                )

            face_eye_centers: List[Tuple[float, float]] = []
            if len(eyes) > 0:
                # Keep at most the 2 best eyes per face (largest / centered in eye band)
                sorted_eyes = sorted(eyes, key=lambda e: e[2] * e[3], reverse=True)[:2]
                for (ex, ey, ew, eh) in sorted_eyes:
                    gx1, gy1 = fx + ex, fy + ey
                    gx2, gy2 = min(w, gx1 + ew), min(h, gy1 + eh)
                    crop = gray[gy1:gy2, gx1:gx2]
                    if crop.size == 0:
                        continue

                    crop_std = cv2.resize(crop, (64, 48), interpolation=cv2.INTER_CUBIC)
                    eye_vars.append(float(cv2.Laplacian(crop_std, cv2.CV_64F).var()))
                    ears.append(self._estimate_haar_eye_ear(crop_std))
                    out.eye_boxes.append((gx1 / w, gy1 / h, (gx2 - gx1) / w, (gy2 - gy1) / h))
                    face_eye_centers.append(((gx1 + gx2) / (2.0 * w), (gy1 + gy2) / (2.0 * h)))
            else:
                # Clear frontal face detected at sufficient resolution with 0 open eyes found:
                # inspect the anatomical eye band (22%..48% of face height) to distinguish closed eyes.
                band_y1 = int(fh * 0.22)
                band_y2 = int(fh * 0.48)
                band_x1 = int(fw * 0.14)
                band_x2 = int(fw * 0.86)
                band = roi_gray[band_y1:band_y2, band_x1:band_x2]
                if band.size > 0 and fw >= 110:
                    band_std = cv2.resize(band, (96, 32), interpolation=cv2.INTER_CUBIC)
                    eye_vars.append(float(cv2.Laplacian(band_std, cv2.CV_64F).var()))
                    est_ear = self._estimate_closed_eye_band_ear(band_std)
                    ears.append(est_ear)
                    out.eye_boxes.append(
                        ((fx + band_x1) / w, (fy + band_y1) / h, (band_x2 - band_x1) / w, (band_y2 - band_y1) / h)
                    )
                    face_eye_centers.append(
                        ((fx + (band_x1 + band_x2) / 2.0) / w, (fy + (band_y1 + band_y2) / 2.0) / h)
                    )

            area = fw * fh
            if area > primary_area:
                primary_area = area
                if face_eye_centers:
                    avg_x = sum(c[0] for c in face_eye_centers) / len(face_eye_centers)
                    avg_y = sum(c[1] for c in face_eye_centers) / len(face_eye_centers)
                    out.focus_point = (avg_x, avg_y)
                else:
                    out.focus_point = ((fx + fw * 0.5) / w, (fy + fh * 0.35) / h)

        if ears:
            out.eyes_detected = True
            out.min_ear = float(min(ears))
        if eye_vars:
            out.eye_laplacian_var = float(np.mean(eye_vars))

        return out

    @staticmethod
    def _estimate_haar_eye_ear(eye_crop_64x48: np.ndarray) -> float:
        """Estimate EAR for an open-eye Haar crop by measuring dark pupil/iris aspect ratio."""
        blur = cv2.GaussianBlur(eye_crop_64x48, (5, 5), 0)
        # Central strip avoids eyebrows at top and cheek at bottom
        center = blur[10:38, 8:56]
        thresh_val = float(np.percentile(center, 22))
        mask = (center <= thresh_val).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.27
        largest = max(contours, key=cv2.contourArea)
        _, _, cw, ch = cv2.boundingRect(largest)
        if cw <= 0:
            return 0.27
        ratio = ch / float(max(cw, 16))
        # Clamp within realistic open-eye EAR range
        return float(max(0.22, min(0.38, 0.20 + ratio * 0.28)))

    @staticmethod
    def _estimate_closed_eye_band_ear(band_96x32: np.ndarray) -> float:
        """
        Estimate EAR when a clear frontal face has no open-eye Haar matches.
        Closed eyelids create strong horizontal Sobel-Y edges relative to Sobel-X iris edges.
        """
        gx = np.abs(cv2.Sobel(band_96x32, cv2.CV_64F, 1, 0, ksize=3))
        gy = np.abs(cv2.Sobel(band_96x32, cv2.CV_64F, 0, 1, ksize=3))
        horiz_strength = float(np.mean(gy))
        vert_strength = float(np.mean(gx)) + 1e-6
        anisotropy = horiz_strength / vert_strength
        # Strong horizontal crease (eyelid line) with missing vertical iris edges => closed eyes
        if anisotropy > 1.35:
            return 0.14
        return 0.23


class AIScorer:
    """Offline AI scoring engine computing sharpness, blink/EAR, exposure, and quality tags."""

    def __init__(self, settings: Optional[CullSettings] = None) -> None:
        self.settings = settings or CullSettings()
        self._face_backend = _ThreadLocalFaceBackend()

    @property
    def detector_backend(self) -> str:
        return self._face_backend.backend_name

    @staticmethod
    def _estimate_noise_sigma(gray: np.ndarray) -> float:
        """
        Estimate sensor noise standard deviation via Immerkaer's fast 3x3 convolution kernel.
        Prevents high-ISO grain from falsely inflating Laplacian sharpness scores.
        """
        kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
        conv = cv2.filter2D(gray.astype(np.float64), cv2.CV_64F, kernel)
        h, w = gray.shape[:2]
        denom = max(1.0, 6.0 * (w - 2) * (h - 2))
        sigma = float(np.sum(np.abs(conv)) * math.sqrt(0.5 * math.pi) / denom)
        return max(0.0, sigma)

    @staticmethod
    def _compute_global_sharpness(gray: np.ndarray) -> Tuple[float, float, float, float]:
        """
        Compute multi-metric global focus quality:
        - Scale-normalized Laplacian variance (blended full-frame + top-3 sharp tiles for bokeh)
        - Tenengrad Sobel gradient energy (Gx^2 + Gy^2)
        - Immerkaer noise sigma estimate
        Returns (effective_lap_var, tenengrad_energy, noise_sigma, sharpness_score_0_100).
        """
        h, w = gray.shape[:2]
        longest = max(h, w)
        if longest > 1024:
            scale = 1024.0 / float(longest)
            std_gray = cv2.resize(
                gray,
                (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            std_gray = gray

        noise_sigma = AIScorer._estimate_noise_sigma(std_gray)
        full_var = float(cv2.Laplacian(std_gray, cv2.CV_64F).var())

        gx = cv2.Sobel(std_gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(std_gray, cv2.CV_64F, 0, 1, ksize=3)
        tenengrad_energy = float(np.mean(gx * gx + gy * gy))

        sh, sw = std_gray.shape[:2]
        tile_vars: List[float] = []
        if sh >= 90 and sw >= 90:
            step_y = sh // 3
            step_x = sw // 3
            for r in range(3):
                for c in range(3):
                    tile = std_gray[r * step_y : (r + 1) * step_y, c * step_x : (c + 1) * step_x]
                    if tile.size > 0:
                        tile_vars.append(float(cv2.Laplacian(tile, cv2.CV_64F).var()))

        if tile_vars:
            top_tiles = sorted(tile_vars, reverse=True)[:3]
            effective_var = 0.55 * full_var + 0.45 * float(np.mean(top_tiles))
        else:
            effective_var = full_var

        score = _normalize_laplacian_score(effective_var, reference_sharp=420.0)
        return effective_var, tenengrad_energy, noise_sigma, score

    @staticmethod
    def _compute_exposure(gray: np.ndarray) -> Tuple[float, float, float]:
        """
        Analyze luminance histogram clipping.
        Returns (exposure_score 0-100, highlight_clip_pct, shadow_clip_pct).
        """
        total_pixels = float(gray.size)
        if total_pixels <= 0:
            return 0.0, 0.0, 0.0

        # Near-exact 255 / 0 bins (allowing +/-1 for JPEG compression rounding)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
        highlight_pixels = float(hist[254] + hist[255])
        shadow_pixels = float(hist[0] + hist[1])

        highlight_pct = (highlight_pixels / total_pixels) * 100.0
        shadow_pct = (shadow_pixels / total_pixels) * 100.0

        mean_lum = float(np.mean(gray))
        std_lum = float(np.std(gray))

        score = 100.0
        # Penalize clipping progressively, heavily above 15%
        if highlight_pct > 2.0:
            score -= min(55.0, (highlight_pct - 2.0) * 2.6)
        if shadow_pct > 2.0:
            score -= min(55.0, (shadow_pct - 2.0) * 2.6)

        # Mild penalty for extremely flat or extreme-mean exposure
        if mean_lum < 38.0:
            score -= min(20.0, (38.0 - mean_lum) * 0.55)
        elif mean_lum > 218.0:
            score -= min(20.0, (mean_lum - 218.0) * 0.55)

        if std_lum < 22.0:
            score -= min(12.0, (22.0 - std_lum) * 0.5)

        return float(max(0.0, min(100.0, score))), highlight_pct, shadow_pct

    def score_image(
        self,
        image_bgr: np.ndarray,
        settings: Optional[CullSettings] = None,
    ) -> Tuple[AIMetrics, CullStatus, List[str]]:
        """Run the full offline AI evaluation on a BGR image."""
        cfg = settings or self.settings
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        global_var, tenengrad_energy, noise_sigma, global_sharp_score = self._compute_global_sharpness(gray)
        exp_score, hi_clip, lo_clip = self._compute_exposure(gray)
        dhash_val = compute_dhash(image_bgr)
        face_res = self._face_backend.analyze(image_bgr, gray)

        eye_sharp_score: Optional[float] = None
        if face_res.eye_laplacian_var is not None:
            eye_sharp_score = _normalize_laplacian_score(
                face_res.eye_laplacian_var,
                reference_sharp=360.0,
            )

        metrics = AIMetrics(
            global_sharpness=global_sharp_score,
            global_laplacian_var=global_var,
            tenengrad_energy=tenengrad_energy,
            noise_sigma=noise_sigma,
            eye_sharpness=eye_sharp_score,
            eye_laplacian_var=face_res.eye_laplacian_var,
            exposure_score=exp_score,
            highlight_clip_pct=hi_clip,
            shadow_clip_pct=lo_clip,
            face_count=face_res.face_count,
            eyes_detected=face_res.eyes_detected,
            min_ear=face_res.min_ear,
            eyes_closed=bool(
                face_res.min_ear is not None and face_res.min_ear < cfg.ear_closed_threshold
            ),
            face_focus_point=face_res.focus_point,
            face_boxes=face_res.face_boxes,
            eye_boxes=face_res.eye_boxes,
            dhash=dhash_val,
            detector_backend=face_res.backend,
        )

        status, tags = self.evaluate_metrics(metrics, cfg)
        return metrics, status, tags

    @staticmethod
    def evaluate_metrics(
        metrics: AIMetrics,
        settings: CullSettings,
    ) -> Tuple[CullStatus, List[str]]:
        """
        Compute overall 0-100 AI score, reason tags, and CullStatus from raw AIMetrics.
        Honors all user-configurable criteria in CullSettings instantaneously.
        """
        tags: List[str] = []
        sensitivity = max(0.3, min(3.0, settings.blur_sensitivity))
        eye_weight = max(1.0, min(4.0, settings.eye_sharpness_weight))

        # Recompute closed-eye flag from current EAR threshold
        metrics.eyes_closed = bool(
            metrics.min_ear is not None and metrics.min_ear < settings.ear_closed_threshold
        )

        # Signal-processing noise floor for white Gaussian sensor noise:
        # Var(Laplacian(noise)) = 20 * sigma^2, E[Tenengrad(noise)] = 24 * sigma^2.
        effective_global_var = metrics.global_laplacian_var
        effective_tenengrad = metrics.tenengrad_energy
        if settings.noise_compensation and metrics.noise_sigma > 6.0:
            lap_noise_floor = 20.0 * (metrics.noise_sigma ** 2)
            ten_noise_floor = 24.0 * (metrics.noise_sigma ** 2)
            effective_global_var = max(0.0, effective_global_var - lap_noise_floor)
            effective_tenengrad = max(0.0, effective_tenengrad - ten_noise_floor)

        # Blend Laplacian sharpness (75%) with Tenengrad Sobel gradient energy (25%) when available
        global_ref = 420.0 * sensitivity
        eye_ref = 360.0 * sensitivity
        lap_score = _normalize_laplacian_score(effective_global_var, reference_sharp=global_ref)
        if metrics.tenengrad_energy > 0.0:
            ten_score = _normalize_laplacian_score(
                effective_tenengrad,
                reference_sharp=1600.0 * sensitivity,
            )
            metrics.global_sharpness = 0.75 * lap_score + 0.25 * ten_score
        else:
            metrics.global_sharpness = lap_score

        if metrics.eye_laplacian_var is not None:
            metrics.eye_sharpness = _normalize_laplacian_score(
                metrics.eye_laplacian_var,
                reference_sharp=eye_ref,
            )

        # Adaptive blur thresholds
        global_blur_var_thresh = 45.0 * sensitivity
        eye_blur_var_thresh = 55.0 * sensitivity

        has_motion_blur = effective_global_var < global_blur_var_thresh
        has_soft_eyes = (
            metrics.eye_laplacian_var is not None
            and metrics.eye_laplacian_var < eye_blur_var_thresh
        )
        is_overexposed = metrics.highlight_clip_pct > settings.exposure_clip_threshold_pct
        is_underexposed = metrics.shadow_clip_pct > settings.exposure_clip_threshold_pct

        # Weight eye sharpness by user-configured eye_sharpness_weight (default 2.0x)
        if metrics.eye_sharpness is not None:
            combined_sharpness = (
                eye_weight * metrics.eye_sharpness + 1.0 * metrics.global_sharpness
            ) / (eye_weight + 1.0)
        else:
            # Non-portrait (landscape / architecture / product): seamlessly use global sharpness
            combined_sharpness = metrics.global_sharpness

        overall = 0.75 * combined_sharpness + 0.25 * metrics.exposure_score

        if metrics.noise_sigma >= 18.0:
            tags.append("High Noise")
            overall -= min(20.0, (metrics.noise_sigma - 16.0) * 0.75)

        if metrics.eyes_closed:
            tags.append("Eyes Closed")
            if settings.reject_closed_eyes:
                overall = min(overall * 0.45, 32.0)
        if has_motion_blur:
            tags.append("Motion Blur")
            if settings.reject_motion_blur:
                overall = min(overall, 42.0)
        elif has_soft_eyes:
            tags.append("Soft Eyes")
            overall *= 0.80

        if is_overexposed:
            tags.append("Overexposed")
            if settings.reject_bad_exposure:
                overall = min(overall, 42.0)
        if is_underexposed:
            tags.append("Underexposed")
            if settings.reject_bad_exposure:
                overall = min(overall, 42.0)

        metrics.overall_score = round(max(0.0, min(100.0, overall)), 1)

        # Auto-classification rules honoring user toggles
        fatal_reject = (
            (metrics.eyes_closed and settings.reject_closed_eyes)
            or (has_motion_blur and settings.reject_motion_blur)
            or ((is_overexposed or is_underexposed) and settings.reject_bad_exposure)
        )

        if fatal_reject or metrics.overall_score < settings.review_score_threshold:
            status = CullStatus.REJECT
        elif metrics.overall_score >= settings.top_pick_score_threshold and not has_soft_eyes:
            status = CullStatus.TOP_PICK
            if metrics.eye_sharpness is not None and metrics.eye_sharpness >= 75.0:
                tags.append("Sharp Eyes")
            elif metrics.global_sharpness >= 78.0:
                tags.append("Tack Sharp")
        else:
            status = CullStatus.REVIEW
            if not tags and metrics.face_count == 0 and metrics.global_sharpness >= 65.0:
                tags.append("Clean Focus")

        return status, tags

    @staticmethod
    def build_evaluation_summary(item: PhotoItem) -> str:
        """Generate a concise human-readable evaluation verdict for a single photo."""
        if item.error_message:
            return f"Rejected: File unreadable or corrupted ({item.error_message})."

        m = item.metrics
        reasons: List[str] = []

        if m.eyes_closed and m.min_ear is not None:
            reasons.append(f"eyes closed (EAR {m.min_ear:.2f} < 0.20)")
        if "Motion Blur" in item.reason_tags:
            reasons.append(f"motion blur detected (sharpness {m.global_sharpness:.0f}/100)")
        elif "Soft Eyes" in item.reason_tags and m.eye_sharpness is not None:
            reasons.append(f"soft eye focus ({m.eye_sharpness:.0f}/100)")
        if "Overexposed" in item.reason_tags:
            reasons.append(f"highlights clipped ({m.highlight_clip_pct:.1f}%)")
        if "Underexposed" in item.reason_tags:
            reasons.append(f"shadows clipped ({m.shadow_clip_pct:.1f}%)")
        if "Burst Duplicate" in item.reason_tags and item.burst_id:
            reasons.append(f"lower-ranked duplicate in burst {item.burst_id}")

        if item.status == CullStatus.TOP_PICK:
            focus_note = (
                f"sharp eye focus ({m.eye_sharpness:.0f}/100)"
                if m.eye_sharpness is not None
                else f"crisp global focus ({m.global_sharpness:.0f}/100)"
            )
            burst_note = f", selected as winner of burst {item.burst_id}" if item.is_burst_winner and item.burst_id else ""
            return f"Top Pick (AI {item.ai_score:.0f}): {focus_note} & balanced exposure{burst_note}."

        if item.status == CullStatus.REVIEW:
            if "Burst Alternate" in item.reason_tags and item.burst_id:
                return f"Review (AI {item.ai_score:.0f}): Alternate framing in burst {item.burst_id}; usable focus ({m.global_sharpness:.0f}/100)."
            detail = "; ".join(reasons) if reasons else f"moderate focus ({m.global_sharpness:.0f}/100) & exposure ({m.exposure_score:.0f}/100)"
            return f"Review (AI {item.ai_score:.0f}): {detail} — verify manually."

        detail = "; ".join(reasons) if reasons else f"low overall quality ({item.ai_score:.0f}/100)"
        return f"Rejected (AI {item.ai_score:.0f}): {detail}."

    def score_photo_item(
        self,
        item: PhotoItem,
        image_bgr: np.ndarray,
        settings: Optional[CullSettings] = None,
    ) -> PhotoItem:
        """Analyze image_bgr and populate item.metrics, item.ai_score, item.status, and item.reason_tags."""
        cfg = settings or self.settings
        metrics, status, tags = self.score_image(image_bgr, cfg)
        item.metrics = metrics
        item.ai_score = metrics.overall_score
        item.reason_tags = tags
        item.analyzed = True
        if not item.user_override:
            item.set_status(status, user_override=False)
        else:
            item.auto_status = status
        item.evaluation_summary = self.build_evaluation_summary(item)
        return item

    def reevaluate_photo_item(
        self,
        item: PhotoItem,
        settings: Optional[CullSettings] = None,
    ) -> PhotoItem:
        """Re-apply thresholds/sensitivity without re-decoding the image."""
        if not item.analyzed or item.error_message:
            return item
        cfg = settings or self.settings
        status, tags = self.evaluate_metrics(item.metrics, cfg)
        item.ai_score = item.metrics.overall_score
        item.reason_tags = tags
        if not item.user_override:
            item.set_status(status, user_override=False)
        else:
            item.auto_status = status
        item.evaluation_summary = self.build_evaluation_summary(item)
        return item
