"""jersey_id.py — Cloud-multimodal jersey OCR for CLARA using Gemini Helium on Vertex AI.

Architecture (clean rewrite, zero legacy local OCR):
  1. Zero-GPU-impact harvesting during tracking (`observe`):
     - No OCR or network calls run inside the YOLO26x-pose + VballNet loop.
     - Per-raw-ID frame-interval gating (`fps`, `min_harvest_interval_s`) skips
       ineligible frames before reading pixels, pose, quality, or disk I/O.
     - Uses COCO-17 pose keypoints (shoulders 5/6, hips 11/12, elbows 7/8,
       wrists 9/10, nose 0) to extract tight and wide-margin torso crops.
     - Privacy rule: when nose (index 0) is visible, top crop boundary is
       strictly below the nose for BOTH tight and wide variants (no faces).
     - Quality filters: rejects collapsed side profiles, arm occlusions
       crossing the inner chest/back box, and heavy motion blur (Laplacian).
     - Spills only privacy-filtered tight & wide native BGR crops as
       uncompressed numeric `.npy` files (`allow_pickle=False`); PNG
       preparation and Lanczos resizing are deferred until `resolve()`.
     - Keeps up to ~24 temporally spread candidates per raw track fragment.
  2. Post-stitch crop merging & lazy PNG preparation (`resolve`):
     - Merges harvested candidates across stitched fragments via `aliases`,
       then selects up to 12 temporally diverse crops spanning the FULL
       stitched track duration.
     - Prepares lossless PNGs lazily inside `_resolve_single_track()` via
       `prepare_crop_png()` (clean Lanczos upscale min_side>=224, max 4x; no
       mosaics, no GAN super-resolution), caching bytes per stitched track
       across Pass 1, Pass 2, and optional `ocr_crops/` output.
  3. Vertex AI `gemini-helium` Paid-Tier Adaptive 2-Pass Cascade:
     - Paid Tier ONLY (`genai.Client(vertexai=True, project=..., location="global")`).
     - Concurrent per-track resolution (`ThreadPoolExecutor`, default 8 workers)
       with bounded `thinking_budget`.
     - Pass 1: 4 sharpest temporally spread PNGs (3 tight + 1 wide).
     - Pass 2 (escalation): up to 12 individual PNGs (at least 2 wide) only if
       Pass 1 returns `number is None`, `confidence < 0.85`, `agree_tiles < 2`,
       or `mixed_identities is True`. Distinct PNG encodes per stitched track
       are capped at 12 across both passes: whenever Pass 1 U Pass 2 fits
       within 12, the default Pass 2 plan is preserved; on overflow only,
       Pass 1 variants are reused on shared frames and missing wide views are
       placed on other selected frames without dropping any frame.
     - Valid jersey numbers are 1-99 intact (never drops/penalizes >= 30).
     - Anti-ID-switch schema: independent `per_image` readings before final
       decision; flags `mixed_identities: true` + `distinct_numbers` rather
       than forcing consensus across different players.
  4. Global Per-Side Exclusivity & Post-Conflict Stitch Suggestions:
     - Resolves simultaneous frame-overlap conflicts independently for Side A
       and Side B using post-stitch frame sets (higher `(confidence, agree_tiles)`
       wins; loser falls back to conflict-free `second_choice` or `None`).
     - Computes non-overlapping same-jersey `stitch_candidates` strictly AFTER
       conflict resolution using final resolved numbers.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import queue
import shutil
import tempfile
import threading
import time
from typing import Any, Callable
import weakref

import cv2
import numpy as np

from spot_checkpoint import CheckpointError
from ocr_quota import QuotaGate, throttled

# Default Vertex AI configuration (Paid Tier ONLY — never Free Tier).
DEFAULT_ID_MODEL = "gemini-helium"
DEFAULT_GCP_LOCATION = "global"
DEFAULT_MAX_WORKERS = 12
DEFAULT_MAX_RAW_FRAGMENTS = 25000
DEFAULT_PASS1_THINKING_BUDGET = 256
DEFAULT_PASS2_THINKING_BUDGET = 1024
MAX_PNG_ENCODES_PER_TRACK = 12

# Pre-OCR CPU Lab torso color gate constants (includes luminance L*).
# Weighted distance: d = sqrt((COLOR_LAB_L_WEIGHT * dL)^2 + da^2 + db^2),
# similarity = max(0.0, 1.0 - d / 100.0). Provisional threshold 0.68 (d <= 32.0)
# rejects white vs black (~0.40) and distinct jersey colors while tolerating
# moderate illumination shifts on the same jersey (>= 0.78).
COLOR_LAB_L_WEIGHT = 0.70
DEFAULT_STITCH_MIN_COLOR_SIM = 0.68

# COCO-17 pose keypoint indices.
NOSE = 0
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12

TORSO_POSE_CONF = 0.30
NOSE_POSE_CONF = 0.25
ARM_POSE_CONF = 0.35

# Jersey domain: all integers 1..99 intact (never drop >= 30 or double digits).
MIN_JERSEY_NUMBER = 1
MAX_JERSEY_NUMBER = 99


def is_valid_jersey_number(val: Any) -> bool:
    """True iff `val` represents an integer jersey number in 1..99."""
    if isinstance(val, bool) or val is None:
        return False
    try:
        n = int(val)
    except (TypeError, ValueError):
        return False
    return MIN_JERSEY_NUMBER <= n <= MAX_JERSEY_NUMBER


def _parse_jersey_int(val: Any) -> int | None:
    if not is_valid_jersey_number(val):
        return None
    return int(val)


def load_roster(path: str | Path) -> dict[int, str]:
    """Read roster.json -> dict {int jersey_number: str player_name}.

    Accepts CLARA's standard `{"team": "...", "players": {"5": "Ana", ...}}`
    as well as a flat `{"5": "Ana", ...}` mapping.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"No encontré el roster: {path}. Copia roster.example.json "
            "a roster.json y pon tus jugadoras."
        )
    data = json.loads(p.read_text(encoding="utf-8"))
    players = data.get("players", data) if isinstance(data, dict) else {}
    roster: dict[int, str] = {}
    if isinstance(players, dict):
        for num_raw, name in players.items():
            num = _parse_jersey_int(num_raw)
            if num is not None:
                roster[num] = str(name)
    if not roster:
        raise ValueError(f"El roster {path} no tiene jugadoras válidas (1-99).")
    return roster


# ────────────────────────────────────────────────────────────────────────────
# Geometry, Privacy (No-Face), Quality Filters & Individual Lossless PNGs
# ────────────────────────────────────────────────────────────────────────────

def _segment_intersects_box(
    x1: float, y1: float, x2: float, y2: float,
    bx1: float, by1: float, bx2: float, by2: float,
) -> bool:
    """Liang-Barsky line-segment vs axis-aligned box intersection test."""
    dx = x2 - x1
    dy = y2 - y1
    p = (-dx, dx, -dy, dy)
    q = (x1 - bx1, bx2 - x1, y1 - by1, by2 - y1)
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if pi == 0.0:
            if qi < 0.0:
                return False
        else:
            t = qi / pi
            if pi < 0.0:
                if t > u2:
                    return False
                if t > u1:
                    u1 = t
            else:
                if t < u1:
                    return False
                if t < u2:
                    u2 = t
    return u1 <= u2


def _has_arm_occlusion(
    kp: Any, sc: Any,
    cx1: float, cy1: float, cx2: float, cy2: float,
    arm_conf: float = ARM_POSE_CONF,
) -> bool:
    """Detect elbows/wrists crossing the inner torso box where the number lives."""
    tw = cx2 - cx1
    th = cy2 - cy1
    if tw <= 2.0 or th <= 2.0 or len(kp) <= R_WRIST or len(sc) <= R_WRIST:
        return False

    # Inner chest/back core box: inset so normal hanging arms at sides pass,
    # while forearms/hands raised or crossed in front of the jersey reject.
    ix1 = cx1 + 0.16 * tw
    ix2 = cx2 - 0.16 * tw
    iy1 = cy1 + 0.14 * th
    iy2 = cy2 - 0.14 * th
    if ix2 <= ix1 or iy2 <= iy1:
        return False

    def _inside(x: float, y: float) -> bool:
        return ix1 <= x <= ix2 and iy1 <= y <= iy2

    for idx in (L_ELBOW, R_ELBOW, L_WRIST, R_WRIST):
        if float(sc[idx]) >= arm_conf:
            if _inside(float(kp[idx][0]), float(kp[idx][1])):
                return True

    for elbow_idx, wrist_idx in ((L_ELBOW, L_WRIST), (R_ELBOW, R_WRIST)):
        if float(sc[elbow_idx]) >= arm_conf and float(sc[wrist_idx]) >= arm_conf:
            ex, ey = float(kp[elbow_idx][0]), float(kp[elbow_idx][1])
            wx, wy = float(kp[wrist_idx][0]), float(kp[wrist_idx][1])
            if _segment_intersects_box(ex, ey, wx, wy, ix1, iy1, ix2, iy2):
                return True

    return False


def _laplacian_blur_var(bgr: np.ndarray) -> float:
    """Laplacian variance sharpness metric on a native BGR crop."""
    if bgr is None or bgr.size == 0 or min(bgr.shape[:2]) < 3:
        return 0.0
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def prepare_crop_png(
    bgr: np.ndarray,
    *,
    min_side: int = 224,
    max_scale: float = 4.0,
    max_side: int = 640,
) -> bytes:
    """Clean Lanczos upscale (min_side >= 224, capped at 4x) + lossless PNG."""
    h, w = bgr.shape[:2]
    short_side = min(h, w)
    img = bgr
    if short_side < min_side and short_side > 0:
        scale = min(float(max_scale), float(min_side) / float(short_side))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side > max_side and long_side > 0:
        scale = float(max_side) / float(long_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("No se pudo codificar el recorte de torso como PNG.")
    return buf.tobytes()


@dataclass
class TorsoExtraction:
    """Tight + wide torso crops extracted from a single frame with quality metadata."""
    tight_bgr: np.ndarray
    wide_bgr: np.ndarray
    tight_box: tuple[int, int, int, int]
    wide_box: tuple[int, int, int, int]
    blur_var: float
    shoulder_aspect: float
    torso_min_side: int
    pose_used: bool
    quality_score: float


def _compute_torso_boxes(
    frame_h: int,
    frame_w: int,
    bbox: list[float] | tuple[float, float, float, float],
    pose: dict[str, Any] | None = None,
    *,
    min_crop_px: int = 18,
    min_shoulder_aspect: float = 0.24,
    check_quality: bool = True,
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int], float, bool] | None:
    """Compute privacy-safe tight & wide torso boxes from geometry/pose (zero pixel reads)."""
    H, W = int(frame_h), int(frame_w)
    x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    bw, bh = x2 - x1, y2 - y1
    if bw < 8.0 or bh < 12.0:
        return None

    kp = pose.get("kp") if isinstance(pose, dict) else None
    sc = pose.get("sc") if isinstance(pose, dict) else None

    pose_used = False
    cx1 = cy1 = cx2 = cy2 = None
    shoulder_aspect = 0.55
    torso_h = 0.38 * bh

    if (
        kp is not None and sc is not None
        and len(kp) > R_HIP and len(sc) > R_HIP
    ):
        torso_idxs = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
        if all(float(sc[i]) >= TORSO_POSE_CONF for i in torso_idxs):
            ls_x, ls_y = float(kp[L_SHOULDER][0]), float(kp[L_SHOULDER][1])
            rs_x, rs_y = float(kp[R_SHOULDER][0]), float(kp[R_SHOULDER][1])
            lh_x, lh_y = float(kp[L_HIP][0]), float(kp[L_HIP][1])
            rh_x, rh_y = float(kp[R_HIP][0]), float(kp[R_HIP][1])

            shoulder_w = abs(ls_x - rs_x)
            sh_y_mid = 0.5 * (ls_y + rs_y)
            hip_y_mid = 0.5 * (lh_y + rh_y)
            torso_h = hip_y_mid - sh_y_mid
            if torso_h < 10.0:
                return None

            shoulder_aspect = shoulder_w / max(torso_h, 1.0)
            if check_quality and shoulder_aspect < min_shoulder_aspect:
                return None

            xs = (ls_x, rs_x, lh_x, rh_x)
            ys = (ls_y, rs_y, lh_y, rh_y)
            cx1, cx2 = min(xs), max(xs)
            cy1, cy2 = min(ys), max(ys)

            if check_quality and _has_arm_occlusion(kp, sc, cx1, cy1, cx2, cy2):
                return None
            pose_used = True

    if cx1 is None:
        if check_quality and (bw / max(bh, 1.0)) < 0.14:
            return None
        cx1 = x1 + 0.14 * bw
        cx2 = x2 - 0.14 * bw
        cy1 = y1 + 0.20 * bh
        cy2 = y1 + 0.58 * bh
        torso_h = max(10.0, cy2 - cy1)
        shoulder_aspect = (cx2 - cx1) / torso_h

    # Privacy floor: NEVER include faces. If nose keypoint (index 0) is visible,
    # keep the top boundary strictly below nose_y on BOTH tight and wide crops.
    face_floor_y = 0
    if kp is not None and sc is not None and len(kp) > NOSE and len(sc) > NOSE:
        if float(sc[NOSE]) >= NOSE_POSE_CONF:
            nose_y = float(kp[NOSE][1])
            face_floor_y = int(math.ceil(nose_y + max(4.0, 0.08 * torso_h)))
    elif not pose_used:
        # Without pose/nose, still keep top boundary below the typical head zone.
        face_floor_y = int(math.ceil(y1 + 0.14 * bh))

    def _clamp_box(pad_x: float, pad_top: float, pad_bot: float) -> tuple[int, int, int, int] | None:
        tw = max(4.0, cx2 - cx1)
        th = max(4.0, cy2 - cy1)
        ix1 = max(0, int(math.floor(cx1 - pad_x * tw)))
        ix2 = min(W, int(math.ceil(cx2 + pad_x * tw)))
        iy1 = max(face_floor_y, max(0, int(math.floor(cy1 - pad_top * th))))
        iy2 = min(H, int(math.ceil(cy2 + pad_bot * th)))
        if (ix2 - ix1) < min_crop_px or (iy2 - iy1) < min_crop_px:
            return None
        return (ix1, iy1, ix2, iy2)

    tight_box = _clamp_box(pad_x=0.20, pad_top=0.06, pad_bot=0.10)
    if tight_box is None:
        return None
    wide_box = _clamp_box(pad_x=0.38, pad_top=0.12, pad_bot=0.18)
    if wide_box is None:
        wide_box = tight_box
    return tight_box, wide_box, shoulder_aspect, pose_used


def _back_view_orientation_bonus(pose: dict[str, Any] | None) -> float:
    """Compute a soft orientation bonus favoring back-of-jersey crops (large FIVB number).

    In COCO-17, a player facing away from the camera typically has nose/eyes
    occluded (conf < 0.35) and L_SHOULDER (5) to the left of R_SHOULDER (6)
    in image coordinates (`kp[5][0] < kp[6][0]`).
    """
    if not isinstance(pose, dict):
        return 0.0
    kp = pose.get("kp")
    sc = pose.get("sc")
    if kp is None or sc is None or len(kp) < 7 or len(sc) < 7:
        return 0.0
    try:
        sh_l_c, sh_r_c = float(sc[5]), float(sc[6])
        if min(sh_l_c, sh_r_c) < 0.35:
            return 0.0
        face_c = max(float(sc[0]), float(sc[1]), float(sc[2]))
        l_x, r_x = float(kp[5][0]), float(kp[6][0])
    except (TypeError, ValueError, IndexError):
        return 0.0
    # Vista trasera limpia: cara ausente y hombro izquierdo a la izquierda en imagen
    if face_c < 0.35 and l_x < r_x:
        return 0.18
    if face_c < 0.35:
        return 0.10
    # Vista frontal directa: pequeño descuento para preferir espalda cuando ambas existen
    if face_c >= 0.65 and l_x > r_x:
        return -0.05
    return 0.0


def _finalize_torso_extraction(
    tight_bgr: np.ndarray,
    wide_bgr: np.ndarray,
    tight_box: tuple[int, int, int, int],
    wide_box: tuple[int, int, int, int],
    shoulder_aspect: float,
    pose_used: bool,
    *,
    min_blur_var: float = 25.0,
    check_quality: bool = True,
    copy_crops: bool = True,
    pose: dict[str, Any] | None = None,
) -> TorsoExtraction | None:
    """Compute blur/quality metrics and wrap tight + wide crops into TorsoExtraction."""
    blur_var = _laplacian_blur_var(tight_bgr)
    if check_quality and blur_var < min_blur_var:
        return None

    tx1, ty1, tx2, ty2 = tight_box
    torso_min_side = min(ty2 - ty1, tx2 - tx1)
    # Composite quality score: sharpness + native size + pose clarity + openness + back orientation.
    sharp_term = min(1.0, math.log1p(max(0.0, blur_var)) / math.log1p(600.0))
    size_term = min(1.0, torso_min_side / 120.0)
    aspect_term = min(1.0, shoulder_aspect / 0.70)
    pose_bonus = 0.25 if pose_used else 0.0
    orient_bonus = _back_view_orientation_bonus(pose) if pose_used else 0.0
    quality = round(
        max(0.0, 0.45 * sharp_term + 0.30 * size_term + 0.25 * aspect_term + pose_bonus + orient_bonus),
        4,
    )

    return TorsoExtraction(
        tight_bgr=(tight_bgr.copy() if copy_crops else tight_bgr),
        wide_bgr=(wide_bgr.copy() if copy_crops else wide_bgr),
        tight_box=tight_box,
        wide_box=wide_box,
        blur_var=round(blur_var, 2),
        shoulder_aspect=round(shoulder_aspect, 3),
        torso_min_side=int(torso_min_side),
        pose_used=pose_used,
        quality_score=quality,
    )


def extract_torso_variants(
    frame: np.ndarray,
    bbox: list[float] | tuple[float, float, float, float],
    pose: dict[str, Any] | None = None,
    *,
    min_crop_px: int = 18,
    min_shoulder_aspect: float = 0.24,
    min_blur_var: float = 25.0,
    check_quality: bool = True,
) -> TorsoExtraction | None:
    """Extract privacy-safe tight & wide-margin torso crops from a player detection.

    Filters out:
      - Collapsed side profiles (low shoulder-width / torso-height aspect).
      - Arm occlusions (elbows/wrists crossing the inner torso box).
      - Heavy motion blur (Laplacian variance below `min_blur_var`).
      - Faces: top crop boundary is strictly below the COCO nose keypoint
        (index 0) whenever visible, for BOTH tight and wide variants.
    """
    if frame is None or frame.ndim < 2:
        return None
    H, W = frame.shape[:2]
    computed = _compute_torso_boxes(
        H, W, bbox, pose=pose,
        min_crop_px=min_crop_px,
        min_shoulder_aspect=min_shoulder_aspect,
        check_quality=check_quality,
    )
    if computed is None:
        return None
    tight_box, wide_box, shoulder_aspect, pose_used = computed
    tx1, ty1, tx2, ty2 = tight_box
    wx1, wy1, wx2, wy2 = wide_box
    return _finalize_torso_extraction(
        frame[ty1:ty2, tx1:tx2],
        frame[wy1:wy2, wx1:wx2],
        tight_box,
        wide_box,
        shoulder_aspect,
        pose_used,
        min_blur_var=min_blur_var,
        check_quality=check_quality,
        copy_crops=True,
        pose=pose,
    )


def torso_crop(
    frame: np.ndarray,
    bbox: list[float] | tuple[float, float, float, float],
    pose: dict[str, Any] | None = None,
    pad: float = 0.14,
) -> np.ndarray | None:
    """Convenience helper returning the privacy-safe tight torso BGR crop."""
    ext = extract_torso_variants(
        frame, bbox, pose=pose, min_crop_px=6, check_quality=False
    )
    if ext is None:
        return None
    if abs(pad - 0.14) < 1e-6:
        return ext.tight_bgr
    return ext.wide_bgr if pad >= 0.30 else ext.tight_bgr


# ────────────────────────────────────────────────────────────────────────────
# Harvest Candidate Storage & Post-Stitch Temporal Selection
# ────────────────────────────────────────────────────────────────────────────

def _write_native_crop(path: Path, bgr: np.ndarray) -> None:
    """Write a native-resolution BGR crop as uncompressed numeric .npy (pickle disabled)."""
    arr = np.ascontiguousarray(bgr)
    with open(path, "wb") as fh:
        np.save(fh, arr, allow_pickle=False)


def _read_native_crop(path: Path) -> np.ndarray:
    """Read a native-resolution BGR crop from .npy (pickle disabled) or .bmp."""
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path, allow_pickle=False)
    elif suffix == ".bmp":
        raw = path.read_bytes()
        arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    else:
        raise ValueError(f"Formato de recorte nativo no soportado: {path.name}")
    if not isinstance(arr, np.ndarray) or arr.ndim < 2 or arr.size == 0:
        raise ValueError(f"Recorte nativo inválido en {path}")
    return arr


def compute_torso_lab_descriptor(bgr: np.ndarray) -> tuple[float, float, float] | None:
    """Compute a CPU-only CIE Lab median descriptor (L*, a*, b*) on the inner torso core.

    Uses L* in [0, 100] alongside chroma (a*, b*) in [-128, 127] so luminance-only
    contrasts such as white vs black jerseys are separated cleanly, unlike Hue-only
    descriptors. Returns None (unknown) when the crop is missing, tiny, or
    chromatically unreliable.
    """
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
        return None
    h, w = bgr.shape[:2]
    if h < 8 or w < 8:
        return None
    y1 = int(round(0.18 * h))
    y2 = max(y1 + 1, int(round(0.82 * h)))
    x1 = int(round(0.18 * w))
    x2 = max(x1 + 1, int(round(0.82 * w)))
    core = bgr[y1:y2, x1:x2]
    if core.size == 0 or min(core.shape[:2]) < 4:
        return None
    lab = cv2.cvtColor(np.ascontiguousarray(core), cv2.COLOR_BGR2Lab)
    flat = lab.reshape(-1, 3).astype(np.float32)
    l_star = flat[:, 0] * (100.0 / 255.0)
    a_star = flat[:, 1] - 128.0
    b_star = flat[:, 2] - 128.0
    a_iqr = float(np.percentile(a_star, 75) - np.percentile(a_star, 25))
    b_iqr = float(np.percentile(b_star, 75) - np.percentile(b_star, 25))
    if (a_iqr + b_iqr) > 65.0:
        return None
    med_l = float(np.median(l_star))
    med_a = float(np.median(a_star))
    med_b = float(np.median(b_star))
    if not (math.isfinite(med_l) and math.isfinite(med_a) and math.isfinite(med_b)):
        return None
    return (round(med_l, 3), round(med_a, 3), round(med_b, 3))


def torso_lab_similarity(
    desc_a: tuple[float, float, float],
    desc_b: tuple[float, float, float],
    *,
    l_weight: float = COLOR_LAB_L_WEIGHT,
) -> float:
    """Perceptual CIE Lab similarity in [0.0, 1.0] including luminance L*.

    Computes weighted distance d = sqrt((l_weight * dL)^2 + da^2 + db^2) and
    maps to similarity = max(0.0, 1.0 - d / 100.0).
    """
    dl = (float(desc_a[0]) - float(desc_b[0])) * float(l_weight)
    da = float(desc_a[1]) - float(desc_b[1])
    db = float(desc_a[2]) - float(desc_b[2])
    dist = math.sqrt(dl * dl + da * da + db * db)
    return max(0.0, 1.0 - dist / 100.0)


@dataclass(slots=True)
class CropCandidate:
    """Single harvested frame candidate for a raw track fragment.

    Native privacy-filtered BGR crops are spilled to disk as uncompressed
    numeric `.npy` files (`allow_pickle=False`) under the temporary harvest
    directory so long 55-minute matches stay bounded in RAM without paying PNG
    encoding or resizing costs during tracking. Optional in-memory PNG bytes
    (`tight_png`, `wide_png`) remain supported for direct callers and tests.
    """
    frame: int
    quality_score: float
    blur_var: float
    torso_min_side: int
    shoulder_aspect: float
    pose_used: bool
    tight_file: str | None = None
    wide_file: str | None = None
    tight_png: bytes | None = None
    wide_png: bytes | None = None

    def load_native_bgr(self, variant: str, harvest_dir: Path | None = None) -> np.ndarray:
        """Load the spilled native-resolution BGR crop for `variant` ('tight' or 'wide')."""
        if variant == "tight":
            rel = self.tight_file
        elif variant == "wide":
            rel = self.wide_file
        else:
            raise ValueError(f"Variante de recorte inválida: {variant!r}")
        if rel and harvest_dir is not None:
            path = harvest_dir / rel
            if not path.is_file():
                raise FileNotFoundError(
                    f"Recorte {variant} faltante para frame {self.frame}: {path}"
                )
            return _read_native_crop(path)
        raise FileNotFoundError(f"Recorte nativo {variant} faltante para frame {self.frame}")

    def load_tight_bgr(self, harvest_dir: Path | None = None) -> np.ndarray:
        return self.load_native_bgr("tight", harvest_dir=harvest_dir)

    def load_wide_bgr(self, harvest_dir: Path | None = None) -> np.ndarray:
        return self.load_native_bgr("wide", harvest_dir=harvest_dir)

    def prepare_variant_png(self, variant: str, harvest_dir: Path | None = None) -> bytes:
        """Return PNG bytes for `variant`, reusing in-memory PNG or encoding lazily."""
        if variant == "tight":
            if self.tight_png is not None:
                return self.tight_png
            rel = self.tight_file
        elif variant == "wide":
            if self.wide_png is not None:
                return self.wide_png
            rel = self.wide_file
        else:
            raise ValueError(f"Variante de recorte inválida: {variant!r}")
        if rel and harvest_dir is not None:
            path = harvest_dir / rel
            if not path.is_file():
                raise FileNotFoundError(
                    f"Recorte {variant} faltante para frame {self.frame}: {path}"
                )
            if path.suffix.lower() == ".png":
                return path.read_bytes()
            return prepare_crop_png(_read_native_crop(path))
        raise FileNotFoundError(f"Recorte {variant} faltante para frame {self.frame}")

    def load_tight_png(self, harvest_dir: Path | None = None) -> bytes:
        """Return tight PNG bytes (in-memory if supplied, else prepared lazily from native crop)."""
        return self.prepare_variant_png("tight", harvest_dir=harvest_dir)

    def load_wide_png(self, harvest_dir: Path | None = None) -> bytes:
        """Return wide PNG bytes (in-memory if supplied, else prepared lazily from native crop)."""
        return self.prepare_variant_png("wide", harvest_dir=harvest_dir)


def _unlink_candidate_files(cand: CropCandidate, harvest_dir: Path | None) -> None:
    if harvest_dir is None:
        return
    for rel in (cand.tight_file, cand.wide_file):
        if rel:
            try:
                (harvest_dir / rel).unlink(missing_ok=True)
            except OSError:
                pass


@dataclass(slots=True)
class PreparedCrop:
    """Single individual PNG crop scheduled for a Gemini Helium request."""
    idx: int
    frame: int
    variant: str  # "tight" or "wide"
    png_bytes: bytes
    quality_score: float


def _canonical_tid(tid: int, aliases: dict[int, int]) -> int:
    seen: set[int] = set()
    cur = int(tid)
    while cur in aliases and cur not in seen:
        seen.add(cur)
        cur = int(aliases[cur])
    return cur


def _thin_candidates_temporal(
    cands: list[CropCandidate],
    max_keep: int,
    harvest_dir: Path | None = None,
) -> list[CropCandidate]:
    """Maintain up to `max_keep` temporally spread candidates, preserving endpoints,
    keeping the sharper frame inside the tightest temporal pair, and unlinking
    evicted native crop files from disk immediately."""
    if len(cands) <= max_keep:
        return cands
    items = sorted(cands, key=lambda c: c.frame)
    while len(items) > max_keep:
        best_drop_idx = 1
        best_gap = float("inf")
        best_drop_q = float("inf")
        n = len(items)
        # Prefer dropping an interior node from the tightest consecutive pair
        # so the overall [first_frame, last_frame] temporal coverage stays intact.
        for i in range(n - 1):
            gap = items[i + 1].frame - items[i].frame
            if i == 0 and n > 2:
                cand_idx = 1
            elif i + 1 == n - 1 and n > 2:
                cand_idx = i
            else:
                cand_idx = i if items[i].quality_score <= items[i + 1].quality_score else (i + 1)
            q = items[cand_idx].quality_score
            if gap < best_gap or (gap == best_gap and q < best_drop_q):
                best_gap = gap
                best_drop_q = q
                best_drop_idx = cand_idx
        dropped = items.pop(best_drop_idx)
        _unlink_candidate_files(dropped, harvest_dir)
    return items


def select_diverse_candidates(
    candidates: list[CropCandidate],
    max_crops: int = 12,
) -> list[CropCandidate]:
    """Select up to `max_crops` temporally diverse, sharpest candidates spanning
    the full merged post-stitch track duration."""
    if not candidates:
        return []
    # Deduplicate by frame (keep highest quality if duplicate frame).
    by_frame: dict[int, CropCandidate] = {}
    for c in candidates:
        prev = by_frame.get(c.frame)
        if prev is None or c.quality_score > prev.quality_score:
            by_frame[c.frame] = c
    ordered = sorted(by_frame.values(), key=lambda c: c.frame)
    if len(ordered) <= max_crops:
        return ordered

    t_min = ordered[0].frame
    t_max = ordered[-1].frame
    span = max(1, t_max - t_min)

    # Stratified time buckets across the full duration -> sharpest in each bucket.
    buckets: list[list[CropCandidate]] = [[] for _ in range(max_crops)]
    for c in ordered:
        b = int(((c.frame - t_min) / span) * max_crops)
        if b >= max_crops:
            b = max_crops - 1
        buckets[b].append(c)

    selected: list[CropCandidate] = []
    selected_frames: set[int] = set()
    for bucket in buckets:
        if bucket:
            best = max(bucket, key=lambda c: (c.quality_score, -c.frame))
            selected.append(best)
            selected_frames.add(best.frame)

    # Fill any remaining slots (from empty temporal gaps) via max-min temporal
    # spacing weighted by quality.
    if len(selected) < max_crops:
        remaining = [c for c in ordered if c.frame not in selected_frames]
        max_q = max((c.quality_score for c in remaining), default=1.0) or 1.0
        while len(selected) < max_crops and remaining:
            best_c = max(
                remaining,
                key=lambda c: (
                    min(abs(c.frame - sf) for sf in selected_frames)
                    * (0.6 + 0.4 * (c.quality_score / max_q)),
                    c.quality_score,
                ),
            )
            selected.append(best_c)
            selected_frames.add(best_c.frame)
            remaining.remove(best_c)

    selected.sort(key=lambda c: c.frame)
    return selected


def _get_or_prepare_png(
    cand: CropCandidate,
    variant: str,
    harvest_dir: Path | None = None,
    png_cache: dict[tuple[int, str], bytes] | None = None,
) -> bytes:
    """Return cached PNG bytes for `(cand.frame, variant)` or encode lazily once."""
    key = (cand.frame, variant)
    if png_cache is not None and key in png_cache:
        return png_cache[key]
    png = cand.prepare_variant_png(variant, harvest_dir=harvest_dir)
    if png_cache is not None:
        png_cache[key] = png
    return png


def build_pass1_crops(
    selected: list[CropCandidate],
    harvest_dir: Path | None = None,
    *,
    png_cache: dict[tuple[int, str], bytes] | None = None,
    skip_corrupt: bool = False,
    errors: list[str] | None = None,
    min_wide: int = 1,
) -> list[PreparedCrop]:
    """Build Pass 1 payload: up to 4 sharpest temporally spread PNGs."""
    if not selected:
        return []
    chosen = select_diverse_candidates(selected, max_crops=4)
    # Pick `min_wide` wide crops (at least the sharpest overall; when >= 2, also
    # the most temporally distant high-quality frame to guard against clipped
    # leading digits like 16 -> 6 or 23 -> 3 without increasing request size).
    first_wide = max(range(len(chosen)), key=lambda i: (chosen[i].quality_score, i))
    wide_positions = {first_wide}
    target_wide = max(1, min(int(min_wide), len(chosen)))
    while len(wide_positions) < target_wide:
        rem = [i for i in range(len(chosen)) if i not in wide_positions]
        if not rem:
            break
        pick = max(
            rem,
            key=lambda i: (
                min(abs(chosen[i].frame - chosen[w].frame) for w in wide_positions),
                chosen[i].quality_score,
                i,
            ),
        )
        wide_positions.add(pick)
    out: list[PreparedCrop] = []
    tried_frames: set[int] = set()
    for idx, cand in enumerate(chosen):
        variant = "wide" if idx in wide_positions else "tight"
        tried_frames.add(cand.frame)
        try:
            png = _get_or_prepare_png(cand, variant, harvest_dir=harvest_dir, png_cache=png_cache)
        except (OSError, ValueError, RuntimeError, EOFError) as exc:
            if not skip_corrupt:
                raise
            if errors is not None:
                errors.append(f"f{cand.frame}/{variant}: {exc}")
            continue
        out.append(PreparedCrop(
            idx=len(out) if skip_corrupt else idx,
            frame=cand.frame,
            variant=variant,
            png_bytes=png,
            quality_score=cand.quality_score,
        ))

    # If every primary Pass 1 pick was corrupt/unreadable, try remaining selected
    # candidates so healthy evidence on the same track is not lost.
    if skip_corrupt and not out and len(selected) > len(chosen):
        fallback_pool = sorted(
            (c for c in selected if c.frame not in tried_frames),
            key=lambda c: (-c.quality_score, c.frame),
        )
        for cand in fallback_pool:
            if len(out) >= 4:
                break
            variant = "wide" if not out else "tight"
            try:
                png = _get_or_prepare_png(cand, variant, harvest_dir=harvest_dir, png_cache=png_cache)
            except (OSError, ValueError, RuntimeError, EOFError) as exc:
                if errors is not None:
                    errors.append(f"f{cand.frame}/{variant}: {exc}")
                continue
            out.append(PreparedCrop(
                idx=len(out),
                frame=cand.frame,
                variant=variant,
                png_bytes=png,
                quality_score=cand.quality_score,
            ))
    return out


def _select_pass2_plan(
    chosen: list[CropCandidate],
    pass1_crops: list[PreparedCrop] | None = None,
    max_png_encodes: int = MAX_PNG_ENCODES_PER_TRACK,
) -> list[tuple[CropCandidate, str]]:
    """Plan ordered `(candidate, variant)` pairs for Pass 2 within the PNG encode cap.

    Preserves the default Pass 2 plan (single-frame tight+wide for n=1, both wide
    for n=2, wide at `{n // 3, (2 * n) // 3}` for n>=3) whenever the union of
    distinct `(frame, variant)` pairs across Pass 1 and Pass 2 is <= `max_png_encodes`.

    On overflow only (`len(pass1_pairs | default_pass2_pairs) > max_png_encodes`),
    keeps every selected frame (never drops frames), reuses Pass 1's variant on
    shared frames, and places any missing wide views on other selected frames
    (preferring unlocked default wide slots, then maximizing temporal spacing
    from existing wide views) so temporal coverage and the >= 2 wide-view minimum
    stay intact without exceeding `max_png_encodes` distinct PNG encodes.
    """
    n = len(chosen)
    if n == 0:
        return []
    if n == 1:
        # With only 1 available frame, include both tight and wide so Pass 2
        # checks the wide margin too.
        c = chosen[0]
        return [(c, "tight"), (c, "wide")]

    default_wide_indices: set[int]
    if n == 2:
        default_wide_indices = {0, 1}
    else:
        default_wide_indices = {n // 3, (2 * n) // 3}
        if len(default_wide_indices) < 2:
            default_wide_indices = {0, n - 1}

    default_plan = [
        (cand, "wide" if idx in default_wide_indices else "tight")
        for idx, cand in enumerate(chosen)
    ]

    if not pass1_crops:
        return default_plan

    pass1_pairs = {(c.frame, c.variant) for c in pass1_crops}
    default_pairs = {(cand.frame, var) for cand, var in default_plan}
    if len(pass1_pairs | default_pairs) <= max_png_encodes:
        return default_plan

    pass1_variant_by_frame = {c.frame: c.variant for c in pass1_crops}
    variants: list[str] = []
    locked_indices: set[int] = set()
    for idx, cand in enumerate(chosen):
        p1_var = pass1_variant_by_frame.get(cand.frame)
        if p1_var is not None:
            variants.append(p1_var)
            locked_indices.add(idx)
        else:
            variants.append("tight")

    min_wide = 2
    wide_indices = {idx for idx, var in enumerate(variants) if var == "wide"}
    unlocked_indices = [idx for idx in range(n) if idx not in locked_indices]

    def _pick_next_wide(pool: list[int]) -> int:
        if wide_indices:
            return max(
                pool,
                key=lambda i: (
                    min(abs(chosen[i].frame - chosen[w].frame) for w in wide_indices),
                    chosen[i].quality_score,
                    -i,
                ),
            )
        return max(pool, key=lambda i: (chosen[i].quality_score, -i))

    while len(wide_indices) < min_wide:
        default_pool = [
            i for i in unlocked_indices
            if i in default_wide_indices and i not in wide_indices
        ]
        pool = default_pool or [i for i in unlocked_indices if i not in wide_indices]
        if not pool:
            break
        pick = _pick_next_wide(pool)
        variants[pick] = "wide"
        wide_indices.add(pick)

    return [(chosen[idx], variants[idx]) for idx in range(n)]


def build_pass2_crops(
    selected: list[CropCandidate],
    harvest_dir: Path | None = None,
    *,
    pass1_crops: list[PreparedCrop] | None = None,
    png_cache: dict[tuple[int, str], bytes] | None = None,
    max_png_encodes: int = MAX_PNG_ENCODES_PER_TRACK,
    skip_corrupt: bool = False,
    errors: list[str] | None = None,
) -> list[PreparedCrop]:
    """Build Pass 2 payload: up to 12 individual PNGs with at least 2 wide variants,
    reusing cached Pass 1 PNGs and bounding distinct encodes across both passes."""
    if not selected:
        return []
    chosen = selected[:MAX_PNG_ENCODES_PER_TRACK]
    plan = _select_pass2_plan(
        chosen,
        pass1_crops=pass1_crops,
        max_png_encodes=max_png_encodes,
    )
    out: list[PreparedCrop] = []
    for idx, (cand, variant) in enumerate(plan):
        try:
            png = _get_or_prepare_png(cand, variant, harvest_dir=harvest_dir, png_cache=png_cache)
        except (OSError, ValueError, RuntimeError, EOFError) as exc:
            if not skip_corrupt:
                raise
            if errors is not None:
                errors.append(f"f{cand.frame}/{variant}: {exc}")
            continue
        out.append(PreparedCrop(
            idx=len(out) if skip_corrupt else idx,
            frame=cand.frame,
            variant=variant,
            png_bytes=png,
            quality_score=cand.quality_score,
        ))
    return out


# ────────────────────────────────────────────────────────────────────────────
# Vertex AI Gemini Helium Prompt, Strict JSON Schema & Response Parsing
# ────────────────────────────────────────────────────────────────────────────

def _build_ocr_prompt(
    crops: list[PreparedCrop],
    roster_numbers: list[int] | None = None,
    pass_num: int = 1,
) -> str:
    manifest_lines = [
        f"  - Image idx={c.idx}: frame={c.frame}, crop={c.variant}"
        for c in crops
    ]
    manifest = "\n".join(manifest_lines)
    roster_block = ""
    if roster_numbers:
        nums_str = ", ".join(str(n) for n in sorted(roster_numbers))
        roster_block = (
            f"\nOPTIONAL TEAM ROSTER CONTEXT: [{nums_str}]. "
            "Use these numbers ONLY as disambiguation context when a digit is slightly "
            "ambiguous (e.g. 18 vs 19 or 10). Opponents or unlisted players may wear "
            "any valid number 1-99; NEVER force a clear non-roster number into the roster.\n"
        )
    return (
        "You are an expert volleyball jersey number reader analyzing individual torso crops "
        f"from a single automatic tracker ID (Pass {pass_num}, {len(crops)} images).\n\n"
        "IMAGE MANIFEST (in exact attachment order):\n"
        f"{manifest}\n"
        f"{roster_block}\n"
        "CRITICAL RULES:\n"
        "1. INDEPENDENT PER-IMAGE READINGS FIRST: Inspect EVERY image independently in order "
        "and record its `per_image` entry (`idx`, `frame`, `reading`, `legible`, `view`). "
        "Set `reading` to null and `legible` to false whenever the number is unreadable, "
        "blurred, occluded, or side-on.\n"
        "2. ANTI-ID-SWITCH RULE: Automatic player trackers MAY contain ID switches "
        "(two or more different players mixed in the same track). NEVER force consensus "
        "across clearly different jersey numbers! If the crops clearly show two or more "
        "different players' jersey numbers (e.g., #12 in earlier frames and #44 in later "
        "frames, not merely a blurry/ambiguous reading), set `mixed_identities: true`, "
        "list all clearly observed distinct numbers in `distinct_numbers`, and set "
        "`number: null`.\n"
        "3. FULL 1-99 RANGE INTACT: Valid volleyball jersey numbers are ALL integers 1-99 "
        "(including numbers >= 30 and repeated digits like 11, 22, 32, 44, 60, 67, 99). "
        "NEVER penalize, fold, or discard high numbers or double digits.\n"
        "4. TIGHT vs WIDE CROPS: Tight crops can occasionally clip a leading or trailing "
        "digit near the edge (e.g., showing only '4' of '14'). Cross-check `wide` crops "
        "before finalizing a single-digit reading.\n"
        "5. Return ONLY valid JSON matching the required schema."
    )


def _build_response_schema():
    from google.genai import types
    return types.Schema(
        type=types.Type.OBJECT,
        properties={
            "per_image": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(
                    type=types.Type.OBJECT,
                    properties={
                        "idx": types.Schema(type=types.Type.INTEGER),
                        "frame": types.Schema(type=types.Type.INTEGER),
                        "reading": types.Schema(type=types.Type.INTEGER, nullable=True),
                        "legible": types.Schema(type=types.Type.BOOLEAN),
                        "view": types.Schema(type=types.Type.STRING),
                    },
                    required=["idx", "frame", "reading", "legible", "view"],
                ),
            ),
            "number": types.Schema(type=types.Type.INTEGER, nullable=True),
            "second_choice": types.Schema(type=types.Type.INTEGER, nullable=True),
            "confidence": types.Schema(type=types.Type.NUMBER),
            "mixed_identities": types.Schema(type=types.Type.BOOLEAN),
            "distinct_numbers": types.Schema(
                type=types.Type.ARRAY,
                items=types.Schema(type=types.Type.INTEGER),
            ),
            "reason": types.Schema(type=types.Type.STRING),
        },
        required=[
            "per_image",
            "number",
            "second_choice",
            "confidence",
            "mixed_identities",
            "distinct_numbers",
            "reason",
        ],
    )


def _build_thinking_config(
    model: str,
    pass_num: int,
    thinking_budget: int | None = None,
):
    """Build a valid `google.genai.types.ThinkingConfig` for the target model.

    Gemini 3+ / `gemini-helium` models on Vertex AI use discrete `thinking_level`
    (`LOW` on Pass 1, `MEDIUM` on Pass 2) and reject integer `thinking_budget`
    with HTTP 400 INVALID_ARGUMENT. Gemini 2.5 models use `thinking_budget`.
    Never sets both fields simultaneously.
    """
    from google.genai import types

    m = str(model or "").strip().lower()
    if "2.5" in m:
        budget = (
            int(thinking_budget)
            if thinking_budget is not None
            else (DEFAULT_PASS1_THINKING_BUDGET if pass_num == 1 else DEFAULT_PASS2_THINKING_BUDGET)
        )
        return types.ThinkingConfig(thinking_budget=budget)
    level = types.ThinkingLevel.LOW if pass_num == 1 else types.ThinkingLevel.MEDIUM
    return types.ThinkingConfig(thinking_level=level)


def _extract_response_json(resp: Any) -> dict[str, Any]:
    """Extract dict payload from a google-genai response or mock return value."""
    if isinstance(resp, dict):
        return resp
    parsed = getattr(resp, "parsed", None)
    if isinstance(parsed, dict):
        return parsed
    if hasattr(parsed, "model_dump"):
        return parsed.model_dump()
    text = getattr(resp, "text", None)
    if not text:
        raise ValueError("Respuesta vacía de Vertex AI Gemini Helium.")
    raw = str(text).strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"Se esperaba objeto JSON, recibido: {type(data).__name__}")
    return data


def _is_partial_digit_of(other: int, full_two_digit: int) -> bool:
    """True iff `other` is a single digit (1..9) contained in two-digit `full_two_digit`."""
    return (
        10 <= full_two_digit <= 99
        and 1 <= other <= 9
        and str(other) in str(full_two_digit)
    )


def _distinct_confirmed_frames(ident: dict[str, Any], num: int) -> int:
    """Count distinct source frames independently confirming exact jersey `num`."""
    per_img = ident.get("per_image")
    if isinstance(per_img, list) and per_img:
        frames = {
            int(e["frame"])
            for e in per_img
            if isinstance(e, dict)
            and e.get("legible")
            and _parse_jersey_int(e.get("reading")) == num
            and e.get("frame") is not None
            and int(e["frame"]) >= 0
        }
        return len(frames)
    val = ident.get("confirmed_frames", ident.get("votes", 0))
    return int(val or 0)


def _normalize_helium_payload(
    raw: dict[str, Any],
    crops: list[PreparedCrop],
) -> dict[str, Any]:
    """Validate and normalize a Helium JSON response with anti-ID-switch safeguards.

    - Validates `per_image` indices strictly against sent `crops`, rejecting
      unknown and duplicate indices.
    - Counts independent confirmation by distinct source frame (two variants of
      one frame cannot confirm an identity twice).
    - Never overrides an explicit `mixed_identities=True`; requires exact
      `raw.get("mixed_identities") is False` for the partial-digit exception.
    - Allows a two-digit consensus at confidence >= 0.80 when every other valid
      reading across `per_image` and `distinct_numbers` is a single digit
      contained in that two-digit number, preserving original readings without
      converting partial digits into votes, flagging repeated partial readings
      in a separate temporal block, and requiring >= 2 distinct source frames of
      the full number for automatic confirmation.
    - Keeps non-substring and two-digit conflicts fail-closed while preserving
      an isolated dissent explicitly marked as `second_choice`.
    """
    by_idx = {c.idx: c for c in crops}
    raw_per_img = raw.get("per_image")
    if not isinstance(raw_per_img, list):
        raw_per_img = []

    per_image: list[dict[str, Any]] = []
    seen_idxs: set[int] = set()
    for item in raw_per_img:
        if not isinstance(item, dict):
            continue
        raw_idx = item.get("idx")
        if isinstance(raw_idx, bool) or raw_idx is None:
            continue
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            continue
        if idx not in by_idx or idx in seen_idxs:
            continue
        crop = by_idx[idx]
        reading = _parse_jersey_int(item.get("reading"))
        legible = bool(item.get("legible", False)) and (reading is not None)
        view = str(item.get("view") or "unknown").strip().lower()[:32]
        entry = {
            "idx": idx,
            "frame": int(crop.frame),
            "reading": reading if legible else None,
            "legible": legible,
            "view": view,
            "variant": crop.variant,
        }
        per_image.append(entry)
        seen_idxs.add(idx)

    # Ensure every sent crop is represented in `per_image`.
    for c in crops:
        if c.idx not in seen_idxs:
            per_image.append({
                "idx": c.idx,
                "frame": int(c.frame),
                "reading": None,
                "legible": False,
                "view": "unknown",
                "variant": c.variant,
            })
    per_image.sort(key=lambda e: e["idx"])

    number = _parse_jersey_int(raw.get("number"))
    second_choice = _parse_jersey_int(raw.get("second_choice"))
    if second_choice == number:
        second_choice = None

    try:
        confidence = float(raw.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    if not math.isfinite(confidence):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    raw_mixed_val = raw.get("mixed_identities")
    explicit_mixed_false = raw_mixed_val is False
    mixed = bool(raw_mixed_val)

    distinct_raw = raw.get("distinct_numbers")
    distinct_set: set[int] = set()
    if isinstance(distinct_raw, list):
        for v in distinct_raw:
            n = _parse_jersey_int(v)
            if n is not None:
                distinct_set.add(n)

    # Count independent confirmation strictly by distinct source frame.
    frames_by_reading: dict[int, set[int]] = defaultdict(set)
    for e in per_image:
        if e["legible"] and e["reading"] is not None and int(e["frame"]) >= 0:
            frames_by_reading[int(e["reading"])].add(int(e["frame"]))
    frame_counts = Counter({num: len(fset) for num, fset in frames_by_reading.items()})

    all_observed = set(frame_counts.keys()) | set(distinct_set)
    other_numbers = {n for n in all_observed if number is None or n != number}

    needs_review = False
    ambiguity_note: str | None = None

    all_partial_digits = (
        not mixed
        and explicit_mixed_false
        and number is not None
        and 10 <= number <= 99
        and confidence >= 0.80
        and bool(other_numbers)
        and all(_is_partial_digit_of(o, number) for o in other_numbers)
    )

    partial_digit_exception = False
    if all_partial_digits:
        full_frames = sorted(frames_by_reading.get(number, set()))
        wide_partial_conflict = any(
            e["legible"] and e["reading"] in other_numbers and e.get("variant") == "wide"
            for e in per_image
        )
        separate_block_partials: list[int] = []
        for p_num in sorted(other_numbers):
            p_frames = sorted(frames_by_reading.get(p_num, set()))
            if len(p_frames) >= 2 and full_frames:
                if p_frames[-1] < full_frames[0] or p_frames[0] > full_frames[-1]:
                    separate_block_partials.append(p_num)

        if separate_block_partials:
            lead_c = len(full_frames)
            max_sep_c = max(len(frames_by_reading.get(p, set())) for p in separate_block_partials)
            if lead_c > 0 and max_sep_c >= 0.5 * lead_c:
                mixed = True
            else:
                needs_review = True
                ambiguity_note = (
                    f"Repeated partial reading(s) {separate_block_partials} in a separate "
                    f"temporal block from #{number}; flagged for review."
                )
                confidence = min(confidence, 0.84)
        elif wide_partial_conflict:
            needs_review = True
            ambiguity_note = (
                f"Partial single-digit reading(s) {sorted(other_numbers)} appeared on a wide crop "
                f"alongside #{number}; retained for review."
            )
            confidence = min(confidence, 0.84)
        elif len(full_frames) < 2:
            needs_review = True
            ambiguity_note = (
                f"Full two-digit #{number} confirmed on {len(full_frames)} distinct frame(s) "
                f"(< 2 required for automatic confirmation); retained for review."
            )
        else:
            partial_digit_exception = True
    elif not mixed:
        # Deterministic anti-ID-switch corroboration across distinct source frames.
        if len(frame_counts) >= 2:
            top_two = frame_counts.most_common(2)
            (_, c1), (_, c2) = top_two[0], top_two[1]
            if c2 >= 2 and c2 >= 0.5 * c1:
                mixed = True

        if not mixed and number is not None and other_numbers:
            for other in sorted(other_numbers):
                other_frames = frame_counts.get(other, 0)
                if other_frames >= 2:
                    mixed = True
                    break
                if other != second_choice:
                    mixed = True
                    break

    if mixed:
        distinct_set.update(frame_counts.keys())
        if number is not None:
            distinct_set.add(number)
        number = None
        second_choice = None
        confidence = min(confidence, 0.49)
        needs_review = True

    agree_tiles = int(frame_counts.get(number, 0)) if number is not None else 0
    reason = str(raw.get("reason") or "").strip()
    if ambiguity_note and not mixed:
        reason = (f"{reason} | {ambiguity_note}").strip(" |")

    auto_merge_eligible = (
        number is not None
        and not mixed
        and not needs_review
        and confidence >= 0.85
        and agree_tiles >= 2
    )

    return {
        "number": number,
        "second_choice": second_choice,
        "confidence": round(confidence, 3),
        "agree_tiles": agree_tiles,
        "confirmed_frames": agree_tiles,
        "mixed_identities": mixed,
        "needs_review": needs_review,
        "ambiguity_note": ambiguity_note,
        "partial_digit_exception": bool(partial_digit_exception and not mixed and not needs_review),
        "auto_merge_eligible": auto_merge_eligible,
        "distinct_numbers": sorted(distinct_set),
        "per_image": per_image,
        "reason": reason,
    }


def _needs_pass2(pass1: dict[str, Any]) -> bool:
    """Escalation predicate from Pass 1 (4 PNGs) to Pass 2 (up to 12 PNGs)."""
    return (
        pass1["number"] is None
        or pass1["confidence"] < 0.85
        or pass1["agree_tiles"] < 2
        or pass1["mixed_identities"] is True
        or bool(pass1.get("needs_review", False))
    )


# ────────────────────────────────────────────────────────────────────────────
# Reliable Identity Scope, Global Exclusivity, Post-OCR Merging & Suggestions
# ────────────────────────────────────────────────────────────────────────────

def resolve_identity_scope(
    meta: dict[str, Any] | None = None,
    ident: dict[str, Any] | None = None,
    *,
    side_fallback: str | None = None,
) -> tuple[str | None, bool, str | None]:
    """Return `(scope_key, scope_stable, display_side)` using one unified rule across
    conflict resolution, post-OCR identity merging, stitch suggestions, and roster.

    - Calibrated footage: requires a known side (`'A'` or `'B'`) in a stable court
      orientation (respecting optional orientation/set epochs and never bridging
      known side changes, set boundaries, or camera cuts).
    - Uncalibrated footage: requires a known team label that passed CLARA's
      appearance separation gate (`team_sep >= 0.15` or `team_verified=True`).
    - Unknown or unstable labels yield `(None, False, display_side)` and NEVER
      establish equality across tracks.
    - When `meta` omits explicit scope keys (e.g. `ocr_review_ui.py` rebuilding
      roster/suggestions after human review), falls back to scope metadata stored
      in `ident`.
    """
    m = meta if isinstance(meta, dict) else {}
    id_d = ident if isinstance(ident, dict) else {}

    def _clean_side(val: Any) -> str | None:
        if val is None:
            return None
        s = str(val).strip()
        if not s or s.lower() == "unknown":
            return None
        return s

    display_side = _clean_side(m.get("side"))
    if display_side is None:
        display_side = _clean_side(side_fallback)
    if display_side is None:
        stored_scope = id_d.get("identity_scope")
        if isinstance(stored_scope, str) and stored_scope.startswith("side:"):
            parts = stored_scope.split(":")
            if len(parts) >= 2 and parts[1]:
                display_side = parts[1]

    # Explicit instability markers on meta always mark the scope uncertain.
    if (
        m.get("scope_stable") is False
        or m.get("side_change_detected") is True
        or m.get("set_boundary") is True
        or m.get("camera_cut") is True
    ):
        return None, False, display_side

    # 1. Explicit identity_scope provided in meta.
    if "identity_scope" in m:
        raw_sc = m.get("identity_scope")
        if raw_sc is None or not str(raw_sc).strip() or str(raw_sc).strip().lower() == "unknown":
            return None, False, display_side
        stable = bool(m.get("scope_stable", True))
        return (str(raw_sc).strip() if stable else None), stable, display_side

    # 2. Scope persisted on identity dict (preserves uncalibrated team scopes,
    #    orientation epochs, and unstable markers across ocr_review_ui.py saves).
    if "identity_scope" in id_d or "scope_stable" in id_d:
        if id_d.get("scope_stable") is False:
            return None, False, display_side
        raw_sc = id_d.get("identity_scope")
        if raw_sc is None or not str(raw_sc).strip() or str(raw_sc).strip().lower() == "unknown":
            return None, False, display_side
        return str(raw_sc).strip(), True, display_side

    # 3. Calibrated side from meta (with optional orientation/set epoch).
    meta_side = _clean_side(m.get("side"))
    if meta_side is not None:
        epoch = (
            m.get("orientation_epoch")
            if m.get("orientation_epoch") is not None
            else (m.get("set_index") if m.get("set_index") is not None else m.get("court_epoch"))
        )
        scope_str = f"side:{meta_side}:epoch:{epoch}" if epoch is not None else f"side:{meta_side}"
        return scope_str, True, meta_side

    # 4. Uncalibrated separated team label from meta (requires separation gate).
    team_lbl = m.get("team")
    if team_lbl is not None and str(team_lbl).strip() and str(team_lbl).strip().lower() != "unknown":
        team_sep = float(m.get("team_sep", 0.0) or 0.0)
        if m.get("team_verified") is True or team_sep >= 0.15:
            return f"team:{str(team_lbl).strip()}", True, None

    # 5. Legacy side fallback (e.g., direct build_roster(identities, sides_by_tid=...)).
    fb_side = _clean_side(side_fallback)
    if fb_side is not None:
        return f"side:{fb_side}", True, fb_side

    return None, False, None


def resolve_side_conflicts(
    identities: dict[int, dict[str, Any]],
    tracks_meta: dict[int, dict[str, Any]],
    roster: dict[int, str] | None = None,
) -> dict[int, dict[str, Any]]:
    """Resolve simultaneous frame-overlap conflicts independently per reliable identity scope.

    Higher `(confidence, agree_tiles)` wins. A losing conflicting track falls
    back to `second_choice` if conflict-free in that scope (marked
    `conflict_fallback=True`, ineligible for automatic post-OCR merging), else `None`.
    Tracks with unknown/unstable scope are never grouped together.
    """
    roster = roster or {}
    by_scope: dict[str, list[int]] = defaultdict(list)
    frame_sets: dict[int, set[int]] = {}
    scope_labels: dict[int, str | None] = {}

    for tid, ident in identities.items():
        meta = tracks_meta.get(tid, {})
        scope_key, scope_stable, display_side = resolve_identity_scope(meta, ident)
        # Persist resolved scope metadata on each identity for shared review helpers.
        ident["identity_scope"] = scope_key if scope_stable else None
        ident["scope_stable"] = bool(scope_stable and scope_key is not None)
        if display_side is not None:
            scope_labels[tid] = display_side
        else:
            scope_labels[tid] = scope_key
        frames = meta.get("frames")
        if frames:
            frame_sets[tid] = {int(f) for f in frames}
        else:
            frame_sets[tid] = {
                int(e["frame"]) for e in ident.get("per_image", [])
                if e.get("frame") is not None and int(e["frame"]) >= 0
            }
        if scope_key is not None and scope_stable:
            by_scope[scope_key].append(tid)

    for scope_key, tids in by_scope.items():
        numbered = [
            tid for tid in tids
            if identities[tid].get("number") is not None
            and not identities[tid].get("mixed_identities", False)
        ]
        # Higher (confidence, agree_tiles) wins; deterministic tie-breakers.
        numbered.sort(
            key=lambda tid: (
                float(identities[tid].get("confidence", 0.0)),
                int(identities[tid].get("votes", 0)),
                len(frame_sets.get(tid, ())),
                -int(tid),
            ),
            reverse=True,
        )

        accepted: list[tuple[int, int]] = []  # (tid, final_number)

        def _find_conflict(tid_check: int, num_check: int) -> int | None:
            f_check = frame_sets.get(tid_check, set())
            if not f_check:
                return None
            for acc_tid, acc_num in accepted:
                if acc_num == num_check and (f_check & frame_sets.get(acc_tid, set())):
                    return acc_tid
            return None

        for tid in numbered:
            ident = identities[tid]
            cand_num = int(ident["number"])
            winner = _find_conflict(tid, cand_num)
            if winner is None:
                accepted.append((tid, cand_num))
                continue

            scope_disp = scope_labels.get(tid) or scope_key
            alt = _parse_jersey_int(ident.get("second_choice"))
            if alt is not None and alt != cand_num and _find_conflict(tid, alt) is None:
                legible_alt_frames = _distinct_confirmed_frames(ident, alt)
                ident["number"] = alt
                ident["name"] = roster.get(alt, f"#{alt}")
                ident["second_choice"] = cand_num
                ident["votes"] = legible_alt_frames
                ident["confirmed_frames"] = legible_alt_frames
                ident["weight"] = round(float(ident.get("confidence", 0.0)) * legible_alt_frames, 3)
                ident["conflict_fallback"] = True
                ident["auto_merge_eligible"] = False
                ident["conflict_note"] = (
                    f"Simultaneous overlap conflict on #{cand_num} with track #{winner} "
                    f"(side {scope_disp}); fell back to second_choice #{alt}."
                )
                accepted.append((tid, alt))
            else:
                ident["number"] = None
                ident["name"] = "desconocida"
                ident["votes"] = 0
                ident["confirmed_frames"] = 0
                ident["weight"] = 0.0
                ident["conflict_fallback"] = False
                ident["auto_merge_eligible"] = False
                ident["conflict_note"] = (
                    f"Simultaneous overlap conflict on #{cand_num} with track #{winner} "
                    f"(side {scope_disp}); nulled (no conflict-free second_choice)."
                )

        # Guard against single-digit vs two-digit confusion on the SAME side
        # (e.g., active player #6 alongside #16): never allow automatic partial-digit
        # confirmation when the dissenting partial digit is an active player in scope,
        # UNLESS the two-digit track physically coexists in the same frames as the
        # active single-digit player (physical proof they are distinct players!).
        active_by_num: dict[int, list[int]] = defaultdict(list)
        for a_tid, a_num in accepted:
            active_by_num[a_num].append(a_tid)
        active_numbers = set(active_by_num.keys())
        for acc_tid, acc_num in accepted:
            ident = identities[acc_tid]
            if not ident.get("partial_digit_exception"):
                continue
            dissent = {
                parsed_r
                for e in (ident.get("per_image") or ())
                if isinstance(e, dict)
                and e.get("legible")
                and (parsed_r := _parse_jersey_int(e.get("reading"))) is not None
                and parsed_r != acc_num
            }
            colliding = sorted(dissent & active_numbers)
            if colliding:
                acc_frames = frame_sets.get(acc_tid) or set()
                acc_clean_votes = sum(
                    1
                    for e in (ident.get("per_image") or ())
                    if isinstance(e, dict)
                    and e.get("legible")
                    and _parse_jersey_int(e.get("reading")) == acc_num
                )
                unresolved_colliding = []
                dissent_frames = [
                    int(e["frame"])
                    for e in (ident.get("per_image") or ())
                    if isinstance(e, dict)
                    and e.get("legible")
                    and e.get("frame") is not None
                    and _parse_jersey_int(e.get("reading")) in colliding
                ]
                acc_wide_clean = sum(
                    1
                    for e in (ident.get("per_image") or ())
                    if isinstance(e, dict)
                    and e.get("legible")
                    and e.get("variant") == "wide"
                    and _parse_jersey_int(e.get("reading")) == acc_num
                )
                for col_num in colliding:
                    # Solo eximir la revocación si #16 tiene soporte abrumador (>=6 lecturas
                    # limpias y >=2 wide) Y coexiste físicamente con #6 en los mismos cuadros
                    # (incluidos los cuadros del disenso parcial).
                    col_frames_union = set().union(
                        *(frame_sets.get(other_tid) or set() for other_tid in active_by_num.get(col_num, ()))
                    )
                    coexists_at_dissent = (
                        bool(dissent_frames)
                        and all(df in col_frames_union for df in dissent_frames)
                    )
                    coexists_with_col = (
                        acc_clean_votes >= 6
                        and acc_wide_clean >= 2
                        and bool(acc_frames & col_frames_union)
                        and coexists_at_dissent
                    )
                    if not coexists_with_col:
                        unresolved_colliding.append(col_num)
                if not unresolved_colliding:
                    continue
                ident["partial_digit_exception"] = False
                ident["needs_review"] = True
                ident["auto_merge_eligible"] = False
                note = (
                    f"Partial reading(s) {unresolved_colliding} match active player(s) in same scope "
                    f"({scope_labels.get(acc_tid) or scope_key}); retained for review."
                )
                ident["ambiguity_note"] = note
                ident["reason"] = (f"{ident.get('reason') or ''} | {note}").strip(" |")

    return identities


def find_stitch_candidates(
    identities: dict[int, dict[str, Any]],
    tracks_meta: dict[int, dict[str, Any]],
    fps: float | None = None,
) -> list[dict[str, Any]]:
    """Compute non-overlapping same-jersey stitch suggestions strictly AFTER
    conflict resolution, using final resolved numbers and reliable identity scope."""
    groups: dict[tuple[str, int], list[int]] = defaultdict(list)
    frame_sets: dict[int, set[int]] = {}
    side_by_scope: dict[str, str | None] = {}

    for tid, ident in identities.items():
        if not isinstance(ident, dict) or ident.get("mixed_identities", False):
            continue
        final_num = _parse_jersey_int(ident.get("number"))
        if final_num is None:
            continue
        meta = tracks_meta.get(tid, {})
        scope_key, scope_stable, display_side = resolve_identity_scope(meta, ident)
        if scope_key is None or not scope_stable:
            continue
        frames = meta.get("frames")
        if frames:
            fset = {int(f) for f in frames}
        else:
            fset = {
                int(e["frame"]) for e in ident.get("per_image", [])
                if e.get("frame") is not None and int(e["frame"]) >= 0
            }
        if not fset:
            continue
        frame_sets[tid] = fset
        side_by_scope.setdefault(scope_key, display_side)
        groups[(scope_key, final_num)].append(tid)

    candidates: list[dict[str, Any]] = []
    for (scope_key, num), tids in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if len(tids) < 2:
            continue
        tids_sorted = sorted(tids, key=lambda t: (min(frame_sets[t]), max(frame_sets[t]), t))
        for i in range(len(tids_sorted) - 1):
            t_a, t_b = tids_sorted[i], tids_sorted[i + 1]
            fa, fb = frame_sets[t_a], frame_sets[t_b]
            if fa & fb:
                continue  # Overlapping tracks are never stitch candidates.
            max_a, min_b = max(fa), min(fb)
            if min_b <= max_a:
                continue
            gap_frames = int(min_b - max_a)
            candidates.append({
                "side": side_by_scope.get(scope_key),
                "scope": scope_key,
                "number": num,
                "track_ids": [int(t_a), int(t_b)],
                "frame_ranges": [[int(min(fa)), int(max_a)], [int(min_b), int(max(fb))]],
                "gap_frames": gap_frames,
                "gap_s": round(gap_frames / float(fps), 2) if fps and fps > 0 else None,
                "confidences": [
                    float(identities[t_a].get("confidence", 0.0)),
                    float(identities[t_b].get("confidence", 0.0)),
                ],
            })
    return candidates


def deduplicate_tracks_by_appearance(
    track_emb: dict[int, Any],
    tracks_meta: dict[int, dict[str, Any]],
    *,
    min_cosine: float = 0.965,
    min_margin: float = 0.03,
) -> dict[int, int]:
    """Agrupa tramos no solapados con apariencia C-RADIOv4 casi idéntica antes de consultar Vertex AI.

    Devuelve `{tid_redundante: tid_representante}` bajo candados estrictos:
      - Mismo alcance estable (`identity_scope`, `scope_stable=True`) y mismo `side`/`team`.
      - Cero solapamiento temporal de cuadros (`frames_a.isdisjoint(frames_b)`).
      - Similitud coseno `>= min_cosine` con el representante y margen `>= min_margin`
        respecto a cualquier otro candidato no solapado del mismo alcance.
      - El representante es siempre el tramo con más cuadros observados (mayor riqueza de recortes).
    """
    if not track_emb or not tracks_meta:
        return {}

    def _unit_arr(v):
        if v is None:
            return None
        arr = np.asarray(v, dtype=np.float64)
        nrm = float(np.linalg.norm(arr))
        if nrm <= 1e-9 or not np.isfinite(arr).all():
            return None
        return arr / nrm

    by_scope: dict[tuple, list[tuple[int, int, np.ndarray, set[int]]]] = defaultdict(list)
    for tid, meta in tracks_meta.items():
        if not isinstance(meta, dict) or not meta.get("scope_stable"):
            continue
        scope = meta.get("identity_scope")
        if not scope:
            continue
        vec = _unit_arr(track_emb.get(tid))
        if vec is None:
            continue
        frames = set(meta.get("frames") or ())
        if not frames:
            continue
        key = (scope, meta.get("side"), meta.get("team"), len(vec))
        by_scope[key].append((len(frames), int(tid), vec, frames))

    mapping: dict[int, int] = {}
    for _, items in by_scope.items():
        if len(items) < 2:
            continue
        # Ordenar por mayor duración observada: los tramos largos actúan como representantes
        items.sort(key=lambda x: (-x[0], x[1]))
        reps: list[tuple[int, np.ndarray, set[int]]] = []
        for _, tid, vec, frames in items:
            if not reps:
                reps.append((tid, vec, set(frames)))
                continue
            sims = []
            for rep_tid, rep_vec, rep_frames in reps:
                cos = float(np.dot(vec, rep_vec))
                overlaps = not frames.isdisjoint(rep_frames)
                sims.append((cos, overlaps, rep_tid))
            sims.sort(key=lambda x: -x[0])
            top_cos, top_ov, top_rep = sims[0]
            second_cos = sims[1][0] if len(sims) > 1 else -1.0
            if (not top_ov and top_cos >= min_cosine
                    and (top_cos - second_cos) >= min_margin):
                mapping[tid] = top_rep
                # Registrar cuadros en el representante para evitar cadenas con solape
                for r_idx, (r_tid, r_vec, r_frames) in enumerate(reps):
                    if r_tid == top_rep:
                        r_frames.update(frames)
                        break
            else:
                reps.append((tid, vec, set(frames)))
    return mapping


def _is_fragment_eligible_for_identity_merge(
    ident: dict[str, Any] | None,
    meta: dict[str, Any] | None,
    *,
    min_confidence: float = 0.85,
    min_confirmed_frames: int = 2,
) -> tuple[bool, str | None, int | None]:
    """Check whether a single pre-merge fragment qualifies for automatic post-OCR merge.

    Mirrors `player_registry._evidence()` so `stitch_tracks_by_identity()` never
    merges an ineligible fragment that would later poison a clean track to `review`.
    """
    if not isinstance(ident, dict):
        return False, None, None
    num = _parse_jersey_int(ident.get("number"))
    if num is None:
        return False, None, None
    if ident.get("mixed_identities", False):
        return False, None, None
    if ident.get("needs_review", False) or ident.get("ambiguity_note"):
        return False, None, None
    if ident.get("continuity_pending", False):
        return False, None, None
    if ident.get("conflict_fallback", False) or ident.get("conflict_note"):
        return False, None, None
    if ident.get("auto_merge_eligible") is False:
        return False, None, None
    conf = float(ident.get("min_member_confidence", ident.get("confidence", 0.0)) or 0.0)
    if not math.isfinite(conf) or conf < float(min_confidence):
        return False, None, None
    if _distinct_confirmed_frames(ident, num) < int(min_confirmed_frames):
        return False, None, None
    per_img = ident.get("per_image")
    if isinstance(per_img, list) and per_img:
        dissent = [
            e for e in per_img
            if isinstance(e, dict)
            and e.get("legible") is True
            and _parse_jersey_int(e.get("reading")) != num
        ]
        if dissent:
            if not (
                ident.get("partial_digit_exception") is True
                and all(
                    (r := _parse_jersey_int(e.get("reading"))) is not None
                    and _is_partial_digit_of(r, num)
                    and e.get("variant") != "wide"
                    for e in dissent
                )
            ):
                return False, None, None
    scope_key, scope_stable, _ = resolve_identity_scope(meta, ident)
    if scope_key is None or not scope_stable:
        return False, None, None
    return True, scope_key, num


def confirmed_dorsal(ident):
    """A visible jersey label needs exact evidence, not a second choice."""
    if not ident:
        return None
    if (ident.get("source") == "human" and ident.get("review_status") == "verified"
            and not ident.get("mixed_identities") and not ident.get("needs_review")):
        return _parse_jersey_int(ident.get("number"))
    ok, _, num = _is_fragment_eligible_for_identity_merge(ident, None)
    return num if ok else None


def _merge_identity_records(
    group_tids: list[int],
    identities: dict[int, dict[str, Any]],
    segment_ranges: list[list[int]],
    scope_key: str,
) -> dict[str, Any]:
    """Merge identity dicts across `group_tids` without duplicating crop evidence."""
    members = [(int(tid), identities[tid]) for tid in group_tids]
    first_ident = members[0][1]
    num = int(first_ident["number"])

    merged_per_image: list[dict[str, Any]] = []
    seen_crop_keys: set[tuple[Any, ...]] = set()
    total_weight = 0.0
    fallback_votes = 0
    fallback_crops = 0
    distinct_nums: set[int] = {num}

    for src_tid, id_d in members:
        src_conf = float(id_d.get("confidence", 0.0) or 0.0)
        for v in (id_d.get("distinct_numbers") or []):
            pv = _parse_jersey_int(v)
            if pv is not None:
                distinct_nums.add(pv)
        raw_per = id_d.get("per_image")
        if isinstance(raw_per, list) and raw_per:
            added_confirmed_frames: set[int] = set()
            for entry in raw_per:
                if not isinstance(entry, dict):
                    continue
                orig_tid = int(entry.get("source_track_id", src_tid))
                orig_idx = int(entry.get("source_idx", entry.get("idx", 0)))
                frame = int(entry.get("frame", -1))
                variant = str(entry.get("variant") or "tight")
                crop_file = entry.get("crop_file")
                dedup_key = (orig_tid, frame, variant, crop_file)
                if dedup_key in seen_crop_keys:
                    continue
                seen_crop_keys.add(dedup_key)
                merged_entry = {
                    "idx": len(merged_per_image),
                    "source_track_id": orig_tid,
                    "source_idx": orig_idx,
                    "frame": frame,
                    "reading": entry.get("reading"),
                    "legible": bool(entry.get("legible", False)),
                    "view": entry.get("view", "unknown"),
                    "variant": variant,
                }
                if crop_file is not None:
                    merged_entry["crop_file"] = crop_file
                merged_per_image.append(merged_entry)
                if (
                    merged_entry["legible"]
                    and _parse_jersey_int(merged_entry["reading"]) == num
                    and frame >= 0
                ):
                    added_confirmed_frames.add(frame)
            total_weight += src_conf * len(added_confirmed_frames)
        else:
            v_cnt = int(id_d.get("confirmed_frames", id_d.get("votes", 0)) or 0)
            fallback_votes += v_cnt
            fallback_crops += int(id_d.get("total_crops", 0) or 0)
            total_weight += float(id_d.get("weight", src_conf * v_cnt) or 0.0)

    confs = [float(id_d.get("confidence", 0.0) or 0.0) for _, id_d in members]
    max_conf = round(max(confs), 3)
    min_conf = round(min(confs), 3)

    if merged_per_image:
        merged_votes = len({
            int(e["frame"])
            for e in merged_per_image
            if e["legible"] and _parse_jersey_int(e["reading"]) == num and int(e["frame"]) >= 0
        })
        total_crops = len(merged_per_image)
    else:
        merged_votes = fallback_votes
        total_crops = fallback_crops

    reasons = [
        f"T{src_tid}: {str(id_d.get('reason') or '').strip()}"
        for src_tid, id_d in members
        if str(id_d.get("reason") or "").strip()
    ]
    merged = dict(first_ident)
    merged.update({
        "number": num,
        "name": first_ident.get("name") or f"#{num}",
        "confidence": max_conf,
        "min_member_confidence": min_conf,
        "votes": int(merged_votes),
        "confirmed_frames": int(merged_votes),
        "weight": round(total_weight, 3),
        "total_crops": int(total_crops),
        "second_choice": None,
        "mixed_identities": False,
        "needs_review": False,
        "ambiguity_note": None,
        "conflict_note": None,
        "conflict_fallback": False,
        "partial_digit_exception": any(bool(id_d.get("partial_digit_exception")) for _, id_d in members),
        "auto_merge_eligible": True,
        "identity_scope": scope_key,
        "scope_stable": True,
        "distinct_numbers": sorted(distinct_nums),
        "per_image": merged_per_image,
        "reason": " | ".join(reasons) if reasons else str(first_ident.get("reason") or ""),
        "pass_used": max(int(id_d.get("pass_used", 0) or 0) for _, id_d in members),
        "source_track_ids": [int(t) for t in group_tids],
        "segment_frame_ranges": [list(r) for r in segment_ranges],
        "merged_from_tracks": len(group_tids),
    })
    return merged


def stitch_tracks_by_identity(
    filtered_tracks: dict[int, list[dict[str, Any]]],
    identities: dict[int, dict[str, Any]],
    tracks_meta: dict[int, dict[str, Any]] | None = None,
    *,
    min_confidence: float = 0.85,
    min_confirmed_frames: int = 2,
) -> dict[str, Any]:
    """Deterministically merge non-overlapping post-OCR tracks sharing the same
    confirmed jersey identity within one verified stable scope.

    - Checks every fragment's eligibility BEFORE merging (confidence >= 0.85,
      >= 2 distinct confirmed full-number frames, no mixed/review/conflict
      fallback, reliable stable scope). Post-merge max confidence never upgrades
      a weak fragment.
    - Enforces strict chronological separation of COMPLETE intervals across all
      members of a proposed group, preventing direct, interleaved, touching, and
      transitive overlaps.
    - Allows arbitrarily long gaps (10s, 37s, 90s, ...) within a verified stable
      scope without interpolating samples or inventing motion across breaks.
    - Preserves physical segments, source track IDs, aliases, and deduplicated
      evidence provenance (`source_track_id`, `source_idx`, `crop_file`).
    """
    tracks_meta = tracks_meta or {}
    sorted_tracks: dict[int, list[dict[str, Any]]] = {
        int(tid): sorted(samples, key=lambda s: int(s["frame"]))
        for tid, samples in filtered_tracks.items()
        if samples
    }

    buckets: dict[tuple[str, int], list[tuple[int, int, int]]] = defaultdict(list)
    for tid in sorted(sorted_tracks.keys()):
        ident = identities.get(tid)
        meta = tracks_meta.get(tid)
        ok, scope_key, num = _is_fragment_eligible_for_identity_merge(
            ident,
            meta,
            min_confidence=min_confidence,
            min_confirmed_frames=min_confirmed_frames,
        )
        if not ok or scope_key is None or num is None:
            continue
        ss = sorted_tracks[tid]
        buckets[(scope_key, num)].append((tid, int(ss[0]["frame"]), int(ss[-1]["frame"])))

    merged_tracks: dict[int, list[dict[str, Any]]] = {}
    segments_by_tid: dict[int, list[list[dict[str, Any]]]] = {}
    seg_ranges_by_tid: dict[int, list[list[int]]] = {}
    merged_identities: dict[int, dict[str, Any]] = {}
    aliases: dict[int, int] = {}
    source_tids_by_tid: dict[int, list[int]] = {}
    merged_groups: list[list[int]] = []
    consumed: set[int] = set()

    for (scope_key, _num), items in sorted(buckets.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        items.sort(key=lambda it: (it[1], it[2], it[0]))
        groups: list[list[tuple[int, int, int]]] = []
        for cand in items:
            _, c_start, c_end = cand
            placed = False
            for grp in groups:
                # Strict chronological separation against EVERY member prevents
                # direct, interleaved, touching, and transitive overlaps.
                if all(m_end < c_start or c_end < m_start for _, m_start, m_end in grp):
                    grp.append(cand)
                    placed = True
                    break
            if not placed:
                groups.append([cand])

        for grp in groups:
            if len(grp) < 2:
                continue
            grp.sort(key=lambda it: (it[1], it[2], it[0]))
            group_tids = [it[0] for it in grp]
            canon_tid = group_tids[0]
            segs = [list(sorted_tracks[t]) for t in group_tids]
            seg_ranges = [[int(seg[0]["frame"]), int(seg[-1]["frame"])] for seg in segs]
            merged_samples = [s for seg in segs for s in seg]

            merged_tracks[canon_tid] = merged_samples
            segments_by_tid[canon_tid] = segs
            seg_ranges_by_tid[canon_tid] = seg_ranges
            source_tids_by_tid[canon_tid] = list(group_tids)
            merged_identities[canon_tid] = _merge_identity_records(
                group_tids, identities, seg_ranges, scope_key
            )
            merged_groups.append(list(group_tids))
            for t in group_tids:
                consumed.add(t)
                if t != canon_tid:
                    aliases[t] = canon_tid

    # Carry over all unmerged tracks unchanged with single-segment provenance.
    for tid in sorted(sorted_tracks.keys()):
        if tid in consumed:
            continue
        ss = list(sorted_tracks[tid])
        merged_tracks[tid] = ss
        segments_by_tid[tid] = [ss]
        seg_ranges_by_tid[tid] = [[int(ss[0]["frame"]), int(ss[-1]["frame"])]]
        source_tids_by_tid[tid] = [tid]
        if tid in identities:
            id_copy = dict(identities[tid])
            meta = tracks_meta.get(tid)
            sc, st, _ = resolve_identity_scope(meta, id_copy)
            id_copy.setdefault("identity_scope", sc if st else None)
            id_copy.setdefault("scope_stable", bool(st and sc is not None))
            id_copy.setdefault("source_track_ids", [tid])
            id_copy.setdefault("segment_frame_ranges", [[int(ss[0]["frame"]), int(ss[-1]["frame"])]])
            merged_identities[tid] = id_copy

    return {
        "tracks": merged_tracks,
        "segments": segments_by_tid,
        "segment_ranges": seg_ranges_by_tid,
        "identities": merged_identities,
        "aliases": aliases,
        "source_tids": source_tids_by_tid,
        "merged_groups": merged_groups,
    }


def build_roster(
    identities: dict[int, dict[str, Any]],
    sides_by_tid: dict[int, str | None] | None = None,
) -> list[dict[str, Any]]:
    """Collapse per-track identities into a sorted roster summary scoped by
    reliable identity scope and jersey number (never grouping rival or
    unknown-scope tracks solely by jersey number)."""
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    sides_by_tid = sides_by_tid or {}
    for tid, ident in identities.items():
        if not isinstance(ident, dict):
            continue
        num = _parse_jersey_int(ident.get("number"))
        if num is None or ident.get("mixed_identities", False):
            continue
        scope_key, scope_stable, display_side = resolve_identity_scope(
            meta=None, ident=ident, side_fallback=sides_by_tid.get(tid)
        )
        group_scope = (
            scope_key if (scope_key is not None and scope_stable) else f"unknown_track:{tid}"
        )
        slot = by_key.setdefault((group_scope, num), {
            "number": num,
            "name": ident.get("name") or f"#{num}",
            "tracks": 0,
            "weight": 0.0,
            "confidence": 0.0,
            "sides": set(),
            "scope": scope_key if (scope_key is not None and scope_stable) else None,
        })
        slot["tracks"] += 1
        slot["weight"] += float(ident.get("weight", 0.0))
        slot["confidence"] = max(slot["confidence"], float(ident.get("confidence", 0.0)))
        if display_side is not None:
            slot["sides"].add(str(display_side))

    roster = sorted(
        by_key.values(),
        key=lambda d: (d["number"], str(d.get("scope") or ""), sorted(d["sides"])),
    )
    for slot in roster:
        slot["weight"] = round(slot["weight"], 3)
        slot["confidence"] = round(slot["confidence"], 3)
        if slot["sides"]:
            slot["sides"] = sorted(slot["sides"])
        else:
            slot.pop("sides", None)
        if slot.get("scope") is None:
            slot.pop("scope", None)
    return roster


# ────────────────────────────────────────────────────────────────────────────
# Main Identifier: Harvest in Loop -> Post-Stitch Select -> Vertex AI Helium
# ────────────────────────────────────────────────────────────────────────────

def _resolve_gcp_project(
    explicit: str | None = None,
    *,
    allow_adc: bool = False,
) -> str | None:
    """Resolve GCP project in priority order:
      1. Explicit `--gcp-project`
      2. Environment `GOOGLE_CLOUD_PROJECT` (and GCP_PROJECT/CLARA_GCP_PROJECT/GCLOUD_PROJECT)
      3. `google.auth.default()` ADC metadata (when `allow_adc=True`)
    """
    if explicit and str(explicit).strip():
        return str(explicit).strip()
    for env_key in ("GOOGLE_CLOUD_PROJECT", "GCP_PROJECT", "CLARA_GCP_PROJECT", "GCLOUD_PROJECT"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    if allow_adc:
        try:
            import google.auth
            _, adc_project = google.auth.default()
            if adc_project and str(adc_project).strip():
                return str(adc_project).strip()
        except Exception:
            pass
    return None


def _default_spill_root() -> str:
    env_tmp = os.environ.get("CLARA_TMP_DIR", "").strip()
    if env_tmp:
        Path(env_tmp).mkdir(parents=True, exist_ok=True)
        return env_tmp
    return tempfile.gettempdir()


class JerseyIdentifier:
    """Post-stitch cloud-multimodal jersey identifier powered by Vertex AI Gemini Helium.

    Usage inside CLARA:
      1. During tracking loop (zero GPU/API impact, bounded RAM via disk spill):
           identifier.observe(raw_tid, frame_bgr, bbox, pose=sample.get("pose"), frame_idx=fidx)
      2. After `stitch_tracks` + filtering:
           identities, stitch_candidates = identifier.resolve(
               aliases=stitch_aliases,
               tracks_meta={tid: {"side": side, "frames": frame_set}},
               crops_out_dir=out / "ocr_crops",
               out_root=out,
               fps=fps,
           )
    """

    def __init__(
        self,
        roster_path: str | Path | None = None,
        *,
        model: str = DEFAULT_ID_MODEL,
        gcp_project: str | None = None,
        gcp_location: str = DEFAULT_GCP_LOCATION,
        max_workers: int = DEFAULT_MAX_WORKERS,
        max_candidates_per_fragment: int = 24,
        max_raw_fragments: int = DEFAULT_MAX_RAW_FRAGMENTS,
        max_crops_per_track: int = 12,
        pass1_thinking_budget: int = DEFAULT_PASS1_THINKING_BUDGET,
        pass2_thinking_budget: int = DEFAULT_PASS2_THINKING_BUDGET,
        min_crop_px: int = 18,
        min_shoulder_aspect: float = 0.24,
        min_blur_var: float = 25.0,
        fps: float = 30.0,
        min_harvest_interval_s: float = 0.4,
        pass1_wide_count: int = 1,
        initial_burst: int = 0,
        enable_fallback_harvest: bool = False,
        fallback_min_crop_px: int = 12,
        fallback_min_blur_var: float = 8.0,
        fallback_min_shoulder_aspect: float = 0.14,
        spill_root: str | Path | None = None,
        client: Any = None,
        call_fn: Callable[[list[PreparedCrop], int, int], dict[str, Any]] | None = None,
        async_harvest: bool = False,
    ):
        self.roster: dict[int, str] = load_roster(roster_path) if roster_path is not None else {}
        self.model = str(model or DEFAULT_ID_MODEL).strip()
        self.gcp_project = _resolve_gcp_project(gcp_project, allow_adc=False)
        self.gcp_location = str(gcp_location or DEFAULT_GCP_LOCATION).strip()
        self.max_workers = max(1, int(max_workers))
        self.max_candidates_per_fragment = max(4, int(max_candidates_per_fragment))
        env_max_frags = (os.environ.get("CLARA_OCR_MAX_RAW_FRAGMENTS") or "").strip()
        if max_raw_fragments == DEFAULT_MAX_RAW_FRAGMENTS and env_max_frags.isdigit():
            max_raw_fragments = int(env_max_frags)
        self.max_raw_fragments = max(16, int(max_raw_fragments))
        self._evicted_fragments = 0
        self.max_crops_per_track = max(4, int(max_crops_per_track))
        self.pass1_thinking_budget = max(0, int(pass1_thinking_budget))
        self.pass2_thinking_budget = max(0, int(pass2_thinking_budget))
        self.min_crop_px = int(min_crop_px)
        self.min_shoulder_aspect = float(min_shoulder_aspect)
        self.min_blur_var = float(min_blur_var)
        self.pass1_wide_count = max(1, min(4, int(pass1_wide_count)))
        self.initial_burst = max(0, int(initial_burst))
        self.enable_fallback_harvest = bool(enable_fallback_harvest)
        self.fallback_min_crop_px = max(6, int(fallback_min_crop_px))
        self.fallback_min_blur_var = max(0.0, float(fallback_min_blur_var))
        self.fallback_min_shoulder_aspect = max(0.05, float(fallback_min_shoulder_aspect))

        fps_val = float(fps)
        if not math.isfinite(fps_val) or fps_val <= 0.0:
            fps_val = 30.0
        interval_val = float(min_harvest_interval_s)
        if not math.isfinite(interval_val) or interval_val < 0.0:
            interval_val = 0.4
        self.fps = fps_val
        self.min_harvest_interval_s = interval_val
        self._harvest_gap_frames = max(3, int(round(self.fps * self.min_harvest_interval_s)))
        self._harvest_retry_frames = max(3, self._harvest_gap_frames // 4)

        self._spill_root = str(spill_root) if spill_root is not None else None
        self._harvest_dir: Path | None = None
        self._finalizer: weakref.finalize | None = None
        self._file_seq = 0

        self._client = client
        self._client_lock = threading.Lock()
        self._call_fn = call_fn
        self.checkpoint = None
        self._candidates: dict[int, list[CropCandidate]] = {}
        self._fallback_candidates: dict[int, list[CropCandidate]] = {}
        self._fallback_next_eligible_frame: dict[int, int] = {}
        self._fragment_last_frame: dict[int, int] = {}
        self._next_eligible_frame: dict[int, int] = {}
        self._rejected_only_order: OrderedDict[int, int] = OrderedDict()
        self._fallback_frame_counter: dict[int, int] = {}
        self.spill_write_failures: int = 0
        self.last_stitch_candidates: list[dict[str, Any]] = []
        self.last_resolve_stats: dict[str, Any] = {}
        self._stats_lock = threading.Lock()
        self._quota = QuotaGate()
        self._async_harvest = bool(async_harvest)
        self._harvest_q: queue.Queue | None = None
        self._harvest_worker: threading.Thread | None = None
        self._harvest_error: BaseException | None = None
        if self._async_harvest:
            self._harvest_q = queue.Queue(maxsize=256)
            self._harvest_worker = threading.Thread(
                target=self._run_harvest_worker,
                args=(self._harvest_q,),
                name="clara-ocr-harvest",
                daemon=True,
            )
            self._harvest_worker.start()

    def _ensure_harvest_dir(self) -> Path:
        if self._harvest_dir is None:
            root = self._spill_root or _default_spill_root()
            Path(root).mkdir(parents=True, exist_ok=True)
            self._harvest_dir = Path(tempfile.mkdtemp(prefix="clara_ocr_harvest_", dir=root))
            self._finalizer = weakref.finalize(
                self, shutil.rmtree, str(self._harvest_dir), True
            )
        return self._harvest_dir

    def _run_harvest_worker(self, q: queue.Queue) -> None:
        while True:
            item = q.get()
            try:
                if item is None:
                    return
                if self._harvest_error is not None:
                    continue
                tid_int, fidx, payload = item
                next_ok = self._next_eligible_frame.get(tid_int)
                if next_ok is not None and fidx < next_ok:
                    continue
                ext = None
                fallback_ext = None
                if payload is not None:
                    if len(payload) == 7 and payload[0] == "fallback":
                        _, tight_bgr, wide_bgr, tight_box, wide_box, shoulder_aspect, pose_used = payload
                        fallback_ext = _finalize_torso_extraction(
                            tight_bgr,
                            wide_bgr,
                            tight_box,
                            wide_box,
                            shoulder_aspect,
                            pose_used,
                            min_blur_var=self.fallback_min_blur_var,
                            check_quality=True,
                            copy_crops=False,
                        )
                    else:
                        tight_bgr, wide_bgr, tight_box, wide_box, shoulder_aspect, pose_used = payload
                        ext = _finalize_torso_extraction(
                            tight_bgr,
                            wide_bgr,
                            tight_box,
                            wide_box,
                            shoulder_aspect,
                            pose_used,
                            min_blur_var=self.min_blur_var,
                            check_quality=True,
                            copy_crops=False,
                        )
                        if (
                            ext is None
                            and self.enable_fallback_harvest
                            and len(self._candidates.get(tid_int, ())) < 4
                            and fidx >= self._fallback_next_eligible_frame.get(tid_int, -1)
                        ):
                            fallback_ext = _finalize_torso_extraction(
                                tight_bgr,
                                wide_bgr,
                                tight_box,
                                wide_box,
                                shoulder_aspect,
                                pose_used,
                                min_blur_var=self.fallback_min_blur_var,
                                check_quality=True,
                                copy_crops=False,
                            )
                self._commit_harvest_result(tid_int, fidx, ext, fallback_ext=fallback_ext)
            except BaseException as exc:
                # Drain queued items so put(), join() and close() cannot hang.
                # Never resolve or publish the partial candidate set.
                self._harvest_error = exc
            finally:
                q.task_done()

    def flush_harvest(self) -> None:
        """Wait for any pending background harvest tasks to finish in strict FIFO order."""
        q = getattr(self, "_harvest_q", None)
        worker = getattr(self, "_harvest_worker", None)
        if q is not None and worker is not None and worker.is_alive():
            q.join()
        error = getattr(self, "_harvest_error", None)
        if error is not None:
            raise RuntimeError("Falló la preparación asíncrona de recortes OCR") from error

    def _stop_harvest_worker(self) -> None:
        q = getattr(self, "_harvest_q", None)
        worker = getattr(self, "_harvest_worker", None)
        self._harvest_q = None
        self._harvest_worker = None
        if q is not None and worker is not None and worker.is_alive():
            q.put(None)
            worker.join()

    def close(self) -> None:
        """Delete temporary spilled native crops and clear all harvested/gating metadata."""
        self._stop_harvest_worker()
        self._candidates.clear()
        fb_cands = getattr(self, "_fallback_candidates", None)
        if fb_cands is not None:
            fb_cands.clear()
        fb_next = getattr(self, "_fallback_next_eligible_frame", None)
        if fb_next is not None:
            fb_next.clear()
        self._fragment_last_frame.clear()
        self._next_eligible_frame.clear()
        self._rejected_only_order.clear()
        self._fallback_frame_counter.clear()
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()
        elif self._harvest_dir is not None and self._harvest_dir.exists():
            shutil.rmtree(self._harvest_dir, ignore_errors=True)
        self._harvest_dir = None
        self._finalizer = None

    def _spill_crop_pair(
        self,
        tid: int,
        fidx: int,
        tight_bgr: np.ndarray,
        wide_bgr: np.ndarray,
    ) -> tuple[str, str]:
        hdir = self._ensure_harvest_dir()
        self._file_seq += 1
        seq = self._file_seq
        t_name = f"t{tid}_f{fidx}_{seq}_t.npy"
        w_name = f"t{tid}_f{fidx}_{seq}_w.npy"
        t_path = hdir / t_name
        w_path = hdir / w_name
        try:
            _write_native_crop(t_path, tight_bgr)
            _write_native_crop(w_path, wide_bgr)
        except Exception:
            for p in (t_path, w_path):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        return t_name, w_name

    def _record_rejected_only(self, tid: int, fidx: int) -> None:
        """Track bounded retry state for IDs that have no harvested candidates yet."""
        if tid in self._candidates:
            return
        self._rejected_only_order[tid] = fidx
        self._rejected_only_order.move_to_end(tid)
        while len(self._rejected_only_order) > self.max_raw_fragments:
            victim_tid, _ = self._rejected_only_order.popitem(last=False)
            if victim_tid not in self._candidates:
                self._next_eligible_frame.pop(victim_tid, None)
                self._fallback_frame_counter.pop(victim_tid, None)

    def _evict_fragment_if_full(self, incoming_tid: int) -> None:
        if incoming_tid in self._candidates or len(self._candidates) < self.max_raw_fragments:
            return
        # Evict the stalest shortest raw fragment (noise fragments first) to cap disk & RAM.
        victim_tid = min(
            self._candidates.keys(),
            key=lambda t: (len(self._candidates[t]), self._fragment_last_frame.get(t, -1), t),
        )
        dropped_list = self._candidates.pop(victim_tid, [])
        dropped_fb = getattr(self, "_fallback_candidates", {}).pop(victim_tid, [])
        getattr(self, "_fallback_next_eligible_frame", {}).pop(victim_tid, None)
        self._fragment_last_frame.pop(victim_tid, None)
        self._next_eligible_frame.pop(victim_tid, None)
        self._fallback_frame_counter.pop(victim_tid, None)
        self._rejected_only_order.pop(victim_tid, None)
        for c in dropped_list + dropped_fb:
            _unlink_candidate_files(c, self._harvest_dir)
        self._evicted_fragments = int(getattr(self, "_evicted_fragments", 0)) + 1
        if self._evicted_fragments == 1:
            print(
                f"⚠ [OCR] Límite max_raw_fragments={self.max_raw_fragments} alcanzado; "
                "se están descartando fragmentos antiguos (sube CLARA_OCR_MAX_RAW_FRAGMENTS).",
                flush=True,
            )

    @property
    def engines(self) -> list[str]:
        return [self.model]

    def identidades(self) -> dict[str, Any]:
        """Stable OCR provenance block for `run_provenance.RegistroRun`."""
        return {
            "backend": "vertex_ai",
            "modelo": self.model,
            "location": self.gcp_location,
            "roster": bool(self.roster),
        }

    def _get_client(self):
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is not None:
                return self._client
            project = _resolve_gcp_project(self.gcp_project, allow_adc=True)
            if not project:
                raise ValueError(
                    "Vertex AI paid tier requiere --gcp-project, GOOGLE_CLOUD_PROJECT "
                    "o credenciales ADC de GCP via google.auth.default() "
                    "(nunca se usa Free Tier para proteger datos de menores)."
                )
            self.gcp_project = project
            from google import genai
            self._client = genai.Client(
                vertexai=True,
                project=self.gcp_project,
                location=self.gcp_location,
            )
            return self._client

    def partition_candidates(self, partitions):
        """Route each stored crop by source frame before computing endpoint colors.

        Called after the final observe(). Crops inside an unresolved overlap
        must not vote for either fragment, even when the same tracker ID persists.
        """
        self.flush_harvest()
        fb_map = getattr(self, "_fallback_candidates", None)
        for raw_tid, intervals in partitions.items():
            for store in (self._candidates, fb_map) if fb_map is not None else (self._candidates,):
                for cand in store.pop(raw_tid, []):
                    for lo, hi, frag in intervals:
                        if lo <= cand.frame <= hi:
                            store.setdefault(frag, []).append(cand)
                            break
                    else:
                        _unlink_candidate_files(cand, self._harvest_dir)

    def compute_fragment_endpoint_color(
        self,
        raw_tid: int,
        end: str = "tail",
        *,
        max_samples: int = 3,
    ) -> tuple[float, float, float] | None:
        """Lazily sample up to `max_samples` existing native tight torso crops
        near the outgoing ('tail') or incoming ('head') end of `raw_tid` and
        return a CPU Lab median descriptor `(L*, a*, b*)`, or None if unknown."""
        self.flush_harvest()
        if self._harvest_dir is None:
            return None
        cands = self._candidates.get(int(raw_tid))
        if not cands:
            return None
        ordered = sorted(cands, key=lambda c: c.frame)
        k = max(1, int(max_samples))
        picked = ordered[-k:] if end == "tail" else ordered[:k]
        descs: list[tuple[float, float, float]] = []
        for cand in picked:
            try:
                bgr = cand.load_tight_bgr(self._harvest_dir)
            except (OSError, ValueError, RuntimeError, EOFError):
                continue
            desc = compute_torso_lab_descriptor(bgr)
            if desc is not None:
                descs.append(desc)
        if not descs:
            return None
        arr = np.asarray(descs, dtype=np.float32)
        return (
            round(float(np.median(arr[:, 0])), 3),
            round(float(np.median(arr[:, 1])), 3),
            round(float(np.median(arr[:, 2])), 3),
        )

    def _commit_fallback_result(self, tid_int: int, fidx: int, fb_ext: TorsoExtraction) -> None:
        if len(self._candidates.get(tid_int, ())) >= 4:
            return
        try:
            t_file, w_file = self._spill_crop_pair(tid_int, fidx, fb_ext.tight_bgr, fb_ext.wide_bgr)
        except (OSError, ValueError):
            self.spill_write_failures += 1
            return
        fb_list = self._fallback_candidates.setdefault(tid_int, [])
        self._fallback_next_eligible_frame[tid_int] = fidx + max(self._harvest_retry_frames * 2, 6)
        fb_list.append(CropCandidate(
            frame=fidx,
            quality_score=fb_ext.quality_score,
            blur_var=fb_ext.blur_var,
            torso_min_side=fb_ext.torso_min_side,
            shoulder_aspect=fb_ext.shoulder_aspect,
            pose_used=fb_ext.pose_used,
            tight_file=t_file,
            wide_file=w_file,
        ))
        if len(fb_list) > 4:
            self._fallback_candidates[tid_int] = _thin_candidates_temporal(
                fb_list, 4, harvest_dir=self._harvest_dir
            )

    def _commit_harvest_result(
        self,
        tid_int: int,
        fidx: int,
        ext: TorsoExtraction | None,
        *,
        fallback_ext: TorsoExtraction | None = None,
    ) -> bool:
        if ext is None:
            if fallback_ext is not None:
                self._commit_fallback_result(tid_int, fidx, fallback_ext)
            self._next_eligible_frame[tid_int] = fidx + self._harvest_retry_frames
            self._record_rejected_only(tid_int, fidx)
            return False

        try:
            t_file, w_file = self._spill_crop_pair(tid_int, fidx, ext.tight_bgr, ext.wide_bgr)
        except (OSError, ValueError):
            self.spill_write_failures += 1
            self._next_eligible_frame[tid_int] = fidx + self._harvest_retry_frames
            self._record_rejected_only(tid_int, fidx)
            return False

        self._rejected_only_order.pop(tid_int, None)
        self._evict_fragment_if_full(tid_int)
        cands = self._candidates.setdefault(tid_int, [])
        self._fragment_last_frame[tid_int] = max(fidx, self._fragment_last_frame.get(tid_int, -1))
        cands.append(CropCandidate(
            frame=fidx,
            quality_score=ext.quality_score,
            blur_var=ext.blur_var,
            torso_min_side=ext.torso_min_side,
            shoulder_aspect=ext.shoulder_aspect,
            pose_used=ext.pose_used,
            tight_file=t_file,
            wide_file=w_file,
        ))
        # Initial burst ensures short ~1s tracks gather >= 4 distinct frames
        # instead of starving at 1 frame under the steady-state 0.4s gap.
        burst_target = getattr(self, "initial_burst", 0)
        gap = self._harvest_retry_frames if len(cands) < burst_target else self._harvest_gap_frames
        self._next_eligible_frame[tid_int] = fidx + gap
        if len(cands) > self.max_candidates_per_fragment:
            self._candidates[tid_int] = _thin_candidates_temporal(
                cands, self.max_candidates_per_fragment, harvest_dir=self._harvest_dir
            )
        return True

    def observe(
        self,
        tid: int,
        frame: np.ndarray,
        bbox: list[float] | tuple[float, float, float, float],
        pose: dict[str, Any] | None = None,
        frame_idx: int | None = None,
    ) -> bool:
        """Harvest a pose-guided torso candidate during tracking (CPU-only, zero OCR).

        Gates work per raw track ID via `next_eligible_frame` BEFORE calling
        `extract_torso_variants()` so skipped calls do not read pixels, check
        pose, score quality, do I/O, or extend deadlines. Accepted tight/wide
        native BGR crops are spilled as uncompressed `.npy` (`allow_pickle=False`)
        under the temporary harvest directory; PNG preparation is deferred until
        post-stitch resolution. On spill write failure, both partial files are
        removed, existing candidates are preserved, a bounded retry cooldown is
        applied, and `spill_write_failures` is incremented.
        """
        tid_int = int(tid)
        if frame_idx is None:
            fidx = self._fallback_frame_counter.get(tid_int, 0)
            self._fallback_frame_counter[tid_int] = fidx + 1
        else:
            fidx = int(frame_idx)

        next_ok = self._next_eligible_frame.get(tid_int)
        if next_ok is not None and fidx < next_ok:
            return False

        q = getattr(self, "_harvest_q", None)
        worker = getattr(self, "_harvest_worker", None)
        if q is not None and worker is not None and worker.is_alive():
            if frame is None or frame.ndim < 2:
                q.put((tid_int, fidx, None))
                return True
            H, W = frame.shape[:2]
            computed = _compute_torso_boxes(
                H, W, bbox, pose=pose,
                min_crop_px=self.min_crop_px,
                min_shoulder_aspect=self.min_shoulder_aspect,
                check_quality=True,
            )
            if computed is None:
                fb_payload = None
                if (
                    self.enable_fallback_harvest
                    and len(self._candidates.get(tid_int, ())) < 4
                    and fidx >= self._fallback_next_eligible_frame.get(tid_int, -1)
                ):
                    fb_comp = _compute_torso_boxes(
                        H, W, bbox, pose=pose,
                        min_crop_px=self.fallback_min_crop_px,
                        min_shoulder_aspect=self.fallback_min_shoulder_aspect,
                        check_quality=False,
                    )
                    if fb_comp is not None:
                        ft_box, fw_box, f_aspect, f_pose = fb_comp
                        ftx1, fty1, ftx2, fty2 = ft_box
                        fwx1, fwy1, fwx2, fwy2 = fw_box
                        fb_payload = (
                            "fallback",
                            frame[fty1:fty2, ftx1:ftx2].copy(),
                            frame[fwy1:fwy2, fwx1:fwx2].copy(),
                            ft_box,
                            fw_box,
                            f_aspect,
                            f_pose,
                        )
                q.put((tid_int, fidx, fb_payload))
                return True
            tight_box, wide_box, shoulder_aspect, pose_used = computed
            tx1, ty1, tx2, ty2 = tight_box
            wx1, wy1, wx2, wy2 = wide_box
            payload = (
                frame[ty1:ty2, tx1:tx2].copy(),
                frame[wy1:wy2, wx1:wx2].copy(),
                tight_box,
                wide_box,
                shoulder_aspect,
                pose_used,
            )
            q.put((tid_int, fidx, payload))
            return True

        ext = extract_torso_variants(
            frame,
            bbox,
            pose=pose,
            min_crop_px=self.min_crop_px,
            min_shoulder_aspect=self.min_shoulder_aspect,
            min_blur_var=self.min_blur_var,
            check_quality=True,
        )
        fallback_ext = None
        if (
            ext is None
            and self.enable_fallback_harvest
            and len(self._candidates.get(tid_int, ())) < 4
            and fidx >= self._fallback_next_eligible_frame.get(tid_int, -1)
        ):
            fallback_ext = extract_torso_variants(
                frame,
                bbox,
                pose=pose,
                min_crop_px=self.fallback_min_crop_px,
                min_shoulder_aspect=self.fallback_min_shoulder_aspect,
                min_blur_var=self.fallback_min_blur_var,
                check_quality=False,
            )
            if fallback_ext is not None and fallback_ext.blur_var < self.fallback_min_blur_var:
                fallback_ext = None
        return self._commit_harvest_result(tid_int, fidx, ext, fallback_ext=fallback_ext)

    def _call_helium(
        self,
        crops: list[PreparedCrop],
        pass_num: int,
        thinking_budget: int,
    ) -> dict[str, Any]:
        if self._call_fn is not None:
            raw = self._call_fn(crops, pass_num, thinking_budget)
            return _extract_response_json(raw)

        from google.genai import types

        client = self._get_client()
        roster_nums = sorted(self.roster.keys()) if self.roster else None
        prompt = _build_ocr_prompt(crops, roster_numbers=roster_nums, pass_num=pass_num)
        contents: list[Any] = [prompt]
        for c in crops:
            contents.append(types.Part.from_bytes(data=c.png_bytes, mime_type="image/png"))

        config = types.GenerateContentConfig(
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=_build_response_schema(),
            thinking_config=_build_thinking_config(self.model, pass_num, thinking_budget),
        )
        resp = client.models.generate_content(
            model=self.model,
            contents=contents,
            config=config,
        )
        return _extract_response_json(resp)

    def _unresolved_track_result(self, reason: str) -> dict[str, Any]:
        return {
            "number": None,
            "name": "desconocida",
            "confidence": 0.0,
            "votes": 0,
            "confirmed_frames": 0,
            "weight": 0.0,
            "total_crops": 0,
            "second_choice": None,
            "mixed_identities": False,
            "needs_review": True,
            "ambiguity_note": None,
            "conflict_note": None,
            "conflict_fallback": False,
            "auto_merge_eligible": False,
            "distinct_numbers": [],
            "per_image": [],
            "reason": reason,
            "pass_used": 0,
            "engine": self.model,
            "source": "auto_ocr",
        }

    def _bump_resolve_stat(self, key: str, delta: int = 1) -> None:
        with self._stats_lock:
            self.last_resolve_stats[key] = int(self.last_resolve_stats.get(key, 0)) + delta

    def _ocr_pass(self, tid, crops, stage, budget):
        journal = self.checkpoint
        if journal is not None:
            key = journal.ocr_key(tid, self.model, crops, stage, budget)
            response = journal.cached(key)
            if response is not None:
                self._bump_resolve_stat("checkpoint_hits")
                return _normalize_helium_payload(response, crops)
        response = self._quota.call(
            lambda: self._call_helium(crops, stage, budget), stage, self._bump_resolve_stat)
        parsed = _normalize_helium_payload(response, crops)
        if journal is not None:
            journal.save_response(key, response)
        return parsed

    def _resolve_single_track(
        self,
        tid: int,
        merged_cands: list[CropCandidate],
        crops_out_dir: Path | None,
        out_root: Path | None,
    ) -> dict[str, Any]:
        selected = select_diverse_candidates(
            merged_cands,
            max_crops=min(self.max_crops_per_track, MAX_PNG_ENCODES_PER_TRACK),
        )
        if not selected:
            return self._unresolved_track_result(
                "Sin recortes de torso válidos tras filtros de calidad/pose."
            )

        png_cache: dict[tuple[int, str], bytes] = {}
        try:
            # Pass 1: up to 4 sharpest temporally spread PNGs (3 tight + 1 wide),
            # prepared lazily and isolated per track so corrupt/missing crops
            # never abort other tracks.
            p1_errors: list[str] = []
            try:
                pass1_crops = build_pass1_crops(
                    selected,
                    harvest_dir=self._harvest_dir,
                    png_cache=png_cache,
                    skip_corrupt=True,
                    errors=p1_errors,
                    min_wide=getattr(self, "pass1_wide_count", 1),
                )
            except Exception as exc:
                pass1_crops = []
                p1_errors.append(str(exc))

            if not pass1_crops:
                self._bump_resolve_stat("prep_failures")
                err_summary = "; ".join(p1_errors[:3]) if p1_errors else "sin recortes legibles"
                return self._unresolved_track_result(
                    f"Sin evidencia utilizable tras error al preparar recortes: {err_summary}"
                )

            final_crops = pass1_crops
            pass_used = 1
            try:
                parsed = self._ocr_pass(tid, pass1_crops, 1, self.pass1_thinking_budget)
            except CheckpointError:
                raise
            except Exception as exc:
                self._bump_resolve_stat("failures")
                if throttled(exc):
                    self._bump_resolve_stat("throttling")
                    # A quota failure is not evidence that more PNGs are needed.
                    return self._unresolved_track_result(f"Error en Pass 1: {exc}")
                parsed = {
                    "number": None,
                    "second_choice": None,
                    "confidence": 0.0,
                    "agree_tiles": 0,
                    "confirmed_frames": 0,
                    "mixed_identities": False,
                    "needs_review": True,
                    "ambiguity_note": None,
                    "auto_merge_eligible": False,
                    "distinct_numbers": [],
                    "per_image": [
                        {
                            "idx": c.idx,
                            "frame": c.frame,
                            "reading": None,
                            "legible": False,
                            "view": "error",
                            "variant": c.variant,
                        }
                        for c in pass1_crops
                    ],
                    "reason": f"Error en Pass 1: {exc}",
                }

            # Pass 2 escalation: up to 12 individual PNGs (at least 2 wide),
            # prepared only on escalation and capped at 12 distinct encodes total.
            # If escalation prep fails or adds no new usable crops due to crop errors,
            # preserve the valid Pass 1 result cleanly.
            if _needs_pass2(parsed):
                p2_errors: list[str] = []
                try:
                    pass2_crops = build_pass2_crops(
                        selected,
                        harvest_dir=self._harvest_dir,
                        pass1_crops=pass1_crops,
                        png_cache=png_cache,
                        max_png_encodes=MAX_PNG_ENCODES_PER_TRACK,
                        skip_corrupt=True,
                        errors=p2_errors,
                    )
                except Exception as exc:
                    pass2_crops = []
                    p2_errors.append(str(exc))

                p1_keys = {(c.frame, c.variant) for c in pass1_crops}
                p2_keys = {(c.frame, c.variant) for c in pass2_crops}
                prep_failed_without_new_evidence = (not pass2_crops) or (
                    bool(p2_errors) and p2_keys.issubset(p1_keys)
                )
                if prep_failed_without_new_evidence:
                    self._bump_resolve_stat("prep_failures")
                    err_summary = "; ".join(p2_errors[:3]) if p2_errors else "sin recortes adicionales"
                    parsed["reason"] = (
                        (parsed.get("reason") or "")
                        + f" | Error al preparar Pass 2 (Pass 1 conservado): {err_summary}"
                    ).strip(" |")
                else:
                    self._bump_resolve_stat("escalations")
                    try:
                        parsed = self._ocr_pass(tid, pass2_crops, 2, self.pass2_thinking_budget)
                        final_crops = pass2_crops
                        pass_used = 2
                    except CheckpointError:
                        raise
                    except Exception as exc:
                        self._bump_resolve_stat("failures")
                        if throttled(exc):
                            self._bump_resolve_stat("throttling")
                            parsed.update(needs_review=True, auto_merge_eligible=False)
                        parsed["reason"] = (
                            (parsed.get("reason") or "") + f" | Error en Pass 2: {exc}"
                        ).strip(" |")

            # Optional: persist the selected individual PNGs into <out_dir>/ocr_crops/
            # reusing cached bytes from the final sent crops.
            if crops_out_dir is not None:
                track_dir = crops_out_dir / f"track_{tid}"
                track_dir.mkdir(parents=True, exist_ok=True)
                crop_by_idx = {c.idx: c for c in final_crops}
                for entry in parsed["per_image"]:
                    c = crop_by_idx.get(entry["idx"])
                    if c is None:
                        continue
                    fname = f"img_{c.idx:02d}_f{c.frame}_{c.variant}.png"
                    fpath = track_dir / fname
                    fpath.write_bytes(c.png_bytes)
                    if out_root is not None:
                        try:
                            rel = fpath.relative_to(out_root).as_posix()
                        except ValueError:
                            rel = f"ocr_crops/track_{tid}/{fname}"
                    else:
                        rel = f"ocr_crops/track_{tid}/{fname}"
                    entry["crop_file"] = rel
        finally:
            png_cache.clear()

        num = parsed["number"]
        agree = int(parsed["agree_tiles"])
        conf = float(parsed["confidence"])
        name = self.roster.get(num, f"#{num}") if num is not None else "desconocida"

        return {
            "number": num,
            "name": name,
            "confidence": round(conf, 3),
            "votes": agree,
            "confirmed_frames": int(parsed.get("confirmed_frames", agree)),
            "weight": round(conf * agree, 3),
            "total_crops": len(final_crops),
            "second_choice": parsed["second_choice"],
            "mixed_identities": bool(parsed["mixed_identities"]),
            "needs_review": bool(parsed.get("needs_review", False)),
            "ambiguity_note": parsed.get("ambiguity_note"),
            "conflict_note": None,
            "conflict_fallback": False,
            "partial_digit_exception": bool(parsed.get("partial_digit_exception", False)),
            "auto_merge_eligible": bool(parsed.get("auto_merge_eligible", False)),
            "distinct_numbers": list(parsed["distinct_numbers"]),
            "per_image": parsed["per_image"],
            "reason": parsed["reason"],
            "pass_used": pass_used,
            "engine": self.model,
            "source": "auto_ocr",
        }

    def merge_post_stitch_candidates(
        self,
        aliases: dict[int, int] | None = None,
        allowed_tids: set[int] | None = None,
        retained_frames_by_tid: dict[int, set[int]] | None = None,
    ) -> dict[int, list[CropCandidate]]:
        """Merge raw-fragment candidates into stitched survivor track buckets,
        intersecting with each survivor's retained frames when provided."""
        self.flush_harvest()
        aliases = aliases or {}
        merged: dict[int, list[CropCandidate]] = defaultdict(list)
        for raw_tid, cands in self._candidates.items():
            surv = _canonical_tid(raw_tid, aliases)
            if allowed_tids is not None and surv not in allowed_tids:
                continue
            if retained_frames_by_tid is not None and surv in retained_frames_by_tid:
                keep_frames = retained_frames_by_tid[surv]
                if not keep_frames:
                    continue
                kept = [c for c in cands if int(c.frame) in keep_frames]
                if kept:
                    merged[surv].extend(kept)
            else:
                merged[surv].extend(cands)
        if allowed_tids is not None:
            for tid in allowed_tids:
                merged.setdefault(int(tid), [])
        fb_map = getattr(self, "_fallback_candidates", None)
        if fb_map:
            fb_by_surv: dict[int, list[CropCandidate]] = defaultdict(list)
            for raw_tid, cands in fb_map.items():
                surv = _canonical_tid(raw_tid, aliases)
                if allowed_tids is not None and surv not in allowed_tids:
                    continue
                if retained_frames_by_tid is not None and surv in retained_frames_by_tid:
                    keep_frames = retained_frames_by_tid[surv]
                    kept = [c for c in cands if int(c.frame) in keep_frames]
                else:
                    kept = list(cands)
                if kept:
                    fb_by_surv[surv].extend(kept)
            for surv, fb_cands in fb_by_surv.items():
                existing = merged.setdefault(surv, [])
                if len(existing) >= 4:
                    continue
                seen_f = {c.frame for c in existing}
                avail = [c for c in fb_cands if c.frame not in seen_f]
                if avail:
                    need = 4 - len(existing)
                    existing.extend(select_diverse_candidates(avail, max_crops=need))
        return dict(merged)

    def resolve(
        self,
        aliases: dict[int, int] | None = None,
        tracks_meta: dict[int, dict[str, Any]] | None = None,
        crops_out_dir: str | Path | None = None,
        out_root: str | Path | None = None,
        fps: float | None = None,
        *,
        close_harvest: bool = True,
    ) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
        """Resolve surviving post-stitch tracks via Vertex AI Gemini Helium,
        cleaning up the temporary spilled harvest directory when finished.

        Distinguishes `tracks_meta=None` (legacy unrestricted call) from
        `tracks_meta={}` (zero survivors: returns empty results immediately
        without creating a Vertex client or sending requests, releasing temp files).

        Returns `(identities_by_tid, ocr_stitch_candidates)`.
        """
        t0 = time.perf_counter()
        self.flush_harvest()
        self.last_resolve_stats = {
            "max_workers": self.max_workers,
            "tracks_total": 0,
            "requests": 0,
            "escalations": 0,
            "failures": 0,
            "throttling": 0,
            "rate_limit_events": 0,
            "retry_requests": 0,
            "retry_recoveries": 0,
            "cooldown_skips": 0,
            "cooldown_worker_ms": 0,
            "pass1_worker_ms": 0,
            "pass2_worker_ms": 0,
            "pass1_requests": 0,
            "pass2_requests": 0,
            "prep_failures": 0,
            "latency_ms": 0.0,
        }

        if tracks_meta is None:
            tracks_meta_norm: dict[int, dict[str, Any]] = {}
            allowed_tids: set[int] | None = None
            retained_frames_by_tid: dict[int, set[int]] | None = None
        else:
            tracks_meta_norm = {int(k): v for k, v in tracks_meta.items()}
            allowed_tids = set(tracks_meta_norm.keys())
            if not allowed_tids:
                try:
                    self.last_stitch_candidates = []
                    self.last_resolve_stats["latency_ms"] = round(
                        (time.perf_counter() - t0) * 1000.0, 2
                    )
                    return {}, []
                finally:
                    if close_harvest:
                        self.close()
            retained_frames_by_tid = {}
            for tid, meta in tracks_meta_norm.items():
                if isinstance(meta, dict) and "frames" in meta and meta["frames"] is not None:
                    retained_frames_by_tid[tid] = {int(f) for f in meta["frames"]}

        merged_by_tid = self.merge_post_stitch_candidates(
            aliases=aliases,
            allowed_tids=allowed_tids,
            retained_frames_by_tid=retained_frames_by_tid,
        )
        crops_dir_path = Path(crops_out_dir) if crops_out_dir is not None else None
        out_root_path = Path(out_root) if out_root is not None else None

        identities: dict[int, dict[str, Any]] = {}
        tids_sorted = sorted(merged_by_tid.keys())
        self.last_resolve_stats["tracks_total"] = len(tids_sorted)
        try:
            if tids_sorted:
                # Initialize paid-tier Vertex AI client once before launching workers,
                # only if at least one survivor has retained candidate crops.
                if self._call_fn is None and any(merged_by_tid[t] for t in tids_sorted):
                    self._get_client()
                workers = min(self.max_workers, len(tids_sorted))
                if workers <= 1:
                    for tid in tids_sorted:
                        identities[tid] = self._resolve_single_track(
                            tid, merged_by_tid[tid], crops_dir_path, out_root_path
                        )
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        fut_to_tid = {
                            pool.submit(
                                self._resolve_single_track,
                                tid,
                                merged_by_tid[tid],
                                crops_dir_path,
                                out_root_path,
                            ): tid
                            # Start the longest queues first without changing the OCR budget.
                            for tid in sorted(tids_sorted, key=lambda t: -len(merged_by_tid[t]))
                        }
                        for fut in as_completed(fut_to_tid):
                            tid = fut_to_tid[fut]
                            identities[tid] = fut.result()
        finally:
            if close_harvest:
                self.close()

        self.last_resolve_stats["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        if getattr(self, "_evicted_fragments", 0):
            self.last_resolve_stats["evicted_fragments"] = int(self._evicted_fragments)

        # Global per-scope simultaneous overlap conflict resolution.
        resolve_side_conflicts(identities, tracks_meta_norm, roster=self.roster)

        # Post-conflict non-overlapping same-jersey stitch suggestions.
        stitch_candidates = find_stitch_candidates(identities, tracks_meta_norm, fps=fps)
        self.last_stitch_candidates = stitch_candidates
        return identities, stitch_candidates

    def re_resolve_tracks(
        self,
        target_tids: list[int] | set[int],
        *,
        identities: dict[int, dict[str, Any]],
        parent_by_piece: dict[int, int] | None = None,
        aliases: dict[int, int] | None = None,
        tracks_meta: dict[int, dict[str, Any]] | None = None,
        crops_out_dir: str | Path | None = None,
        out_root: str | Path | None = None,
        fps: float | None = None,
    ) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
        """Independently re-run OCR on newly split clean pieces using ONLY each
        piece's own retained frames, then re-check global per-scope conflicts.

        Never inherits the mixed parent's confidence; a piece only clears
        `continuity_pending` if its fresh independent OCR meets the full gate.
        """
        targets = sorted({int(t) for t in target_tids})
        if not targets or self._harvest_dir is None:
            return identities, self.last_stitch_candidates

        t0 = time.perf_counter()
        self.flush_harvest()
        aliases = aliases or {}
        parent_map = {int(k): int(v) for k, v in (parent_by_piece or {}).items()}
        meta_norm = {int(k): v for k, v in (tracks_meta or {}).items()}
        crops_dir_path = Path(crops_out_dir) if crops_out_dir is not None else None
        out_root_path = Path(out_root) if out_root is not None else None

        by_parent: dict[int, list[CropCandidate]] = defaultdict(list)
        for raw_tid, cands in self._candidates.items():
            by_parent[_canonical_tid(raw_tid, aliases)].extend(cands)
        fb_by_parent: dict[int, list[CropCandidate]] = defaultdict(list)
        for raw_tid, cands in getattr(self, "_fallback_candidates", {}).items():
            fb_by_parent[_canonical_tid(raw_tid, aliases)].extend(cands)

        piece_cands: dict[int, list[CropCandidate]] = {}
        for tid in targets:
            parent_tid = parent_map.get(tid, tid)
            keep_frames = {int(f) for f in (meta_norm.get(tid, {}).get("frames") or ())}
            strict = [c for c in by_parent.get(parent_tid, ()) if c.frame in keep_frames]
            if len(strict) < 4:
                seen_f = {c.frame for c in strict}
                fb = [
                    c for c in fb_by_parent.get(parent_tid, ())
                    if c.frame in keep_frames and c.frame not in seen_f
                ]
                if fb:
                    strict.extend(select_diverse_candidates(fb, max_crops=4 - len(strict)))
            piece_cands[tid] = strict

        runnable = [tid for tid in targets if piece_cands.get(tid)]
        if runnable:
            if self._call_fn is None:
                self._get_client()
            workers = min(self.max_workers, len(runnable))
            fresh_by_tid: dict[int, dict[str, Any]] = {}
            if workers <= 1:
                for tid in runnable:
                    fresh_by_tid[tid] = self._resolve_single_track(
                        tid, piece_cands[tid], crops_dir_path, out_root_path
                    )
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    fut_map = {
                        pool.submit(
                            self._resolve_single_track,
                            tid,
                            piece_cands[tid],
                            crops_dir_path,
                            out_root_path,
                        ): tid
                        for tid in runnable
                    }
                    for fut in as_completed(fut_map):
                        fresh_by_tid[fut_map[fut]] = fut.result()

            for tid, fresh in fresh_by_tid.items():
                meta = meta_norm.get(tid, {})
                sc, st, _ = resolve_identity_scope(meta, fresh)
                fresh["identity_scope"] = sc if st else None
                fresh["scope_stable"] = bool(st and sc is not None)
                fresh["review_source_id"] = parent_map.get(tid, tid)
                ok, _, _ = _is_fragment_eligible_for_identity_merge(fresh, meta)
                if ok:
                    fresh["continuity_pending"] = False
                    fresh["re_resolved_after_switch"] = True
                    identities[tid] = fresh
                else:
                    prev = dict(identities.get(tid) or {})
                    prev.update({
                        "continuity_pending": True,
                        "needs_review": True,
                        "auto_merge_eligible": False,
                        "number": None,
                        "proposed_number": fresh.get("number") or prev.get("proposed_number"),
                        "per_image": fresh.get("per_image") or prev.get("per_image", []),
                        "distinct_numbers": fresh.get("distinct_numbers") or prev.get("distinct_numbers", []),
                        "reason": fresh.get("reason") or prev.get("reason"),
                    })
                    identities[tid] = prev

            if isinstance(self.last_resolve_stats, dict):
                self.last_resolve_stats["re_resolved_pieces"] = len(runnable)
                self.last_resolve_stats["latency_ms"] = round(
                    float(self.last_resolve_stats.get("latency_ms", 0.0))
                    + (time.perf_counter() - t0) * 1000.0,
                    2,
                )

        resolve_side_conflicts(identities, meta_norm, roster=self.roster)
        stitch_candidates = find_stitch_candidates(identities, meta_norm, fps=fps)
        self.last_stitch_candidates = stitch_candidates
        return identities, stitch_candidates
