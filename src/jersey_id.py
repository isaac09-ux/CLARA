"""jersey_id.py — Cloud-multimodal jersey OCR for CLARA using Gemini Helium on Vertex AI.

Architecture (clean rewrite, zero legacy local OCR):
  1. Zero-GPU-impact harvesting during tracking (`observe`):
     - No OCR or network calls run inside the YOLO26x-pose + VballNet loop.
     - Uses COCO-17 pose keypoints (shoulders 5/6, hips 11/12, elbows 7/8,
       wrists 9/10, nose 0) to extract tight and wide-margin torso crops.
     - Privacy rule: when nose (index 0) is visible, top crop boundary is
       strictly below the nose for BOTH tight and wide variants (no faces).
     - Quality filters: rejects collapsed side profiles, arm occlusions
       crossing the inner chest/back box, and heavy motion blur (Laplacian).
     - Encodes individual lossless PNGs (clean Lanczos upscale min_side>=224,
       max 4x; no mosaics, no GAN super-resolution).
     - Keeps up to ~24 temporally spread candidates per raw track fragment.
  2. Post-stitch crop merging (`resolve`):
     - Merges harvested candidates across stitched fragments via `aliases`,
       then selects up to 12 temporally diverse crops spanning the FULL
       stitched track duration.
  3. Vertex AI `gemini-helium` Paid-Tier Adaptive 2-Pass Cascade:
     - Paid Tier ONLY (`genai.Client(vertexai=True, project=..., location="global")`).
     - Concurrent per-track resolution (`ThreadPoolExecutor`, default 8 workers)
       with bounded `thinking_budget`.
     - Pass 1: 4 sharpest temporally spread PNGs (3 tight + 1 wide).
     - Pass 2 (escalation): up to 12 individual PNGs (at least 2 wide) only if
       Pass 1 returns `number is None`, `confidence < 0.85`, `agree_tiles < 2`,
       or `mixed_identities is True`.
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

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
from typing import Any, Callable
import weakref

import cv2
import numpy as np

# Default Vertex AI configuration (Paid Tier ONLY — never Free Tier).
DEFAULT_ID_MODEL = "gemini-helium"
DEFAULT_GCP_LOCATION = "global"
DEFAULT_MAX_WORKERS = 8
DEFAULT_MAX_RAW_FRAGMENTS = 4000
DEFAULT_PASS1_THINKING_BUDGET = 256
DEFAULT_PASS2_THINKING_BUDGET = 1024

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

    tight_box = _clamp_box(pad_x=0.14, pad_top=0.06, pad_bot=0.10)
    if tight_box is None:
        return None
    wide_box = _clamp_box(pad_x=0.38, pad_top=0.12, pad_bot=0.18)
    if wide_box is None:
        wide_box = tight_box

    tx1, ty1, tx2, ty2 = tight_box
    wx1, wy1, wx2, wy2 = wide_box
    tight_bgr = frame[ty1:ty2, tx1:tx2]
    wide_bgr = frame[wy1:wy2, wx1:wx2]

    blur_var = _laplacian_blur_var(tight_bgr)
    if check_quality and blur_var < min_blur_var:
        return None

    torso_min_side = min(ty2 - ty1, tx2 - tx1)
    # Composite quality score: sharpness + native size + pose clarity + openness.
    sharp_term = min(1.0, math.log1p(max(0.0, blur_var)) / math.log1p(600.0))
    size_term = min(1.0, torso_min_side / 120.0)
    aspect_term = min(1.0, shoulder_aspect / 0.70)
    pose_bonus = 0.25 if pose_used else 0.0
    quality = round(0.45 * sharp_term + 0.30 * size_term + 0.25 * aspect_term + pose_bonus, 4)

    return TorsoExtraction(
        tight_bgr=tight_bgr.copy(),
        wide_bgr=wide_bgr.copy(),
        tight_box=tight_box,
        wide_box=wide_box,
        blur_var=round(blur_var, 2),
        shoulder_aspect=round(shoulder_aspect, 3),
        torso_min_side=int(torso_min_side),
        pose_used=pose_used,
        quality_score=quality,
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

@dataclass(slots=True)
class CropCandidate:
    """Single harvested frame candidate for a raw track fragment.

    PNG bytes are spilled to disk under the temporary harvest directory so
    long 55-minute matches (3,000+ raw fragments) stay under ~55 MB peak RAM.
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

    def load_tight_png(self, harvest_dir: Path | None = None) -> bytes:
        if self.tight_png is not None:
            return self.tight_png
        if self.tight_file and harvest_dir is not None:
            return (harvest_dir / self.tight_file).read_bytes()
        raise FileNotFoundError(f"Recorte tight faltante para frame {self.frame}")

    def load_wide_png(self, harvest_dir: Path | None = None) -> bytes:
        if self.wide_png is not None:
            return self.wide_png
        if self.wide_file and harvest_dir is not None:
            return (harvest_dir / self.wide_file).read_bytes()
        raise FileNotFoundError(f"Recorte wide faltante para frame {self.frame}")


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
    evicted PNGs from disk immediately."""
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


def build_pass1_crops(
    selected: list[CropCandidate],
    harvest_dir: Path | None = None,
) -> list[PreparedCrop]:
    """Build Pass 1 payload: up to 4 sharpest temporally spread PNGs (3 tight + 1 wide)."""
    if not selected:
        return []
    chosen = select_diverse_candidates(selected, max_crops=4)
    # Pick 1 wide crop (prefer sharpest interior or sharpest overall so a wide
    # margin always protects against clipped leading digits like 14 -> 4).
    wide_pos = max(range(len(chosen)), key=lambda i: (chosen[i].quality_score, i))
    out: list[PreparedCrop] = []
    for idx, cand in enumerate(chosen):
        variant = "wide" if idx == wide_pos else "tight"
        png = cand.load_wide_png(harvest_dir) if variant == "wide" else cand.load_tight_png(harvest_dir)
        out.append(PreparedCrop(
            idx=idx,
            frame=cand.frame,
            variant=variant,
            png_bytes=png,
            quality_score=cand.quality_score,
        ))
    return out


def build_pass2_crops(
    selected: list[CropCandidate],
    harvest_dir: Path | None = None,
) -> list[PreparedCrop]:
    """Build Pass 2 payload: up to 12 individual PNGs with at least 2 wide variants."""
    if not selected:
        return []
    chosen = selected[:12]
    n = len(chosen)
    if n == 1:
        # With only 1 available frame, include both tight and wide so Pass 2
        # checks the wide margin too.
        c = chosen[0]
        return [
            PreparedCrop(0, c.frame, "tight", c.load_tight_png(harvest_dir), c.quality_score),
            PreparedCrop(1, c.frame, "wide", c.load_wide_png(harvest_dir), c.quality_score),
        ]
    wide_indices: set[int]
    if n == 2:
        wide_indices = {0, 1}
    else:
        wide_indices = {n // 3, (2 * n) // 3}
        if len(wide_indices) < 2:
            wide_indices = {0, n - 1}

    out: list[PreparedCrop] = []
    for idx, cand in enumerate(chosen):
        variant = "wide" if idx in wide_indices else "tight"
        png = cand.load_wide_png(harvest_dir) if variant == "wide" else cand.load_tight_png(harvest_dir)
        out.append(PreparedCrop(
            idx=idx,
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


def _normalize_helium_payload(
    raw: dict[str, Any],
    crops: list[PreparedCrop],
) -> dict[str, Any]:
    """Validate and normalize a Helium JSON response with anti-ID-switch safeguards."""
    by_idx = {c.idx: c for c in crops}
    raw_per_img = raw.get("per_image")
    if not isinstance(raw_per_img, list):
        raw_per_img = []

    per_image: list[dict[str, Any]] = []
    seen_idxs: set[int] = set()
    for item in raw_per_img:
        if not isinstance(item, dict):
            continue
        try:
            idx = int(item.get("idx", len(per_image)))
        except (TypeError, ValueError):
            idx = len(per_image)
        crop = by_idx.get(idx)
        frame = int(crop.frame) if crop is not None else int(item.get("frame", -1))
        reading = _parse_jersey_int(item.get("reading"))
        legible = bool(item.get("legible", False)) and (reading is not None)
        view = str(item.get("view") or "unknown").strip().lower()[:32]
        entry = {
            "idx": idx,
            "frame": frame,
            "reading": reading if legible else None,
            "legible": legible,
            "view": view,
            "variant": crop.variant if crop is not None else "tight",
        }
        per_image.append(entry)
        seen_idxs.add(idx)

    # Ensure every sent crop is represented in `per_image`.
    for c in crops:
        if c.idx not in seen_idxs:
            per_image.append({
                "idx": c.idx,
                "frame": c.frame,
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

    mixed = bool(raw.get("mixed_identities", False))
    distinct_raw = raw.get("distinct_numbers")
    distinct_set: set[int] = set()
    if isinstance(distinct_raw, list):
        for v in distinct_raw:
            n = _parse_jersey_int(v)
            if n is not None:
                distinct_set.add(n)

    legible_counts = Counter(
        e["reading"] for e in per_image
        if e["legible"] and e["reading"] is not None
    )

    # Deterministic anti-ID-switch corroboration: if two distinct numbers each
    # have >= 2 independent legible readings and the runner-up is at least half
    # as frequent as the leader, refuse to force a single identity.
    if not mixed and len(legible_counts) >= 2:
        top_two = legible_counts.most_common(2)
        (_, c1), (_, c2) = top_two[0], top_two[1]
        if c2 >= 2 and c2 >= 0.5 * c1:
            mixed = True

    if mixed:
        distinct_set.update(legible_counts.keys())
        if number is not None:
            distinct_set.add(number)
        number = None
        second_choice = None
        confidence = min(confidence, 0.49)

    agree_tiles = int(legible_counts.get(number, 0)) if number is not None else 0
    reason = str(raw.get("reason") or "").strip()

    return {
        "number": number,
        "second_choice": second_choice,
        "confidence": round(confidence, 3),
        "agree_tiles": agree_tiles,
        "mixed_identities": mixed,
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
    )


# ────────────────────────────────────────────────────────────────────────────
# Global Per-Side Exclusivity & Post-Conflict Stitch Suggestions
# ────────────────────────────────────────────────────────────────────────────

def resolve_side_conflicts(
    identities: dict[int, dict[str, Any]],
    tracks_meta: dict[int, dict[str, Any]],
    roster: dict[int, str] | None = None,
) -> dict[int, dict[str, Any]]:
    """Resolve simultaneous frame-overlap conflicts independently per court side.

    Higher `(confidence, agree_tiles)` wins. A losing conflicting track falls
    back to `second_choice` if conflict-free on that side, else `None`.
    """
    roster = roster or {}
    by_side: dict[str, list[int]] = defaultdict(list)
    frame_sets: dict[int, set[int]] = {}

    for tid, ident in identities.items():
        meta = tracks_meta.get(tid, {})
        side = meta.get("side")
        side_key = str(side) if side is not None else "unknown"
        by_side[side_key].append(tid)
        frames = meta.get("frames")
        if frames:
            frame_sets[tid] = {int(f) for f in frames}
        else:
            frame_sets[tid] = {
                int(e["frame"]) for e in ident.get("per_image", [])
                if e.get("frame") is not None and int(e["frame"]) >= 0
            }

    for side_key, tids in by_side.items():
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

            # Simultaneous overlap conflict on the same side!
            alt = _parse_jersey_int(ident.get("second_choice"))
            if alt is not None and alt != cand_num and _find_conflict(tid, alt) is None:
                legible_alt = sum(
                    1 for e in ident.get("per_image", [])
                    if e.get("legible") and e.get("reading") == alt
                )
                ident["number"] = alt
                ident["name"] = roster.get(alt, f"#{alt}")
                ident["second_choice"] = cand_num
                ident["votes"] = legible_alt
                ident["weight"] = round(float(ident.get("confidence", 0.0)) * legible_alt, 3)
                ident["conflict_note"] = (
                    f"Simultaneous overlap conflict on #{cand_num} with track #{winner} "
                    f"(side {side_key}); fell back to second_choice #{alt}."
                )
                accepted.append((tid, alt))
            else:
                ident["number"] = None
                ident["name"] = "desconocida"
                ident["votes"] = 0
                ident["weight"] = 0.0
                ident["conflict_note"] = (
                    f"Simultaneous overlap conflict on #{cand_num} with track #{winner} "
                    f"(side {side_key}); nulled (no conflict-free second_choice)."
                )

    return identities


def find_stitch_candidates(
    identities: dict[int, dict[str, Any]],
    tracks_meta: dict[int, dict[str, Any]],
    fps: float | None = None,
) -> list[dict[str, Any]]:
    """Compute non-overlapping same-jersey stitch candidates strictly AFTER
    conflict resolution, using final resolved numbers only."""
    groups: dict[tuple[str | None, int], list[int]] = defaultdict(list)
    frame_sets: dict[int, set[int]] = {}

    for tid, ident in identities.items():
        if ident.get("mixed_identities", False):
            continue
        final_num = _parse_jersey_int(ident.get("number"))
        if final_num is None:
            continue
        meta = tracks_meta.get(tid, {})
        side = meta.get("side")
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
        groups[(side, final_num)].append(tid)

    candidates: list[dict[str, Any]] = []
    for (side, num), tids in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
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
                "side": side,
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


def build_roster(
    identities: dict[int, dict[str, Any]],
    sides_by_tid: dict[int, str | None] | None = None,
) -> list[dict[str, Any]]:
    """Collapse per-track identities into a sorted roster summary by jersey number."""
    by_num: dict[int, dict[str, Any]] = {}
    sides_by_tid = sides_by_tid or {}
    for tid, ident in identities.items():
        if not isinstance(ident, dict):
            continue
        num = _parse_jersey_int(ident.get("number"))
        if num is None or ident.get("mixed_identities", False):
            continue
        slot = by_num.setdefault(num, {
            "number": num,
            "name": ident.get("name") or f"#{num}",
            "tracks": 0,
            "weight": 0.0,
            "confidence": 0.0,
            "sides": set(),
        })
        slot["tracks"] += 1
        slot["weight"] += float(ident.get("weight", 0.0))
        slot["confidence"] = max(slot["confidence"], float(ident.get("confidence", 0.0)))
        side = sides_by_tid.get(tid)
        if side is not None:
            slot["sides"].add(str(side))

    roster = sorted(by_num.values(), key=lambda d: d["number"])
    for slot in roster:
        slot["weight"] = round(slot["weight"], 3)
        slot["confidence"] = round(slot["confidence"], 3)
        if slot["sides"]:
            slot["sides"] = sorted(slot["sides"])
        else:
            slot.pop("sides", None)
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
        spill_root: str | Path | None = None,
        client: Any = None,
        call_fn: Callable[[list[PreparedCrop], int, int], dict[str, Any]] | None = None,
    ):
        self.roster: dict[int, str] = load_roster(roster_path) if roster_path is not None else {}
        self.model = str(model or DEFAULT_ID_MODEL).strip()
        self.gcp_project = _resolve_gcp_project(gcp_project, allow_adc=False)
        self.gcp_location = str(gcp_location or DEFAULT_GCP_LOCATION).strip()
        self.max_workers = max(1, int(max_workers))
        self.max_candidates_per_fragment = max(4, int(max_candidates_per_fragment))
        self.max_raw_fragments = max(16, int(max_raw_fragments))
        self.max_crops_per_track = max(4, int(max_crops_per_track))
        self.pass1_thinking_budget = max(0, int(pass1_thinking_budget))
        self.pass2_thinking_budget = max(0, int(pass2_thinking_budget))
        self.min_crop_px = int(min_crop_px)
        self.min_shoulder_aspect = float(min_shoulder_aspect)
        self.min_blur_var = float(min_blur_var)

        self._spill_root = str(spill_root) if spill_root is not None else None
        self._harvest_dir: Path | None = None
        self._finalizer: weakref.finalize | None = None
        self._file_seq = 0

        self._client = client
        self._client_lock = threading.Lock()
        self._call_fn = call_fn
        self._candidates: dict[int, list[CropCandidate]] = defaultdict(list)
        self._fragment_last_frame: dict[int, int] = {}
        self._fallback_frame_counter: dict[int, int] = defaultdict(int)
        self.last_stitch_candidates: list[dict[str, Any]] = []

    def _ensure_harvest_dir(self) -> Path:
        if self._harvest_dir is None:
            root = self._spill_root or _default_spill_root()
            Path(root).mkdir(parents=True, exist_ok=True)
            self._harvest_dir = Path(tempfile.mkdtemp(prefix="clara_ocr_harvest_", dir=root))
            self._finalizer = weakref.finalize(
                self, shutil.rmtree, str(self._harvest_dir), True
            )
        return self._harvest_dir

    def close(self) -> None:
        """Delete temporary spilled crop PNGs and clear harvested metadata."""
        self._candidates.clear()
        self._fragment_last_frame.clear()
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()
        elif self._harvest_dir is not None and self._harvest_dir.exists():
            shutil.rmtree(self._harvest_dir, ignore_errors=True)
        self._harvest_dir = None
        self._finalizer = None

    def _spill_png_pair(self, tid: int, fidx: int, tight_png: bytes, wide_png: bytes) -> tuple[str, str]:
        hdir = self._ensure_harvest_dir()
        self._file_seq += 1
        seq = self._file_seq
        t_name = f"t{tid}_f{fidx}_{seq}_t.png"
        w_name = f"t{tid}_f{fidx}_{seq}_w.png"
        (hdir / t_name).write_bytes(tight_png)
        (hdir / w_name).write_bytes(wide_png)
        return t_name, w_name

    def _evict_fragment_if_full(self, incoming_tid: int) -> None:
        if incoming_tid in self._candidates or len(self._candidates) < self.max_raw_fragments:
            return
        # Evict the stalest shortest raw fragment (noise fragments first) to cap disk & RAM.
        victim_tid = min(
            self._candidates.keys(),
            key=lambda t: (len(self._candidates[t]), self._fragment_last_frame.get(t, -1), t),
        )
        dropped_list = self._candidates.pop(victim_tid, [])
        self._fragment_last_frame.pop(victim_tid, None)
        for c in dropped_list:
            _unlink_candidate_files(c, self._harvest_dir)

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

    def observe(
        self,
        tid: int,
        frame: np.ndarray,
        bbox: list[float] | tuple[float, float, float, float],
        pose: dict[str, Any] | None = None,
        frame_idx: int | None = None,
    ) -> bool:
        """Harvest a pose-guided torso candidate during tracking (CPU-only, zero OCR).

        Spills encoded lossless PNG pairs to the temporary harvest directory on
        disk and keeps up to `max_candidates_per_fragment` temporally spread
        metadata slots per raw track fragment (bounded by `max_raw_fragments`).
        """
        tid_int = int(tid)
        if frame_idx is None:
            fidx = self._fallback_frame_counter[tid_int]
            self._fallback_frame_counter[tid_int] += 1
        else:
            fidx = int(frame_idx)

        ext = extract_torso_variants(
            frame,
            bbox,
            pose=pose,
            min_crop_px=self.min_crop_px,
            min_shoulder_aspect=self.min_shoulder_aspect,
            min_blur_var=self.min_blur_var,
            check_quality=True,
        )
        if ext is None:
            return False

        self._evict_fragment_if_full(tid_int)
        cands = self._candidates[tid_int]
        self._fragment_last_frame[tid_int] = max(fidx, self._fragment_last_frame.get(tid_int, -1))

        # Skip redundant immediate neighbors unless quality improves (keeps PNG encoding cheap).
        if cands and abs(fidx - cands[-1].frame) < 3:
            if ext.quality_score <= cands[-1].quality_score:
                return False
            tight_png = prepare_crop_png(ext.tight_bgr)
            wide_png = prepare_crop_png(ext.wide_bgr)
            t_file, w_file = self._spill_png_pair(tid_int, fidx, tight_png, wide_png)
            old_cand = cands[-1]
            cands[-1] = CropCandidate(
                frame=fidx,
                quality_score=ext.quality_score,
                blur_var=ext.blur_var,
                torso_min_side=ext.torso_min_side,
                shoulder_aspect=ext.shoulder_aspect,
                pose_used=ext.pose_used,
                tight_file=t_file,
                wide_file=w_file,
            )
            _unlink_candidate_files(old_cand, self._harvest_dir)
            return True

        tight_png = prepare_crop_png(ext.tight_bgr)
        wide_png = prepare_crop_png(ext.wide_bgr)
        t_file, w_file = self._spill_png_pair(tid_int, fidx, tight_png, wide_png)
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
        if len(cands) > self.max_candidates_per_fragment:
            self._candidates[tid_int] = _thin_candidates_temporal(
                cands, self.max_candidates_per_fragment, harvest_dir=self._harvest_dir
            )
        return True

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

    def _resolve_single_track(
        self,
        tid: int,
        merged_cands: list[CropCandidate],
        crops_out_dir: Path | None,
        out_root: Path | None,
    ) -> dict[str, Any]:
        selected = select_diverse_candidates(merged_cands, max_crops=self.max_crops_per_track)
        if not selected:
            return {
                "number": None,
                "name": "desconocida",
                "confidence": 0.0,
                "votes": 0,
                "weight": 0.0,
                "total_crops": 0,
                "second_choice": None,
                "mixed_identities": False,
                "distinct_numbers": [],
                "conflict_note": None,
                "per_image": [],
                "reason": "Sin recortes de torso válidos tras filtros de calidad/pose.",
                "pass_used": 0,
                "engine": self.model,
                "source": "auto_ocr",
            }

        # Pass 1: 4 sharpest temporally spread PNGs (3 tight + 1 wide).
        pass1_crops = build_pass1_crops(selected, harvest_dir=self._harvest_dir)
        final_crops = pass1_crops
        pass_used = 1
        try:
            raw1 = self._call_helium(pass1_crops, 1, self.pass1_thinking_budget)
            parsed = _normalize_helium_payload(raw1, pass1_crops)
        except Exception as exc:
            parsed = {
                "number": None,
                "second_choice": None,
                "confidence": 0.0,
                "agree_tiles": 0,
                "mixed_identities": False,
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

        # Pass 2 escalation: up to 12 individual PNGs (at least 2 wide).
        if _needs_pass2(parsed):
            pass2_crops = build_pass2_crops(selected, harvest_dir=self._harvest_dir)
            try:
                raw2 = self._call_helium(pass2_crops, 2, self.pass2_thinking_budget)
                parsed = _normalize_helium_payload(raw2, pass2_crops)
                final_crops = pass2_crops
                pass_used = 2
            except Exception as exc:
                parsed["reason"] = (
                    (parsed.get("reason") or "") + f" | Error en Pass 2: {exc}"
                ).strip(" |")

        # Optional: persist the selected individual PNGs into <out_dir>/ocr_crops/.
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

        num = parsed["number"]
        agree = int(parsed["agree_tiles"])
        conf = float(parsed["confidence"])
        name = self.roster.get(num, f"#{num}") if num is not None else "desconocida"

        return {
            "number": num,
            "name": name,
            "confidence": round(conf, 3),
            "votes": agree,
            "weight": round(conf * agree, 3),
            "total_crops": len(final_crops),
            "second_choice": parsed["second_choice"],
            "mixed_identities": bool(parsed["mixed_identities"]),
            "distinct_numbers": list(parsed["distinct_numbers"]),
            "conflict_note": None,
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
    ) -> dict[int, list[CropCandidate]]:
        """Merge raw-fragment candidates into stitched survivor track buckets."""
        aliases = aliases or {}
        merged: dict[int, list[CropCandidate]] = defaultdict(list)
        for raw_tid, cands in self._candidates.items():
            surv = _canonical_tid(raw_tid, aliases)
            if allowed_tids is not None and surv not in allowed_tids:
                continue
            merged[surv].extend(cands)
        if allowed_tids is not None:
            for tid in allowed_tids:
                merged.setdefault(int(tid), [])
        return dict(merged)

    def resolve(
        self,
        aliases: dict[int, int] | None = None,
        tracks_meta: dict[int, dict[str, Any]] | None = None,
        crops_out_dir: str | Path | None = None,
        out_root: str | Path | None = None,
        fps: float | None = None,
    ) -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]]]:
        """Resolve all surviving post-stitch tracks via Vertex AI Gemini Helium,
        cleaning up the temporary spilled harvest directory when finished.

        Returns `(identities_by_tid, ocr_stitch_candidates)`.
        """
        tracks_meta = tracks_meta or {}
        allowed_tids = {int(t) for t in tracks_meta.keys()} if tracks_meta else None
        merged_by_tid = self.merge_post_stitch_candidates(
            aliases=aliases, allowed_tids=allowed_tids
        )
        crops_dir_path = Path(crops_out_dir) if crops_out_dir is not None else None
        out_root_path = Path(out_root) if out_root is not None else None

        identities: dict[int, dict[str, Any]] = {}
        tids_sorted = sorted(merged_by_tid.keys())
        try:
            if tids_sorted:
                # Initialize paid-tier Vertex AI client once before launching workers.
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
                            for tid in tids_sorted
                        }
                        for fut in as_completed(fut_to_tid):
                            tid = fut_to_tid[fut]
                            identities[tid] = fut.result()
        finally:
            self.close()

        # Global per-side simultaneous overlap conflict resolution.
        resolve_side_conflicts(identities, tracks_meta, roster=self.roster)

        # Post-conflict non-overlapping same-jersey stitch suggestions.
        stitch_candidates = find_stitch_candidates(identities, tracks_meta, fps=fps)
        self.last_stitch_candidates = stitch_candidates
        return identities, stitch_candidates
