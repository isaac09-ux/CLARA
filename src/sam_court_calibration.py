"""
sam_court_calibration.py
========================

Court auto-calibration for CLARA via SAM 3 court-floor masking.

Idea
----
Instead of training court-keypoint weights (the v0.8 blocker, dead on multi-use
gyms due to domain gap), we let SAM 3 segment the *playable court floor* with a
text prompt, fit a quadrilateral to that mask, and solve a homography from the
4 corners against the known FIVB court rectangle (9 m x 18 m). No trained
keypoint weights required: the mask discards basketball/handball markings that
poison line-based methods, attacking the domain gap at the source.

What this gives you
-------------------
- `H_img2court` : pixels -> court metres   (what the tracking pipeline needs)
- `H_court2img` : court metres -> pixels   (used to overlay the court template
                  for validation, and later to draw zones)
- An *automatic* validation metric (`interior` line-alignment score): we project
  the center line + both attack lines back onto the image and measure how much
  of them lands on real painted edges (Canny). Those lines are NOT used to fit
  the homography, so their alignment is an honest test of the calibration.

Important caveats (read these)
------------------------------
1. The painted court markings are symmetric (rectangle + center + symmetric
   attack lines). A homography from the mask therefore recovers the court frame
   only *up to that symmetry*. Which endline is "zone 1" needs a separate cue
   (camera side, net/antenna, or team positions). For putting tracks into metric
   space this usually doesn't matter, or is resolved once per camera setup.
2. Very oblique angles or a partially-visible court can break the 4-corner fit.
   The metrics and overlays are designed to make that obvious per frame.
3. SAM 3 is heavy (~3.45 GB, slow on CPU). Fine for a one-off experiment on a
   handful of frames; not for per-frame runtime. Runtime detection stays YOLO.

Wiring into CLARA
-----------------
Match the court coordinate convention to your `court_geometry.py` (origin and
axis order). Here the canonical court is x in [0, COURT_W] (width, 9 m), y in
[0, COURT_L] (length, 18 m). If your geometry uses a different origin, change
`CANONICAL_CORNERS` / `court_template_lines()` and nothing else moves.
`calibrate_frame(...)` returns a `CalibrationResult` you can feed straight into
the auto path of `court_calibration.py`.

CLI
---
    python sam_court_calibration.py selftest
        Synthetic check of the geometry (no SAM, no weights). Run this first to
        confirm your OpenCV install + the math are sane.

    python sam_court_calibration.py run --frames "frames/*.jpg" --out out_calib \
        --weights sam3.pt --prompts "volleyball court" "court floor"
        Real experiment on your gym frames. Writes overlays + report.json and
        prints a recommendation.

Requires: numpy, opencv-python(-headless). For `run`: ultralytics>=8.3.237 and
gated SAM 3 weights (see instructions).
"""

from __future__ import annotations

import argparse
import glob
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

# --- FIVB court model (canonical frame) -------------------------------------
# Constantes desde el SoT compartido (court_constants). COURT_W/COURT_L se
# re-exportan porque court_detector las importa desde aquí.
from court_constants import (  # noqa: E402
    COURT_W, FULL_COURT_L as COURT_L, ATTACK_OFFSET as ATTACK_FROM_CENTER,
    canonical_corners, build_calibration_core,
)

# Canónica de cancha COMPLETA. La selección de frame por line_alignment de SAM
# opera en marco completo; el TAMAÑO final (media/completa) lo detecta
# build_calibration_core en el emit.
CANONICAL_CORNERS = canonical_corners(COURT_L)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------
def order_quad(pts: np.ndarray) -> np.ndarray:
    """Return the 4 points in a deterministic order: top-left first, then a
    consistent winding. (4,2) float in, (4,2) float out."""
    pts = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    # enforce consistent winding via signed area sign
    area = 0.0
    for i in range(4):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % 4]
        area += x1 * y2 - x2 * y1
    if area > 0:
        pts = pts[::-1]
    # rotate so the top-left-most point (min x+y) is index 0
    tl = int(np.argmin(pts.sum(axis=1)))
    pts = np.roll(pts, -tl, axis=0)
    return pts


def quad_from_mask(
    mask: np.ndarray, close_kernel: int = 9, min_area_frac: float = 0.02
) -> tuple[Optional[np.ndarray], dict]:
    """Fit a 4-corner quadrilateral to the largest blob of a binary mask.

    Returns (corners or None, diagnostics). Corners are ordered by `order_quad`.
    """
    diag: dict = {}
    m = (mask > 0).astype(np.uint8) * 255
    if close_kernel > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)

    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        diag["reason"] = "no_contour"
        return None, diag
    cnt = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    img_area = float(m.shape[0] * m.shape[1])
    diag["mask_coverage"] = round(area / img_area, 4)
    if area / img_area < min_area_frac:
        diag["reason"] = "mask_too_small"
        return None, diag

    hull = cv2.convexHull(cnt)
    hull_area = cv2.contourArea(hull)
    diag["hull_solidity"] = round(area / hull_area, 4) if hull_area > 0 else 0.0
    peri = cv2.arcLength(hull, True)

    quad = None
    for eps_frac in np.linspace(0.005, 0.15, 30):
        approx = cv2.approxPolyDP(hull, eps_frac * peri, True)
        if len(approx) == 4:
            quad = approx.reshape(4, 2).astype(np.float64)
            diag["eps_frac"] = round(float(eps_frac), 4)
            break
    if quad is None:
        # fall back to a minimum-area rotated rect (loses perspective, but
        # better than nothing as a diagnostic)
        box = cv2.boxPoints(cv2.minAreaRect(cnt))
        quad = np.asarray(box, dtype=np.float64)
        diag["reason"] = "fallback_minarearect"

    return order_quad(quad), diag


def homography_for_k(img_corners: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Homographies for canonical-corner assignment rotated by k*90 deg.

    img_corners: ordered (4,2) image points from `order_quad` — TL-most point
    first, then a CONSISTENT winding around the quad (NOT necessarily
    [TL,TR,BR,BL]; empirically it can come out [TL,BL,BR,TR]). That rotational
    ambiguity is exactly what the k-search in `calibrate_frame` absorbs:
    line_alignment picks the k whose assignment matches reality.
    Returns (H_img2court, H_court2img).
    """
    target = np.roll(CANONICAL_CORNERS, -k % 4, axis=0)
    H_i2c, _ = cv2.findHomography(img_corners.astype(np.float64), target)
    H_c2i, _ = cv2.findHomography(target, img_corners.astype(np.float64))
    return H_i2c, H_c2i


def project(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Apply homography H to (N,2) points -> (N,2)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, H)
    return out.reshape(-1, 2)


def court_template_lines() -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Court markings in canonical metres: (p0, p1, tag) with tag in
    {'boundary','interior'}. Interior lines are the validation signal."""
    cy = COURT_L / 2.0
    a0, a1 = cy - ATTACK_FROM_CENTER, cy + ATTACK_FROM_CENTER
    L: list[tuple[np.ndarray, np.ndarray, str]] = []
    # boundary
    L.append((np.array([0, 0]), np.array([COURT_W, 0]), "boundary"))
    L.append((np.array([COURT_W, 0]), np.array([COURT_W, COURT_L]), "boundary"))
    L.append((np.array([COURT_W, COURT_L]), np.array([0, COURT_L]), "boundary"))
    L.append((np.array([0, COURT_L]), np.array([0, 0]), "boundary"))
    # interior (NOT used to fit H -> honest validation)
    L.append((np.array([0, cy]), np.array([COURT_W, cy]), "interior"))   # center
    L.append((np.array([0, a0]), np.array([COURT_W, a0]), "interior"))   # attack -
    L.append((np.array([0, a1]), np.array([COURT_W, a1]), "interior"))   # attack +
    return L


def line_alignment(
    image: np.ndarray, H_c2i: np.ndarray, band: int = 7, samples: int = 200
) -> dict:
    """Fraction of projected court-template line length that lands on a Canny
    edge. Returns {'boundary','interior','overall'} in [0,1].

    Interior is the meaningful gate: those lines are not used to fit H.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    edges = cv2.Canny(gray, 50, 150)
    if band > 1:
        edges = cv2.dilate(edges, np.ones((band, band), np.uint8))
    h, w = edges.shape[:2]

    def score_line(p0, p1) -> Optional[float]:
        pts_court = np.linspace(p0, p1, samples)
        pts_img = project(H_c2i, pts_court)
        hits = inb = 0
        for x, y in pts_img:
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < w and 0 <= yi < h:
                inb += 1
                if edges[yi, xi] > 0:
                    hits += 1
        return (hits / inb) if inb >= samples * 0.5 else None  # need line mostly in view

    by_tag: dict[str, list[float]] = {"boundary": [], "interior": []}
    for p0, p1, tag in court_template_lines():
        s = score_line(p0, p1)
        if s is not None:
            by_tag[tag].append(s)

    def avg(xs): return round(float(np.mean(xs)), 3) if xs else 0.0
    b, i = avg(by_tag["boundary"]), avg(by_tag["interior"])
    allv = by_tag["boundary"] + by_tag["interior"]
    return {"boundary": b, "interior": i, "overall": avg(allv)}


def draw_overlay(image: np.ndarray, H_c2i: np.ndarray, img_corners: np.ndarray,
                 metrics: Optional[dict] = None) -> np.ndarray:
    """Draw the projected court template + detected corners for eyeballing."""
    out = image.copy()
    color = {"boundary": (0, 220, 0), "interior_center": (0, 255, 255),
             "interior_attack": (255, 200, 0)}
    lines = court_template_lines()
    for idx, (p0, p1, tag) in enumerate(lines):
        a = tuple(np.round(project(H_c2i, p0[None])[0]).astype(int))
        b = tuple(np.round(project(H_c2i, p1[None])[0]).astype(int))
        if tag == "boundary":
            c = color["boundary"]
        else:
            c = color["interior_center"] if idx == 4 else color["interior_attack"]
        cv2.line(out, a, b, c, 2, cv2.LINE_AA)
    for n, (x, y) in enumerate(img_corners):
        cv2.circle(out, (int(x), int(y)), 7, (0, 0, 255), -1)
        cv2.putText(out, str(n), (int(x) + 8, int(y) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
    if metrics:
        txt = (f"interior={metrics.get('interior')}  "
               f"boundary={metrics.get('boundary')}  k={metrics.get('k')}")
        cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), -1)
        cv2.putText(out, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return out


# ---------------------------------------------------------------------------
# Calibration result + per-frame calibration
# ---------------------------------------------------------------------------
@dataclass
class CalibrationResult:
    success: bool
    H_img2court: Optional[list] = None        # 3x3 as nested list (JSON-safe)
    H_court2img: Optional[list] = None
    corners_img: Optional[list] = None        # ordered (4,2)
    k: Optional[int] = None                   # canonical rotation chosen
    metrics: dict = field(default_factory=dict)
    diag: dict = field(default_factory=dict)

    @property
    def Hi2c(self) -> Optional[np.ndarray]:
        return np.asarray(self.H_img2court) if self.H_img2court is not None else None

    @property
    def Hc2i(self) -> Optional[np.ndarray]:
        return np.asarray(self.H_court2img) if self.H_court2img is not None else None


def calibrate_frame(
    image: np.ndarray,
    mask: np.ndarray,
    auto_orient: bool = True,
    orientation: str = "endline_near",  # used only if auto_orient=False
    corner_offset: int = 0,
) -> CalibrationResult:
    """Calibrate from an image + a court-floor binary mask.

    If auto_orient, tries the 4 canonical rotations and keeps the one whose
    *interior* line-alignment is highest (the painted lines are symmetric, so
    this finds a valid metric homography up to court symmetry).
    """
    corners, diag = quad_from_mask(mask)
    if corners is None:
        return CalibrationResult(success=False, diag=diag)

    base_k = 0 if orientation == "endline_near" else 1
    candidate_ks = [0, 1, 2, 3] if auto_orient else [(base_k + corner_offset) % 4]

    best = None
    for k in candidate_ks:
        H_i2c, H_c2i = homography_for_k(corners, k)
        if H_i2c is None or H_c2i is None:
            continue
        al = line_alignment(image, H_c2i)
        score = al["interior"]
        if best is None or score > best[0]:
            best = (score, k, H_i2c, H_c2i, al)

    if best is None:
        diag["reason"] = "homography_failed"
        return CalibrationResult(success=False, corners_img=corners.tolist(), diag=diag)

    score, k, H_i2c, H_c2i, al = best
    al = dict(al); al["k"] = k
    return CalibrationResult(
        success=True,
        H_img2court=H_i2c.tolist(),
        H_court2img=H_c2i.tolist(),
        corners_img=corners.tolist(),
        k=k,
        metrics=al,
        diag=diag,
    )


# ---------------------------------------------------------------------------
# SAM 3 court segmenter (isolated; only imported when used)
# ---------------------------------------------------------------------------
class CourtSegmenter:
    """Wraps Ultralytics SAM 3 concept (text-prompt) segmentation to produce a
    single court-floor mask. Keep the SAM dependency confined to this class so
    the geometry above stays testable without weights.
    """

    def __init__(self, weights: str = "sam3.pt", conf: float = 0.25,
                 device: Optional[str] = None, half: bool = True):
        try:
            from ultralytics.models.sam import SAM3SemanticPredictor
        except Exception as e:  # pragma: no cover
            raise ImportError(
                "Ultralytics SAM 3 not available. Need ultralytics>=8.3.237 "
                "(`pip install -U ultralytics`) and gated weights `sam3.pt` "
                "from https://huggingface.co/facebook/sam3 . Original error: " + repr(e)
            )
        # NMS en FP16 no esta implementado en CPU (torchvision) -> en CPU usa FP32.
        if device is None or "cpu" in str(device).lower():
            half = False
        # imgsz OBLIGATORIO desde ultralytics 8.4.x: sin él, setup_source lee
        # self.imgsz=None y revienta con "'NoneType' object is not iterable".
        # 1008 = múltiplo del stride 14 del ViT de SAM3 (resolución nativa).
        overrides = dict(conf=conf, task="segment", mode="predict",
                         model=weights, half=half, save=False, verbose=False,
                         imgsz=1008)
        if device is not None:
            overrides["device"] = device
        self.predictor = SAM3SemanticPredictor(overrides=overrides)

    def court_mask_from_box(self, frame: np.ndarray, box: Sequence[float]) -> Optional[np.ndarray]:
        """Genera una máscara binaria para una caja específica usando SAM."""
        h, w = frame.shape[:2]
        # Bbox format: [x1, y1, x2, y2]
        try:
            # SAM3 en ultralytics permite pasar bboxes directas. La imagen va
            # como `source=` (el viejo `image=` de 8.3.x se ignoraba en 8.4.x
            # y el predictor terminaba sin fuente).
            results = self.predictor(source=frame, bboxes=[box])
            r0 = results[0] if isinstance(results, (list, tuple)) else results
            masks = getattr(r0, "masks", None)
            if masks is not None and getattr(masks, "data", None) is not None:
                m = masks.data[0].cpu().numpy()
                mm = (m > 0.5).astype(np.uint8)
                if mm.shape[:2] != (h, w):
                    mm = cv2.resize(mm, (w, h), interpolation=cv2.INTER_NEAREST)
                return mm * 255
        except Exception:
            # `except Exception`, NO bare except: el bare escondió durante
            # meses la ruptura de API de 8.4.x (imgsz/source/text) — la máscara
            # volvía None "sin razón" y el backend parecía simplemente malo.
            pass
        return None

    def court_mask(self, frame_path_or_img, prompts, image=None):
        """Genera una máscara de la cancha por prompts de texto.
        frame_path_or_img: ruta al .jpg o np.array BGR.
        prompts: lista de strings (ej: ['volleyball court', 'court floor']).
        """
        import cv2
        if isinstance(frame_path_or_img, (str, Path)):
            img = cv2.imread(str(frame_path_or_img))
        else:
            img = frame_path_or_img
        
        # SAM3 en ultralytics permite pasar prompts de texto directos.
        # API 8.4.x: la imagen va como `source=` y el kwarg es `text=`
        # (singular) — los viejos `image=`/`texts=` de 8.3.x dejaban al
        # predictor sin fuente / sin prompt y morían o devolvían vacío.
        results = self.predictor(source=img, text=list(prompts))
        r0 = results[0] if isinstance(results, (list, tuple)) else results
        masks = getattr(r0, "masks", None)
        if masks is None or getattr(masks, "data", None) is None:
            return np.zeros(img.shape[:2], np.uint8)
        
        # Union de todas las mascaras que pasen el conf
        data = masks.data.cpu().numpy()
        union = np.zeros(img.shape[:2], np.uint8)
        for i in range(len(data)):
            m = (data[i] > 0.5).astype(np.uint8) * 255
            if m.shape[:2] != img.shape[:2]:
                m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            union = cv2.bitwise_or(union, m)

        # Cierre morfológico agresivo (para unir las líneas de saque y marcas
        # pintadas que SAM segmenta por separado) antes de quedarnos con el
        # componente mayor -> apunta a cobertura de cancha COMPLETA, no parcial.
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))
        union = cv2.morphologyEx(union, cv2.MORPH_CLOSE, k)
        # keep largest connected component
        n, labels, stats, _ = cv2.connectedComponentsWithStats(union, 8)
        if n > 1:
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            union = np.where(labels == largest, 255, 0).astype(np.uint8)
        return union


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------
def run_experiment(
    frame_paths: list[str],
    out_dir: str,
    weights: str = "sam3.pt",
    prompts: Sequence[str] = ("volleyball court", "court floor"),
    conf: float = 0.25,
    device: Optional[str] = None,
    save_masks: bool = False,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seg = CourtSegmenter(weights=weights, conf=conf, device=device)

    rows = []
    for p in frame_paths:
        img = cv2.imread(p)
        if img is None:
            rows.append({"frame": p, "success": False, "diag": {"reason": "unreadable"}})
            continue
        mask = seg.court_mask(p, prompts)
        if save_masks:
            cv2.imwrite(str(out / (Path(p).stem + "_mask.png")), mask)
        res = calibrate_frame(img, mask, auto_orient=True)
        if res.success:
            ov = draw_overlay(img, res.Hc2i, np.asarray(res.corners_img), res.metrics)
            cv2.imwrite(str(out / (Path(p).stem + "_overlay.jpg")), ov)
        rows.append({"frame": p, "success": res.success, "k": res.k,
                     "metrics": res.metrics, "diag": res.diag,
                     "H_img2court": res.H_img2court})

    report = {"prompts": list(prompts), "weights": weights, "frames": rows}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    _print_summary(rows, out)
    return report


def _print_summary(rows: list[dict], out: Path) -> None:
    ok = [r for r in rows if r.get("success")]
    print("\n" + "=" * 64)
    print(f"  SAM court-calibration experiment  ({len(ok)}/{len(rows)} frames fit a quad)")
    print("=" * 64)
    for r in rows:
        name = Path(r["frame"]).name
        if r.get("success"):
            m = r["metrics"]
            print(f"  {name:<28} interior={m['interior']:<6} "
                  f"boundary={m['boundary']:<6} k={r['k']}")
        else:
            print(f"  {name:<28} FAILED  ({r['diag'].get('reason','?')})")
    if ok:
        inter = sorted(r["metrics"]["interior"] for r in ok)
        med = inter[len(inter) // 2]
        worst = inter[0]
        print("-" * 64)
        print(f"  interior alignment  median={med}  worst={worst}")
        print("-" * 64)
        # decision gate (operationalizes the plan)
        if med >= 0.6 and worst >= 0.45:
            verdict = ("VIABLE. The mask shortcut rectifies the court reliably, "
                       "including weaker angles. Wire calibrate_frame() into the "
                       "auto path of court_calibration.py and close the blocker.")
        elif med >= 0.4:
            verdict = ("PROMISING but shaky on some angles. Try: add a SAM image "
                       "exemplar of the court, raise close_kernel, or upgrade corner "
                       "extraction to line-fitting. Worst case, use the masks to "
                       "constrain manual keypoint labeling (far faster than blind).")
        else:
            verdict = ("INSUFFICIENT alone. Fall to plan B (label ~150 frames), but "
                       "use these SAM masks to crop/guide labeling. Mask still pays off.")
        print("  VERDICT:", verdict)
        print(f"  Overlays + report.json in: {out}")
    print("=" * 64 + "\n")


# ---------------------------------------------------------------------------
# Self-test: synthetic court, no SAM, no weights
# ---------------------------------------------------------------------------
def selftest() -> bool:
    print("Running synthetic self-test (no SAM, no weights)...")
    W, H = 1280, 720
    # ground-truth perspective: camera behind an endline, slightly elevated.
    # canonical [(0,0),(9,0),(9,18),(0,18)] -> image (near endline at bottom).
    img_pts = np.array([[300, 650], [980, 650], [760, 230], [520, 230]], np.float64)
    H_c2i_true, _ = cv2.findHomography(CANONICAL_CORNERS, img_pts)

    # render: dark bg, white floor polygon, darker painted lines (so Canny fires)
    img = np.full((H, W, 3), 30, np.uint8)
    cv2.fillConvexPoly(img, img_pts.astype(np.int32), (235, 235, 235))
    for p0, p1, _tag in court_template_lines():
        a = tuple(np.round(project(H_c2i_true, p0[None])[0]).astype(int))
        b = tuple(np.round(project(H_c2i_true, p1[None])[0]).astype(int))
        cv2.line(img, a, b, (90, 90, 90), 3, cv2.LINE_AA)
    # add a distractor (e.g. basketball arc) to mimic a multi-use gym
    cv2.ellipse(img, (640, 700), (240, 90), 0, 180, 360, (120, 120, 120), 3)

    # the "mask" is just the floor polygon (what SAM should return)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(mask, img_pts.astype(np.int32), 255)

    res = calibrate_frame(img, mask, auto_orient=True)
    assert res.success, f"calibration failed: {res.diag}"

    # corners should match ground truth as a SET (order/symmetry agnostic)
    rec = np.asarray(res.corners_img)
    def set_match(a, b, tol=6.0):
        b = b.copy().tolist()
        for pa in a:
            j = min(range(len(b)), key=lambda i: np.hypot(*(pa - np.array(b[i]))))
            if np.hypot(*(pa - np.array(b[j]))) > tol:
                return False
            b.pop(j)
        return True
    corners_ok = set_match(rec, img_pts)

    # projected canonical boundary should land on the true boundary corners
    proj = project(res.Hc2i, CANONICAL_CORNERS)
    proj_ok = set_match(proj, img_pts, tol=8.0)

    interior = res.metrics["interior"]
    print(f"  corners recovered (set match): {corners_ok}")
    print(f"  canonical->image reprojection (set match): {proj_ok}")
    print(f"  interior line-alignment score: {interior}  (chosen k={res.k})")
    ok = corners_ok and proj_ok and interior >= 0.7
    print("  SELFTEST:", "PASS" if ok else "FAIL")
    return ok


# ---------------------------------------------------------------------------
# Puente a CLARA: auto-calibración que devuelve un cal.json compatible
# ---------------------------------------------------------------------------
def auto_calibrate_sam(video_path, weights="sam3.pt",
                       prompts=("volleyball court", "court floor",
                                "wooden indoor sports floor", "playing court"),
                       device="cpu", ppm=40, n_sample_frames=3,
                       conf=0.25, qc_path=None, verbose=True,
                       min_score=0.45, court_size="auto", net_side="auto"):
    """Auto-calibración por SAM3 para CLARA (puente sobre calibrate_frame).

    Segmenta el PISO con SAM3, fitea un cuadrilátero y arma la homografía
    contra el rectángulo FIVB 9×18. Muestrea n_sample_frames y se queda con el
    de mejor `interior` score. Devuelve un dict tipo cal.json compatible con
    clara.py — MISMA convención que court_segmentation/motion: cercana=abajo→
    y=court_h, lejana=arriba→y=0; x: izq=0→der=court_w; la homografía da
    metros×ppm (igual que project() en clara). None si no se pudo calibrar.
    """
    import os
    import tempfile

    seg = CourtSegmenter(weights=weights, conf=conf, device=device)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No pude abrir video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    Hf = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if verbose:
        print(f"[sam-cal] Video {W}x{Hf}, muestreando {n_sample_frames} "
              f"frames (device={device})...")
    idxs = np.linspace(0, max(total - 1, 0), n_sample_frames, dtype=int)
    canon = CANONICAL_CORNERS.astype(np.float32)
    canon_px = (CANONICAL_CORNERS * ppm).astype(np.float32)
    fd, tmp = tempfile.mkstemp(prefix="clara_sam_frame_", suffix=".jpg")
    os.close(fd)
    best = None   # (score, ordered, H_clara, frame, H_c2i)
    try:
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, frame = cap.read()
            if not ok:
                continue
            cv2.imwrite(tmp, frame)
            try:
                mask = seg.court_mask(tmp, prompts, image=frame)
            except Exception as e:
                if verbose:
                    print(f"[sam-cal]   frame {fi}: SAM falló ({type(e).__name__})")
                continue
            corners, _ = quad_from_mask(mask)
            if corners is None:
                continue
            # Re-ordenar a [lejana-izq, lejana-der, cercana-der, cercana-izq] por
            # POSICIÓN en imagen (arriba=lejana, abajo=cercana) -> convención clara,
            # sin depender de la simetría/rotación k del módulo SAM.
            c = np.asarray(corners, np.float32).reshape(4, 2)
            s = c.sum(1)
            d = c[:, 0] - c[:, 1]
            ordered = np.array([c[np.argmin(s)], c[np.argmax(d)],
                                c[np.argmax(s)], c[np.argmin(d)]], np.float32)
            # Esquinas degeneradas (máscara colapsada en línea/punto): la
            # homografía sale singular o con valores absurdos — descartar el
            # frame en vez de emitir una cal inválida que pasa el validate.
            try:
                H_m = cv2.getPerspectiveTransform(ordered, canon)
            except cv2.error:
                continue
            if (H_m is None or not np.all(np.isfinite(H_m))
                    or abs(np.linalg.det(H_m)) < 1e-9):
                continue
            try:
                H_c2i = np.linalg.inv(H_m)
            except np.linalg.LinAlgError:
                continue
            score = float(line_alignment(frame, H_c2i).get("interior", 0.0))
            if best is None or score > best[0]:
                H_clara = cv2.getPerspectiveTransform(ordered, canon_px)
                best = (score, ordered, H_clara, frame.copy(), H_c2i)
    finally:
        cap.release()
        try:
            os.remove(tmp)   # siempre, aunque la última iteración fallara
        except OSError:
            pass

    if best is None:
        if verbose:
            print("[sam-cal] ✗ SAM no produjo una cancha utilizable. Usa manual.")
        return None
    score, ordered, H_clara, frame, H_c2i = best
    if score < min_score:
        # Las líneas interiores proyectadas NO caen sobre líneas reales: SAM
        # agarró el piso entero (o algo que no es la cancha). Emitir esa cal
        # daría zonas/coords basura EN SILENCIO — medido: corridas buenas dan
        # interior 0.65-0.77; un piso-entero da ~0.32. Mejor fallar claro.
        if qc_path is not None:
            cv2.imwrite(str(qc_path), draw_overlay(
                frame, H_c2i, ordered,
                {"interior": round(score, 3), "boundary": "-", "k": 0}))
        if verbose:
            print(f"[sam-cal] ✗ Score interior {score:.3f} < {min_score} — la "
                  "máscara no parece la cancha (¿piso entero?). Revisa "
                  f"{qc_path or 'el QC'} y calibra asistido "
                  "(calibrate_assisted.py).")
        return None
    if verbose:
        print(f"[sam-cal] ✓ Calibrado por SAM3 (interior={score:.3f})")
    if qc_path is not None:
        cv2.imwrite(str(qc_path), draw_overlay(
            frame, H_c2i, ordered,
            {"interior": round(score, 3), "boundary": "-", "k": 0}))
        if verbose:
            print(f"[sam-cal]   QC overlay en {qc_path} — REVÍSALO.")
    # Núcleo consistente desde el SoT: detecta media/completa, red y reproyección
    # (mismo que los demás backends). Reusa las esquinas seleccionadas por SAM.
    core = build_calibration_core(ordered, (Hf, W), ppm, frame=frame,
                                  court_size=court_size, net_side=net_side,
                                  verbose=verbose)
    if core is None:
        if verbose:
            print("[sam-cal] ✗ Esquinas degeneradas (H singular).")
        return None
    return {
        "_comment": "Generado por sam_court_calibration.auto_calibrate_sam (SAM3, sin entrenar)",
        "video_reference": Path(video_path).name,
        "frame_shape": [Hf, W],
        **core,
        "court_horizon_y": None,
        "max_person_height_ratio": 0.55,
        "max_person_width_ratio": 0.40,
        "auto_calibration": {
            "method": "sam3",
            "interior_score": round(score, 3),
            "corners_px": core["pixel_corners"],
            "reprojection_error_px": core["reprojection_error_px"],
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _main() -> None:
    ap = argparse.ArgumentParser(description="SAM-mask court calibration for CLARA")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("selftest", help="synthetic geometry check (no SAM)")

    r = sub.add_parser("run", help="run the experiment on real frames")
    r.add_argument("--frames", required=True,
                   help="glob of input frames, e.g. 'frames/*.jpg'")
    r.add_argument("--out", default="out_calib", help="output directory")
    r.add_argument("--weights", default="sam3.pt", help="path to SAM 3 weights")
    r.add_argument("--prompts", nargs="+",
                   default=["volleyball court", "court floor"],
                   help="SAM 3 text prompts for the court floor")
    r.add_argument("--conf", type=float, default=0.25)
    r.add_argument("--save-masks", action="store_true")

    args = ap.parse_args()
    if args.cmd == "selftest":
        raise SystemExit(0 if selftest() else 1)
    if args.cmd == "run":
        paths = sorted(glob.glob(args.frames))
        if not paths:
            raise SystemExit(f"no frames matched: {args.frames}")
        # Reparto fijo iGPU+CPU (no hay flag --device desde d439e25; la
        # referencia vieja a args.device reventaba este subcomando con
        # AttributeError).
        import device_utils
        run_experiment(paths, args.out, weights=args.weights, prompts=args.prompts,
                       conf=args.conf, device=device_utils.pick_torch_device(),
                       save_masks=args.save_masks)


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    _main()
