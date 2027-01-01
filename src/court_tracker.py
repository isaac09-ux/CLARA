"""
court_tracker.py — Calibración ADAPTABLE: la homografía sigue a la cámara.

PROBLEMA
--------
La auto-cal (SAM/keypoints) o la asistida te dan UNA homografía cancha↔imagen
para un frame. Si la cámara se mueve (paneo, zoom, golpe al trípode, handheld),
esa homografía deja de valer y toda la analítica espacial se corre. Re-correr
SAM por frame es imposible (3-4 min/frame).

IDEA
----
La cancha es un PLANO. El movimiento de cámara induce una homografía ENTRE
frames para los puntos de ese plano. Así que:
  1. Sembramos puntos rastreables SOBRE el piso/cancha (no jugadoras ni fondo).
  2. Los seguimos frame a frame con flujo óptico (Lucas-Kanade piramidal).
  3. Estimamos la homografía inter-frame M (RANSAC) de las correspondencias.
  4. Actualizamos la cal: H mapea imagen→cancha; un punto del plano va de p_old
     a p_new con p_new = M·p_old, y su coord de cancha es invariante
     (H_old·p_old = H_new·p_new) ⇒ **H_new = H_old · M⁻¹**.
Re-sembramos cuando sobreviven pocos puntos. Es liviano (corre en CPU en
tiempo real) y NO necesita modelo entrenado — funciona desde el primer video.

LÍMITES (honestos)
------------------
- Los cambios de ancla pueden acumular deriva. La consistencia del movimiento
  por sí sola no demuestra que la calibración inicial esté bien alineada.
- Si el plano se ocluye mucho (jugadoras tapando el piso) o hay motion blur
  fuerte, el tracking puede perder puntos → cae a "mantener la última H buena".
- Asume que lo que se mueve es la CÁMARA respecto a un piso estático (cierto en
  voleibol). No corrige si re-ubicás físicamente la cancha.
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import cv2

import court_constants as cc


class CourtTracker:
    """Mantiene la homografía imagen→cancha actualizada frame a frame.

    Incluye:
      - Máscara de exclusión de jugadoras (`exclude_boxes`) al sembrar y
        rastrear puntos LK para que el movimiento de los equipos no arrastre
        el RANSAC del plano del piso.
      - Recorte homogéneo del polígono de cancha frente a cámara para no
        generar máscaras retorcidas en paneos bajos/oblicuos.
      - Compuerta geométrica sobre cada `H_cand = key_H @ inv(M)`: mínimo de
        inliers y fracción RANSAC, condicionamiento, preservación de orientación
        (`det(J) > 0`), esquinas frente a cámara y desplazamiento máximo acotado
        por paso — un RANSAC corrupto nunca se promueve a keyframe.
    """

    def __init__(self, base_frame, H_img2court, court_w=9.0, court_h=18.0,
                 ppm=40, reseed_min_pts=25, max_pts=300, court_margin_m=0.5,
                 max_lk_err=35.0, min_inlier_ratio=0.45,
                 max_corner_step_frac=0.35, exclude_boxes=None):
        self.H = np.asarray(H_img2court, np.float64).copy()   # imagen→cancha (px→m·ppm)
        if self.H.shape != (3, 3):
            # Preserva cv2.error esperado por callers/tests con matrices mal formadas.
            cv2.perspectiveTransform(np.zeros((1, 1, 2), np.float32), self.H)
        self.H_base = self.H.copy()
        self.court_w, self.court_h, self.ppm = float(court_w), float(court_h), float(ppm)
        self.reseed_min_pts = int(reseed_min_pts)
        self.max_pts = int(max_pts)
        self.court_margin_m = float(court_margin_m)
        self.max_lk_err = float(max_lk_err)
        self.min_inlier_ratio = float(min_inlier_ratio)
        self.max_corner_step_frac = float(max_corner_step_frac)
        self._base_ori_ok, _, _ = cc.check_court_orientation_and_horizon(
            self.H_base, (self.court_w, self.court_h), self.ppm
        )
        # Anclaje a KEYFRAME: rastreamos los puntos desde un fotograma-ancla
        # (no el anterior). Así, dentro de un segmento, M es keyframe→actual
        # DIRECTO (una sola homografía) y NO se acumula deriva. Re-anclamos
        # cuando sobreviven pocos puntos. La H del keyframe se congela y la del
        # frame actual sale de key_H · M⁻¹.
        self.key_gray = self._gray(base_frame)
        self.key_H = self.H.copy()
        self.key_pts = self._seed_points(self.key_gray, exclude_boxes=exclude_boxes)
        self.ref_gray = self.key_gray.copy()
        self.ref_H = self.H_base.copy()
        self._ref_mask = self._court_mask(self.ref_gray, exclude_boxes=exclude_boxes)
        self._orb = None
        self._ref_orb_kp = None
        self._ref_orb_des = None
        self.initial_points = len(self.key_pts)
        self.lost = self.initial_points < self.reseed_min_pts
        self.accepted = self.held = self.streak = self.max_streak = 0
        self.recoveries = 0
        self.reloc_interval = 5
        self.reasons = Counter()
        self.min_inliers = None

    # ---- helpers ----
    @staticmethod
    def _gray(frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

    @staticmethod
    def _apply_box_exclusions(mask, exclude_boxes, pad_frac=0.10):
        """Pone en 0 las cajas de jugadoras (con pequeño margen) para no sembrar
        ni rastrear flujo óptico sobre ropa/zapatos en movimiento."""
        if not exclude_boxes:
            return mask
        h, w = mask.shape[:2]
        for bb in exclude_boxes:
            if bb is None or len(bb) < 4:
                continue
            x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            if not (np.isfinite(x1) and np.isfinite(y1) and np.isfinite(x2) and np.isfinite(y2)):
                continue
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            px = pad_frac * bw
            py = pad_frac * bh
            ix1 = max(0, int(np.floor(x1 - px)))
            iy1 = max(0, int(np.floor(y1 - py)))
            ix2 = min(w, int(np.ceil(x2 + px)))
            iy2 = min(h, int(np.ceil(y2 + py)))
            if ix2 > ix1 and iy2 > iy1:
                mask[iy1:iy2, ix1:ix2] = 0
        return mask

    @staticmethod
    def _pts_outside_boxes(pts_xy, exclude_boxes, pad_frac=0.05):
        """Máscara booleana True para puntos (N, 2) fuera de cualquier caja excluida."""
        keep = np.ones(len(pts_xy), dtype=bool)
        if not exclude_boxes or len(pts_xy) == 0:
            return keep
        xs = pts_xy[:, 0]
        ys = pts_xy[:, 1]
        for bb in exclude_boxes:
            if bb is None or len(bb) < 4:
                continue
            x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            if not (np.isfinite(x1) and np.isfinite(y1) and np.isfinite(x2) and np.isfinite(y2)):
                continue
            px = pad_frac * max(0.0, x2 - x1)
            py = pad_frac * max(0.0, y2 - y1)
            inside = (xs >= x1 - px) & (xs <= x2 + px) & (ys >= y1 - py) & (ys <= y2 + py)
            keep &= ~inside
        return keep

    def _court_mask(self, gray, exclude_boxes=None):
        """Máscara (en imagen) de la cancha+margen menos las jugadoras, para
        sembrar SOLO puntos del plano de juego. Usa recorte homogéneo frente a
        cámara antes de proyectar por H⁻¹."""
        h, w = gray.shape[:2]
        try:
            Hinv = np.linalg.inv(self.H)
        except np.linalg.LinAlgError:
            return np.zeros((h, w), np.uint8)
        m = self.court_margin_m
        cw, ch, p = self.court_w, self.court_h, self.ppm
        corners_px = np.array(
            [[-m, -m], [cw + m, -m], [cw + m, ch + m], [-m, ch + m]],
            dtype=np.float64,
        ) * p
        center_px = np.array([0.5 * cw * p, 0.5 * ch * p], dtype=np.float64)
        img_pts = cc.clip_court_polygon_to_front_of_camera(Hinv, corners_px, center_px)
        mask = np.zeros((h, w), np.uint8)
        if img_pts is not None and len(img_pts) >= 3:
            cv2.fillConvexPoly(mask, np.round(img_pts).astype(np.int32), 255)
        return self._apply_box_exclusions(mask, exclude_boxes)

    def _seed_points(self, gray, exclude_boxes=None):
        mask = self._court_mask(gray, exclude_boxes=exclude_boxes)
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=self.max_pts, qualityLevel=0.01,
                                      minDistance=8, mask=mask, blockSize=7)
        return pts if pts is not None else np.empty((0, 1, 2), np.float32)

    def _rekey(self, gray, H, exclude_boxes=None):
        """Promueve el frame actual a nuevo keyframe (congela su H, re-siembra)."""
        points = self._seed_points(gray, exclude_boxes=exclude_boxes)
        if len(points) >= self.reseed_min_pts:
            self.key_gray = gray
            self.key_H = H.copy()
            self.key_pts = points

    def _validate_candidate_H(self, H_cand, frame_shape, *, check_step: bool = True) -> bool:
        """Gate geométrico sobre una actualización candidata de homografía."""
        if H_cand is None or H_cand.shape != (3, 3) or not np.all(np.isfinite(H_cand)):
            return False
        det = float(np.linalg.det(H_cand))
        if not np.isfinite(det) or abs(det) < 1e-12:
            return False
        cond = float(np.linalg.cond(H_cand))
        if not np.isfinite(cond) or cond > 1e9:
            return False
        if self._base_ori_ok:
            ori_ok, _, _ = cc.check_court_orientation_and_horizon(
                H_cand, (self.court_w, self.court_h), self.ppm
            )
            if not ori_ok:
                return False
        if not check_step:
            return True
        # Acotar salto súbito de las 4 esquinas de la cancha respecto a la H previa.
        try:
            Hinv_prev = np.linalg.inv(self.H)
            Hinv_cand = np.linalg.inv(H_cand)
        except np.linalg.LinAlgError:
            return False
        canon_px = np.array([
            [0.0, 0.0],
            [self.court_w * self.ppm, 0.0],
            [self.court_w * self.ppm, self.court_h * self.ppm],
            [0.0, self.court_h * self.ppm],
        ], dtype=np.float64)
        h, w = frame_shape[:2]
        max_step = self.max_corner_step_frac * float(max(h, w))
        if max_step > 0:
            prev_pts = cc.project(Hinv_prev, canon_px)
            cand_pts = cc.project(Hinv_cand, canon_px)
            if not (np.all(np.isfinite(prev_pts)) and np.all(np.isfinite(cand_pts))):
                return False
            # Solo validar el salto sobre esquinas razonablemente cercanas al cuadro
            # (esquinas muy extrapoladas en modo esquina tienen palanca grande).
            pad = float(max(h, w))
            in_view = (
                (prev_pts[:, 0] >= -pad) & (prev_pts[:, 0] <= w + pad)
                & (prev_pts[:, 1] >= -pad) & (prev_pts[:, 1] <= h + pad)
            )
            if np.any(in_view):
                step = float(np.max(np.linalg.norm(cand_pts[in_view] - prev_pts[in_view], axis=1)))
                if not np.isfinite(step) or step > max_step:
                    return False
        return True

    def _ensure_ref_orb(self):
        if self._orb is None:
            self._orb = cv2.ORB_create(nfeatures=800)
            self._ref_orb_kp, self._ref_orb_des = self._orb.detectAndCompute(
                self.ref_gray, self._ref_mask
            )

    def _try_relocalize(self, gray, exclude_boxes=None) -> bool:
        """Intenta relocalizar la homografía contra el frame de referencia `ref_gray` vía ORB+RANSAC.

        Evita el bloqueo irreversible en `lost=True` tras un paneo brusco, golpe al
        trípode o cruce de un espectador frente al lente.
        """
        try:
            self._ensure_ref_orb()
            if self._ref_orb_des is None or len(self._ref_orb_kp) < 12:
                return False
            cur_mask = np.full(gray.shape[:2], 255, dtype=np.uint8)
            cur_mask = self._apply_box_exclusions(cur_mask, exclude_boxes)
            cur_kp, cur_des = self._orb.detectAndCompute(gray, cur_mask)
            if cur_des is None or len(cur_kp) < 12:
                return False
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            knn = bf.knnMatch(self._ref_orb_des, cur_des, k=2)
            good = [m[0] for m in knn if len(m) == 2 and m[0].distance < 0.75 * m[1].distance]
            if len(good) < 10:
                return False
            ref_pts = np.float32([self._ref_orb_kp[m.queryIdx].pt for m in good])
            cur_pts = np.float32([cur_kp[m.trainIdx].pt for m in good])
            M, inl = cv2.findHomography(ref_pts, cur_pts, cv2.RANSAC, 4.0)
            if M is None or inl is None or not np.isfinite(M).all():
                return False
            n_inliers = int(np.count_nonzero(inl))
            if n_inliers < max(10, int(0.35 * len(good))):
                return False
            H_cand = self.ref_H @ np.linalg.inv(M)
            if abs(H_cand[2, 2]) > 1e-12:
                H_cand = H_cand / H_cand[2, 2]
            if not self._validate_candidate_H(H_cand, gray.shape, check_step=False):
                return False
            self.H = H_cand
            self.lost = False
            self.streak = 0
            self.accepted += 1
            self.recoveries += 1
            self._rekey(gray, self.H, exclude_boxes=exclude_boxes)
            return True
        except (cv2.error, np.linalg.LinAlgError):
            return False

    def _hold(self, reason, *, gray=None, exclude_boxes=None):
        if gray is not None and reason != "initial_points":
            # Intentar relocalización inmediata tras perder el flujo o cada `reloc_interval` cuadros
            if self.streak == 0 or (self.streak % max(1, int(self.reloc_interval)) == 0):
                if self._try_relocalize(gray, exclude_boxes=exclude_boxes):
                    return self.H
        self.lost = True
        self.held += 1
        self.streak += 1
        self.max_streak = max(self.max_streak, self.streak)
        self.reasons[reason] += 1
        return self.H

    def stats(self):
        total = self.accepted + self.held
        return dict(
            updates=total,
            accepted=self.accepted,
            held=self.held,
            lost_ratio=round(self.held / total, 4) if total > 0 else 0.0,
            recoveries=self.recoveries,
            max_consecutive_held=self.max_streak,
            lost=self.lost,
            reasons=dict(self.reasons),
            initial_points=self.initial_points,
            min_inliers=self.min_inliers,
        )

    # ---- API principal ----
    def update(self, frame, exclude_boxes=None):
        """Procesa el frame siguiente y devuelve la homografía imagen→cancha
        actualizada. Si pierde el tracking, intenta relocalizar vía ORB contra
        el ancla inicial antes de congelar la última H válida."""
        gray = self._gray(frame)
        if self.key_pts is None or len(self.key_pts) < self.reseed_min_pts:
            # No anclar una imagen posterior a una H que nunca se pudo verificar.
            return self._hold("initial_points")

        new_pts, st, err = cv2.calcOpticalFlowPyrLK(self.key_gray, gray, self.key_pts,
                                                   None, winSize=(21, 21), maxLevel=3)
        if new_pts is None or st is None:
            return self._hold("flow", gray=gray, exclude_boxes=exclude_boxes)
        cur_xy = new_pts.reshape(-1, 2)
        valid = st.reshape(-1).astype(bool)
        valid &= ((cur_xy >= 0) & (cur_xy < gray.shape[::-1])).all(axis=1)
        if err is not None:
            valid &= err.reshape(-1) <= self.max_lk_err
        if exclude_boxes:
            valid &= self._pts_outside_boxes(cur_xy, exclude_boxes)
        good_key = self.key_pts.reshape(-1, 2)[valid]
        good_cur = cur_xy[valid]
        if len(good_cur) < max(4, self.reseed_min_pts):
            return self._hold("points", gray=gray, exclude_boxes=exclude_boxes)

        try:
            M, inl = cv2.findHomography(good_key, good_cur, cv2.RANSAC, 3.0)
            if M is None or inl is None or not np.isfinite(M).all():
                return self._hold("homography", gray=gray, exclude_boxes=exclude_boxes)
            n_inliers = int(np.count_nonzero(inl))
            # El mínimo para resembrar no debe limitar el porcentaje de consenso.
            if n_inliers < max(4, self.min_inlier_ratio * len(good_cur)):
                return self._hold("consensus", gray=gray, exclude_boxes=exclude_boxes)
            H_cand = self.key_H @ np.linalg.inv(M)
            if abs(H_cand[2, 2]) > 1e-12:
                H_cand = H_cand / H_cand[2, 2]
            if not self._validate_candidate_H(H_cand, gray.shape):
                return self._hold("geometry", gray=gray, exclude_boxes=exclude_boxes)
        except (cv2.error, np.linalg.LinAlgError):
            return self._hold("estimation", gray=gray, exclude_boxes=exclude_boxes)

        self.H = H_cand
        self.lost = False
        self.streak = 0
        self.accepted += 1
        self.min_inliers = min(self.min_inliers or n_inliers, n_inliers)
        if len(good_cur) < 0.4 * len(self.key_pts):
            self._rekey(gray, self.H, exclude_boxes=exclude_boxes)
        return self.H
