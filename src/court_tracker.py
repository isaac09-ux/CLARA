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
- Acumula deriva: cada frame multiplica por M⁻¹. La re-siembra periódica la
  acota, pero en clips muy largos conviene re-detectar la cal absoluta de vez
  en cuando (cuando exista el modelo de keypoints, Capa 3).
- Si el plano se ocluye mucho (jugadoras tapando el piso) o hay motion blur
  fuerte, el tracking puede perder puntos → cae a "mantener la última H buena".
- Asume que lo que se mueve es la CÁMARA respecto a un piso estático (cierto en
  voleibol). No corrige si re-ubicás físicamente la cancha.
"""
from __future__ import annotations

import numpy as np
import cv2


class CourtTracker:
    """Mantiene la homografía imagen→cancha actualizada frame a frame."""

    def __init__(self, base_frame, H_img2court, court_w=9.0, court_h=18.0,
                 ppm=40, reseed_min_pts=25, max_pts=300, court_margin_m=0.5,
                 max_lk_err=35.0):
        self.H = np.asarray(H_img2court, np.float64).copy()   # imagen→cancha (px→m·ppm)
        self.court_w, self.court_h, self.ppm = court_w, court_h, ppm
        self.reseed_min_pts = reseed_min_pts
        self.max_pts = max_pts
        self.court_margin_m = court_margin_m
        self.max_lk_err = max_lk_err
        # Anclaje a KEYFRAME: rastreamos los puntos desde un fotograma-ancla
        # (no el anterior). Así, dentro de un segmento, M es keyframe→actual
        # DIRECTO (una sola homografía) y NO se acumula deriva. Re-anclamos
        # cuando sobreviven pocos puntos. La H del keyframe se congela y la del
        # frame actual sale de key_H · M⁻¹.
        self.key_gray = self._gray(base_frame)
        self.key_H = self.H.copy()
        self.key_pts = self._seed_points(self.key_gray)
        self.lost = False          # True si perdimos el tracking (cal = última buena)

    # ---- helpers ----
    @staticmethod
    def _gray(frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame

    def _court_mask(self, gray):
        """Máscara (en imagen) de la cancha+margen, para sembrar SOLO puntos del
        plano de juego (no público/fondo). Proyecta el rectángulo de cancha por
        H⁻¹. Si H no es invertible, usa todo el frame."""
        h, w = gray.shape[:2]
        try:
            Hinv = np.linalg.inv(self.H)
        except np.linalg.LinAlgError:
            return np.full((h, w), 255, np.uint8)
        m = self.court_margin_m
        cw, ch, p = self.court_w, self.court_h, self.ppm
        corners_m = np.array([[-m, -m], [cw + m, -m], [cw + m, ch + m], [-m, ch + m]],
                             np.float32) * p
        img_pts = cv2.perspectiveTransform(corners_m.reshape(-1, 1, 2), Hinv).reshape(-1, 2)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, img_pts.astype(np.int32), 255)
        return mask

    def _seed_points(self, gray):
        mask = self._court_mask(gray)
        pts = cv2.goodFeaturesToTrack(gray, maxCorners=self.max_pts, qualityLevel=0.01,
                                      minDistance=8, mask=mask, blockSize=7)
        return pts if pts is not None else np.empty((0, 1, 2), np.float32)

    def _rekey(self, gray, H):
        """Promueve el frame actual a nuevo keyframe (congela su H, re-siembra)."""
        self.key_gray = gray
        self.key_H = H.copy()
        self.key_pts = self._seed_points(gray)

    # ---- API principal ----
    def update(self, frame):
        """Procesa el frame siguiente y devuelve la homografía imagen→cancha
        actualizada. Si pierde el tracking, devuelve la última H válida."""
        gray = self._gray(frame)
        if self.key_pts is None or len(self.key_pts) < self.reseed_min_pts:
            self._rekey(gray, self.H)
            return self.H

        # Rastrear los puntos del KEYFRAME hasta el frame actual (sin acumular).
        new_pts, st, err = cv2.calcOpticalFlowPyrLK(self.key_gray, gray, self.key_pts,
                                                    None, winSize=(21, 21), maxLevel=3)
        if new_pts is None or st is None:
            self.lost = True
            return self.H
        valid = st.reshape(-1).astype(bool)
        if err is not None:
            valid &= (err.reshape(-1) <= self.max_lk_err)
        good_key = self.key_pts.reshape(-1, 2)[valid]
        good_cur = new_pts.reshape(-1, 2)[valid]

        if len(good_cur) >= self.reseed_min_pts:
            # M = homografía keyframe→actual (DIRECTA, una sola, sin deriva).
            M, inl = cv2.findHomography(good_key, good_cur, cv2.RANSAC, 3.0)
            if M is not None and np.isfinite(M).all():
                try:
                    self.H = self.key_H @ np.linalg.inv(M)   # imagen_actual→cancha
                    self.lost = False
                except np.linalg.LinAlgError:
                    self.lost = True
            else:
                self.lost = True
        else:
            self.lost = True

        # Re-anclar cuando quedan pocos puntos rastreables desde el keyframe
        # (la cámara se alejó del ancla): el frame actual pasa a ser el keyframe.
        if not self.lost and len(good_cur) < max(self.reseed_min_pts, 0.4 * len(self.key_pts)):
            self._rekey(gray, self.H)
        return self.H
