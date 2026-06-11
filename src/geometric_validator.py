"""
geometric_validator.py
======================

Módulo senior de validación geométrica y por color de líneas de cancha para CLARA.
Filtra líneas de distracción (básquet, etc.) usando clustering K-means y
reglas estrictas de geometría de voleibol.
"""

import argparse
import math
import os
import sys
from typing import List, Tuple, Optional

import cv2
import numpy as np
from sklearn.cluster import KMeans

class CalibrationError(Exception):
    """Excepción lanzada cuando la geometría detectada no coincide con una cancha de voleibol."""
    pass

class GeometricCourtValidator:
    def __init__(self, frame: np.ndarray, mask: np.ndarray, side_view: bool = False):
        """
        frame: Imagen BGR original.
        mask: Máscara binaria de la cancha (SAM3).
        side_view: Indica si la grabación es lateral (mayor distorsión geométrica esperada).
        """
        self.frame = frame
        self.mask = mask
        self.side_view = side_view
        self.h, self.w = frame.shape[:2]

    def _get_dynamic_threshold(self) -> float:
        """Calcula el umbral mínimo de validación en función de la perspectiva y resolución."""
        base_threshold = 0.40
        # Tolerancia proporcional a la resolución (no step function).
        # Un frame de 640px de ancho recibe ~30% de penalización; uno de 1920px, 0%.
        resolution_factor = min(1.0, self.w / 1280.0)
        base_threshold *= (0.70 + 0.30 * resolution_factor)
        # En tomas laterales las líneas horizontales se confunden y el ratio 2:1 falla
        if self.side_view:
            base_threshold -= 0.10
        return max(0.20, base_threshold)

    def _sample_line_color(self, line: np.ndarray, num_samples: int = 20) -> Optional[np.ndarray]:
        """Muestrea colores BGR a lo largo del segmento, solo dentro de la máscara SAM."""
        x1, y1, x2, y2 = line.astype(int)
        pts_x = np.linspace(x1, x2, num_samples)
        pts_y = np.linspace(y1, y2, num_samples)
        
        colors = []
        for x, y in zip(pts_x, pts_y):
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < self.w and 0 <= yi < self.h:
                if self.mask[yi, xi] > 0:
                    colors.append(self.frame[yi, xi])
        
        if len(colors) < num_samples // 3:
            return None
        return np.mean(colors, axis=0)

    def validate(self, lines: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Filtra líneas por clúster de color y valida geometría.
        Retorna (líneas_ganadoras, score).
        """
        if lines is None or len(lines) < 4:
            raise CalibrationError("Insumo de líneas insuficiente.")

        # 1. Clustering por color
        valid_segments = []
        colors = []
        for l in lines:
            seg = l.flatten()
            c = self._sample_line_color(seg)
            if c is not None:
                valid_segments.append(seg)
                colors.append(c)

        if len(valid_segments) < 4:
            raise CalibrationError("No hay suficientes líneas dentro de la máscara SAM.")

        n_clusters = min(3, len(valid_segments))
        kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        labels = kmeans.fit_predict(colors)

        best_score = -1.0
        winner = None

        for i in range(n_clusters):
            cluster_lines = [valid_segments[j] for j in range(len(labels)) if labels[j] == i]
            if len(cluster_lines) < 4: continue
            
            score = self._score_geometry(cluster_lines)
            if score > best_score:
                best_score = score
                winner = np.array(cluster_lines)

        min_required = self._get_dynamic_threshold()
        if winner is None or best_score < min_required:
            raise CalibrationError(f"Ningún clúster de color cumple la geometría (Best score: {best_score:.2f} < Req: {min_required:.2f})")

        return winner, best_score

    def _score_geometry(self, lines: List[np.ndarray]) -> float:
        """Puntuación estricta de geometría de voleibol (0.0 a 1.0)."""
        horizontals = []
        verticals = []
        
        # En vista lateral las líneas de fondo pueden rotar más de 40°
        # respecto al horizonte de la imagen → ensanchar la banda.
        h_band = 55 if self.side_view else 40
        
        for l in lines:
            x1, y1, x2, y2 = l
            dx = x2 - x1
            dy = y2 - y1
            angle = math.degrees(math.atan2(dy, dx)) % 180
            # Normalizar a [-90, 90]
            if angle > 90: angle -= 180
            length = math.hypot(dx, dy)
            
            if -h_band <= angle <= h_band:
                horizontals.append((l, length))
            else:
                verticals.append((l, length))

        if len(horizontals) < 2 or len(verticals) < 2:
            return 0.1

        horizontals.sort(key=lambda x: x[1], reverse=True)
        verticals.sort(key=lambda x: x[1], reverse=True)

        score = 0.3 # Base por tener H y V paralelas entre sí

        # Ratio de aspecto (FIVB 2:1 -> 18m / 9m)
        l_h = horizontals[0][1]
        l_v = verticals[0][1]
        ratio = max(l_h, l_v) / (min(l_h, l_v) + 1e-6)
        
        # En perspectiva lateral el ratio aparente puede ser más extremo
        if self.side_view:
            if 1.2 <= ratio <= 5.0:
                score += 0.4
            elif 0.9 <= ratio <= 6.0:
                score += 0.2
        else:
            if 1.4 <= ratio <= 3.5:
                score += 0.4
            elif 1.1 <= ratio <= 5.0:
                score += 0.2

        # Líneas internas (centro, ataque)
        if len(horizontals) >= 3:
            score += 0.15
        if len(horizontals) >= 5: # 2 endlines + center + 2 attack lines
            score += 0.15

        return min(score, 1.0)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--frame", required=True)
    parser.add_argument("--mask", help="Opcional: máscara .png")
    parser.add_argument("--side-view", action="store_true", help="Activar umbral dinámico para vista lateral")
    args = parser.parse_args()

    img = cv2.imread(args.frame)
    if img is None:
        print(f"Error: No se pudo leer {args.frame}")
        return

    mask = cv2.imread(args.mask, 0) if args.mask else None
    if mask is None:
        mask = np.zeros(img.shape[:2], np.uint8)
        h, w = img.shape[:2]
        cv2.rectangle(mask, (int(w*0.1), int(h*0.1)), (int(w*0.9), int(h*0.9)), 255, -1)

    # Detectar líneas crudas con sensibilidad industrial
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=30, minLineLength=40, maxLineGap=100)

    validator = GeometricCourtValidator(img, mask, side_view=args.side_view)
    try:
        winner, score = validator.validate(lines)
        print(f"✓ Éxito: Cancha validada con score {score:.2f} ({len(winner)} líneas)")
        
        # Overlay de diagnóstico
        diag = img.copy()
        for l in winner:
            cv2.line(diag, (int(l[0]), int(l[1])), (int(l[2]), int(l[3])), (0, 255, 0), 2, cv2.LINE_AA)
        
        cv2.putText(diag, f"Score: {score:.2f}", (20, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.imwrite("diagnostic_geometric.jpg", diag)
        print("✓ Diagnóstico guardado en diagnostic_geometric.jpg")
        
    except CalibrationError as e:
        print(f"✗ Fallo: {e}")

if __name__ == "__main__":
    main()
