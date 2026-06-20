"""
geometric_court_validator.py
============================

Módulo independiente para la validación geométrica y por color de las líneas de la cancha.
Filtra líneas de distracción (ej. básquet) y asegura que la estructura detectada
corresponda a una cancha de voleibol reglamentaria.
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
    """Excepción lanzada cuando no se encuentra una geometría de cancha válida."""
    pass

class GeometricCourtValidator:
    def __init__(self, frame: np.ndarray, mask: np.ndarray):
        """
        Args:
            frame: Imagen original en BGR.
            mask: Máscara binaria de la cancha (SAM3).
        """
        self.frame = frame
        self.mask = mask
        self.h, self.w = frame.shape[:2]

    def _sample_line_color(self, line: np.ndarray, num_samples: int = 10) -> Optional[np.ndarray]:
        """
        Muestrea colores a lo largo de un segmento, solo dentro de la máscara SAM.
        """
        x1, y1, x2, y2 = line
        pts_x = np.linspace(x1, x2, num_samples)
        pts_y = np.linspace(y1, y2, num_samples)
        
        colors = []
        for x, y in zip(pts_x, pts_y):
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < self.w and 0 <= yi < self.h:
                if self.mask[yi, xi] > 0:
                    colors.append(self.frame[yi, xi])
        
        if len(colors) < num_samples // 2:
            return None
        return np.mean(colors, axis=0)

    def _get_line_params(self, line: np.ndarray) -> Tuple[float, float, float]:
        """Retorna (ángulo_deg, longitud, intercepto_medio)."""
        x1, y1, x2, y2 = line
        dx = x2 - x1
        dy = y2 - y1
        angle = math.degrees(math.atan2(dy, dx)) % 180
        if angle > 90: angle -= 180
        length = math.hypot(dx, dy)
        # Intercepto medio (distancia al origen o similar para clustering espacial)
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        return angle, length, (mid_x, mid_y)

    def validate(self, lines: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Valida y filtra las líneas basándose en color y geometría.
        
        Returns:
            (winning_lines, confidence_score)
        """
        if lines is None or len(lines) < 4:
            raise CalibrationError("No hay suficientes líneas para validar (mínimo 4).")

        # 1. Muestreo de color y filtrado inicial por máscara
        valid_lines = []
        line_colors = []
        for l in lines:
            seg = l.flatten()
            color = self._sample_line_color(seg)
            if color is not None:
                valid_lines.append(seg)
                line_colors.append(color)

        if len(valid_lines) < 4:
            raise CalibrationError("Muy pocas líneas caen dentro de la máscara de la cancha.")

        # 2. Clustering por color usando K-means
        # Intentamos K=2 (líneas vs ruido) o K=3 (si hay múltiples colores de líneas)
        n_clusters = min(3, len(valid_lines))
        kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42)
        clusters = kmeans.fit_predict(line_colors)

        best_score = -1.0
        best_cluster_lines = None

        for k in range(n_clusters):
            cluster_indices = np.where(clusters == k)[0]
            if len(cluster_indices) < 4: continue
            
            cluster_lines = [valid_lines[i] for i in cluster_indices]
            score = self._evaluate_geometry(cluster_lines)
            
            if score > best_score:
                best_score = score
                best_cluster_lines = np.array(cluster_lines)

        if best_score < 0.3: # Umbral mínimo de confianza geométrica
            raise CalibrationError(f"Ningún clúster de color parece una cancha (Best score: {best_score:.2f}).")

        return best_cluster_lines, best_score

    def _evaluate_geometry(self, lines: List[np.ndarray]) -> float:
        """
        Evalúa si un set de líneas cumple con la firma de una cancha de voleibol.
        Score: [0, 1]
        """
        # Separar en horizontales (H) y verticales (V) - relativo a la imagen
        h_lines = []
        v_lines = []
        for l in lines:
            angle, length, _ = self._get_line_params(l)
            if -40 <= angle <= 40:
                h_lines.append((l, length))
            elif 50 <= angle <= 130 or angle <= -50:
                v_lines.append((l, length))

        if len(h_lines) < 2 or len(v_lines) < 2:
            return 0.1

        # Ordenar por longitud
        h_lines.sort(key=lambda x: x[1], reverse=True)
        v_lines.sort(key=lambda x: x[1], reverse=True)

        # 1. Paralelismo y estructura básica (0.4)
        score = 0.2 # Base por tener H y V
        
        # 2. Aspect Ratio aproximado (0.4)
        # Tomamos las más largas de cada grupo para estimar dimensiones
        # Nota: Esto es impreciso en perspectiva, pero sirve para descartar cuadrados (básquet)
        l_h = h_lines[0][1]
        l_v = v_lines[0][1]
        ratio = max(l_h, l_v) / (min(l_h, l_v) + 1e-6)
        
        # Voleibol: 18m x 9m -> Ratio 2.0. Aceptamos [1.5, 3.0] por perspectiva.
        if 1.5 <= ratio <= 3.0:
            score += 0.3
        elif 1.1 <= ratio <= 4.0:
            score += 0.1

        # 3. Líneas internas (Centro y Ataque) (0.2)
        # Si hay 3+ líneas horizontales, buscamos si una está cerca del medio
        if len(h_lines) >= 3:
            y_coords = sorted([(l[1] + l[3]) / 2 for l, _ in [h_lines[0], h_lines[1], h_lines[2]]])
            mid_gap = abs((y_coords[1] - y_coords[0]) - (y_coords[2] - y_coords[1]))
            total_h = y_coords[2] - y_coords[0]
            if total_h > 0 and mid_gap / total_h < 0.2:
                score += 0.2 # Detectamos algo parecido a una línea central simétrica

        return min(score, 1.0)

def main():
    parser = argparse.ArgumentParser(description="Validación Geométrica de Cancha")
    parser.add_argument("--frame", required=True, help="Ruta al frame .jpg")
    parser.add_argument("--mask", help="Ruta a la máscara (opcional, si no existe se genera dummy)")
    args = parser.parse_args()

    frame = cv2.imread(args.frame)
    if frame is None:
        print(f"Error: No se pudo leer {args.frame}")
        return

    # Generar máscara dummy si no se provee (rectángulo central)
    if args.mask and os.path.exists(args.mask):
        mask = cv2.imread(args.mask, 0)
    else:
        print("Aviso: No se proveyó máscara. Usando máscara dummy central.")
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        h, w = frame.shape[:2]
        cv2.rectangle(mask, (int(w*0.1), int(h*0.2)), (int(w*0.9), int(h*0.9)), 255, -1)

    # Detectar líneas crudas
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=50, minLineLength=50, maxLineGap=50)

    validator = GeometricCourtValidator(frame, mask)
    try:
        winning_lines, confidence = validator.validate(lines)
        print(f"✓ Validación exitosa! Confidence: {confidence:.2f}")
        print(f"  Líneas filtradas: {len(winning_lines)}")
        
        # Visualización
        out = frame.copy()
        for l in winning_lines:
            cv2.line(out, (l[0], l[1]), (l[2], l[3]), (0, 255, 0), 2, cv2.LINE_AA)
        
        cv2.putText(out, f"Confidence: {confidence:.2f}", (20, 40), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv_name = "Geometric Validation Result"
        cv2.imwrite("validation_result.jpg", out)
        print("✓ Resultado guardado en 'validation_result.jpg'")
        
    except CalibrationError as e:
        print(f"✗ Fallo en validación: {e}")

if __name__ == "__main__":
    main()
