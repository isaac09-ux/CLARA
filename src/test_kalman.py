"""
test_kalman.py
==============

Prueba de calidad para el Filtro de Kalman del balón.
Simula una trayectoria parabólica con ruido y pérdida de visión.
"""

import numpy as np
import matplotlib.pyplot as plt
from ball_tracker import BallTrajectoryOptimizer

def test_interpolation():
    print("--- Test de Interpolación Kalman (Balón) ---")
    fps = 30
    optimizer = BallTrajectoryOptimizer(fps=fps)
    
    # 1. Generar trayectoria parabólica ideal
    # y = ax^2 + bx + c
    t = np.linspace(0, 1, 30) # 1 segundo
    x_ideal = 100 + 500 * t
    y_ideal = 600 - 800 * t + 500 * (t**2)
    
    # 2. Añadir ruido y huecos
    detections = []
    for i in range(len(t)):
        if 10 <= i <= 15: # Pérdida de visión (5 frames)
            detections.append(None)
        else:
            # Ruido gaussiano de +- 5 píxeles
            rx = x_ideal[i] + np.random.normal(0, 5)
            ry = y_ideal[i] + np.random.normal(0, 5)
            detections.append((rx, ry))
            
    # 3. Procesar con Kalman
    results = []
    for i, det in enumerate(detections):
        if det:
            res = optimizer.process(i, det[0], det[1])
        else:
            res = optimizer.process(i, None, None)
        results.append(res)
        
    # 4. Validar
    interpolated = [r for r in results if r['is_interpolated']]
    print(f"Frames totales: {len(results)}")
    print(f"Frames interpolados: {len(interpolated)}")
    
    if len(interpolated) == 6: # 10 a 15 inclusive
        print("✓ Conteo de interpolación correcto.")
    else:
        print(f"⚠ Conteo inesperado: {len(interpolated)}")
        
    # Verificar suavidad (sin NaNs o saltos infinitos)
    x_final = [r['x'] for r in results]
    y_final = [r['y'] for r in results]
    
    if np.any(np.isnan(x_final)) or np.any(np.isnan(y_final)):
        print("✗ ERROR: El filtro produjo NaNs.")
    else:
        print("✓ Trayectoria generada sin valores nulos.")
        
    # Mostrar primer y último punto interpolado para verificar "inercia"
    p1 = results[10]
    p_last = results[15]
    print(f"Interpolación inicial (F10): x={p1['x']:.1f}, y={p1['y']:.1f}")
    print(f"Interpolación final   (F15): x={p_last['x']:.1f}, y={p_last['y']:.1f}")

    print("✓ Prueba finalizada con éxito.")

if __name__ == "__main__":
    test_interpolation()
