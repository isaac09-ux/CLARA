"""
test_full_suite.py
==================
Test integral End-to-End para verificar:
1. daemon clara_service.py
2. cliente ligero
3. validación geométrica dinámica
4. filtro de Kalman + touch_machine (guarda espacial)
"""

import cv2
import numpy as np
import time
import subprocess
import os
from multiprocessing.connection import Client

def create_mock_video():
    """Genera un video corto sintético para la prueba."""
    out = cv2.VideoWriter("tests/data/mock_clip.mp4", cv2.VideoWriter_fourcc(*'mp4v'), 30, (1280, 720))
    for i in range(30):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Dibujar cancha
        court_poly = np.array([[300, 200], [980, 200], [1100, 600], [180, 600]], np.int32)
        cv2.fillPoly(frame, [court_poly], (100, 140, 180))
        cv2.polylines(frame, [court_poly], True, (240, 240, 240), 4)
        
        # Simular pelota (trayectoria parabólica)
        bx = 200 + i * 30
        by = 500 - (i * 15) + (i**2 * 0.5)
        # Ocultar la pelota unos frames para forzar interpolación de Kalman
        if not (10 <= i <= 15):
            cv2.circle(frame, (int(bx), int(by)), 8, (60, 220, 230), -1)
            
        out.write(frame)
    out.release()
    print("✓ Video sintético generado.")

class MockClaraClient:
    def __init__(self, port=6000):
        self.port = port
        self.address = ('127.0.0.1', self.port)
        self.authkey = b'clara_secret'
    
    def _send_recv(self, payload):
        conn = Client(self.address, authkey=self.authkey)
        conn.send(payload)
        res = conn.recv()
        conn.close()
        return res

    def ping(self):
        try:
            return self._send_recv({'cmd': 'ping'}).get('status') == 'pong'
        except:
            return False

    def segment(self, frame):
        res = self._send_recv({'cmd': 'segment', 'frame': frame, 'prompt': 'volleyball court'})
        return res.get('data')

    def yolo_track(self, frame):
        res = self._send_recv({'cmd': 'yolo_track', 'frame': frame})
        return res.get('data')

    def stop_service(self):
        try:
            self._send_recv({'cmd': 'stop'})
        except:
            pass

def run_suite():
    os.makedirs("tests/data", exist_ok=True)
    create_mock_video()
    
    # 1. Levantar el daemon
    print("\n[Suite] Levantando clara_service.py...")
    daemon = subprocess.Popen(["python", "src/clara_service.py"])
    
    client = MockClaraClient()
    for _ in range(30): # Esperar hasta 30 seg a que carguen los modelos
        if client.ping():
            break
        time.sleep(1)
    
    if not client.ping():
        print("❌ El servicio no respondió. Abortando.")
        daemon.kill()
        return

    print("✓ Servicio activo. Probando cliente ligero...")
    
    # 2. Leer un frame
    cap = cv2.VideoCapture("tests/data/mock_clip.mp4")
    ret, frame = cap.read()
    cap.release()
    
    # 3. Test Segmentación y YOLO
    print("[Suite] Pidiendo segmentación a SAM3...")
    mask = client.segment(frame)
    print(f"✓ Máscara recibida. Shape: {mask.shape}")
    
    print("[Suite] Pidiendo track a YOLO...")
    track_res = client.yolo_track(frame)
    print(f"✓ YOLO respondió: {track_res}")
    
    # 4. Validación geométrica dinámica
    print("\n[Suite] Probando GeometricCourtValidator con umbral dinámico...")
    from geometric_validator import GeometricCourtValidator
    edges = cv2.Canny(mask, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, 30, minLineLength=40, maxLineGap=100)
    
    val = GeometricCourtValidator(frame, mask, side_view=True)
    try:
        winner, score = val.validate(lines)
        print(f"✓ Cancha validada (score: {score:.2f})")
    except Exception as e:
        print(f"⚠ Falla de validación controlada: {e}")
        
    # 5. Test Kalman + Guarda Espacial
    print("\n[Suite] Probando Kalman + Guarda Espacial (touch_machine.py)...")
    from ball_tracker import filter_ball_detections
    # Simular detecciones con hueco
    raw_ball = []
    for i in range(30):
        if not (10 <= i <= 15):
            raw_ball.append({
                "frame": i,
                "img_x": 200 + i * 30,
                "img_y": 500 - (i * 15) + (i**2 * 0.5),
                "conf": 0.9
            })
            
    smoothed = filter_ball_detections(raw_ball, fps=30)
    interp_count = sum(1 for d in smoothed if d["is_interpolated"])
    print(f"✓ Filtro Kalman aplicado. Frames totales: {len(smoothed)}, Interpolados: {interp_count}")
    
    from touch_machine import detect_touches
    # Reconstruir en formato touch_machine
    from touch_machine import reconstruct_ball
    ball_obj = reconstruct_ball(smoothed, 5, 3)
    touches, _, _ = detect_touches(ball_obj, 30.0)
    
    print(f"✓ Toques detectados (incluyendo interpolados): {len(touches)}")
    for t in touches:
        if t.get("is_interpolated"):
            print(f"  - Toque interpolado en frame {t['frame']}")

    # 6. Apagar
    print("\n[Suite] Apagando servicio...")
    client.stop_service()
    daemon.wait(timeout=10)
    print("✓ Suite completada con éxito.")

if __name__ == "__main__":
    run_suite()