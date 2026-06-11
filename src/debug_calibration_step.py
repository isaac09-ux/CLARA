import cv2
import numpy as np
import json
import sys
from pathlib import Path
from multiprocessing.connection import Client

def run_calibration_audit(video_path):
    # Forzar salida UTF-8 para Windows
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')
        
    print(f"🔍 [audit] Iniciando auditoría de calibración para: {Path(video_path).name}")
    
    # 1. Extraer frame central para calibrar
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("❌ [audit] No se pudo leer el video.")
        return

    address = ('127.0.0.1', 6001)
    authkey = b'clara_secret'
    
    try:
        # Guardar frame temporalmente para pasar al servicio (más robusto que socket data)
        tmp_frame_path = str(Path("out/tmp_audit_frame.jpg").absolute())
        cv2.imwrite(tmp_frame_path, frame)
        
        # 2. Obtener Seeds (Boxes de NVIDIA)
        print("👁 [audit] Consultando semillas estructurales a NVIDIA Locate...")
        with Client(address, authkey=authkey) as conn:
            conn.send({
                'cmd': 'locate', 
                'frame_path': tmp_frame_path, 
                'prompts': ["volleyball court baseline", "volleyball court sideline", "net"]
            })
            res_locate = conn.recv()
        
        if res_locate['status'] != 'ok':
            print(f"❌ [audit] Error en Locate: {res_locate.get('msg')}")
            return
            
        boxes = np.array(res_locate['data'])
        
        # Visualizar SEEDS
        vis_seeds = frame.copy()
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(vis_seeds, (x1, y1), (x2, y2), (0, 255, 0), 3)
            cv2.putText(vis_seeds, f"Seed_{i}", (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # 3. Obtener Máscara (SAM 3.1)
        print("🧬 [audit] Consultando refinamiento de máscara a SAM 3.1...")
        with Client(address, authkey=authkey) as conn:
            conn.send({
                'cmd': 'segment', 
                'frame_path': tmp_frame_path, 
                'prompt': boxes.tolist()
            })
            res_seg = conn.recv()
            
        if res_seg['status'] != 'ok':
            print(f"❌ [audit] Error en Segment: {res_seg.get('msg')}")
            return
            
        mask = np.array(res_seg['data'])
        
        # Superponer máscara en vis_seeds (color cian traslúcido)
        mask_color = np.zeros_like(frame)
        mask_color[mask > 0] = [255, 255, 0]
        vis_seeds = cv2.addWeighted(vis_seeds, 0.7, mask_color, 0.3, 0)
        
        cv2.imwrite("out/calibration_seeds.jpg", vis_seeds)
        print("✓ [audit] Imagen de semillas guardada: out/calibration_seeds.jpg")

        # 4. Resolver Geometría (Paramétrica)
        from court_detector import ParametricMathEngine, score_esquinas
        math_engine = ParametricMathEngine()
        corners, score = math_engine.solve(mask)
        
        # 5. Visualizar Homografía Final
        vis_final = frame.copy()
        if corners is not None:
            cv2.polylines(vis_final, [corners.astype(int).reshape(-1, 1, 2)], True, (0, 0, 255), 4)
            for i, p in enumerate(corners):
                cv2.circle(vis_final, (int(p[0]), int(p[1])), 10, (255, 255, 255), -1)
                cv2.putText(vis_final, str(i), (int(p[0])+15, int(p[1])), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 3)
        
        cv2.putText(vis_final, f"Score de Consenso: {score:.3f}", (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
        
        cv2.imwrite("out/calibration_final.jpg", vis_final)
        print("✓ [audit] Homografía resuelta: out/calibration_final.jpg")
        
        print("\n" + "="*60)
        print(f" RESULTADO: {'OK' if score > 0.45 else 'DÉBIL'}")
        print(f" SCORE: {score:.4f}")
        print("="*60)
        print("Por favor, revisa las imágenes en 'out/' antes de autorizar la ingesta masiva.")

    except Exception as e:
        print(f"❌ [audit] Error crítico: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    vid = sys.argv[1] if len(sys.argv) > 1 else "data/test_video.mp4"
    run_calibration_audit(vid)
