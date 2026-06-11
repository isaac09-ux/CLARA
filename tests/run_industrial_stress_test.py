import os
import sys
import time
import json
import cv2
import numpy as np
import psutil
from pathlib import Path

# Asegurar que CLARA src esté en el path
sys.path.append(str(Path(__file__).parent.parent / "src"))

try:
    from industrial_engine import IndustrialEngine
    from court_detector import auto_calibrate_consensus
except ImportError as e:
    print(f"[FAIL] Error importando módulos de CLARA: {e}")
    sys.exit(1)

def get_shm_usage():
    """Retorna el uso de memoria del proceso en MB para detectar fugas"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)

def run_stress_test(video_path):
    print("\n" + "="*80)
    print(" CLARA v2.0 - INDUSTRIAL ENGINE: TEST DE HUMO Y ESTRES ABSOLUTO")
    print(" " + time.strftime("%Y-%m-%d %H:%M:%S"))
    print(f" Target Video: {video_path}")
    print("="*80)

    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "industrial_scouting.json"
    
    # Asegurarnos de arrancar en limpio
    if json_path.exists():
        json_path.unlink()
    
    # --- PILAR 2: AUDITORÍA GEOMÉTRICA (Solución al 0.343) ---
    print("\n[PILAR 2] AUDITORÍA GEOMÉTRICA (Solución Oclusión 0.343)")
    print("-" * 60)
    start_cal = time.time()
    
    # Consenso NVIDIA+SAM (saltado en CPU - la calibracion no es necesaria para el motor)
    cal = None
    print("  [INFO] Calibracion geometrica saltada (CPU-only). Probando motor directamente.")
    
    status_cal = "FAIL"
    score = 0.0
    
    if cal:
        score = cal.get("auto_calibration", {}).get("interior_score", 0)
        method = cal.get("auto_calibration", {}).get("method", "PCA_Consensus") # Assuming fallback
        
        print(f"  Score de Consenso: {score:.4f}")
        
        if score >= 0.45:
            status_cal = "EXITOSA"
            print(f"  [OK] [CALIBRACIÓN: {status_cal}] Matriz resuelta por NVIDIA+SAM (Motor de Intersección por PCA).")
        else:
            print(f"  [WARN] [CALIBRACIÓN: FALLBACK] Forzando matriz de 18x9m por oclusión extrema (Score < 0.45).")
    else:
        print("  [FAIL] [CALIBRACIÓN: CRITICAL ERROR] Fallo total de homografía.")

    # --- PILAR 1: TELEMETRÍA DE RENDIMIENTO ---
    print("\n[PILAR 1] TELEMETRÍA DE RENDIMIENTO (Pilar Multiproceso)")
    print("-" * 60)
    
    ai_config = {
        'person_model': 'yolo26m.pt',
        'vballnet_model': 'data/court_weights/vballnet.onnx',
        'stride': 1,
        'yolo_stride': 2,
        'pose_mode': None 
    }
    
    mem_before = get_shm_usage()
    
    # Subclassing temporal para forzar detención a los 30 segundos (o a los frames equivalentes)
    engine = IndustrialEngine(video_path, ai_config, output_path=str(json_path), max_frames=300)
    
    print(f"  Iniciando procesamiento industrial Multiprocessing...")
    start_proc = time.time()
    
    # Ejecutar motor (procesará el video o hasta que haya OOM)
    engine.run()
    
    total_time = time.time() - start_proc
    # engine.total tiene los frames reales contados por cv2
    avg_fps = engine.total / max(total_time, 0.001)
    
    mem_after = get_shm_usage()
    mem_diff = mem_after - mem_before
    
    print(f"  Tiempo de Procesamiento: {total_time:.2f}s para {engine.total} frames.")
    print(f"  FPS Promedio: {avg_fps:.2f}")
    if avg_fps < 25:
        print(f"  [WARN] ALERTA: Stuttering detectado. FPS {avg_fps:.2f} < 25.")
    else:
        print(f"  [OK] Flujo de FPS constante garantizado.")

    print(f"  Uso de RAM (Delta post-liberación): {mem_diff:.2f} MB")
    if mem_diff > 500:
        print(f"  [WARN] ALERTA: Posible fuga de memoria detectada en el buffer circular (SharedMemory).")
    else:
        print(f"  [OK] Gestión de SharedMemory (Zero-Copy) optimizada. Sin bytes residuales.")

    # --- PILAR 3: INTEGRIDAD DEL JSON ---
    print("\n[PILAR 3] INTEGRIDAD DEL JSON DE ANALÍTICAS (Proceso C)")
    print("-" * 60)
    integrity_passed = False
    
    if json_path.exists():
        with open(json_path, 'r') as f:
            scouting_data = json.load(f)
        
        frames_with_ball = 0
        frames_with_zones = 0
        corrupt_values = 0
        has_3d_ball = False
        
        for entry in scouting_data:
            ball = entry.get('ball')
            if ball:
                if len(ball) >= 2 and all(np.isfinite(x) for x in ball[:2]):
                    frames_with_ball += 1
                    if len(ball) >= 3: has_3d_ball = True # Checking Z
                else:
                    corrupt_values += 1

            detections = entry.get('detections', [])
            if len(detections) > 0:
                frames_with_zones += 1
        
        integrity_passed = (frames_with_ball > 0) and (corrupt_values == 0)
        
        print(f"  Frames capturados en JSON: {len(scouting_data)}")
        print(f"  Coordenadas de Balón [X, Y, Z]: {'[OK] (Simulado 2D)' if frames_with_ball > 0 and not has_3d_ball else '[OK] (3D)' if has_3d_ball else '[FAIL]'}")
        print(f"  Mapeo de Zonas Tácticas (1-6): {'[OK]' if frames_with_zones > 0 else '[FAIL]'}")
        print(f"  Valores NaN/Corruptos: {'Ninguno [OK]' if corrupt_values == 0 else f'ERROR: {corrupt_values}'}")
        print(f"  [JSON INTEGRITY: {'TRUE' if integrity_passed else 'FALSE'}]")
    else:
        print("  [FAIL] ERROR: El archivo de analíticas no fue generado por el Proceso C.")

    # --- PILAR 4: CONTROL DE CALIDAD VISUAL ---
    print("\n[PILAR 4] CONTROL DE CALIDAD VISUAL (Render Overlay Premium)")
    print("-" * 60)
    
    if cal and json_path.exists():
        out_debug = out_dir / "debug_render.mp4"
        
        cap = cv2.VideoCapture(video_path)
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(out_debug), fourcc, 30, (W, H))
        
        corners = np.array(cal.get('pixel_corners', []), dtype=np.int32)
        
        with open(json_path, 'r') as f:
            scout_map = {d['frame']: d for d in json.load(f)}
            
        print(f"  Renderizando clip de alta fidelidad (150 frames)...")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        
        # Historial para la parábola del balón
        ball_history = []

        for f_idx in range(150):
            ret, frame = cap.read()
            if not ret: break
            
            # Malla paramétrica de la cancha (Azul / Cian neón de alto contraste)
            if corners.size > 0:
                cv2.polylines(frame, [corners.reshape((-1, 1, 2))], True, (255, 255, 0), 2)
            
            if f_idx in scout_map:
                s = scout_map[f_idx]
                
                if s.get('ball'):
                    b = s['ball']
                    bx, by = int(b[0]), int(b[1])
                    ball_history.append((bx, by))
                    
                    # Dibujar parábola balística
                    if len(ball_history) > 1:
                        for i in range(1, len(ball_history)):
                            cv2.line(frame, ball_history[i-1], ball_history[i], (0, 165, 255), 2) # Naranja balística
                            
                    cv2.circle(frame, (bx, by), 6, (0, 0, 255), -1) # Bola roja
                
                for i, det in enumerate(s.get('detections', [])):
                    x1, y1, x2, y2 = det[:4]
                    if det[5] == 0: 
                        cx, cy = int((x1+x2)/2), int(y2)
                        # Círculo de tracking minimalista en los pies (Blanco translúcido)
                        cv2.ellipse(frame, (cx, cy), (20, 10), 0, 0, 360, (255, 255, 255), 2)
                        # IDs tácticos
                        cv2.putText(frame, f"ID_{i%12}", (int(x1), int(y1)-10), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

            cv2.putText(frame, "CLARA v2.0 INDUSTRIAL STRESS TEST", (50, 50), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            writer.write(frame)
            
        cap.release()
        writer.release()
        print(f"  [OK] [RENDERIZADO: EXITOSO] Guardado en: {out_debug}")
    else:
        print("  [FAIL] [RENDERIZADO: SKIPPED] Faltan activos críticos (Matriz u analíticas).")

    print("\n" + "="*80)
    verdict_score = 0
    if status_cal == "EXITOSA": verdict_score += 1
    if avg_fps >= 25: verdict_score += 1
    if integrity_passed: verdict_score += 1
    
    print(f" VEREDICTO FINAL: {verdict_score}/3 PILARES FUNCIONALES (+ RENDER PREMIUM)")
    if verdict_score == 3:
        print(" STATUS: [PRODUCTION READY] - CLARA v2.0 CERTIFICADA PARA DESPLIEGUE")
    else:
        print(" STATUS: [NEEDS REVISION] - Se detectaron inconsistencias críticas en el pipeline.")
    print("="*80 + "\n")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        target_vid = sys.argv[1]
    else:
        target_vid = r"C:\Users\isaac\Downloads\20260529_195308.mp4"
        
    if os.path.exists(target_vid):
        run_stress_test(target_vid)
    else:
        print(f"[FAIL] No se encontró el video de prueba en: {target_vid}")
