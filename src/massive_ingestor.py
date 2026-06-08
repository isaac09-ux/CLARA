import subprocess
import os
import json
import gc
import time
from pathlib import Path
import cv2

# Importar el motor industrial de CLARA v2.0
try:
    from industrial_engine import IndustrialEngine
except ImportError:
    from src.industrial_engine import IndustrialEngine

def split_massive_video(video_path, chunk_duration=120):
    """
    Troza el video original en segmentos de duracion fija sin recodificar.
    Usa el modo 'segment' de FFmpeg para máxima velocidad (copy codec).
    """
    video_path = Path(video_path)
    temp_dir = Path("data/temp_chunks")
    temp_dir.mkdir(parents=True, exist_ok=True)
    
    # Limpieza de restos de ejecuciones fallidas previas
    for f in temp_dir.glob("chunk_*.mp4"):
        try:
            f.unlink()
        except Exception:
            pass
            
    output_pattern = str(temp_dir / "chunk_%03d.mp4")
    
    # 1. PRE-CALIBRACIÓN MAESTRA (Evita recargas de modelos pesados en cada chunk)
    print(f"🧬 [massive-ingestor] Calibrando video original para evitar redundancia...")
    master_cal_path = None
    try:
        # Importación tardía para no penalizar si no se usa
        from court_detector import auto_calibrate_consensus
        master_cal = auto_calibrate_consensus(str(video_path), verbose=True)
        if master_cal:
            master_cal_path = temp_dir / "master_calibration.json"
            with open(master_cal_path, "w") as f:
                json.dump(master_cal, f, indent=2)
            print(f"✓ [massive-ingestor] Calibración maestra fijada.")
        else:
            print("⚠ [massive-ingestor] No se pudo obtener calibración automática. Se usará fallback por chunk.")
    except Exception as e:
        print(f"⚠ [massive-ingestor] Error en pre-calibración: {e}")

    # Comando FFmpeg optimizado para splitting ultra-rápido
    command = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-f", "segment",
        "-segment_time", str(chunk_duration),
        "-c", "copy",               # No recodificar, solo copiar streams
        "-reset_timestamps", "1",   # Cada chunk empieza en 0s para el Ingestor
        output_pattern
    ]
    
    print(f"🎬 [massive-ingestor] Iniciando split de: {video_path.name}")
    process = subprocess.run(command, capture_output=True, text=True)
    
    if process.returncode != 0:
        print(f"❌ [massive-ingestor] FFmpeg falló: {process.stderr}")
        return [], None
    
    chunks = sorted(list(temp_dir.glob("chunk_*.mp4")))
    print(f"✓ [massive-ingestor] Se generaron {len(chunks)} segmentos de ~{chunk_duration}s.")
    return chunks, master_cal_path

def merge_json_reports(report_paths, output_master, chunk_duration):
    """
    Fusiona todos los reportes parciales en un solo archivo maestro,
    ajustando los timestamps y el conteo de frames de forma global.
    """
    master_analytics = []
    
    # Intentar detectar el FPS real del video para un ajuste preciso de frames
    fps = 30.0
    if report_paths:
        first_chunk = Path("data/temp_chunks/chunk_000.mp4")
        if first_chunk.exists():
            cap = cv2.VideoCapture(str(first_chunk))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()

    for i, r_path in enumerate(report_paths):
        if not r_path.exists():
            print(f"⚠ [merger] Reporte no encontrado: {r_path.name}")
            continue
            
        with open(r_path, 'r') as f:
            try:
                chunk_data = json.load(f)
            except Exception as e:
                print(f"⚠ [merger] Error leyendo JSON {r_path.name}: {e}")
                continue
        
        # El offset temporal se basa en el índice del chunk y la duración configurada
        time_offset = i * chunk_duration
        frame_offset = int(time_offset * fps)
        
        for entry in chunk_data:
            # Ajustar metadatos para la línea de tiempo maestra
            entry['global_frame'] = entry.get('frame', 0) + frame_offset
            entry['video_ts_s'] = round((entry.get('frame', 0) / fps) + time_offset, 3)
            master_analytics.append(entry)
            
    with open(output_master, 'w') as f:
        json.dump(master_analytics, f, indent=2)
    
    print(f"✓ [merger] Reporte MAESTRO generado: {output_master} ({len(master_analytics)} eventos)")

def process_match_batch(video_path, ai_config, chunk_duration=120, judge_config=None):
    """
    Bucle principal de orquestación. Procesa el video por lotes para evitar OOM.
    """
    out_dir = Path("out")
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # 1. Troceado y Calibración Maestra
    chunks, master_cal_path = split_massive_video(video_path, chunk_duration)
    if not chunks:
        print("❌ [orchestrator] Abortando: No se pudieron generar chunks.")
        return
        
    report_paths = []
    
    # 2. Procesamiento secuencial con limpieza profunda
    for i, chunk in enumerate(chunks):
        chunk_report = out_dir / f"chunk_{i:03d}_analytics.json"
        print(f"\n🚀 [orchestrator] Procesando lote {i+1}/{len(chunks)}: {chunk.name}")
        
        try:
            # Si tenemos calibración maestra, la inyectamos en la config para que el motor no recalibre
            if master_cal_path and master_cal_path.exists():
                ai_config['fixed_calibration'] = str(master_cal_path)

            # Inicializar el motor industrial (Multiprocessing) para este clip
            # Habilitamos 'persistent=True' para no recargar YOLO/VballNet en cada chunk
            engine = IndustrialEngine(
                video_path=str(chunk),
                ai_config=ai_config,
                judge_config=judge_config,
                output_path=str(chunk_report),
                persistent=True
            )
            
            # Ejecución del pipeline completo
            engine.run()
            
            if chunk_report.exists():
                report_paths.append(chunk_report)
            
        except Exception as e:
            print(f"❌ [orchestrator] Error crítico en lote {i}: {e}")
            # Registrar fallo y continuar con el siguiente lote
            with open("error.log", "a", encoding="utf-8") as log:
                log.write(f"{time.ctime()}: Error en {chunk.name}: {str(e)}\n")
        finally:
            # LIMPIEZA PROFUNDA de memoria compartida (el cerebro IA sigue vivo)
            gc.collect()
            time.sleep(1)
            
    # Cerrar el cerebro IA persistente al finalizar todo el partido
    IndustrialEngine.shutdown_persistent_brain()

    # 3. Fusión final
    master_report = out_dir / "master_match_analytics.json"
    merge_json_reports(report_paths, master_report, chunk_duration)
    
    print(f"\n🏁 [orchestrator] Análisis de partido masivo completado exitosamente.")

if __name__ == "__main__":
    # Configuración de prueba (ajustar según el entorno)
    video_input = "data/massive_match_raw.mp4" 
    ai_settings = {
        'person_model': 'yolo26m.pt',
        'vballnet_model': 'data/court_weights/vballnet.onnx',
        'yolo_stride': 3,
        'stride': 1
    }
    
    if os.path.exists(video_input):
        process_match_batch(video_input, ai_settings)
    else:
        print(f"ℹ [massive-ingestor] Para ejecutar: coloca un video en {video_input}")
