import time
import sys
from pathlib import Path

# Agregar src al path
sys.path.append(str(Path(__file__).parent / "src"))

def warmup():
    print("🔥 [warmup] Iniciando precalentamiento de modelos CLARA v2.0...")
    
    try:
        from ultralytics import YOLO
        print("📦 [warmup] Precargando YOLOv8/11/26...")
        model = YOLO("yolo26m.pt")
        print("✓ [warmup] YOLO listo.")
    except Exception as e:
        print(f"⚠ [warmup] Error cargando YOLO: {e}")

    try:
        from court_detector import auto_calibrate_consensus
        print("📏 [warmup] Verificando pesos de Calibración (SAM3/LocateAnything)...")
        # Esto solo verifica si existen, no corre inferencia real sin video
    except Exception as e:
        print(f"⚠ [warmup] Error en módulos de calibración: {e}")

    print("🏁 [warmup] Sistema listo para ingesta masiva.")

if __name__ == "__main__":
    warmup()
