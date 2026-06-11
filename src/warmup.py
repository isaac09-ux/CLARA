import time
import sys
from pathlib import Path

# Agregar src al path
sys.path.append(str(Path(__file__).parent / "src"))

def warmup():
    print("🔥 [warmup] Iniciando precalentamiento de modelos CLARA v2.0...")
    
    # 1. Iniciar Servicio de Modelos en Background (NVIDIA + SAM)
    print("📡 [warmup] Lanzando CLARA Model Service (Background Brain)...")
    try:
        import subprocess
        # Lanzar como proceso independiente para que siga vivo tras cerrar esta terminal
        # En Windows usamos DETACHED_PROCESS para que no se cierre con el padre
        # y creationflags=0x00000008 para que no cree ventana de consola
        subprocess.Popen([sys.executable, "src/clara_service.py"], 
                         creationflags=0x00000008 | 0x00000200, # DETACHED + CREATE_NO_WINDOW
                         close_fds=True)
        print("✓ [warmup] Servicio enviado a background. Se cargará en ~2 min.")
    except Exception as e:
        print(f"⚠ [warmup] No se pudo lanzar el servicio: {e}")

    # 2. Precarga de YOLO en proceso local
    try:
        from ultralytics import YOLO
        print("📦 [warmup] Verificando YOLOv8/11/26...")
        model = YOLO("yolo26m.pt")
        print("✓ [warmup] YOLO verificado.")
    except Exception as e:
        print(f"⚠ [warmup] Error verificando YOLO: {e}")

    print("🏁 [warmup] Sistema listo para ingesta masiva.")

if __name__ == "__main__":
    warmup()
