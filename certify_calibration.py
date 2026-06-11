import sys
from pathlib import Path
import json
import cv2

sys.path.append(str(Path("src").absolute()))
from court_detector import auto_calibrate_consensus

video_path = r"C:\Users\isaac\Downloads\20260529_195308.mp4"
print(f"🎬 Iniciando calibración de video definitivo: {video_path}")

# Ejecutar calibración y generar QC image
cal = auto_calibrate_consensus(video_path, verbose=True)

if cal:
    print("\n✅ CALIBRACIÓN COMPLETADA")
    print(json.dumps(cal, indent=2))
    print(f"\n📸 Verifica el frame calibrado en: out/cal_check.jpg")
else:
    print("\n❌ FALLO EN LA CALIBRACIÓN")
