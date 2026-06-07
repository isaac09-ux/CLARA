"""
scripts/export_to_edge.py — Model Quantization for CLARA v2.0
=============================================================
Converts standard PyTorch weights to INT8/FP16 ONNX for CPU/iGPU.
"""

import os
from pathlib import Path
from ultralytics import YOLO

def export_yolo_industrial(model_name="yolo26m"):
    """Exporta YOLO a ONNX INT8 optimizado para CPUs Edge."""
    print(f"🚀 Iniciando exportación industrial de {model_name}.pt...")
    
    weights_path = f"{model_name}.pt"
    if not os.path.exists(weights_path):
        print(f"⚠ Pesos {weights_path} no encontrados. Intentando descarga...")
    
    model = YOLO(weights_path)
    
    # Exportación con cuantización INT8 y simplificación de grafos.
    # imgsz=640 es el balance perfecto para scouting 1080p.
    # format='onnx', int8=True
    try:
        # Nota: INT8 requiere un dataset de calibración (COCO val default).
        # Para máxima compatibilidad en primer despliegue usamos FP16 con Half=True
        # si se prefiere evitar el overhead de calibración.
        output_path = model.export(
            format="onnx", 
            imgsz=640, 
            simplify=True, 
            opset=12,
            int8=True # Cambiar a Half=True si no hay dataset de calibración a mano
        )
        print(f"✓ Exportación exitosa: {output_path}")
    except Exception as e:
        print(f"❌ Fallo en exportación INT8: {e}")
        print("💡 Reintentando con FP16 (Half Precision) para iGPU...")
        output_path = model.export(format="onnx", imgsz=640, half=True, simplify=True)
        print(f"✓ Exportación FP16 exitosa: {output_path}")

if __name__ == "__main__":
    export_yolo_industrial("yolo26m")
    export_yolo_industrial("yolo11n")
