"""
device_utils.py — Industrial Hardware Orchestration for CLARA v2.0
==================================================================
Optimized for EXCLUSIVE CPU + iGPU (DirectML/OpenVINO) performance.
"""

import os
import sys
import psutil
import platform
import numpy as np
import onnxruntime as ort
import torch

class NoAcceleratorError(Exception):
    """Lanzada cuando se requiere aceleración pero no hay hardware compatible."""
    pass

def setup_runtime_env():
    """Configura el entorno de ejecución para máxima eficiencia en hardware limitado."""
    # Optimización de hilos para CPUs modernas (evitar SMT latency)
    physical_cores = psutil.cpu_count(logical=False) or 4
    os.environ["OMP_NUM_THREADS"] = str(physical_cores)
    os.environ["MKL_NUM_THREADS"] = str(physical_cores)
    
    # Aceleración de grafos en ONNX Runtime
    os.environ["ORT_TENSORRT_FP16_ENABLE"] = "1"
    
    if sys.platform == "win32":
        # Asegurar que DirectML sea visible
        os.environ["DIRECTML_DEBUG"] = "0"

def get_inference_session(model_path, provider="cpu", prefer=None):
    """
    Crea una sesión de inferencia ONNX blindada para hardware industrial.
    
    Args:
        model_path: Ruta al archivo .onnx
        provider: "igpu" (DirectML) o "cpu" (Optimized CPU)
        prefer: Alias para compatibilidad legacy.
    """
    if prefer and provider == "cpu": # Mapeo legacy
        provider = "igpu" if prefer in ("gpu", "cuda", "dml", "directml") else "cpu"

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    
    physical_cores = psutil.cpu_count(logical=False) or 4
    opts.intra_op_num_threads = physical_cores
    opts.inter_op_num_threads = physical_cores

    providers = []
    if provider == "igpu":
        if 'DmlExecutionProvider' in ort.get_available_providers():
            providers.append(('DmlExecutionProvider', {'device_id': 0}))
        elif 'OpenVINOExecutionProvider' in ort.get_available_providers():
            providers.append('OpenVINOExecutionProvider')
    
    providers.append('CPUExecutionProvider')
    
    try:
        return ort.InferenceSession(model_path, sess_options=opts, providers=providers)
    except Exception as e:
        print(f"⚠ [hw-opt] No se pudo cargar sesión {provider}: {e}. Degradando a CPU standard.")
        return ort.InferenceSession(model_path, sess_options=opts, providers=['CPUExecutionProvider'])

def make_ort_session(model_path, prefer=None):
    """Alias de compatibilidad legacy para CLARA v0.8.
    Auto-detecta DirectML/iGPU cuando no hay preferencia explicita."""
    if prefer is None and 'DmlExecutionProvider' in ort.get_available_providers():
        prefer = 'dml'
    return get_inference_session(model_path, prefer=prefer)

def pick_torch_device():
    """Selección inteligente de dispositivo para PyTorch."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    # En Windows, DirectML es preferible para iGPU, pero Torch nativo no lo soporta sin torch-directml
    # Por defecto en Edge AI CLARA v2.0 usamos CPU para Torch (YOLO) y ORT para iGPU.
    return torch.device("cpu")

def enable_utf8_stdout():
    if sys.stdout.encoding != 'utf-8':
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

def rtmlib_device_backend():
    """Configuración optimizada para RTMPose."""
    if torch.cuda.is_available():
        return "cuda", "onnxruntime"
    # RTMLib rinde excelente en CPU con el backend de onnxruntime
    return "cpu", "onnxruntime"
