"""
Selección de dispositivo vendor-agnóstica para CLARA.

Objetivo: REPARTIR el trabajo entre la GPU integrada (la que sea: Apple MPS,
Intel iGPU vía OpenVINO/XPU, AMD/Windows vía DirectML, o NVIDIA CUDA) y la CPU,
sin que el usuario tenga que saber qué hardware tiene. "Auto" detecta en runtime
lo que haya instalado y cae a CPU si no hay nada — nunca rompe un install pelado.

Dos familias de modelos en CLARA, dos rutas:

  • PyTorch (YOLO26 personas/balón, ViT, SAM3):
        device = pick_torch_device(prefer)   →  'cuda' | 'mps' | 'xpu' | 'cpu'
    La GPU integrada corre la red; el resto del pipeline (asociación de tracks,
    homografía, analítica de zonas, encoding) corre en CPU. Reparto a nivel
    pipeline: GPU = inferencia, CPU = lógica.

  • ONNX Runtime (VballNet, RTMPose con backend onnxruntime):
        providers, opts = onnx_providers(prefer)
    Devuelve una lista de execution providers con el de la iGPU PRIMERO y
    CPUExecutionProvider SIEMPRE al final. ORT asigna cada nodo del grafo al
    primer provider que lo soporta y manda el resto a CPU → el modelo se
    reparte de verdad entre iGPU y CPU. Para Intel (OpenVINO EP) además se pide
    device_type HETERO:GPU,CPU, que divide los subgrafos entre iGPU y CPU.

Overrides por entorno:
  CLARA_DEVICE            fija el prefer global (auto|cpu|gpu|cuda|mps|xpu|openvino|dml)
  CLARA_OPENVINO_DEVICE   device_type del OpenVINO EP (default HETERO:GPU,CPU;
                          también GPU, CPU, AUTO:GPU,CPU, MULTI:GPU,CPU)
"""
import os

# EPs de ONNX Runtime que tocan una GPU (integrada o discreta), en orden de
# preferencia. CPUExecutionProvider se añade SIEMPRE aparte, al final.
_GPU_EP_PRIORITY = [
    "CUDAExecutionProvider",      # NVIDIA (discreta + Jetson integrada)
    "ROCMExecutionProvider",      # AMD (Linux)
    "OpenVINOExecutionProvider",  # Intel iGPU (UHD/Iris) + CPU
    "DmlExecutionProvider",       # DirectML: cualquier GPU DX12 en Windows (Intel/AMD iGPU)
    "CoreMLExecutionProvider",    # Apple Silicon (GPU/ANE)
]

# prefer explícito -> EP de ONNX Runtime
_PREFER_TO_EP = {
    "cuda": "CUDAExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "dml": "DmlExecutionProvider",
    "directml": "DmlExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
}

_CPU_EP = "CPUExecutionProvider"


def _torch():
    """Importa torch o None si no está instalado."""
    try:
        import torch
        return torch
    except Exception:
        return None


def _ort():
    """Importa onnxruntime o None si no está instalado."""
    try:
        import onnxruntime as ort
        return ort
    except Exception:
        return None


def normalize_prefer(prefer=None):
    """Normaliza el prefer: arg explícito > $CLARA_DEVICE > 'auto'."""
    if prefer is None:
        prefer = os.environ.get("CLARA_DEVICE", "auto")
    prefer = str(prefer).strip().lower()
    # 'gpu' es alias de 'auto' pero sin caer a CPU salvo que no haya nada.
    return prefer or "auto"


# ============================================================
#  PyTorch (YOLO26, ViT, SAM3)
# ============================================================
def torch_accelerators():
    """Aceleradores PyTorch disponibles, en orden de preferencia.

    Incluye GPUs integradas: 'mps' (Apple Silicon) y 'xpu' (Intel iGPU/dGPU vía
    intel-extension-for-pytorch). 'cuda' cubre NVIDIA (discreta o integrada).
    """
    torch = _torch()
    if torch is None:
        return []
    avail = []
    try:
        if torch.cuda.is_available():
            avail.append("cuda")
    except Exception:
        pass
    try:
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            avail.append("mps")
    except Exception:
        pass
    try:
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            avail.append("xpu")
    except Exception:
        pass
    return avail


def pick_torch_device(prefer=None):
    """Device string de PyTorch: 'cuda' | 'mps' | 'xpu' | 'cpu'.

    auto/gpu -> primer acelerador disponible (iGPU incluida), si no 'cpu'.
    Un prefer explícito (cuda/mps/xpu) se respeta si existe; si no, cae a 'cpu'.
    """
    prefer = normalize_prefer(prefer)
    if prefer == "cpu":
        return "cpu"
    accel = torch_accelerators()
    if prefer in ("cuda", "mps", "xpu"):
        return prefer if prefer in accel else "cpu"
    # Prefer de ONNX (openvino/dml/...) o auto/gpu: usa el mejor torch que haya.
    return accel[0] if accel else "cpu"


# ============================================================
#  ONNX Runtime (VballNet, RTMPose)
# ============================================================
def onnx_providers(prefer=None):
    """(providers, provider_options) para ort.InferenceSession.

    El EP de la GPU (integrada o no) va primero y CPUExecutionProvider SIEMPRE
    al final, de modo que ORT reparta los nodos del grafo entre iGPU y CPU.
    provider_options es una lista alineada con providers, o None si todas vacías.
    """
    prefer = normalize_prefer(prefer)
    ort = _ort()
    if ort is None or prefer == "cpu":
        return ([_CPU_EP], None)

    available = set(ort.get_available_providers())

    if prefer in _PREFER_TO_EP and _PREFER_TO_EP[prefer] in available:
        order = [_PREFER_TO_EP[prefer]]
    else:  # auto / gpu / prefer no disponible -> el mejor EP de GPU que haya
        order = [ep for ep in _GPU_EP_PRIORITY if ep in available]

    providers, options = [], []
    for ep in order:
        providers.append(ep)
        if ep == "OpenVINOExecutionProvider":
            # HETERO:GPU,CPU divide los subgrafos entre la iGPU Intel y la CPU.
            dev = os.environ.get("CLARA_OPENVINO_DEVICE", "HETERO:GPU,CPU")
            options.append({"device_type": dev})
        else:
            options.append({})

    # CPU como red de seguridad: corre los ops que la iGPU no soporta.
    providers.append(_CPU_EP)
    options.append({})

    if not any(options):
        options = None
    return (providers, options)


def make_ort_session(model_path, prefer=None, sess_options=None):
    """Crea un InferenceSession repartido iGPU+CPU, con fallback a CPU.

    Si el EP de la iGPU está listado pero falla al inicializar (driver/dll que
    falta, modelo no soportado), reintenta en CPU en vez de reventar.
    """
    ort = _ort()
    if ort is None:
        raise ImportError("onnxruntime no instalado. pip install onnxruntime")
    providers, options = onnx_providers(prefer)
    try:
        return ort.InferenceSession(
            str(model_path), sess_options=sess_options,
            providers=providers, provider_options=options)
    except Exception as e:
        if providers == [_CPU_EP]:
            raise
        print(f"⚠ ONNX: EP acelerado falló ({e}); cayendo a CPU.")
        return ort.InferenceSession(
            str(model_path), sess_options=sess_options,
            providers=[_CPU_EP])


def rtmlib_device_backend(prefer=None):
    """(device, backend) para rtmlib.RTMPose.

    rtmlib soporta backend 'onnxruntime' | 'openvino' | 'opencv' y device
    'cpu' | 'cuda' | 'mps'. Mapea la iGPU al backend que la sabe usar:
    Intel -> openvino, Apple -> onnxruntime+mps, NVIDIA -> onnxruntime+cuda.
    """
    prefer = normalize_prefer(prefer)
    if prefer == "cpu":
        return ("cpu", "onnxruntime")
    accel = torch_accelerators()
    ort = _ort()
    eps = set(ort.get_available_providers()) if ort is not None else set()

    if prefer == "openvino" or (prefer in ("auto", "gpu") and
                                "OpenVINOExecutionProvider" in eps and
                                "cuda" not in accel and "mps" not in accel):
        return ("cpu", "openvino")  # OpenVINO elige iGPU+CPU internamente
    if "cuda" in accel or "CUDAExecutionProvider" in eps:
        return ("cuda", "onnxruntime")
    if "mps" in accel:
        return ("mps", "onnxruntime")
    if "OpenVINOExecutionProvider" in eps:
        return ("cpu", "openvino")
    return ("cpu", "onnxruntime")


# ============================================================
#  Reporte legible (para el banner de arranque)
# ============================================================
def describe(prefer=None):
    """Texto multilínea de qué se eligió para cada motor. Para logging."""
    prefer = normalize_prefer(prefer)
    tdev = pick_torch_device(prefer)
    providers, _ = onnx_providers(prefer)
    rdev, rbackend = rtmlib_device_backend(prefer)
    torch = _torch()
    ort = _ort()
    lines = [
        f"Dispositivo (prefer={prefer}):",
        f"  PyTorch (YOLO/ViT/SAM): {tdev}"
        + ("" if torch is not None else "   [torch no instalado]"),
        f"  ONNX (VballNet):        {' + '.join(providers)}"
        + ("" if ort is not None else "   [onnxruntime no instalado]"),
        f"  RTMPose:                device={rdev}, backend={rbackend}",
    ]
    if tdev == "cpu" and providers == [_CPU_EP]:
        lines.append("  ⚠ Sin GPU integrada detectada — todo en CPU. "
                     "Instala el extra de aceleración para tu hardware "
                     "(ver requirements.txt).")
    return "\n".join(lines)
