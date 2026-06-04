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
  CLARA_THREADS           nº de hilos de CPU para torch/ONNX (default: cores
                          FÍSICOS si se detectan —mejor con SMT de AMD Zen—, si
                          no, os.cpu_count()). --threads en clara.py lo pisa.

Forzar la GPU (no caer a CPU en silencio):
  prefer 'gpu' (y los explícitos cuda/mps/xpu/openvino/dml/...) EXIGEN GPU. Si
  ningún motor alcanza una, `require_acceleration` lanza NoAcceleratorError con
  qué instalar para el hardware detectado, en vez de correr todo en CPU sin que
  el usuario se entere. 'auto' y 'cpu' degradan a CPU a propósito y nunca fuerzan.
  Diagnóstico: `python src/device_utils.py [prefer]` (o `clara.py --device-check`).
"""
import os
import platform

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

# IDs de fabricante PCI (campo `vendor` de /sys/class/drm/cardN/device/vendor en
# Linux) -> fabricante. Sirve para detectar la GPU FÍSICA aunque su runtime de
# cómputo no esté instalado (el caso en que CLARA cae a CPU sin avisar).
_PCI_VENDOR_IDS = {
    "0x8086": "intel",    # Intel iGPU (UHD/Iris) y Arc
    "0x10de": "nvidia",   # NVIDIA
    "0x1002": "amd",      # AMD/ATI
    "0x1022": "amd",      # AMD (APU)
}

_VENDOR_GPU_NAME = {
    "intel": "Intel iGPU",
    "nvidia": "NVIDIA GPU",
    "amd": "AMD GPU",
    "apple": "Apple Silicon GPU",
}

# Prefers que SIGNIFICAN "quiero GPU": si se piden y ningún motor alcanza una
# GPU, es un error (no caer a CPU en silencio). 'auto' y 'cpu' NO fuerzan.
_FORCE_PREFERS = {"gpu", "cuda", "rocm", "mps", "xpu",
                  "openvino", "dml", "directml", "coreml"}


class NoAcceleratorError(RuntimeError):
    """Se forzó la GPU (p.ej. --device gpu) pero ningún motor logra usarla."""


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


def torch_directml_device(prefer=None):
    """Device de torch-directml (iGPU AMD/APU o cualquier GPU DX12 en Windows) o None.

    torch NO expone la iGPU de una APU AMD como cuda/mps/xpu; hay que pedir su
    device aparte vía torch-directml. Centraliza la lógica que vivía suelta en
    jersey_id.py para que la familia torch (p.ej. el ViT) pueda usar la iGPU en
    Windows. Devuelve un OBJETO device de torch (no un string), o None si no
    aplica. NO altera pick_torch_device/torch_accelerators (que devuelven
    strings y de los que dependen otros consumidores y los tests).

    Sólo intenta si `prefer` permite GPU (auto/gpu/dml/directml); con 'cpu' o un
    prefer de otro acelerador explícito, devuelve None.
    """
    prefer = normalize_prefer(prefer)
    if prefer not in ("auto", "gpu", "dml", "directml"):
        return None
    try:
        import torch_directml
        if torch_directml.is_available():
            return torch_directml.device()
    except Exception:
        pass
    return None


# ============================================================
#  Hilos de CPU (reparto fino del cómputo entre cores)
# ============================================================
def _physical_cpu_count():
    """Cores FÍSICOS si se pueden detectar, si no None.

    En CPUs AMD Zen con SMT (2 hilos lógicos por core), fijar los hilos de
    inferencia al nº de cores FÍSICOS suele rendir igual o mejor que usar los
    lógicos (menos contención de caché/ALU). psutil lo da cross-platform y es
    opcional: si no está, devolvemos None y el llamador cae a os.cpu_count().
    """
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        return int(n) if n and n > 0 else None
    except Exception:
        return None


def _resolve_thread_count(num_threads=None):
    """Resuelve el nº de hilos: arg explícito > $CLARA_THREADS > físicos > lógicos.

    Devuelve un int >= 1, o None si no se puede determinar (sin núcleos).
    """
    if num_threads is not None:
        try:
            n = int(num_threads)
            return n if n > 0 else None
        except (TypeError, ValueError):
            return None
    env = os.environ.get("CLARA_THREADS")
    if env:
        try:
            n = int(env)
            if n > 0:
                return n
        except ValueError:
            pass
    return _physical_cpu_count() or os.cpu_count() or 1


def configure_cpu_threads(num_threads=None, prefer=None):
    """Fija los hilos de CPU de torch (y OpenCV) UNA vez para todo el proceso.

    `torch.set_num_threads` es GLOBAL al proceso, así que una sola llamada antes
    de cargar el primer modelo cubre toda la familia torch que corra en CPU
    (YOLO de personas en DirectML, ViT, GLM-OCR, PARSeq). NO cambia ningún
    resultado numérico —sólo reparte los mismos cómputos entre más/menos cores—,
    por eso es metric-safe. Best-effort: nunca lanza.

    Precedencia del conteo: arg explícito > $CLARA_THREADS > cores físicos >
    os.cpu_count(). `prefer` se acepta por simetría con el resto de la API (y por
    si en el futuro se quiere no-op en GPU pura); hoy siempre configura, porque
    aun con acelerador la CPU corre el resto del pipeline.

    Devuelve el nº de hilos fijado, o None si no se pudo (torch ausente, etc.).
    """
    n = _resolve_thread_count(num_threads)
    if not n:
        return None
    torch = _torch()
    if torch is None:
        return None
    try:
        torch.set_num_threads(int(n))
    except Exception:
        return None
    # OpenCV comparte tiempo de CPU con la inferencia (decode/resize/cvtColor).
    # Alinear su pool evita sobre-suscripción de hilos. Best-effort.
    try:
        import cv2
        cv2.setNumThreads(int(n))
    except Exception:
        pass
    return int(n)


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


def make_ort_session_options(num_threads=None, prefer=None):
    """SessionOptions por defecto para CLARA: optimización de grafo + hilos.

    - graph_optimization_level = ORT_ENABLE_ALL: fusión de operadores, constant
      folding y eliminación de nodos redundantes. Son transformaciones
      ALGEBRAICAMENTE EQUIVALENTES → la salida del modelo es idéntica, sólo se
      evalúa más rápido. Metric-safe.
    - intra_op_num_threads: cuántos hilos usa cada operador. Sólo afecta la parte
      del grafo que corre en CPU (CPUExecutionProvider), no la que va a la iGPU,
      y no cambia el resultado. En reparto iGPU+CPU (p.ej. VballNet en DirectML)
      acelera los ops que caen a CPU.

    Devuelve un ort.SessionOptions, o None si onnxruntime no está. Best-effort.
    `prefer` se acepta por simetría de API (hoy no cambia las opciones).
    """
    ort = _ort()
    if ort is None:
        return None
    try:
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        n = _resolve_thread_count(num_threads)
        if n:
            so.intra_op_num_threads = int(n)
        return so
    except Exception:
        return None


def make_ort_session(model_path, prefer=None, sess_options=None, num_threads=None):
    """Crea un InferenceSession repartido iGPU+CPU, con fallback a CPU.

    Si el EP de la iGPU está listado pero falla al inicializar (driver/dll que
    falta, modelo no soportado), reintenta en CPU en vez de reventar.

    Si el caller no pasa `sess_options`, se construye el default de CLARA
    (make_ort_session_options): optimización de grafo ORT_ENABLE_ALL + hilos
    intra-op. Esto acelera VballNet sin que el caller tenga que saberlo, y es
    metric-safe (no cambia la salida del modelo).
    """
    ort = _ort()
    if ort is None:
        raise ImportError("onnxruntime no instalado. pip install onnxruntime")
    if sess_options is None:
        sess_options = make_ort_session_options(num_threads=num_threads,
                                                prefer=prefer)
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
#  Detección de GPU física y "forzar GPU"
# ============================================================
def detect_gpus():
    """GPUs FÍSICAS presentes, SIN depender de torch/onnxruntime.

    Mira el sistema directamente (sysfs en Linux, plataforma en macOS) para saber
    si HAY una iGPU/GPU aunque su runtime de cómputo no esté instalado — justo el
    caso en que CLARA cae a CPU sin que el usuario sepa por qué. Así el banner
    puede decir "tienes una iGPU Intel, instala onnxruntime-openvino" en vez de
    un mudo "todo en CPU". Best-effort y NUNCA lanza: si no puede mirar, [].

    Devuelve lista de dicts {"vendor","name","kind"}, un elemento por fabricante
    (vendor en intel|nvidia|amd|apple; kind en igpu|dgpu|gpu).
    """
    sysname = platform.system()
    found = {}   # vendor -> dict (dedup por fabricante)
    try:
        if sysname == "Darwin":
            if platform.machine().lower() in ("arm64", "aarch64"):
                found["apple"] = {"vendor": "apple",
                                  "name": _VENDOR_GPU_NAME["apple"],
                                  "kind": "igpu"}
        elif sysname == "Linux":
            import glob
            for vpath in sorted(glob.glob("/sys/class/drm/card*/device/vendor")):
                try:
                    with open(vpath) as fh:
                        vid = fh.read().strip().lower()
                except OSError:
                    continue
                vendor = _PCI_VENDOR_IDS.get(vid)
                if vendor and vendor not in found:
                    kind = {"nvidia": "dgpu", "intel": "igpu"}.get(vendor, "gpu")
                    found[vendor] = {"vendor": vendor,
                                     "name": _VENDOR_GPU_NAME[vendor],
                                     "kind": kind}
        # Windows: sin sysfs portable; nos apoyamos en los EPs/torch del runtime.
    except Exception:
        pass
    return list(found.values())


def install_hint(vendor):
    """(etiqueta, comando_pip) para HABILITAR la GPU de `vendor`. cmd='' si nada.

    OS-aware donde importa: AMD usa DirectML en Windows y ROCm en Linux.
    """
    sysname = platform.system()
    if vendor == "intel":
        return ("Intel iGPU",
                "pip install onnxruntime-openvino"
                "   (+ YOLO/ViT: pip install intel-extension-for-pytorch)")
    if vendor == "nvidia":
        return ("NVIDIA", "pip install onnxruntime-gpu   (+ torch con CUDA)")
    if vendor == "amd":
        if sysname == "Windows":
            return ("AMD (Windows/DirectML)",
                    "pip install onnxruntime-directml"
                    "   (+ pip install torch-directml)")
        return ("AMD (Linux/ROCm)",
                "pip install onnxruntime-rocm"
                "   (+ torch ROCm: https://pytorch.org)")
    if vendor == "apple":
        return ("Apple Silicon", "")   # mps/CoreML vienen out-of-the-box
    return (vendor, "")


def is_force(prefer=None):
    """True si el prefer EXIGE GPU (no debe caer a CPU en silencio).

    'gpu' y los explícitos (cuda/mps/xpu/openvino/dml/...) fuerzan; 'auto' y
    'cpu' no (degradan a CPU a propósito).
    """
    return normalize_prefer(prefer) in _FORCE_PREFERS


def acceleration_plan(prefer=None):
    """Resumen estructurado: a qué dispositivo va cada motor y si alcanza GPU.

    Única fuente de verdad para el banner (describe), el chequeo de forzar
    (require_acceleration) y el doctor (run_doctor). Combina las tres rutas
    (PyTorch, ONNX, rtmlib) con la detección de GPU física.
    """
    prefer = normalize_prefer(prefer)
    tdev = pick_torch_device(prefer)
    providers, _ = onnx_providers(prefer)
    rdev, rbackend = rtmlib_device_backend(prefer)

    torch_on_gpu = tdev != "cpu"
    onnx_on_gpu = any(p != _CPU_EP for p in providers)
    rtmlib_on_gpu = rdev in ("cuda", "mps") or rbackend == "openvino"
    any_gpu = torch_on_gpu or onnx_on_gpu or rtmlib_on_gpu

    gpus = detect_gpus()
    return {
        "prefer": prefer,
        "force": is_force(prefer),
        "torch_device": tdev,
        "torch_on_gpu": torch_on_gpu,
        "torch_installed": _torch() is not None,
        "onnx_providers": providers,
        "onnx_on_gpu": onnx_on_gpu,
        "onnx_installed": _ort() is not None,
        "rtmlib_device": rdev,
        "rtmlib_backend": rbackend,
        "rtmlib_on_gpu": rtmlib_on_gpu,
        "any_gpu": any_gpu,
        "physical_gpus": gpus,
        "missing_runtime": bool(gpus) and not any_gpu,
    }


def _gpu_hint_lines(plan):
    """Líneas con la GPU física detectada y el pip que la habilita."""
    gpus = plan["physical_gpus"]
    if not gpus:
        return ["  No se detectó GPU física (¿VM/contenedor/headless?)."]
    out = []
    for g in gpus:
        _, cmd = install_hint(g["vendor"])
        if cmd:
            out.append(f"  • {g['name']} detectada → {cmd}")
        else:
            out.append(f"  • {g['name']} detectada → ya soportada sin extra")
    return out


def require_acceleration(prefer=None):
    """Garantiza el reparto iGPU+CPU cuando se FUERZA la GPU.

    Si `prefer` exige GPU (gpu/cuda/openvino/dml/...) y NINGÚN motor alcanza una,
    lanza NoAcceleratorError con qué instalar para el hardware detectado, en vez
    de dejar que todo corra en CPU en silencio. Para 'auto'/'cpu' no hace nada.
    Devuelve el plan si todo bien (útil para encadenar).
    """
    plan = acceleration_plan(prefer)
    if not plan["force"] or plan["any_gpu"]:
        return plan
    lines = [
        f"✖ Pediste --device {plan['prefer']} (forzar GPU) pero NINGÚN motor "
        "encontró una GPU utilizable: todo correría en CPU.",
    ]
    lines += _gpu_hint_lines(plan)
    lines += [
        "Soluciones:",
        "  • Instala el runtime de tu hardware (arriba) y reintenta.",
        "  • O usa --device auto: reparte lo que se pueda y cae a CPU sin error.",
        "  • O usa --no-gpu / --device cpu para correr en CPU a propósito.",
    ]
    raise NoAcceleratorError("\n".join(lines))


# ============================================================
#  Reporte legible (para el banner de arranque)
# ============================================================
def describe(prefer=None):
    """Texto multilínea de qué se eligió para cada motor. Para logging."""
    plan = acceleration_plan(prefer)
    torch_note = "" if plan["torch_installed"] else "   [torch no instalado]"
    ort_note = "" if plan["onnx_installed"] else "   [onnxruntime no instalado]"
    forced = "  (FORZADO: error si no hay GPU)" if plan["force"] else ""
    lines = [
        f"Dispositivo (prefer={plan['prefer']}):{forced}",
        f"  PyTorch (YOLO/ViT/SAM): {plan['torch_device']}{torch_note}",
        f"  ONNX (VballNet):        {' + '.join(plan['onnx_providers'])}{ort_note}",
        f"  RTMPose:                device={plan['rtmlib_device']}, "
        f"backend={plan['rtmlib_backend']}",
    ]
    if not plan["any_gpu"]:
        if plan["physical_gpus"]:
            lines.append("  ⚠ Hay GPU pero su runtime NO está instalado — todo "
                         "en CPU. Instala:")
            lines += _gpu_hint_lines(plan)
        else:
            lines.append("  ⚠ Sin GPU integrada detectada — todo en CPU. "
                         "Instala el extra de aceleración para tu hardware "
                         "(ver requirements.txt).")
    return "\n".join(lines)


def run_doctor(prefer=None):
    """Imprime el reporte de dispositivo y confirma el reparto. Para CLI.

    `clara.py --device-check` y `python src/device_utils.py [prefer]` lo usan.
    Devuelve un código de salida (0 = informativo, siempre).
    """
    plan = acceleration_plan(prefer)
    print(describe(prefer))
    if plan["any_gpu"]:
        print("✓ Reparto GPU+CPU ACTIVO: la inferencia usa la GPU; la CPU corre "
              "el resto del pipeline y los ops que la GPU no soporta.")
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(run_doctor(sys.argv[1] if len(sys.argv) > 1 else None))
