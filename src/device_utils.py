"""
Selección de dispositivo vendor-agnóstica para CLARA.

Objetivo: REPARTIR el trabajo entre la GPU integrada (la que sea: Apple MPS,
Intel iGPU vía OpenVINO/XPU, AMD/Windows vía DirectML, o NVIDIA CUDA) y la CPU,
sin que el usuario tenga que saber qué hardware tiene NI pueda elegir: el reparto
iGPU+CPU es la ÚNICA política. Se detecta el acelerador en runtime; si no hay
ninguno utilizable, CLARA NO corre en solo-CPU a escondidas — exige el runtime.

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

POLÍTICA FIJA — sin elección de dispositivo:
  CLARA SIEMPRE reparte entre la GPU integrada y la CPU. No hay forma de elegir:
  `normalize_prefer` ignora cualquier argumento y cualquier variable de entorno
  (CLARA_DEVICE / CLARA_OPENVINO_DEVICE) y devuelve siempre el modo de reparto
  forzado. La GPU integrada corre la inferencia y la CPU el resto + los ops que
  la iGPU no soporte. El OpenVINO EP pide siempre HETERO:GPU,CPU.

  Como el reparto es OBLIGATORIO (no opcional), si NINGÚN motor alcanza una GPU
  `require_acceleration` lanza NoAcceleratorError con qué instalar para tu
  hardware, en vez de correr todo en CPU a escondidas. Diagnóstico sin procesar
  video: `python src/device_utils.py` (o `clara.py --device-check`).
"""
import os
import platform
import sys


def enable_utf8_stdout():
    """Fuerza utf-8 en stdout/stderr (best-effort, nunca lanza).

    En consolas Windows cp1252 los caracteres ✓/⚠/✗/┌─ de los banners revientan
    con UnicodeEncodeError — incluso este mismo módulo como CLI moría al
    diagnosticar. Todos los entry points de CLARA deben llamar esto antes de
    imprimir (clara.py ya lo hacía inline; esto lo centraliza).
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8")
        except Exception:
            pass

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
    """El reparto iGPU+CPU es obligatorio pero ningún motor logra usar una GPU."""


class CpuOnlyForbiddenError(RuntimeError):
    """Se pidió correr SOLO en CPU, pero el reparto iGPU+CPU es obligatorio."""


# Peticiones que significan "solo CPU" — PROHIBIDAS: el reparto iGPU+CPU es
# obligatorio, CLARA no arranca en solo-CPU.
_CPU_ONLY_REQUESTS = {"cpu", "no-gpu", "nogpu", "no_gpu", "none"}


def reject_cpu_only(prefer=None):
    """Aborta si se pidió correr SOLO en CPU (--device cpu / --no-gpu / env).

    CLARA EXIGE repartir entre la GPU integrada y la CPU a la par: no existe el
    modo solo-CPU. Esto valida la PETICIÓN CRUDA del usuario (antes de
    normalizarla, que la ignora) para fallar con un mensaje claro en vez de
    arrancar degradado. Mira el argumento dado y también CLARA_DEVICE.
    """
    candidates = []
    if prefer is not None:
        candidates.append(str(prefer))
    env = os.environ.get("CLARA_DEVICE")
    if env:
        candidates.append(env)
    for c in candidates:
        if c.strip().lower() in _CPU_ONLY_REQUESTS:
            raise CpuOnlyForbiddenError(
                "✖ Pediste correr SOLO en CPU (--no-gpu / --device cpu / "
                "CLARA_DEVICE=cpu), pero CLARA EXIGE repartir entre la GPU "
                "integrada y la CPU a la par.\n"
                "  El modo solo-CPU está deshabilitado: quita --no-gpu / "
                "--device cpu (y CLARA_DEVICE) y reintenta. CLARA usará la iGPU "
                "para la inferencia y la CPU para el resto del pipeline.\n"
                "  Diagnóstico del reparto:  python src/clara.py --device-check")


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


# Política fija: CLARA SIEMPRE reparte iGPU+CPU. 'gpu' es el modo que EXIGE la
# GPU (no cae a CPU en silencio) y deja el resto del pipeline en la CPU. NO es
# configurable: este es el único valor que produce normalize_prefer().
FORCED_PREFER = "gpu"


def normalize_prefer(prefer=None):
    """Devuelve SIEMPRE el modo de reparto forzado iGPU+CPU.

    No hay elección de dispositivo en CLARA: se ignoran el argumento `prefer` y
    cualquier override de entorno (CLARA_DEVICE). Todo lo demás en device_utils
    pasa por aquí, así que esto fija la política para TODOS los motores: la GPU
    integrada corre la inferencia y la CPU el resto + los ops no soportados.
    """
    return FORCED_PREFER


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


def setup_runtime_env():
    """
    Configura variables de entorno para evitar picos de CPU y colisiones de hilos.
    Evita que las librerías de álgebra lineal (BLAS/MKL) lancen demasiados hilos
    internos que compitan con nuestro ThreadPool de inferencia.
    """
    import os
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    os.environ["NUMEXPR_NUM_THREADS"] = "2"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "2"


def pick_torch_device(prefer=None):
    """Device string de PyTorch: 'cuda' | 'mps' | 'xpu' | 'cpu'.

    El reparto es fijo (normalize_prefer siempre devuelve 'gpu'), así que esto
    es simplemente: el mejor acelerador torch disponible, o 'cpu'. El argumento
    `prefer` se acepta por compatibilidad pero se ignora.

    NOTA torch-directml: no se detecta aquí a propósito — expone un device
    'privateuseone' que ultralytics/YOLO no maneja de forma fiable. En AMD/
    Windows la aceleración real viene por ONNX Runtime (DirectML); ver
    install_hint(). TODO: revisar cuando ultralytics soporte DML estable.
    """
    normalize_prefer(prefer)
    accel = torch_accelerators()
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
    normalize_prefer(prefer)
    ort = _ort()
    if ort is None:
        return ([_CPU_EP], None)

    available = set(ort.get_available_providers())
    # Reparto fijo: el mejor EP de GPU disponible primero (el prefer del
    # llamador se ignora; ver normalize_prefer).
    order = [ep for ep in _GPU_EP_PRIORITY if ep in available]

    providers, options = [], []
    for ep in order:
        providers.append(ep)
        if ep == "OpenVINOExecutionProvider":
            # HETERO:GPU,CPU divide los subgrafos entre la iGPU Intel y la CPU.
            # Fijo (sin override de entorno): el reparto iGPU+CPU es obligatorio.
            options.append({"device_type": "HETERO:GPU,CPU"})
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
        # ÚNICA degradación a CPU sancionada tras pasar require_acceleration():
        # el EP de la iGPU existía pero falló al inicializar (DLL/driver que
        # falta, modelo no soportado). Abortar a mitad de pipeline sería peor;
        # se degrada PERO con un banner imposible de no ver.
        failed = [p for p in providers if p != _CPU_EP]
        print("\n" + "=" * 62)
        print("⚠⚠ ONNX: el EP acelerado FALLÓ al inicializar — este modelo")
        print(f"   correrá SOLO EN CPU. EP que falló: {', '.join(failed)}")
        print(f"   Motivo: {e}")
        print("   Reinstala el runtime de tu GPU (python src/clara.py "
              "--device-check te dice cuál) y reintenta.")
        print("=" * 62 + "\n")
        return ort.InferenceSession(
            str(model_path), sess_options=sess_options,
            providers=[_CPU_EP])


def rtmlib_device_backend(prefer=None):
    """(device, backend) para rtmlib.RTMPose.

    rtmlib soporta backend 'onnxruntime' | 'openvino' | 'opencv' y device
    'cpu' | 'cuda' | 'mps'. Mapea la iGPU al backend que la sabe usar:
    Intel -> openvino, Apple -> onnxruntime+mps, NVIDIA -> onnxruntime+cuda.
    """
    normalize_prefer(prefer)
    accel = torch_accelerators()
    ort = _ort()
    eps = set(ort.get_available_providers()) if ort is not None else set()

    # Intel sin cuda/mps: OpenVINO reparte iGPU+CPU internamente.
    if ("OpenVINOExecutionProvider" in eps and
            "cuda" not in accel and "mps" not in accel):
        return ("cpu", "openvino")
    if "cuda" in accel or "CUDAExecutionProvider" in eps:
        return ("cuda", "onnxruntime")
    if "mps" in accel:
        return ("mps", "onnxruntime")
    return ("cpu", "onnxruntime")


# ============================================================
#  Detección de GPU física y "forzar GPU"
# ============================================================
def _windows_gpu_names():
    """Nombres de adaptadores de video en Windows, best-effort, nunca lanza.

    Primero CIM vía PowerShell (Win32_VideoController); wmic solo como
    fallback (Microsoft lo quitó de los Windows 11 nuevos).
    """
    import subprocess
    cmds = [
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_VideoController).Name"],
        ["wmic", "path", "win32_VideoController", "get", "name"],
    ]
    for cmd in cmds:
        try:
            out = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=15)
            names = [ln.strip() for ln in (out.stdout or "").splitlines()
                     if ln.strip() and ln.strip().lower() != "name"]
            if names:
                return names
        except Exception:
            continue
    return []


# Substrings de nombre de adaptador -> vendor (Windows, case-insensitive).
_WIN_NAME_TO_VENDOR = [
    ("nvidia", "nvidia"), ("geforce", "nvidia"), ("quadro", "nvidia"),
    ("radeon", "amd"), ("amd", "amd"), ("ati ", "amd"),
    ("intel", "intel"), ("iris", "intel"), ("uhd graphics", "intel"),
]

_detect_gpus_cache = None


def detect_gpus():
    """GPUs FÍSICAS presentes, SIN depender de torch/onnxruntime.

    Mira el sistema directamente (sysfs en Linux, Win32_VideoController en
    Windows, plataforma en macOS) para saber si HAY una iGPU/GPU aunque su
    runtime de cómputo no esté instalado — justo el caso en que CLARA cae a CPU
    sin que el usuario sepa por qué. Así el banner puede decir "tienes una iGPU
    AMD, instala onnxruntime-directml" en vez de un mudo "todo en CPU".
    Best-effort y NUNCA lanza: si no puede mirar, []. Memoizado (el plan se
    consulta 2+ veces por corrida y la consulta CIM en Windows tarda ~1 s).

    Devuelve lista de dicts {"vendor","name","kind"}, un elemento por fabricante
    (vendor en intel|nvidia|amd|apple; kind en igpu|dgpu|gpu).
    """
    global _detect_gpus_cache
    if _detect_gpus_cache is not None:
        return list(_detect_gpus_cache)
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
        elif sysname == "Windows":
            for name in _windows_gpu_names():
                low = name.lower()
                vendor = next((v for sub, v in _WIN_NAME_TO_VENDOR
                               if sub in low), None)
                if vendor and vendor not in found:
                    # iGPU heurístico: las integradas Intel/AMD se anuncian como
                    # "Intel(R) UHD/Iris" / "AMD Radeon(TM) Graphics".
                    kind = ("igpu" if any(s in low for s in
                                          ("uhd", "iris", "radeon(tm) graphics",
                                           "radeon (tm) graphics", "vega"))
                            else {"nvidia": "dgpu"}.get(vendor, "gpu"))
                    found[vendor] = {"vendor": vendor, "name": name,
                                     "kind": kind}
    except Exception:
        pass
    _detect_gpus_cache = list(found.values())
    return list(_detect_gpus_cache)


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
            # Honesto: con DirectML se acelera la ruta ONNX (VballNet/RTMPose);
            # YOLO/ViT (torch) quedan en CPU — torch-directml expone un device
            # 'privateuseone' que ultralytics no maneja fiable, así que
            # pick_torch_device no lo usa. TODO: revisar soporte DML de torch.
            return ("AMD (Windows/DirectML)",
                    "pip install onnxruntime-directml   "
                    "(acelera VballNet/RTMPose; YOLO/ViT siguen en CPU)")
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
        "✖ CLARA reparte SIEMPRE entre la GPU integrada y la CPU, pero NINGÚN "
        "motor encontró una GPU utilizable: falta el runtime de tu hardware.",
    ]
    lines += _gpu_hint_lines(plan)
    lines += [
        "Instala el runtime de tu GPU (arriba) y reintenta. El reparto iGPU+CPU "
        "es obligatorio: no hay modo solo-CPU.",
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
    lines = [
        "Reparto iGPU+CPU (fijo, sin elección de dispositivo):",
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
    # Sin argumento de dispositivo: el reparto iGPU+CPU es fijo. Solo diagnostica.
    enable_utf8_stdout()   # los ✓/⚠ del banner reventaban en consolas cp1252
    raise SystemExit(run_doctor())
