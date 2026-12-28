"""
Selección de dispositivo vendor-agnóstica para CLARA.

Objetivo: REPARTIR el trabajo entre la GPU integrada (la que sea: Apple MPS,
Intel iGPU vía OpenVINO/XPU, AMD vía ROCm —RDNA4 discreta tipo RX 9070— o
DirectML —iGPU tipo 780M en Windows—, o NVIDIA CUDA) y la CPU, sin que el
usuario tenga que saber qué hardware tiene NI pueda elegir: el reparto iGPU+CPU
es la ÚNICA política. Se detecta el acelerador en runtime; si no hay ninguno
utilizable, CLARA NO corre en solo-CPU a escondidas — exige el runtime.

AMD es el objetivo principal de CLARA (AMD-first); el resto de fabricantes sigue
soportado por autodetección. Rutas AMD:
  • GPU discreta RDNA4 (RX 9070/9060, gfx1201/gfx1200) → ROCm. En Windows YA hay
    wheels de PyTorch ROCm (torch.cuda vía HIP), así que YOLO/ViT/SAM corren en
    la GPU; el balón (ONNX) se acelera aparte con DirectML.
  • iGPU (Radeon 780M, Vega 8/11 y similares, gfx1103/gfx90c) → DirectML en
    Windows: ROCm no las soporta ahí (no están en la allowlist y HSA_OVERRIDE
    no aplica en Windows). DirectML acelera VballNet/OCR; YOLO/ViT en CPU.
  • Linux → ROCm para todo el torch path (+ onnxruntime-rocm para ONNX). Las
    iGPU (Vega/780M) corren con HSA_OVERRIDE_GFX_VERSION (9.0.0 Vega, 11.0.0
    RDNA3) por no estar en la allowlist.

Dos familias de modelos en CLARA, dos rutas:

  • PyTorch (YOLO26 personas/balón, ViT, SAM3):
        device = pick_torch_device(prefer)   →  'cuda' | 'mps' | 'xpu' | 'cpu'
    La GPU integrada corre la red; el resto del pipeline (asociación de tracks,
    homografía, analítica de zonas, encoding) corre en CPU. Reparto a nivel
    pipeline: GPU = inferencia, CPU = lógica.

  • ONNX Runtime (VballNet):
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

  EXCEPCIÓN AMD (AMD-first): una CPU AMD (Ryzen/EPYC) es un objetivo de cómputo
  válido POR SÍ SOLA. En una máquina AMD sin GPU utilizable CLARA NO aborta:
  corre en la CPU AMD (acelerada con ZenDNN/zentorch si está) y solo-CPU está
  permitido. Si hay una GPU AMD sin runtime, avisa para que lo instales pero no
  bloquea. En hardware no-AMD el veto al solo-CPU sigue vigente.
"""
import os
import platform
import sys

from accelerator import (  # noqa: F401
    RuntimeProfile,
    VALID_ACCELERATORS,
    configure_tpu_persistent_cache,
    detect_runtime_profile,
    detect_tpu_environment_signal,
    recommended_ort_cpu_parallel_threads,
    resolve_requested_accelerator,
    sync_device,
)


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
    "ROCMExecutionProvider",      # AMD ROCm (onnxruntime-rocm; Linux)
    "OpenVINOExecutionProvider",  # Intel iGPU (UHD/Iris) + CPU
    "DmlExecutionProvider",       # DirectML: AMD iGPU (780M) y cualquier GPU DX12 en Windows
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

# ── Clasificación de GPUs AMD por nombre (para la ruta correcta en Windows) ──
# RDNA4 discreta (RX 9000) → ROCm; el índice de wheels ROCm va por arquitectura
# gfx, así que mapeamos el modelo a su gfx. RX 9070/9070 XT = gfx1201;
# RX 9060 XT = gfx1200.
def _amd_gfx_arch(name):
    """gfx target ROCm para una GPU AMD discreta soportada en Windows, o None.

    Devuelve None para iGPU (780M y cía.) y modelos que ROCm-Windows no lista:
    esos NO van por ROCm sino por DirectML.
    """
    low = (name or "").lower()
    if "9070" in low:
        return "gfx1201"
    if "9060" in low or "9050" in low:
        return "gfx1200"
    # Otras RDNA4 discretas (RX 9xxx / Radeon AI PRO R9x00) → gfx1201 por defecto.
    if "rx 90" in low or "ai pro r9" in low:
        return "gfx1201"
    return None


# Substrings que delatan una iGPU AMD (APU). ROCm NO las soporta en Windows
# (no están en la allowlist y HSA_OVERRIDE no aplica) → su ruta es DirectML.
_AMD_IGPU_HINTS = (
    # RDNA3/3.5 (Phoenix/Hawk Point/Strix): Radeon 700M / 800M
    "780m", "760m", "740m", "880m", "890m", "860m", "840m", "820m",
    # RDNA2 (Rembrandt/Mendocino): Radeon 600M
    "680m", "660m", "610m",
    # GCN5 "Vega" (Raven Ridge/Picasso/Renoir/Cezanne, y Vega discreta antigua)
    "vega",
    # APU sin número de modelo en el nombre ("AMD Radeon(TM) Graphics")
    "radeon(tm) graphics", "radeon (tm) graphics", "radeon graphics",
)


def _amd_is_igpu(name):
    """True si el nombre es una iGPU AMD (Radeon 780M, Vega 8, etc.)."""
    low = (name or "").lower()
    return any(s in low for s in _AMD_IGPU_HINTS)


def _amd_igpu_hsa_override(name):
    """HSA_OVERRIDE_GFX_VERSION sugerido para una iGPU AMD bajo ROCm/Linux, o ''.

    Las iGPU no están en la allowlist oficial de ROCm; en Linux suelen
    funcionar spoofeando una arquitectura gfx soportada vía esta variable
    (en Windows NO aplica → allí van por DirectML). Best-effort por familia.
    """
    low = (name or "").lower()
    if "vega" in low:
        return "9.0.0"      # GCN5 Vega (gfx900 / gfx90c en APU)
    if any(s in low for s in ("680m", "660m", "610m")):
        return "10.3.0"     # RDNA2 (gfx1031 / gfx1035)
    if any(s in low for s in ("780m", "760m", "740m", "880m", "890m",
                              "860m", "840m", "820m")):
        return "11.0.0"     # RDNA3/3.5 (gfx1103 / gfx115x)
    return ""


def _amd_windows_runtime(name):
    """('rocm', gfx) si la GPU AMD va por ROCm en Windows; ('dml', None) si no.

    RDNA4 discreta → ROCm (torch.cuda vía HIP). iGPU y modelos no listados →
    DirectML (acelera ONNX/OCR; YOLO/ViT quedan en CPU).
    """
    arch = _amd_gfx_arch(name)
    if arch:
        return ("rocm", arch)
    return ("dml", None)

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

    EXCEPCIÓN AMD: una CPU AMD (Ryzen/EPYC) es un objetivo de cómputo válido por
    sí sola, así que en AMD SÍ se permite el modo solo-CPU (acelerado con
    zentorch si está). En el resto de hardware sigue vetado: CLARA exige repartir
    entre la GPU integrada y la CPU. Esto valida la PETICIÓN CRUDA del usuario
    (antes de normalizarla, que la ignora). Mira el argumento dado y CLARA_DEVICE.
    """
    if cpu_is_amd():
        return   # CPU AMD: solo-CPU permitido (AMD-first)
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


def _torch_is_rocm():
    """True si el torch instalado es un build ROCm (HIP).

    Un torch-ROCm anuncia su GPU AMD como device 'cuda' (HIP se expone como
    cuda), pero `torch.version.hip` está seteado. Sirve para reportar con
    precisión en el banner que ese 'cuda' es en realidad una GPU AMD/ROCm.
    Best-effort, nunca lanza.
    """
    torch = _torch()
    try:
        return bool(torch is not None and getattr(torch.version, "hip", None))
    except Exception:
        return False


def _ort():
    """Importa onnxruntime o None si no está instalado."""
    try:
        import onnxruntime as ort
        return ort
    except Exception:
        return None


def free_torch_memory():
    """Libera la VRAM cacheada de torch entre fases del pipeline.

    El caching allocator de PyTorch retiene como *reservada* la memoria de un
    modelo aunque ese modelo ya saliera de scope. Sin esto, el pico de una fase
    (p.ej. SAM3 o LocateAnything-3B en la calibración, ~3-6 GB) sigue ocupando
    VRAM durante el tracking, y dos fases pesadas pueden sumar en vez de
    solaparse — el riesgo real en GPUs de 8 GB. Llamar en las fronteras de fase
    (calibración → tracking). `gc.collect()` primero para soltar los objetos sin
    referencia antes de devolver sus bloques. Best-effort, nunca lanza.
    """
    import gc
    gc.collect()
    torch = _torch()
    if torch is None:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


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


def setup_runtime_env(runtime_profile=None):
    """
    Configura variables de entorno para acotar los hilos de las librerías de
    álgebra lineal (BLAS/MKL/OMP) y que no colisionen con nuestro ThreadPool.

    - Si CLARA_CPU_THREADS está definido explícitamente, pisa todos los topes.
    - Si hay GPU CUDA activa, aplica higiene anti-oversubscription por defecto
      (OMP_NUM_THREADS=4, OMP_WAIT_POLICY=PASSIVE, OPENBLAS/MKL=1) respetando
      valores previos del entorno (p.ej. Dockerfile.gcp) vía setdefault.
    - En Cloud TPU, acota OMP/BLAS para convivir con `ort_cpu_parallel` (VballNet)
      y el worker de compilación/alimentación XLA sin spin-wait.
    - En equipos sin CUDA, usa la mitad de los hilos lógicos (piso 2) vía
      setdefault para no pisar overrides explícitos del usuario.
    """
    import os
    explicit = os.environ.get("CLARA_CPU_THREADS")
    if explicit:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[var] = explicit
        return

    accel_kind = getattr(runtime_profile, "accelerator", None)
    if accel_kind == "cuda" or (accel_kind is None and "cuda" in torch_accelerators()):
        os.environ.setdefault("OMP_NUM_THREADS", "4")
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
        os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        return

    if accel_kind == "tpu":
        intra, _ = recommended_ort_cpu_parallel_threads()
        os.environ.setdefault("OMP_NUM_THREADS", str(intra))
        os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
        os.environ.setdefault("MKL_NUM_THREADS", "2")
        os.environ.setdefault("NUMEXPR_NUM_THREADS", "2")
        os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "2")
        return

    import multiprocessing
    n = str(max(2, multiprocessing.cpu_count() // 2))
    os.environ.setdefault("OMP_NUM_THREADS", n)
    os.environ.setdefault("MKL_NUM_THREADS", n)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", n)
    os.environ.setdefault("NUMEXPR_NUM_THREADS", n)
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", n)


def pick_torch_device(prefer=None):
    """Device string de PyTorch: 'cuda' | 'mps' | 'xpu' | 'cpu'.

    El reparto es fijo (normalize_prefer siempre devuelve 'gpu'), así que esto
    es simplemente: el mejor acelerador torch disponible, o 'cpu'. El argumento
    `prefer` se acepta por compatibilidad pero se ignora.

    NOTA AMD: una GPU discreta RDNA4 (RX 9070, gfx1201) con los wheels de
    PyTorch ROCm de Windows expone torch.cuda (HIP se anuncia como 'cuda'), así
    que cae por la rama 'cuda' de arriba y YOLO/ViT/SAM corren en la GPU. Las
    iGPU AMD (tipo 780M) NO: torch-directml expone un device 'privateuseone' que
    ultralytics/YOLO no maneja de forma fiable, así que ahí el torch path queda
    en CPU y la aceleración llega por ONNX Runtime (DirectML); ver install_hint().
    """
    normalize_prefer(prefer)
    accel = torch_accelerators()
    return accel[0] if accel else "cpu"


def cuda_device_count() -> int:
    """Número de GPUs CUDA visibles en este proceso (0 si CUDA no está activo)."""
    torch = _torch()
    if torch is None:
        return 0
    try:
        if not torch.cuda.is_available():
            return 0
        count_fn = getattr(torch.cuda, "device_count", None)
        if callable(count_fn):
            return max(0, int(count_fn()))
        return 1
    except Exception:
        return 0


def _parse_optional_gpu_index(raw_val, *, name: str, gpu_count: int):
    if raw_val is None or not str(raw_val).strip():
        return None
    try:
        idx = int(str(raw_val).strip())
    except ValueError as exc:
        raise ValueError(f"{name} inválido: {raw_val!r} (se espera entero >= 0)") from exc
    if idx < 0 or (gpu_count > 0 and idx >= gpu_count):
        raise ValueError(
            f"{name}={idx} fuera de rango para {gpu_count} GPU(s) CUDA disponibles."
        )
    return idx


def resolve_cuda_gpu_plan(yolo_device="cuda", *, env=None) -> dict:
    """Resuelve el reparto de GPUs CUDA en una misma máquina (1 GPU L4 o multi-GPU g2-standard-24).

    En máquinas con >= 2 GPUs NVIDIA (ej. `g2-standard-24` con 2x L4):
      - GPU 0 (`cuda:0`): dedicada 100% a YOLO26x-Pose TensorRT FP16.
      - GPU 1 (`cuda:1`): VBallNet (ORT `CUDAExecutionProvider` device_id=1),
        Deep OC-SORT ReID, detector auxiliar de balón, ViT y renderizado NVENC (`-gpu 1`).
      - CPU: decode, ByteTrack / asociación y analítica frame a frame.

    En máquinas con 1 GPU (ej. `g2-standard-8`) conserva el comportamiento legado
    (`vballnet_device_id=None`, `nvenc_gpu=None`, `yolo_device` intacto).
    Acepta overrides opcionales `CLARA_YOLO_GPU`, `CLARA_AUX_GPU`, `CLARA_NVENC_GPU`.
    """
    dev_str = str(yolo_device or "cpu")
    if not dev_str.startswith("cuda"):
        return {
            "gpu_count": 0,
            "multi_gpu": False,
            "yolo_gpu": None,
            "aux_gpu": None,
            "nvenc_gpu": None,
            "yolo_device": dev_str,
            "aux_device": dev_str,
            "vballnet_device_id": None,
            "gpu_names": (),
        }

    env_map = os.environ if env is None else env
    gpu_count = cuda_device_count()
    torch = _torch()
    gpu_names = []
    if torch is not None and gpu_count > 0:
        for i in range(gpu_count):
            try:
                gpu_names.append(str(torch.cuda.get_device_name(i) or f"CUDA:{i}"))
            except Exception:
                gpu_names.append(f"CUDA:{i}")

    explicit_yolo = _parse_optional_gpu_index(
        env_map.get("CLARA_YOLO_GPU"), name="CLARA_YOLO_GPU", gpu_count=gpu_count
    )
    explicit_aux = _parse_optional_gpu_index(
        env_map.get("CLARA_AUX_GPU"), name="CLARA_AUX_GPU", gpu_count=gpu_count
    )
    explicit_nvenc = _parse_optional_gpu_index(
        env_map.get("CLARA_NVENC_GPU"), name="CLARA_NVENC_GPU", gpu_count=gpu_count
    )

    if gpu_count >= 2:
        yolo_idx = 0 if explicit_yolo is None else explicit_yolo
        default_aux = 1 if yolo_idx == 0 else 0
        aux_idx = default_aux if explicit_aux is None else explicit_aux
        nvenc_idx = aux_idx if explicit_nvenc is None else explicit_nvenc
        return {
            "gpu_count": gpu_count,
            "multi_gpu": True,
            "yolo_gpu": yolo_idx,
            "aux_gpu": aux_idx,
            "nvenc_gpu": nvenc_idx,
            "yolo_device": f"cuda:{yolo_idx}",
            "aux_device": f"cuda:{aux_idx}",
            "vballnet_device_id": aux_idx,
            "gpu_names": tuple(gpu_names),
        }

    # 1 GPU (o entorno mockeado con device_count <= 1): preservar exactamente la ruta previa.
    base_idx = 0
    if ":" in dev_str:
        try:
            base_idx = int(dev_str.split(":", 1)[1])
        except ValueError:
            base_idx = 0
    yolo_idx = base_idx if explicit_yolo is None else explicit_yolo
    aux_idx = yolo_idx if explicit_aux is None else explicit_aux
    eff_yolo_dev = f"cuda:{yolo_idx}" if explicit_yolo is not None else dev_str
    eff_aux_dev = f"cuda:{aux_idx}" if explicit_aux is not None else eff_yolo_dev
    return {
        "gpu_count": max(1, gpu_count) if gpu_count > 0 else 0,
        "multi_gpu": False,
        "yolo_gpu": yolo_idx,
        "aux_gpu": aux_idx,
        "nvenc_gpu": explicit_nvenc,
        "yolo_device": eff_yolo_dev,
        "aux_device": eff_aux_dev,
        "vballnet_device_id": explicit_aux,
        "gpu_names": tuple(gpu_names),
    }


# ============================================================
#  ONNX Runtime (VballNet)
# ============================================================
def onnx_providers(prefer=None, *, device_id=None):
    """(providers, provider_options) para ort.InferenceSession.

    El EP de la GPU (integrada o no) va primero y CPUExecutionProvider SIEMPRE
    al final, de modo que ORT reparta los nodos del grafo entre iGPU y CPU.
    `device_id` (int opcional) fija la GPU CUDA exacta para `CUDAExecutionProvider`
    (p.ej. `device_id=1` en `g2-standard-24` para aislar VBallNet en GPU 1).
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
        elif ep == "CUDAExecutionProvider" and device_id is not None:
            options.append({"device_id": str(int(device_id))})
        else:
            options.append({})

    # CPU como red de seguridad: corre los ops que la iGPU no soporta.
    providers.append(_CPU_EP)
    options.append({})

    if not any(options):
        options = None
    return (providers, options)


def build_ort_session_options(ort_mod=None, cuda_active=False, *,
                              parallel_cpu=False, intra_threads=None,
                              inter_threads=None):
    """Construye ort.SessionOptions sin busy-wait spinning para sesiones CUDA o TPU host CPU.

    Con sesiones ORT (VballNet) más PyTorch/OpenCV en
    un ThreadPoolExecutor, el default de ORT (hilos = todos los vCPUs y
    allow_spinning=1) provoca ~54% kernel CPU (%sy) por contención de futex/spin.
    En TPU (`parallel_cpu=True`), usa un pool paralelo acotado (4–8 hilos por defecto)
    sin spin-wait para correr VBallNetV4c en paralelo con `yolo26x-pose` en TPU.
    """
    ort = ort_mod if ort_mod is not None else _ort()
    if ort is None or not (cuda_active or parallel_cpu):
        return None
    so_cls = getattr(ort, "SessionOptions", None)
    if not callable(so_cls):
        return None
    so = so_cls()
    if parallel_cpu:
        rec_intra, rec_inter = recommended_ort_cpu_parallel_threads()
        so.intra_op_num_threads = int(rec_intra if intra_threads is None else intra_threads)
        so.inter_op_num_threads = int(rec_inter if inter_threads is None else inter_threads)
    else:
        so.intra_op_num_threads = int(2 if intra_threads is None else intra_threads)
        so.inter_op_num_threads = int(1 if inter_threads is None else inter_threads)
    exec_mode = getattr(ort, "ExecutionMode", None)
    if exec_mode is not None and hasattr(exec_mode, "ORT_SEQUENTIAL"):
        so.execution_mode = exec_mode.ORT_SEQUENTIAL
    add_cfg = getattr(so, "add_session_config_entry", None)
    if callable(add_cfg):
        add_cfg("session.intra_op.allow_spinning", "0")
        add_cfg("session.inter_op.allow_spinning", "0")
    return so


def make_ort_session(model_path, prefer=None, sess_options=None, *,
                     vballnet_backend=None, device_id=None):
    """Crea un InferenceSession repartido iGPU+CPU, con fallback a CPU.

    Si `vballnet_backend` es `"ort_cpu_parallel"` (perfil Cloud TPU) o `"ort_cpu"`
    (`--accelerator cpu`), fija `CPUExecutionProvider` explícitamente (con hilos
    paralelos afinados sin busy-wait en `ort_cpu_parallel`).
    Si `device_id` (int) se indica en CUDA (p.ej. `1` en `g2-standard-24`),
    fija `CUDAExecutionProvider` a esa GPU exacta.
    Si el EP de la iGPU está listado pero falla al inicializar (driver/dll que
    falta, modelo no soportado), reintenta en CPU en vez de reventar.
    En CUDA configura SessionOptions sin busy-wait spinning si no se pasaron.
    """
    ort = _ort()
    if ort is None:
        raise ImportError("onnxruntime no instalado. pip install onnxruntime")
    preload = getattr(ort, "preload_dlls", None)
    if callable(preload):
        try:
            preload()
        except Exception:
            pass
    if vballnet_backend in ("ort_cpu_parallel", "ort_cpu"):
        providers, options = ([_CPU_EP], None)
        eff_sess_options = (
            sess_options if sess_options is not None
            else build_ort_session_options(
                ort,
                cuda_active=False,
                parallel_cpu=(vballnet_backend == "ort_cpu_parallel"),
            )
        )
    else:
        if device_id is not None:
            providers, options = onnx_providers(prefer, device_id=device_id)
        else:
            providers, options = onnx_providers(prefer)
        eff_sess_options = (
            sess_options if sess_options is not None
            else build_ort_session_options(ort, cuda_active=("CUDAExecutionProvider" in providers))
        )
    try:
        sess = ort.InferenceSession(
            str(model_path), sess_options=eff_sess_options,
            providers=providers, provider_options=options)
        # ORT puede descartar CUDAExecutionProvider en silencio (dlopen fallido)
        # sin lanzar excepción, quedando solo CPUExecutionProvider. Avisar fuerte.
        requested_gpu = [p for p in providers if p != _CPU_EP]
        if requested_gpu and hasattr(sess, "get_providers"):
            active = set(sess.get_providers())
            if not any(ep in active for ep in requested_gpu):
                print("\n" + "=" * 62)
                print("⚠⚠ ONNX: el EP acelerado fue descartado en silencio por ORT")
                print(f"   Pedido: {', '.join(requested_gpu)} | Activo: {', '.join(sess.get_providers())}")
                print("   Verifica CUDA/cuDNN y onnxruntime-gpu (sin onnxruntime CPU).")
                print("=" * 62 + "\n")
        return sess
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
            if not found:
                t = _torch()
                if t is not None:
                    try:
                        if t.cuda.is_available():
                            vendor = "amd" if _torch_is_rocm() else "nvidia"
                            try:
                                gname = t.cuda.get_device_name(0) or _VENDOR_GPU_NAME[vendor]
                            except Exception:
                                gname = _VENDOR_GPU_NAME[vendor]
                            found[vendor] = {"vendor": vendor,
                                             "name": gname,
                                             "kind": "dgpu"}
                    except Exception:
                        pass
        elif sysname == "Windows":
            for name in _windows_gpu_names():
                low = name.lower()
                vendor = next((v for sub, v in _WIN_NAME_TO_VENDOR
                               if sub in low), None)
                if vendor and vendor not in found:
                    # AMD: RDNA4 discreta (RX 9000) → dgpu (ruta ROCm); iGPU tipo
                    # 780M → igpu (ruta DirectML). Resto Intel/NVIDIA por nombre.
                    if vendor == "amd":
                        kind = ("dgpu" if _amd_gfx_arch(name)
                                else "igpu" if _amd_is_igpu(name) else "gpu")
                    else:
                        kind = ("igpu" if any(s in low for s in ("uhd", "iris"))
                                else {"nvidia": "dgpu"}.get(vendor, "gpu"))
                    found[vendor] = {"vendor": vendor, "name": name,
                                     "kind": kind}
    except Exception:
        pass
    _detect_gpus_cache = list(found.values())
    return list(_detect_gpus_cache)


def install_hint(vendor, name=None):
    """(etiqueta, comando_pip) para HABILITAR la GPU de `vendor`. cmd='' si nada.

    OS-aware y, para AMD (el foco de CLARA), sensible al modelo (`name`): una
    RDNA4 discreta (RX 9070, gfx1201) va por ROCm —en Windows ya hay wheels de
    PyTorch ROCm, así que YOLO/ViT/SAM corren en GPU— mientras que una iGPU
    (Radeon 780M) va por DirectML (acelera ONNX/OCR; YOLO/ViT quedan en CPU).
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
            runtime, arch = _amd_windows_runtime(name)
            if runtime == "rocm":
                # RDNA4 discreta (RX 9000): los wheels ROCm de Windows dan
                # torch.cuda (HIP) → YOLO/ViT/SAM en GPU. El balón/pose (ONNX)
                # se acelera aparte con DirectML.
                return ("AMD RDNA4 (Windows/ROCm)",
                        "pip install --index-url "
                        f"https://rocm.nightlies.amd.com/v2/{arch}/ --pre "
                        "torch torchvision   "
                        "(YOLO/ViT/SAM en GPU; + ONNX: pip install "
                        "onnxruntime-directml)")
            if name:
                # iGPU AMD (780M y cía.): ROCm no la soporta en Windows
                # (no está en la allowlist, HSA_OVERRIDE no aplica) → DirectML
                # acelera VballNet/OCR; YOLO/ViT quedan en CPU.
                return ("AMD iGPU (Windows/DirectML)",
                        "pip install onnxruntime-directml   "
                        "(acelera VballNet/OCR; YOLO/ViT en CPU — ROCm "
                        "no soporta esta iGPU en Windows)")
            # Sin modelo concreto: ofrece ambas rutas AMD/Windows.
            return ("AMD (Windows)",
                    "RDNA4/RX 9000 → ROCm: pip install --index-url "
                    "https://rocm.nightlies.amd.com/v2/gfx1201/ --pre torch "
                    "torchvision  |  iGPU (780M/Vega)/otras → pip install "
                    "onnxruntime-directml")
        # Linux: ROCm para el torch path + onnxruntime-rocm para ONNX. Las iGPU
        # (Vega, 780M…) no están en la allowlist pero corren spoofeando una gfx
        # soportada con HSA_OVERRIDE_GFX_VERSION (solo Linux).
        ovr = _amd_igpu_hsa_override(name)
        extra = (f"   [iGPU: exporta HSA_OVERRIDE_GFX_VERSION={ovr} para que "
                 f"ROCm la acepte]") if ovr else ""
        return ("AMD (Linux/ROCm)",
                "torch ROCm: elige tu versión en https://pytorch.org"
                "   (+ ONNX: pip install onnxruntime-rocm)" + extra)
    if vendor == "apple":
        return ("Apple Silicon", "")   # mps/CoreML vienen out-of-the-box
    return (vendor, "")


# ============================================================
#  CPU AMD (Ryzen/EPYC) + ZenDNN/zentorch
# ============================================================
_detect_cpu_cache = None


def detect_cpu():
    """Fabricante y modelo del CPU. Best-effort, nunca lanza, memoizado.

    Devuelve {"vendor": "amd"|"intel"|"arm"|"unknown", "brand": str}. CLARA usa
    el CPU para la otra mitad del reparto; en AMD (Ryzen/EPYC) ese trabajo se
    acelera con ZenDNN/zentorch y, además, una CPU AMD es un objetivo válido por
    sí sola: permite correr sin GPU (ver require_acceleration / reject_cpu_only).
    """
    global _detect_cpu_cache
    if _detect_cpu_cache is not None:
        return dict(_detect_cpu_cache)
    vendor, brand = "unknown", ""
    try:
        if platform.system() == "Linux":
            try:
                with open("/proc/cpuinfo") as fh:
                    for line in fh:
                        if not brand and line.lower().startswith("model name"):
                            brand = line.split(":", 1)[1].strip()
                        if vendor == "unknown" and line.startswith("vendor_id"):
                            vid = line.split(":", 1)[1].strip()
                            vendor = {"AuthenticAMD": "amd",
                                      "GenuineIntel": "intel"}.get(vid, vendor)
            except OSError:
                pass
        else:
            brand = platform.processor() or ""
        blob = f"{brand} {platform.processor()}".lower()
        if vendor == "unknown":
            if any(s in blob for s in ("authenticamd", "ryzen", "epyc",
                                       "threadripper")):
                vendor = "amd"
            elif "genuineintel" in blob or "intel" in blob:
                vendor = "intel"
            elif platform.machine().lower() in ("arm64", "aarch64"):
                vendor = "arm"
    except Exception:
        pass
    if not brand:
        try:
            brand = platform.processor() or platform.machine()
        except Exception:
            brand = ""
    _detect_cpu_cache = {"vendor": vendor, "brand": brand}
    return dict(_detect_cpu_cache)


def cpu_is_amd():
    """True si el CPU es AMD (Ryzen/EPYC/Threadripper)."""
    return detect_cpu().get("vendor") == "amd"


def zentorch_available():
    """True si el plugin zentorch (ZenDNN para PyTorch) está instalado."""
    try:
        import zentorch  # type: ignore[import]  # noqa: F401
        return True
    except Exception:
        return False


def maybe_zentorch_compile(model):
    """Acelera un modelo torch en CPU AMD con zentorch (best-effort).

    Solo actúa si el CPU es AMD y zentorch está instalado; ante CUALQUIER fallo
    devuelve el modelo intacto (nunca rompe el pipeline). Pensado para cuando el
    torch path cae a CPU: YOLO/ViT en una caja con iGPU Vega/780M, o una CPU AMD
    sin GPU. Uso: `model = device_utils.maybe_zentorch_compile(model)`.
    """
    if not (cpu_is_amd() and zentorch_available()):
        return model
    try:
        import torch
        import zentorch  # type: ignore[import]  # noqa: F401
        return torch.compile(model, backend="zentorch")
    except Exception:
        return model


def cpu_install_hint():
    """(etiqueta, comando) para acelerar la mitad-CPU en AMD, o ('','')."""
    if not (cpu_is_amd() and not zentorch_available()):
        return ("", "")
    if platform.system() != "Linux":
        return ("AMD CPU (ZenDNN)",
                "zentorch no publica wheel Windows/macOS (solo Linux manylinux, "
                "ninguna versión) — para probarlo hace falta WSL2 u otro host Linux")
    return ("AMD CPU (ZenDNN)",
            "pip install zentorch   (acelera el torch path cuando corre en "
            "CPU AMD; ZenDNN está afinado sobre todo para EPYC)")


def is_force(prefer=None):
    """True si el prefer EXIGE GPU (no debe caer a CPU en silencio).

    'gpu' y los explícitos (cuda/mps/xpu/openvino/dml/...) fuerzan; 'auto' y
    'cpu' no (degradan a CPU a propósito).
    """
    return normalize_prefer(prefer) in _FORCE_PREFERS


def acceleration_plan(prefer=None):
    """Resumen estructurado: a qué dispositivo va cada motor y si alcanza GPU.

    Única fuente de verdad para el banner (describe), el chequeo de forzar
    (require_acceleration) y el doctor (run_doctor). Combina las rutas
    (PyTorch y ONNX) con la detección de GPU física.
    """
    prefer = normalize_prefer(prefer)
    tdev = pick_torch_device(prefer)
    providers, _ = onnx_providers(prefer)

    torch_on_gpu = tdev != "cpu"
    onnx_on_gpu = any(p != _CPU_EP for p in providers)
    any_gpu = torch_on_gpu or onnx_on_gpu

    gpus = detect_gpus()
    cpu = detect_cpu()
    return {
        "prefer": prefer,
        "force": is_force(prefer),
        "torch_device": tdev,
        "torch_on_gpu": torch_on_gpu,
        "torch_installed": _torch() is not None,
        "onnx_providers": providers,
        "onnx_on_gpu": onnx_on_gpu,
        "onnx_installed": _ort() is not None,
        "any_gpu": any_gpu,
        "physical_gpus": gpus,
        "missing_runtime": bool(gpus) and not any_gpu,
        "cpu_vendor": cpu.get("vendor"),
        "cpu_brand": cpu.get("brand"),
        "cpu_is_amd": cpu.get("vendor") == "amd",
        "zentorch": zentorch_available(),
    }


def _gpu_hint_lines(plan):
    """Líneas con la GPU física detectada y el pip que la habilita."""
    gpus = plan["physical_gpus"]
    if not gpus:
        return ["  No se detectó GPU física (¿VM/contenedor/headless?)."]
    out = []
    for g in gpus:
        _, cmd = install_hint(g["vendor"], g.get("name"))
        if cmd:
            out.append(f"  • {g['name']} detectada → {cmd}")
        else:
            out.append(f"  • {g['name']} detectada → ya soportada sin extra")
    return out


def require_acceleration(prefer=None, *, runtime_profile=None,
                         explicit_cpu_allowed=False):
    """Garantiza el reparto acelerador+CPU cuando se FUERZA la aceleración.

    - Si `runtime_profile` resolvió a `"tpu"` o `"cuda"` o `"mps"`, la aceleración
      está activa y devuelve el plan enriquecido sin abortar (las Cloud TPU VMs
      tienen host Intel Xeon sin GPU ni EP CUDA, y TPU es el acelerador primario).
    - Si el usuario pidió explícitamente `--accelerator cpu` (`explicit_cpu_allowed=True`),
      permite ejecución CPU explícita.
    - En caso contrario conserva intacta la política histórica de `device_utils`.
    """
    plan = acceleration_plan(prefer)
    if runtime_profile is not None:
        if runtime_profile.accelerator in ("cuda", "tpu", "mps"):
            plan = dict(
                plan,
                any_gpu=True,
                accelerator=runtime_profile.accelerator,
                tpu_runtime=runtime_profile.tpu_runtime,
                torch_device=str(runtime_profile.torch_device),
                torch_on_gpu=True,
            )
            return plan
        if explicit_cpu_allowed and runtime_profile.accelerator == "cpu":
            plan = dict(
                plan,
                accelerator="cpu",
                tpu_runtime=None,
                torch_device="cpu",
            )
            return plan
    if not plan["force"] or plan["any_gpu"]:
        return plan
    # Ningún motor alcanzó una GPU. EXCEPCIÓN AMD: una CPU AMD es objetivo válido
    # por sí sola, así que CLARA corre en ella en vez de abortar. Si encima hay
    # una GPU FÍSICA sin runtime, avisamos fuerte (sería un desperdicio no usarla),
    # pero NO bloqueamos.
    if plan["cpu_is_amd"]:
        if plan["missing_runtime"]:
            print("\n" + "=" * 62)
            print("⚠ GPU AMD detectada pero SIN su runtime — CLARA correrá en la "
                  "CPU AMD.")
            print("   Para usar la GPU, instala:")
            for ln in _gpu_hint_lines(plan):
                print(ln)
        ch, cc = cpu_install_hint()
        if cc:
            print(f"  • {ch} → {cc}")
        print("✓ CPU AMD: objetivo válido — CLARA corre sin GPU"
              + (" (zentorch ACTIVO)" if plan["zentorch"] else "") + ".")
        return plan
    lines = [
        "✖ CLARA reparte SIEMPRE entre la GPU integrada y la CPU, pero NINGÚN "
        "motor encontró una GPU utilizable: falta el runtime de tu hardware.",
    ]
    lines += _gpu_hint_lines(plan)
    lines += [
        "Instala el runtime de tu GPU (arriba) y reintenta. El reparto iGPU+CPU "
        "es obligatorio (salvo en CPU AMD, que es objetivo válido por sí sola).",
    ]
    raise NoAcceleratorError("\n".join(lines))


# ============================================================
#  Reporte legible (para el banner de arranque)
# ============================================================
def describe(prefer=None, *, runtime_profile=None):
    """Texto multilínea de qué se eligió para cada motor. Para logging."""
    if runtime_profile is not None and runtime_profile.accelerator == "tpu":
        cpu = detect_cpu()
        cpu_brand = cpu.get("brand") or cpu.get("vendor") or "?"
        intra, _ = recommended_ort_cpu_parallel_threads()
        return "\n".join([
            f"Google Cloud TPU ({runtime_profile.device_name}) + Host vCPUs:",
            f"  PyTorch (YOLO-pose): {runtime_profile.torch_device} "
            f"[{runtime_profile.tpu_runtime}, {runtime_profile.precision}, "
            f"static batch={runtime_profile.yolo_batch_size}]",
            f"  ONNX (VballNet):     CPUExecutionProvider "
            f"({runtime_profile.vballnet_backend}, {intra} intra-op threads)",
            f"  Video Encoder:       {runtime_profile.video_encoder}",
            f"  CPU (tracking/post): {cpu_brand}",
        ])
    plan = acceleration_plan(prefer)
    torch_note = "" if plan["torch_installed"] else "   [torch no instalado]"
    ort_note = "" if plan["onnx_installed"] else "   [onnxruntime no instalado]"
    # Un torch-ROCm anuncia la GPU AMD como 'cuda'; acláralo en el banner.
    torch_dev = plan["torch_device"]
    if torch_dev == "cuda" and _torch_is_rocm():
        torch_dev = "cuda (ROCm/AMD)"
    cpu_brand = plan["cpu_brand"] or plan["cpu_vendor"] or "?"
    if plan["cpu_is_amd"]:
        zt = ("zentorch ACTIVO" if plan["zentorch"]
              else "zentorch disponible: pip install zentorch")
        cpu_line = f"  CPU (resto + fallback): {cpu_brand}  [AMD · {zt}]"
    else:
        cpu_line = f"  CPU (resto + fallback): {cpu_brand}"
    is_nvidia_cuda = (plan["torch_device"] == "cuda" and not _torch_is_rocm())
    header = ("GPU discreta NVIDIA (CUDA) + CPU:"
              if (is_nvidia_cuda and plan["onnx_on_gpu"])
              else "Reparto iGPU+CPU (fijo, sin elección de dispositivo):")
    lines = [
        header,
        f"  PyTorch (YOLO-pose/ViT/SAM): {torch_dev}{torch_note}",
        f"  ONNX (VballNet):             {' + '.join(plan['onnx_providers'])}{ort_note}",
        cpu_line,
    ]
    if is_nvidia_cuda and not plan["onnx_on_gpu"]:
        lines.append(
            "  ⚠ PyTorch usa CUDA pero ONNX Runtime NO tiene CUDAExecutionProvider — "
            "VballNet corre en CPU (verifica onnxruntime-gpu sin onnxruntime CPU)."
        )
    if not plan["any_gpu"]:
        if plan["cpu_is_amd"]:
            lines.append("  ✓ Sin GPU utilizable, pero el CPU es AMD: objetivo "
                         "válido — CLARA corre en CPU AMD (no aborta).")
            if plan["physical_gpus"]:
                lines.append("    (hay GPU AMD sin runtime; para usarla instala:)")
                lines += _gpu_hint_lines(plan)
            if not plan["zentorch"]:
                lines.append("    acelera la mitad-CPU: pip install zentorch")
        elif plan["physical_gpus"]:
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
    elif plan["cpu_is_amd"]:
        print("✓ CPU AMD ACTIVA: sin GPU utilizable, CLARA corre en la CPU AMD "
              "(objetivo válido)" + (" con zentorch." if plan["zentorch"]
              else "; `pip install zentorch` para acelerarla."))
    return 0


if __name__ == "__main__":
    # Sin argumento de dispositivo: el reparto iGPU+CPU es fijo. Solo diagnostica.
    enable_utf8_stdout()   # los ✓/⚠ del banner reventaban en consolas cp1252
    raise SystemExit(run_doctor())
