"""
Unified Accelerator Runtime Abstraction for CLARA (NVIDIA CUDA + Google Cloud TPU + CPU).

Design invariants:
  1. Zero eager TPU imports: `torch_xla` (and any TPU-only package) is NEVER
     imported at module load time, nor on CPU/CUDA machines lacking TPU hardware
     signals unless `--accelerator tpu` / `CLARA_ACCELERATOR=tpu` is explicitly forced.
  2. Zero NVIDIA regression: when CUDA is active, preserves `fp16`, TensorRT
     engine caching (`use_tensorrt`), ONNX Runtime `CUDAExecutionProvider`
     (`ort_cuda`), and `h264_nvenc` (`video_encoder`).
  3. Native TPU efficiency: defaults to `bf16`, fixed static batching
     (`yolo_batch_size=8`), multi-threaded CPU ONNX Runtime (`ort_cpu_parallel`)
     for VBallNetV4c in parallel with TPU YOLO26x-pose, and `libx264` encoding.
"""
from __future__ import annotations

from dataclasses import dataclass
import glob
import os
import platform
import re
from typing import Any
import urllib.request


VALID_ACCELERATORS = ("auto", "cuda", "tpu", "mps", "cpu")
VALID_VBALLNET_TPU_BACKENDS = ("ort_cpu_parallel", "tpu_xla", "ort_cpu")

_TPU_ENV_SIGNAL_KEYS = (
    "TPU_NAME",
    "TPU_CHIPS_PER_HOST_BOUNDS",
    "TPU_WORKER_ID",
    "TPU_VISIBLE_DEVICES",
    "CLOUD_TPU_TASK_ID",
    "XRT_TPU_CONFIG",
    "TORCHTPU_VISIBLE_DEVICES",
)

_TPU_TYPE_RE = re.compile(r"^(?:v[2-9][a-z0-9]*|ct[2-9][a-z0-9]*|tpu)[-_a-z0-9]*$", re.IGNORECASE)
_GOOGLE_PCI_VENDOR = "0x1ae0"
_GCE_TPU_METADATA_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/attributes/accelerator-type"
)
_gce_tpu_type_cache: tuple[bool, str | None] | None = None
_initialized_xla_cache_dir: str | None = None


@dataclass(frozen=True)
class RuntimeProfile:
    """Resolved execution profile across NVIDIA GPU, Cloud TPU, MPS, and CPU."""
    accelerator: str            # "cuda" | "tpu" | "mps" | "cpu"
    tpu_runtime: str | None     # "torchtpu" | "torch_xla" | None
    torch_device: Any           # torch.device / XLA device handle / str fallback
    precision: str              # "fp16" | "bf16" | "fp32"
    use_tensorrt: bool          # True only on CUDA
    yolo_batch_size: int        # 1 (or group_size) on CUDA/CPU; static B (default 8) on TPU
    vballnet_backend: str       # "ort_cuda" | "ort_cpu_parallel" | "tpu_xla" | "ort_cpu"
    video_encoder: str          # "h264_nvenc" | "libx264"
    device_name: str            # Human-readable GPU, TPU accelerator-type/chip, or CPU

    def to_telemetry_dict(self) -> dict[str, Any]:
        """Additive telemetry fields for `progress.json` and `scouting_data.json`."""
        return {
            "accelerator": self.accelerator,
            "tpu_runtime": self.tpu_runtime,
            "precision": self.precision,
            "video_encoder": self.video_encoder,
            "device_name": self.device_name,
        }


def _get_torch():
    try:
        import torch
        return torch
    except Exception:
        return None


def _get_ort():
    try:
        import onnxruntime as ort
        return ort
    except Exception:
        return None


def resolve_requested_accelerator(
    requested: str | None = "auto",
    *,
    env: dict[str, str] | None = None,
) -> str:
    """Resolve effective accelerator request from explicit flag and `CLARA_ACCELERATOR`.

    Precedence:
      1. Explicit non-`"auto"` `requested` argument (`cuda`, `tpu`, `mps`, `cpu`).
      2. `CLARA_ACCELERATOR` environment variable if set and non-`"auto"`.
      3. `"auto"`.
    """
    env_map = os.environ if env is None else env
    raw_req = "" if requested is None else str(requested).strip().lower()
    raw_env = str(env_map.get("CLARA_ACCELERATOR", "") or "").strip().lower()

    if raw_req and raw_req not in VALID_ACCELERATORS:
        raise ValueError(
            f"Acelerador inválido: {requested!r} "
            f"(válidos: {', '.join(VALID_ACCELERATORS)})"
        )
    if raw_env and raw_env not in VALID_ACCELERATORS:
        raise ValueError(
            f"CLARA_ACCELERATOR inválido: {raw_env!r} "
            f"(válidos: {', '.join(VALID_ACCELERATORS)})"
        )

    if raw_req and raw_req != "auto":
        return raw_req
    if raw_env and raw_env != "auto":
        return raw_env
    return "auto"


def _probe_gce_tpu_accelerator_type(timeout_s: float = 0.25) -> str | None:
    """Query GCE instance metadata `accelerator-type` on Linux VMs (best-effort, cached)."""
    global _gce_tpu_type_cache
    if _gce_tpu_type_cache is not None:
        return _gce_tpu_type_cache[1]

    if os.environ.get("CLARA_SKIP_GCE_METADATA") == "1":
        return None
    if platform.system() != "Linux" and os.environ.get("CLARA_PROBE_GCE_METADATA") != "1":
        _gce_tpu_type_cache = (True, None)
        return None

    tpu_type: str | None = None
    try:
        req = urllib.request.Request(
            _GCE_TPU_METADATA_URL,
            headers={"Metadata-Flavor": "Google"},
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            if getattr(resp, "status", 200) == 200:
                val = resp.read(128).decode("utf-8", errors="ignore").strip()
                if val and _TPU_TYPE_RE.match(val):
                    tpu_type = val
    except Exception:
        tpu_type = None

    _gce_tpu_type_cache = (True, tpu_type)
    return tpu_type


def _reset_gce_metadata_cache() -> None:
    global _gce_tpu_type_cache
    _gce_tpu_type_cache = None


def _find_tpu_device_nodes() -> list[str]:
    """Detect Linux TPU device nodes (`/dev/accel[0-9]*` or Google VFIO `/dev/vfio/[0-9]*`).

    Ignores `/dev/vfio/vfio` (generic kernel VFIO control node present on non-TPU hosts).
    """
    nodes: list[str] = []
    try:
        for p in sorted(glob.glob("/dev/accel*")):
            base = os.path.basename(p)
            if len(base) > len("accel") and base[len("accel"):].isdigit():
                nodes.append(p)
    except Exception:
        pass
    if nodes:
        return nodes

    try:
        vfio_groups = [
            p for p in sorted(glob.glob("/dev/vfio/*"))
            if os.path.basename(p).isdigit()
        ]
    except Exception:
        vfio_groups = []

    if not vfio_groups:
        return []

    # On real Linux systems with /sys/bus/pci/devices, confirm Google PCI vendor (0x1ae0)
    # so GPU passthrough VFIO groups on non-TPU hosts are never mistaken for TPUs.
    pci_vendors_glob = "/sys/bus/pci/devices/*/vendor"
    try:
        vendor_files = glob.glob(pci_vendors_glob)
    except Exception:
        vendor_files = []

    if not vendor_files:
        return vfio_groups

    for vf in vendor_files:
        try:
            with open(vf, encoding="utf-8") as fh:
                if fh.read().strip().lower() == _GOOGLE_PCI_VENDOR:
                    return vfio_groups
        except OSError:
            continue
    return []


def detect_tpu_environment_signal(
    *,
    env: dict[str, str] | None = None,
    probe_metadata: bool | None = None,
) -> str | None:
    """Return a non-empty signal/name if TPU hardware or TPU environment is present, else None.

    Guards lazy `torch_xla` imports so CPU/GPU hosts with `torch_xla` accidentally
    installed never hang initializing PJRT.
    """
    env_map = os.environ if env is None else env

    pjrt = str(env_map.get("PJRT_DEVICE", "") or "").strip()
    if pjrt.upper() == "TPU":
        tpu_type = str(env_map.get("TPU_ACCELERATOR_TYPE", "") or "").strip()
        tpu_name = str(env_map.get("TPU_NAME", "") or "").strip()
        return tpu_type or tpu_name or "Cloud TPU (PJRT_DEVICE=TPU)"

    for key in _TPU_ENV_SIGNAL_KEYS:
        val = str(env_map.get(key, "") or "").strip()
        if val:
            tpu_type = str(env_map.get("TPU_ACCELERATOR_TYPE", "") or "").strip()
            return tpu_type or (val if key == "TPU_NAME" else f"Cloud TPU ({key})")

    tpu_type_env = str(env_map.get("TPU_ACCELERATOR_TYPE", "") or "").strip()
    if tpu_type_env and _TPU_TYPE_RE.match(tpu_type_env):
        return tpu_type_env

    dev_nodes = _find_tpu_device_nodes()
    if dev_nodes:
        # Try enriching device name with GCE accelerator-type if allowed
        do_meta = (env is None) if probe_metadata is None else bool(probe_metadata)
        meta_type = _probe_gce_tpu_accelerator_type() if do_meta else None
        return meta_type or f"Cloud TPU ({dev_nodes[0]})"

    do_meta = (env is None) if probe_metadata is None else bool(probe_metadata)
    if do_meta:
        meta_type = _probe_gce_tpu_accelerator_type()
        if meta_type:
            return f"Cloud TPU ({meta_type})"

    return None


def _probe_torchtpu(torch_mod, signal_label: str | None, *, forced: bool) -> tuple[Any, str] | None:
    """Check native TorchTPU (`torch.tpu` / `torch.device('tpu')`) availability."""
    if torch_mod is None:
        return None
    tpu_ns = getattr(torch_mod, "tpu", None)
    if tpu_ns is None:
        return None

    is_avail_fn = getattr(tpu_ns, "is_available", None)
    if callable(is_avail_fn):
        try:
            if not bool(is_avail_fn()):
                return None
        except Exception:
            return None
    elif not (signal_label or forced):
        return None

    dev: Any = "tpu:0"
    device_ctor = getattr(torch_mod, "device", None)
    if callable(device_ctor):
        try:
            dev = device_ctor("tpu", 0)
        except Exception:
            try:
                dev = device_ctor("tpu")
            except Exception:
                return None

    dev_name = None
    get_name = getattr(tpu_ns, "get_device_name", None)
    if callable(get_name):
        try:
            dev_name = get_name(0)
        except Exception:
            try:
                dev_name = get_name()
            except Exception:
                dev_name = None

    resolved_name = str(dev_name or signal_label or "Google Cloud TPU (TorchTPU)")
    return dev, resolved_name


def _probe_torch_xla(signal_label: str | None, *, forced: bool) -> tuple[Any, str] | None:
    """Lazily import `torch_xla` ONLY when TPU signal exists or `--accelerator tpu` is forced."""
    if not (signal_label or forced):
        return None
    try:
        import torch_xla  # type: ignore[import]
    except Exception:
        return None

    dev = None
    dev_fn = getattr(torch_xla, "device", None)
    if callable(dev_fn):
        try:
            dev = dev_fn()
        except Exception:
            dev = None

    xm = None
    if dev is None:
        try:
            from torch_xla.core import xla_model as xm  # type: ignore[import]
            xla_dev_fn = getattr(xm, "xla_device", None)
            if callable(xla_dev_fn):
                dev = xla_dev_fn()
        except Exception:
            dev = None

    if dev is None:
        return None

    # Guard against PJRT CPU fallback when running in auto mode without real TPU
    hw_kind = None
    try:
        if xm is None:
            from torch_xla.core import xla_model as xm  # type: ignore[import]
        hw_fn = getattr(xm, "xla_device_hw", None)
        if callable(hw_fn):
            hw_kind = str(hw_fn(dev) or "").upper()
    except Exception:
        hw_kind = None

    if hw_kind and hw_kind not in ("TPU", "XLA"):
        if not forced:
            return None
        raise RuntimeError(
            f"torch_xla inicializó dispositivo '{hw_kind}' en lugar de TPU "
            "(verifica PJRT_DEVICE=TPU y acceso a los chips TPU)."
        )

    dev_name = signal_label
    if not dev_name or dev_name.startswith("Cloud TPU (PJRT_DEVICE"):
        meta_type = _probe_gce_tpu_accelerator_type()
        if meta_type:
            dev_name = f"Cloud TPU ({meta_type})"
    resolved_name = str(dev_name or (f"Cloud TPU ({hw_kind})" if hw_kind else "Google Cloud TPU (XLA)"))
    return dev, resolved_name


def probe_nvenc_available() -> bool:
    """Return True if ffmpeg + h264_nvenc micro-probe succeeds on this host."""
    try:
        import detections_adapter
        ok, _ = detections_adapter._probe_nvenc_available()
        return bool(ok)
    except Exception:
        return False


def _ort_has_cuda_ep() -> bool:
    ort = _get_ort()
    if ort is None:
        return False
    try:
        return "CUDAExecutionProvider" in set(ort.get_available_providers())
    except Exception:
        return False


def _tensorrt_available() -> bool:
    try:
        import tensorrt as trt  # type: ignore[import]
        return bool(trt is not None and getattr(trt, "__version__", None))
    except Exception:
        return False


def _cpu_device_name() -> str:
    try:
        import device_utils
        cpu = device_utils.detect_cpu()
        brand = str(cpu.get("brand") or "").strip()
        if brand:
            return brand
    except Exception:
        pass
    return platform.processor() or platform.machine() or "CPU"


def _make_torch_device(torch_mod, spec: str) -> Any:
    if torch_mod is not None and callable(getattr(torch_mod, "device", None)):
        try:
            return torch_mod.device(spec)
        except Exception:
            return spec
    return spec


def detect_runtime_profile(
    requested: str | None = "auto",
    *,
    yolo_half: bool = True,
    yolo_trt: bool = True,
    yolo_group_size: int = 1,
    tpu_batch_size: int = 8,
    tpu_fp32: bool = False,
    vballnet_tpu_backend: str = "ort_cpu_parallel",
    nvenc_available: bool | None = None,
    trt_available: bool | None = None,
    ort_cuda_available: bool | None = None,
    env: dict[str, str] | None = None,
    probe_metadata: bool | None = None,
) -> RuntimeProfile:
    """Resolve unified `RuntimeProfile` across CUDA, Cloud TPU, MPS, and CPU.

    Priority in `auto` mode:
      1. NVIDIA CUDA (`torch.cuda.is_available()`)
      2. Google Cloud TPU:
         a) Native TorchTPU (`torch.tpu`)
         b) PyTorch/XLA (`torch_xla`), lazily imported ONLY when TPU hardware/env
            signals exist (`PJRT_DEVICE=TPU`, `TPU_NAME`, `/dev/accel*`, `/dev/vfio/*`,
            or GCE metadata `accelerator-type`).
      3. Apple MPS (`torch.backends.mps.is_available()`)
      4. CPU
    """
    eff_req = resolve_requested_accelerator(requested, env=env)
    if isinstance(tpu_batch_size, bool) or int(tpu_batch_size) < 1:
        raise ValueError(f"tpu_batch_size debe ser >= 1 (recibido: {tpu_batch_size!r})")
    if vballnet_tpu_backend not in VALID_VBALLNET_TPU_BACKENDS:
        raise ValueError(
            f"vballnet_tpu_backend inválido: {vballnet_tpu_backend!r} "
            f"(válidos: {', '.join(VALID_VBALLNET_TPU_BACKENDS)})"
        )

    torch_mod = _get_torch()

    # ── 1. Explicit CPU override ──────────────────────────────────────────
    if eff_req == "cpu":
        return RuntimeProfile(
            accelerator="cpu",
            tpu_runtime=None,
            torch_device=_make_torch_device(torch_mod, "cpu"),
            precision="fp32",
            use_tensorrt=False,
            yolo_batch_size=max(1, int(yolo_group_size)),
            vballnet_backend="ort_cpu",
            video_encoder="libx264",
            device_name=_cpu_device_name(),
        )

    # ── 2. NVIDIA CUDA ────────────────────────────────────────────────────
    cuda_ok = False
    if torch_mod is not None:
        try:
            cuda_ok = bool(torch_mod.cuda.is_available())
        except Exception:
            cuda_ok = False

    if eff_req == "cuda" or (eff_req == "auto" and cuda_ok):
        if not cuda_ok:
            raise RuntimeError(
                "Se solicitó --accelerator cuda (o CLARA_ACCELERATOR=cuda), "
                "pero torch.cuda.is_available() es False. Verifica drivers NVIDIA y PyTorch CUDA."
            )
        gpu_name = "NVIDIA CUDA GPU"
        try:
            name = torch_mod.cuda.get_device_name(0)
            if name:
                gpu_name = str(name)
        except Exception:
            pass

        has_trt = _tensorrt_available() if trt_available is None else bool(trt_available)
        use_trt = bool(yolo_trt and yolo_half and has_trt)
        eff_prec = "fp16" if (yolo_half or use_trt) else "fp32"
        has_ort_cuda = _ort_has_cuda_ep() if ort_cuda_available is None else bool(ort_cuda_available)
        has_nvenc = probe_nvenc_available() if nvenc_available is None else bool(nvenc_available)

        return RuntimeProfile(
            accelerator="cuda",
            tpu_runtime=None,
            torch_device=_make_torch_device(torch_mod, "cuda:0"),
            precision=eff_prec,
            use_tensorrt=use_trt,
            yolo_batch_size=max(1, int(yolo_group_size)),
            vballnet_backend="ort_cuda" if has_ort_cuda else "ort_cpu",
            video_encoder="h264_nvenc" if has_nvenc else "libx264",
            device_name=gpu_name,
        )

    # ── 3. Google Cloud TPU (TorchTPU -> torch_xla) ───────────────────────
    if eff_req in ("tpu", "auto"):
        forced_tpu = (eff_req == "tpu")
        tpu_signal = detect_tpu_environment_signal(env=env, probe_metadata=probe_metadata)

        # 3a. Native TorchTPU first
        torchtpu_hit = _probe_torchtpu(torch_mod, tpu_signal, forced=forced_tpu)
        if torchtpu_hit is not None:
            tpu_dev, tpu_name = torchtpu_hit
            return RuntimeProfile(
                accelerator="tpu",
                tpu_runtime="torchtpu",
                torch_device=tpu_dev,
                precision="fp32" if tpu_fp32 else "bf16",
                use_tensorrt=False,
                yolo_batch_size=int(tpu_batch_size),
                vballnet_backend=vballnet_tpu_backend,
                video_encoder="libx264",
                device_name=tpu_name,
            )

        # 3b. PyTorch/XLA (`torch_xla`), guarded by TPU signal when auto
        xla_hit = _probe_torch_xla(tpu_signal, forced=forced_tpu)
        if xla_hit is not None:
            xla_dev, tpu_name = xla_hit
            return RuntimeProfile(
                accelerator="tpu",
                tpu_runtime="torch_xla",
                torch_device=xla_dev,
                precision="fp32" if tpu_fp32 else "bf16",
                use_tensorrt=False,
                yolo_batch_size=int(tpu_batch_size),
                vballnet_backend=vballnet_tpu_backend,
                video_encoder="libx264",
                device_name=tpu_name,
            )

        if forced_tpu:
            raise RuntimeError(
                "Se solicitó --accelerator tpu (o CLARA_ACCELERATOR=tpu), pero no hay "
                "ningún runtime TPU utilizable (ni TorchTPU nativo ni torch_xla con "
                "dispositivo TPU activo). Instala torch_xla[tpu] / TorchTPU y verifica "
                "PJRT_DEVICE=TPU o los dispositivos /dev/accel* · /dev/vfio/*."
            )

    # ── 4. Apple MPS ──────────────────────────────────────────────────────
    mps_ok = False
    if torch_mod is not None:
        try:
            mps_ns = getattr(torch_mod.backends, "mps", None)
            mps_ok = bool(mps_ns is not None and mps_ns.is_available())
        except Exception:
            mps_ok = False

    if eff_req == "mps" or (eff_req == "auto" and mps_ok):
        if not mps_ok:
            raise RuntimeError(
                "Se solicitó --accelerator mps, pero torch.backends.mps.is_available() es False."
            )
        return RuntimeProfile(
            accelerator="mps",
            tpu_runtime=None,
            torch_device=_make_torch_device(torch_mod, "mps"),
            precision="fp32",
            use_tensorrt=False,
            yolo_batch_size=max(1, int(yolo_group_size)),
            vballnet_backend="ort_cpu",
            video_encoder="libx264",
            device_name="Apple Silicon GPU (MPS)",
        )

    # ── 5. CPU fallback ───────────────────────────────────────────────────
    return RuntimeProfile(
        accelerator="cpu",
        tpu_runtime=None,
        torch_device=_make_torch_device(torch_mod, "cpu"),
        precision="fp32",
        use_tensorrt=False,
        yolo_batch_size=max(1, int(yolo_group_size)),
        vballnet_backend="ort_cpu",
        video_encoder="libx264",
        device_name=_cpu_device_name(),
    )


def sync_device(profile: RuntimeProfile | None) -> None:
    """Synchronize accelerator execution barrier (`cuda`, `torchtpu`, `torch_xla`, or no-op)."""
    if profile is None:
        return
    accel = profile.accelerator
    if accel == "cuda":
        torch_mod = _get_torch()
        if torch_mod is not None:
            try:
                if torch_mod.cuda.is_available():
                    try:
                        torch_mod.cuda.synchronize(profile.torch_device)
                    except TypeError:
                        torch_mod.cuda.synchronize()
            except Exception:
                pass
        return

    if accel == "tpu":
        if profile.tpu_runtime == "torchtpu":
            torch_mod = _get_torch()
            tpu_ns = getattr(torch_mod, "tpu", None) if torch_mod is not None else None
            sync_fn = getattr(tpu_ns, "synchronize", None) if tpu_ns is not None else None
            if callable(sync_fn):
                sync_fn()
            return

        # torch_xla: prefer modern `torch_xla.sync()`, fall back to `xm.mark_step()`
        import torch_xla  # type: ignore[import]
        sync_fn = getattr(torch_xla, "sync", None)
        if callable(sync_fn):
            sync_fn()
            return
        from torch_xla.core import xla_model as xm  # type: ignore[import]
        mark_step = getattr(xm, "mark_step", None)
        if callable(mark_step):
            mark_step()
        return


def configure_tpu_persistent_cache(
    profile: RuntimeProfile | None,
    cache_dir: str | os.PathLike[str] | None = None,
    *,
    env: dict[str, str] | None = None,
) -> str | None:
    """Configure persistent XLA compilation cache on disk so Spot TPU runs skip cold recompiles.

    Resolves directory from `cache_dir` -> `$CLARA_XLA_CACHE_DIR` -> `$XLA_PERSISTENT_CACHE_PATH`.
    Sets `XLA_PERSISTENT_CACHE_PATH` and invokes `torch_xla.runtime.initialize_cache` once per
    process (idempotent; `torch_xla` raises if initialized twice with different paths).
    """
    global _initialized_xla_cache_dir
    if profile is None or profile.accelerator != "tpu":
        return None

    env_map = os.environ if env is None else env
    raw_dir = (
        str(cache_dir).strip()
        if cache_dir is not None and str(cache_dir).strip()
        else str(
            env_map.get("CLARA_XLA_CACHE_DIR")
            or env_map.get("XLA_PERSISTENT_CACHE_PATH")
            or ""
        ).strip()
    )
    if not raw_dir:
        return None

    resolved = os.path.abspath(raw_dir)
    try:
        os.makedirs(resolved, exist_ok=True)
    except OSError:
        return None

    os.environ["XLA_PERSISTENT_CACHE_PATH"] = resolved
    if _initialized_xla_cache_dir is not None:
        return _initialized_xla_cache_dir

    if profile.tpu_runtime == "torch_xla":
        try:
            import torch_xla  # type: ignore[import]
            rt_mod = getattr(torch_xla, "runtime", None)
            if rt_mod is None:
                import torch_xla.runtime as rt_mod  # type: ignore[import]
            init_fn = getattr(rt_mod, "initialize_cache", None)
            if callable(init_fn):
                init_fn(resolved, readonly=False)
        except Exception:
            pass

    _initialized_xla_cache_dir = resolved
    return resolved


def recommended_ort_cpu_parallel_threads(env: dict[str, str] | None = None) -> tuple[int, int]:
    """Return `(intra_op_num_threads, inter_op_num_threads)` for `ort_cpu_parallel` on TPU hosts.

    Cloud TPU VMs provide 24–180 host vCPUs. VBallNetV4c is a <1 MB 288x512 conv net;
    4–8 intra-op threads with `allow_spinning=0` maximizes throughput without futex
    spin contention against the TPU compilation/feeding worker and frame decoder.
    """
    env_map = os.environ if env is None else env
    raw = str(env_map.get("CLARA_ORT_CPU_THREADS", "") or "").strip()
    if raw:
        try:
            val = max(1, int(raw))
            return (val, 1)
        except ValueError:
            pass
    ncpu = os.cpu_count() or 4
    intra = max(2, min(8, ncpu // 2))
    return (intra, 1)
