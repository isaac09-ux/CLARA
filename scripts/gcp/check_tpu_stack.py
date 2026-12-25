#!/usr/bin/env python3
"""Verifica el stack de inferencia Cloud TPU de CLARA (build-time o runtime en TPU VM).

Modos:
  - Runtime en Cloud TPU VM (default):
      1. Verifica `detect_runtime_profile("tpu")` (TorchTPU o `torch_xla`, `bf16`, sin TRT).
      2. Ejecuta un matmul estático `[8, 64, 64]` en `bfloat16` sobre el dispositivo TPU
         seguido de `sync_device(profile)` y valida valores finitos exactos en CPU.
      3. Confirma `onnxruntime` con `CPUExecutionProvider` y `SessionOptions` paralelo.
      4. Confirma `ffmpeg` con codificador `libx264`.

  - Build-time en contenedor sin chip TPU adjunto (`--build-only`):
      Verifica Python >= 3.11, paquetes `torch` + (`torch.tpu` o `torch_xla`),
      `onnxruntime` (`CPUExecutionProvider`), `ffmpeg` (`libx264`) y `/app/yolo26x-pose.pt`.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def check_ort_cpu_and_ffmpeg_libx264() -> tuple[list[str], str]:
    import onnxruntime as ort
    import device_utils
    import detections_adapter

    eps = list(ort.get_available_providers())
    print("ORT:", ort.__version__, "providers:", eps)
    if "CPUExecutionProvider" not in eps:
        raise RuntimeError(f"CPUExecutionProvider ausente en ONNX Runtime: {eps}")

    so = device_utils.build_ort_session_options(ort, cuda_active=False, parallel_cpu=True)
    if so is None or getattr(so, "intra_op_num_threads", 0) < 1:
        raise RuntimeError("No se pudo construir SessionOptions paralelo para VBallNet en CPU")

    ok_x264, ffmpeg_bin = detections_adapter._probe_libx264_available()
    print("ffmpeg libx264:", ok_x264, "bin:", ffmpeg_bin)
    if not ok_x264 or not ffmpeg_bin:
        raise RuntimeError("ffmpeg con soporte libx264 no disponible en la imagen/host")
    return eps, str(ffmpeg_bin)


def check_tpu_build_only(weights_path: str | None = "/app/yolo26x-pose.pt") -> dict:
    if sys.version_info < (3, 11):
        raise RuntimeError(f"Se requiere Python >= 3.11; encontrado {sys.version}")
    import torch

    has_torchtpu = hasattr(torch, "tpu")
    has_torch_xla = importlib.util.find_spec("torch_xla") is not None
    print(
        "torch:", torch.__version__,
        "has_torchtpu:", has_torchtpu,
        "has_torch_xla_spec:", has_torch_xla,
    )
    if not (has_torchtpu or has_torch_xla):
        raise RuntimeError(
            "Falta runtime TPU en la imagen: instala torch_xla[tpu] o TorchTPU."
        )

    eps, ffmpeg_bin = check_ort_cpu_and_ffmpeg_libx264()

    if weights_path:
        wp = Path(weights_path)
        if not wp.is_file() or wp.stat().st_size < 1_000_000:
            raise RuntimeError(f"Peso YOLO-pose ausente o truncado: {wp}")

    return {
        "mode": "build_only",
        "torch": torch.__version__,
        "has_torchtpu": has_torchtpu,
        "has_torch_xla": has_torch_xla,
        "ort_providers": eps,
        "ffmpeg_bin": ffmpeg_bin,
    }


def check_tpu_live_runtime() -> dict:
    import torch
    from accelerator import detect_runtime_profile, sync_device

    profile = detect_runtime_profile("tpu")
    print("RuntimeProfile:", profile)
    if profile.accelerator != "tpu":
        raise RuntimeError(f"Se esperaba accelerator='tpu', recibido {profile.accelerator!r}")
    if profile.tpu_runtime not in ("torchtpu", "torch_xla"):
        raise RuntimeError(f"tpu_runtime inesperado: {profile.tpu_runtime!r}")
    if profile.use_tensorrt:
        raise RuntimeError("use_tensorrt debe ser False en Cloud TPU")
    if profile.video_encoder != "libx264":
        raise RuntimeError(f"video_encoder esperado 'libx264', recibido {profile.video_encoder!r}")

    # Matmul estático bf16 [8, 64, 64] + barrera de sincronización en TPU
    dtype = torch.bfloat16 if profile.precision == "bf16" else torch.float32
    a = torch.full((8, 64, 64), 0.5, dtype=dtype, device=profile.torch_device)
    b = torch.full((8, 64, 64), 0.25, dtype=dtype, device=profile.torch_device)
    c = torch.matmul(a, b)
    sync_device(profile)
    c_cpu = c.detach().to(device="cpu", dtype=torch.float32)
    if tuple(c_cpu.shape) != (8, 64, 64) or not bool(torch.isfinite(c_cpu).all()):
        raise RuntimeError(f"Matmul TPU inválido: shape={tuple(c_cpu.shape)}")
    # 64 * (0.5 * 0.25) = 8.0 exacto en bf16 y fp32
    max_err = float((c_cpu - 8.0).abs().max().item())
    if max_err > 1e-2:
        raise RuntimeError(f"Resultado numérico inesperado en matmul TPU (max_err={max_err})")
    print(f"TPU static matmul OK: shape={tuple(c_cpu.shape)} dtype={dtype} max_err={max_err}")

    eps, ffmpeg_bin = check_ort_cpu_and_ffmpeg_libx264()
    return {
        "mode": "live_tpu",
        "profile": profile.to_telemetry_dict(),
        "ort_providers": eps,
        "ffmpeg_bin": ffmpeg_bin,
        "matmul_max_err": max_err,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Verifica el stack Cloud TPU de CLARA.")
    p.add_argument(
        "--build-only",
        action="store_true",
        help="Valida paquetes, ORT CPU, libx264 y pesos en build-time sin requerir chip TPU físico.",
    )
    p.add_argument(
        "--weights",
        default="/app/yolo26x-pose.pt",
        help="Ruta a yolo26x-pose.pt para verificación en --build-only (vacío para omitir).",
    )
    args = p.parse_args(argv)
    if args.build_only:
        check_tpu_build_only(args.weights or None)
    else:
        check_tpu_live_runtime()
    print("✓ TPU stack verificado correctamente.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
