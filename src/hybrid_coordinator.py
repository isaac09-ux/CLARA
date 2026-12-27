#!/usr/bin/env python3
"""
hybrid_coordinator.py — Orquestación híbrida en paralelo Cloud TPU + NVIDIA L4 por partido.

Reparto de silicio en una misma corrida (cero degradación de pesos, resolución ni tracking):
  • **Cloud TPU Worker (`--accelerator tpu --hybrid-sync-uri <gs://...|dir>`)**:
      Dedica el 100% de sus MXUs a `yolo26x-pose.pt` en lotes fijos `bfloat16` `[B, 3, H, W]`
      (con `LetterBox` + reescalado dentro del grafo XLA y 0 forwards de balón en CPU),
      corre `BYTETracker` / `Deep OC-SORT` continuo cuadro a cuadro + cosecha de dorsales,
      fusiona al terminar el bucle el caché `VBallNetV4c` verificado por SHA-256 producido en
      paralelo por la NVIDIA L4, ejecuta física/Kalman/OCR Vertex AI, escribe `scouting_data.json`
      y publica `render_manifest.json` para que la L4 codifique `annotated.mp4` en `h264_nvenc`.

  • **NVIDIA L4 Worker (`python src/hybrid_coordinator.py nvidia-worker ...`)**:
      1. Ejecuta `VBallNetV4c` FP32 al 100% en `CUDAExecutionProvider` (sin contención con YOLO)
         en paralelo con la TPU y publica atómicamente `vballnet_cache.json` verificado por SHA-256.
      2. Espera `render_manifest.json` de la TPU, verifica `video_sha256` y renderiza
         `annotated.mp4` por hardware en `h264_nvenc` (`-preset p2`).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

_SRC_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SRC_DIR.parent
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


VBALLNET_ARTIFACT_NAME = "vballnet_cache.json"
RENDER_MANIFEST_NAME = "render_manifest.json"
NVIDIA_DONE_NAME = "nvidia_worker_done.json"


def is_gcs_uri(uri_or_path: str | Path) -> bool:
    return str(uri_or_path).strip().startswith("gs://")


def join_sync_target(base_uri_or_dir: str | Path, filename: str) -> str:
    base = str(base_uri_or_dir).strip().rstrip("/\\")
    if is_gcs_uri(base):
        return f"{base}/{filename}"
    return str(Path(base) / filename)


def publish_file_atomic(local_src: str | Path, target_uri_or_path: str) -> None:
    """Publica `local_src` de forma atómica en disco local o en Google Cloud Storage (`gs://`)."""
    src_p = Path(local_src)
    if not src_p.is_file():
        raise FileNotFoundError(f"Archivo fuente inexistente para publicar: {src_p}")

    if is_gcs_uri(target_uri_or_path):
        cmd = ["gcloud", "storage", "cp", str(src_p), target_uri_or_path, "--quiet"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(
                f"Falló subida a GCS ({target_uri_or_path}): {(res.stderr or res.stdout).strip()}"
            )
        return

    dst_p = Path(target_uri_or_path)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst_p.parent / f".{dst_p.name}.{os.getpid()}.tmp"
    shutil.copy2(src_p, tmp_dst)
    os.replace(tmp_dst, dst_p)


def try_fetch_file(source_uri_or_path: str, local_dst: str | Path) -> bool:
    """Intenta traer `source_uri_or_path` (local o `gs://`) a `local_dst`. True si ya existe."""
    dst_p = Path(local_dst)
    dst_p.parent.mkdir(parents=True, exist_ok=True)

    if is_gcs_uri(source_uri_or_path):
        tmp_dst = dst_p.parent / f".{dst_p.name}.{os.getpid()}.fetch.tmp"
        try:
            res = subprocess.run(
                ["gcloud", "storage", "cp", source_uri_or_path, str(tmp_dst), "--quiet"],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0 and tmp_dst.is_file() and tmp_dst.stat().st_size > 0:
                os.replace(tmp_dst, dst_p)
                return True
        finally:
            try:
                tmp_dst.unlink(missing_ok=True)
            except OSError:
                pass
        return False

    src_p = Path(source_uri_or_path)
    if not src_p.is_file() or src_p.stat().st_size == 0:
        return False
    if src_p.resolve() != dst_p.resolve():
        tmp_dst = dst_p.parent / f".{dst_p.name}.{os.getpid()}.copy.tmp"
        shutil.copy2(src_p, tmp_dst)
        os.replace(tmp_dst, dst_p)
    return True


def publish_json_atomic(payload: dict[str, Any], target_uri_or_path: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".json", delete=False
    ) as tf:
        tmp_path = Path(tf.name)
        json.dump(payload, tf, allow_nan=False)
        tf.flush()
    try:
        publish_file_atomic(tmp_path, target_uri_or_path)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def await_and_load_hybrid_vballnet_cache(
    sync_uri_or_dir: str | Path,
    *,
    local_staging_dir: str | Path,
    video_path: str | Path,
    vballnet_model: str | Path,
    threshold: float,
    stride: int,
    pred_step: int,
    expected_frames: int,
    video_sha256: str | None,
    video_bytes: int | None,
    model_sha256: str | None,
    model_bytes: int | None,
    timeout_s: float = 3600.0,
    poll_interval_s: float = 2.0,
) -> dict[str, Any]:
    """Espera y verifica por SHA-256 el artefacto `vballnet_cache.json` generado en paralelo por NVIDIA L4."""
    import clara

    remote_target = join_sync_target(sync_uri_or_dir, VBALLNET_ARTIFACT_NAME)
    local_cache = Path(local_staging_dir) / VBALLNET_ARTIFACT_NAME
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    t0 = time.perf_counter()

    while True:
        if try_fetch_file(remote_target, local_cache):
            entry = clara._load_vballnet_cache(
                video_path,
                vballnet_model,
                threshold,
                stride,
                cache_path=local_cache,
                pred_step=pred_step,
                return_meta=True,
                expected_frames=expected_frames,
                video_sha256=video_sha256,
                video_bytes=video_bytes,
                model_sha256=model_sha256,
                model_bytes=model_bytes,
            )
            if entry is not None:
                wait_s = time.perf_counter() - t0
                dets = entry.get("detections") or []
                providers = (entry.get("model_meta") or {}).get("providers") or []
                print(
                    f"[Hybrid TPU+NVIDIA] VBallNet recibido de NVIDIA L4 y verificado por SHA-256: "
                    f"{len(dets)} detecciones (providers={providers}, espera post-loop={wait_s:.2f}s)"
                )
                entry["hybrid_wait_s"] = round(wait_s, 3)
                return entry
            raise RuntimeError(
                f"El artefacto híbrido VBallNet en '{remote_target}' NO pasó la verificación "
                f"criptográfica SHA-256 / contrato para video='{Path(video_path).name}' y "
                f"modelo='{Path(vballnet_model).name}'."
            )

        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timeout ({timeout_s}s) esperando '{remote_target}' del worker NVIDIA L4."
            )
        time.sleep(max(0.05, float(poll_interval_s)))


def build_render_manifest(
    *,
    video_sha256: str | None,
    video_bytes: int | None,
    total_frames: int,
    annotate_requested: bool,
    filtered_tracks: dict[int, list[dict[str, Any]]],
    ball_track: list[dict[str, Any]],
    dorsals: dict[int, int | None] | None,
) -> dict[str, Any]:
    """Serializa sólo las cajas mínimas y trayectoria de balón para `annotate_video` en NVIDIA NVENC."""
    compact_tracks: dict[str, list[dict[str, Any]]] = {}
    for tid, samples in (filtered_tracks or {}).items():
        compact_samples = []
        for s in samples:
            bb = s.get("bbox")
            fr = s.get("frame")
            if bb is not None and fr is not None:
                entry: dict[str, Any] = {
                    "frame": int(fr),
                    "bbox": [round(float(x), 2) for x in bb],
                }
                if "_fragment" in s:
                    entry["_fragment"] = s["_fragment"]
                compact_samples.append(entry)
        compact_tracks[str(int(tid))] = compact_samples

    compact_ball = [
        {
            "frame": int(b["frame"]),
            "img_x": float(b["img_x"]),
            "img_y": float(b["img_y"]),
            **(
                {"is_interpolated": True}
                if b.get("is_interpolated")
                else {}
            ),
            **(
                {"play_state": b["play_state"]}
                if "play_state" in b
                else {}
            ),
        }
        for b in (ball_track or [])
        if b.get("img_x") is not None and b.get("img_y") is not None
    ]

    compact_dorsals = (
        {str(int(k)): (int(v) if v is not None else None) for k, v in dorsals.items()}
        if dorsals is not None
        else None
    )

    return {
        "schema": "clara_hybrid_render_v1",
        "video_sha256": video_sha256,
        "video_bytes": video_bytes,
        "total_frames": int(total_frames),
        "annotate_requested": bool(annotate_requested),
        "filtered_tracks": compact_tracks,
        "ball_track": compact_ball,
        "dorsals": compact_dorsals,
    }


def publish_render_manifest(
    sync_uri_or_dir: str | Path,
    manifest: dict[str, Any],
) -> str:
    target = join_sync_target(sync_uri_or_dir, RENDER_MANIFEST_NAME)
    publish_json_atomic(manifest, target)
    print(f"[Hybrid TPU+NVIDIA] Manifiesto de render publicado para NVIDIA NVENC: {target}")
    return target


def run_nvidia_hybrid_worker(
    video_path: str | Path,
    vballnet_model: str | Path,
    sync_uri_or_dir: str | Path,
    output_dir: str | Path,
    *,
    vballnet_threshold: float = 0.5,
    vballnet_stride: int = 1,
    vballnet_pred_step: int = 1,
    expect_nvenc_render: bool = True,
    wait_timeout_s: float = 7200.0,
    poll_interval_s: float = 2.0,
    require_cuda_ep: bool = True,
) -> dict[str, Any]:
    """Ejecuta el worker NVIDIA L4 de una corrida híbrida TPU + NVIDIA:
      1. `VBallNetV4c` / `V1` en CUDA y publicación atómica de `vballnet_cache.json`.
      2. Espera de `render_manifest.json` de la TPU y codificación `annotated.mp4` con `h264_nvenc`.
    """
    import ball_vballnet
    import clara
    import detections_adapter

    vp = Path(video_path)
    mp = Path(vballnet_model)
    out_p = Path(output_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    if not vp.is_file():
        raise FileNotFoundError(f"Video no encontrado en worker NVIDIA: {vp}")
    if not mp.is_file():
        raise FileNotFoundError(f"Modelo VBallNet no encontrado en worker NVIDIA: {mp}")

    v_sha, v_bytes = clara._hash_file_sha256_and_size(vp)
    m_sha, m_bytes = clara._hash_file_sha256_and_size(mp)

    # ── Fase 1: Inferencia dedicada VBallNet en GPU NVIDIA (CUDAExecutionProvider) ──
    checkpoint_args = {}
    uri = os.environ.get("CLARA_H17_BALL_URI")
    if uri and os.environ.get("CLARA_H17_BENCH") == "1":
        from spot_checkpoint import image_identity
        checkpoint_args["checkpoint"] = (uri, dict(
            **image_identity(os.environ), video=v_sha, model=m_sha, threshold=vballnet_threshold,
            stride=vballnet_stride, pred_step=vballnet_pred_step, worker="h17-ball"))
    t0_vb = time.perf_counter()
    raw_dets, meta = ball_vballnet.detect_balls_with_metadata(
        str(vp),
        str(mp),
        threshold=float(vballnet_threshold),
        stride=int(vballnet_stride),
        pred_step=int(vballnet_pred_step),
        device="cuda",
        file_sha256=m_sha,
        file_bytes=m_bytes,
        verbose=True,
        **checkpoint_args,
    )
    dt_vb = time.perf_counter() - t0_vb

    model_meta = meta.get("model_meta") or {}
    providers = list(model_meta.get("providers") or [])
    if require_cuda_ep and "CUDAExecutionProvider" not in providers:
        raise RuntimeError(
            f"Worker híbrido NVIDIA requiere CUDAExecutionProvider para VBallNet; "
            f"activos={providers}"
        )
    if meta.get("decode_complete") is not True:
        raise RuntimeError(
            f"Decodificación incompleta en worker NVIDIA VBallNet: "
            f"decoded={meta.get('decoded_frames')} vs expected={meta.get('expected_frames')}"
        )

    local_cache_file = out_p / VBALLNET_ARTIFACT_NAME
    ok_saved = clara._save_vballnet_cache(
        str(vp),
        str(mp),
        float(vballnet_threshold),
        int(vballnet_stride),
        raw_dets,
        cache_path=local_cache_file,
        pred_step=int(vballnet_pred_step),
        model_meta=model_meta,
        eligible_frames=meta.get("eligible_frames"),
        admitted_frames=meta.get("admitted_frames"),
        decoded_frames=meta.get("decoded_frames"),
        expected_frames=meta.get("expected_frames"),
        video_sha256=v_sha,
        video_bytes=v_bytes,
        model_sha256=m_sha,
        model_bytes=m_bytes,
    )
    if not ok_saved:
        raise RuntimeError("No se pudo serializar/validar vballnet_cache.json en worker NVIDIA.")

    cache_target = join_sync_target(sync_uri_or_dir, VBALLNET_ARTIFACT_NAME)
    publish_file_atomic(local_cache_file, cache_target)
    decoded_n = int(meta.get("decoded_frames") or 0)
    replayed = int(meta.get("replayed_frames", 0))
    vb_fps = None if replayed else round(decoded_n / max(dt_vb, 1e-6), 2)
    print(
        f"[Hybrid NVIDIA] VBallNet publicado ({len(raw_dets)} detecciones en {dt_vb:.2f}s "
        f"= {vb_fps} fps, providers={providers}) -> {cache_target}",
        flush=True,
    )

    # ── Fase 2: Renderizado hardware h264_nvenc tras recibir tracks de la Cloud TPU ──
    annotated_out: str | None = None
    dt_nvenc = 0.0
    if expect_nvenc_render:
        manifest_target = join_sync_target(sync_uri_or_dir, RENDER_MANIFEST_NAME)
        local_manifest = out_p / RENDER_MANIFEST_NAME
        deadline = time.monotonic() + max(0.1, float(wait_timeout_s))
        while not try_fetch_file(manifest_target, local_manifest):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timeout ({wait_timeout_s}s) esperando '{manifest_target}' de la Cloud TPU."
                )
            time.sleep(max(0.05, float(poll_interval_s)))

        manifest = json.loads(local_manifest.read_text(encoding="utf-8"))
        if manifest.get("video_sha256") != v_sha:
            raise RuntimeError(
                f"SHA-256 de video en render_manifest ({manifest.get('video_sha256')}) "
                f"no coincide con el video en worker NVIDIA ({v_sha})."
            )

        if manifest.get("annotate_requested", True):
            tracks_by_id = {
                int(tid): samples
                for tid, samples in (manifest.get("filtered_tracks") or {}).items()
            }
            ball_track = manifest.get("ball_track") or []
            raw_dorsals = manifest.get("dorsals")
            dorsals = (
                {int(k): v for k, v in raw_dorsals.items()}
                if isinstance(raw_dorsals, dict)
                else None
            )
            t0_nv = time.perf_counter()
            annotated_out = detections_adapter.annotate_video(
                str(vp),
                tracks_by_id,
                ball_track,
                str(out_p / "annotated.mp4"),
                dorsals=dorsals,
                video_encoder="h264_nvenc",
            )
            dt_nvenc = time.perf_counter() - t0_nv

    summary = {
        "role": "nvidia_hybrid_worker",
        "video_sha256": v_sha,
        "vballnet_model_sha256": m_sha,
        "vballnet_providers": providers,
        "vballnet_detections": len(raw_dets),
        "vballnet_elapsed_s": round(dt_vb, 3),
        "vballnet_fps": vb_fps,
        "replayed_frames": replayed,
        "annotated_path": annotated_out,
        "nvenc_render_s": round(dt_nvenc, 3),
    }
    publish_json_atomic(summary, join_sync_target(sync_uri_or_dir, NVIDIA_DONE_NAME))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Coordinador de worker NVIDIA L4 para corridas híbridas TPU + NVIDIA en CLARA."
    )
    sub = parser.add_subparsers(dest="subcmd", required=True)

    p_nv = sub.add_parser(
        "nvidia-worker",
        help="Corre VBallNetV4c en CUDA y renderiza annotated.mp4 en h264_nvenc en paralelo con la TPU.",
    )
    p_nv.add_argument("video", help="Ruta local al video preprocesado (_clara.mp4).")
    p_nv.add_argument("--vballnet-model", required=True, help="Ruta al checkpoint .onnx de VBallNet.")
    p_nv.add_argument("--sync-uri", required=True, help="Carpeta local o URI gs://.../.hybrid de sincronización.")
    p_nv.add_argument("--out", required=True, help="Directorio local de salida para annotated.mp4.")
    p_nv.add_argument("--vballnet-threshold", type=float, default=0.5)
    p_nv.add_argument("--vballnet-stride", type=int, default=1)
    p_nv.add_argument("--vballnet-pred-step", type=int, choices=[1, 3], default=1)
    p_nv.add_argument("--skip-nvenc-render", action="store_true",
                      help="Solo publica vballnet_cache.json y termina (cuando la corrida usa --no-annotate).")
    p_nv.add_argument("--wait-timeout", type=float, default=7200.0,
                      help="Segundos máximos esperando render_manifest.json de la TPU (default: 7200).")
    p_nv.add_argument("--allow-cpu-ort", action="store_true",
                      help="Solo para pruebas en CI sin GPU física.")

    args = parser.parse_args(argv)
    if args.subcmd == "nvidia-worker":
        run_nvidia_hybrid_worker(
            args.video,
            args.vballnet_model,
            args.sync_uri,
            args.out,
            vballnet_threshold=args.vballnet_threshold,
            vballnet_stride=args.vballnet_stride,
            vballnet_pred_step=args.vballnet_pred_step,
            expect_nvenc_render=not args.skip_nvenc_render,
            wait_timeout_s=args.wait_timeout,
            require_cuda_ep=not args.allow_cpu_ort,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
