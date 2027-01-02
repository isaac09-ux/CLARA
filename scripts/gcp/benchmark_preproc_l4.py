#!/usr/bin/env python3
"""Benchmark A/B real en GPU (NVIDIA L4 / T4 / G4 / CPU) para video_preprocessor v2.

Compara lado a lado sobre el mismo hardware y exactamente los mismos videos:
  - Baseline v1 (receta anterior e7cb788): decode CPU + tonemap 4K antes de scale
    + h264_nvenc sin NVDEC/scale_cuda/stream_copy/audio-copy/GOP corto.
  - Preprocesador v2 (actual): pipeline escalonado NVDEC/scale_cuda/híbrido 10-bit,
    escala antes de tonemap, stream copy SDR y audio AAC, BT.709 + Spatial AQ + GOP<=2s
    y paralelización por segmentos (--workers 2).

También mide latencia de seeks aleatorios en OpenCV (`CAP_PROP_POS_FRAMES`) para
verificar la mejora real en `appearance_recovery` / `identity_switch` / `Clef`.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import video_preprocessor as vp  # noqa: E402

logger = logging.getLogger("clara.bench_preproc")

_V1_HDR_FILTER = (
    "zscale=t=linear:npl=100,tonemap=hable:desat=0,"
    "zscale=p=bt709:t=bt709:m=bt709,format=yuv420p"
)


def _gpu_info() -> dict:
    info = {"gpu_name": "CPU", "gpu_count": 0, "driver_version": None}
    smi = shutil.which("nvidia-smi")
    if not smi:
        return info
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if lines:
            parts = [p.strip() for p in lines[0].split(",")]
            info["gpu_name"] = parts[0]
            info["gpu_count"] = len(lines)
            if len(parts) > 1:
                info["driver_version"] = parts[1]
    except Exception:
        pass
    return info


def _build_v1_cmd(
    ffmpeg_bin: str,
    src: Path,
    dst: Path,
    *,
    is_hdr: bool,
    scale_1080: bool = False,
    max_height: int | None = None,
    codec: str,
    start_s: float | None = None,
    end_s: float | None = None,
) -> list[str]:
    """Receta exacta de video_preprocessor v1 (commit e7cb788) para A/B justo."""
    cmd = [ffmpeg_bin, "-y", "-v", "error"]
    if start_s is not None and start_s > 0:
        cmd += ["-ss", f"{start_s:g}"]
    cmd += ["-i", str(src)]
    if end_s is not None:
        cmd += ["-t", f"{end_s - (start_s or 0.0):g}"]
    eff_h = max_height if (max_height is not None) else (1080 if scale_1080 else None)
    parts: list[str] = []
    if is_hdr:
        parts.append(_V1_HDR_FILTER)
    if scale_1080 and eff_h is not None:
        parts.append(f"scale=-2:{eff_h}")
    if parts:
        cmd += ["-vf", ",".join(parts)]
    if codec == "h264_nvenc":
        small_out = eff_h is not None and eff_h <= 1080
        cmd += [
            "-c:v", "h264_nvenc",
            "-preset", "p4",
            "-rc", "vbr",
            "-cq", "20",
            "-b:v", "0",
            "-maxrate", "12M" if small_out else "25M",
            "-bufsize", "24M" if small_out else "50M",
        ]
    else:
        cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "fast"]
    cmd += ["-c:a", "aac", "-b:a", "128k", str(dst)]
    return cmd


def _measure_opencv_seeks(video_path: Path, n_seeks: int = 25, seed: int = 42) -> dict:
    """Mide latencia promedio de seeks aleatorios CAP_PROP_POS_FRAMES (ms)."""
    try:
        import cv2
    except Exception:
        return {"available": False}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"available": False, "error": "open_failed"}
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total < 20:
            return {"available": False, "total_frames": total}
        rng = random.Random(seed)
        targets = [rng.randint(0, total - 2) for _ in range(n_seeks)]
        ok_reads = 0
        exact_hits = 0
        t0 = time.perf_counter()
        for fidx in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
            ok, _ = cap.read()
            if ok:
                ok_reads += 1
                if abs(pos - fidx) < 0.5:
                    exact_hits += 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "available": True,
            "n_seeks": n_seeks,
            "ok_reads": ok_reads,
            "exact_hits": exact_hits,
            "total_ms": round(elapsed_ms, 2),
            "avg_ms_per_seek": round(elapsed_ms / max(1, n_seeks), 2),
        }
    finally:
        cap.release()


def _generate_synthetic_clips(work_dir: Path, ffmpeg_bin: str, seconds: int, use_nvenc: bool) -> dict[str, Path]:
    """Genera clips sintéticos realistas 60 fps en Local SSD NVMe para el A/B."""
    clips: dict[str, Path] = {}
    dur = str(max(10, int(seconds)))

    # 1) 4K 60fps HEVC 10-bit HDR10 (PQ + BT.2020) + audio AAC
    hdr_path = work_dir / "synth_4k_hdr10_60fps.mp4"
    hdr_enc = (
        ["-c:v", "hevc_nvenc", "-preset", "p1", "-profile:v", "main10", "-pix_fmt", "p010le", "-cq", "24"]
        if use_nvenc
        else ["-c:v", "libx265", "-preset", "ultrafast", "-pix_fmt", "yuv420p10le", "-crf", "24"]
    )
    gen_hdr_cmd = [
        ffmpeg_bin, "-y", "-v", "error",
        "-f", "lavfi",
        "-i", (
            f"testsrc2=size=3840x2160:rate=60:duration={dur},"
            "format=yuv420p10le,"
            "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc"
        ),
        "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}",
        *hdr_enc,
        "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
        "-c:a", "aac", "-b:a", "128k",
        str(hdr_path),
    ]
    r = subprocess.run(gen_hdr_cmd, capture_output=True, text=True)
    if r.returncode != 0:
        # Fallback seguro a libx264 10-bit si hevc_nvenc/libx265 no soporta main10
        logger.warning("[bench] Fallback generación HDR10 sintético (%s)", r.stderr.strip()[:200])
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-v", "error",
                "-f", "lavfi",
                "-i", (
                    f"testsrc2=size=3840x2160:rate=60:duration={dur},"
                    "format=yuv420p10le,"
                    "setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc"
                ),
                "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p10le",
                "-color_primaries", "bt2020", "-color_trc", "smpte2084", "-colorspace", "bt2020nc",
                "-c:a", "aac", "-b:a", "128k",
                str(hdr_path),
            ],
            check=True,
        )
    clips["4k_hdr10"] = hdr_path

    # 2) 4K 60fps H.264 SDR + audio AAC
    sdr4k_path = work_dir / "synth_4k_sdr_60fps.mp4"
    sdr_enc = (
        ["-c:v", "h264_nvenc", "-preset", "p1", "-pix_fmt", "yuv420p", "-cq", "22"]
        if use_nvenc
        else ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
    )
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=3840x2160:rate=60:duration={dur}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}",
            *sdr_enc, "-g", "250",
            "-c:a", "aac", "-b:a", "128k",
            str(sdr4k_path),
        ],
        check=True,
    )
    clips["4k_sdr"] = sdr4k_path

    # 3) 1080p 60fps H.264 SDR + audio AAC (para benchmark de recorte stream copy)
    sdr1080_path = work_dir / "synth_1080p_sdr_60fps.mp4"
    subprocess.run(
        [
            ffmpeg_bin, "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=1920x1080:rate=60:duration={dur}",
            "-f", "lavfi", "-i", f"sine=frequency=440:duration={dur}",
            *sdr_enc, "-g", "60",
            "-c:a", "aac", "-b:a", "128k",
            str(sdr1080_path),
        ],
        check=True,
    )
    clips["1080p_sdr"] = sdr1080_path
    return clips


def _link_or_copy(src: Path, dst: Path) -> None:
    try:
        os.symlink(src.resolve(), dst)
    except OSError:
        shutil.copy2(src, dst)


def _run_scenario(
    name: str,
    src_video: Path,
    work_dir: Path,
    *,
    ffmpeg_bin: str,
    encoder: str,
    resolved_codec: str,
    max_height: int | None = 1080,
    start_s: float | None = None,
    end_s: float | None = None,
    run_w2: bool = True,
) -> dict:
    info = vp.get_video_info(src_video)
    orig_dur = float(info.get("duration") or 0.0)
    t0 = start_s or 0.0
    t1 = end_s if end_s is not None else orig_dur
    clip_dur = max(0.0, t1 - t0)
    fps = float(info.get("fps") or 30.0)
    frames = clip_dur * fps
    scale_1080 = bool(
        max_height is not None
        and info.get("height") is not None
        and info["height"] > max_height
    )

    scen_dir = work_dir / name
    scen_dir.mkdir(parents=True, exist_ok=True)

    # ── Baseline v1 ───────────────────────────────────────────────────────
    v1_out = scen_dir / "v1_out.mp4"
    v1_cmd = _build_v1_cmd(
        ffmpeg_bin,
        src_video,
        v1_out,
        is_hdr=bool(info.get("is_hdr")),
        scale_1080=scale_1080,
        max_height=max_height,
        codec=resolved_codec,
        start_s=start_s,
        end_s=end_s,
    )
    t_start = time.perf_counter()
    subprocess.run(v1_cmd, check=True)
    v1_wall = max(1e-6, time.perf_counter() - t_start)
    v1_info = vp.get_video_info(v1_out)
    v1_seeks = _measure_opencv_seeks(v1_out)

    # ── Nuevo v2 (workers=1) ──────────────────────────────────────────────
    v2_w1_dir = scen_dir / "v2_w1"
    v2_w1_dir.mkdir(exist_ok=True)
    v2_w1_in = v2_w1_dir / src_video.name
    _link_or_copy(src_video, v2_w1_in)

    caps = vp._probe_ffmpeg_capabilities(ffmpeg_bin)
    reasons = vp._preprocess_reasons(
        info, max_height=max_height, start_s=start_s, end_s=end_s
    )
    planned_tier = vp._plan_transcode_tiers(
        info,
        reasons,
        max_height=max_height,
        preferred_codec=resolved_codec,
        caps=caps,
        allow_stream_copy=not start_s,
    )[0].name

    t_start = time.perf_counter()
    stats_w1 = {}
    v2_w1_out = vp.preprocess_video(
        v2_w1_in,
        stats=stats_w1,
        max_height=max_height,
        start_s=start_s,
        end_s=end_s,
        encoder=encoder,
        faststart=False,
        timeout_s=0,
        workers=1,
    )
    v2_w1_wall = max(1e-6, time.perf_counter() - t_start)
    v2_w1_info = vp.get_video_info(v2_w1_out)
    v2_w1_seeks = _measure_opencv_seeks(v2_w1_out)

    result: dict = {
        "scenario": name,
        "input": {
            "width": info.get("width"),
            "height": info.get("height"),
            "fps": round(fps, 3),
            "duration_s": round(clip_dur, 2),
            "codec": info.get("codec"),
            "pix_fmt": info.get("pix_fmt"),
            "is_hdr": bool(info.get("is_hdr")),
            "is_vfr": bool(info.get("is_vfr")),
            "audio_codec": info.get("audio_codec"),
        },
        "v1_baseline": {
            "wall_s": round(v1_wall, 3),
            "preproc_fps": round(frames / v1_wall, 2),
            "realtime_x": round(clip_dur / v1_wall, 2),
            "size_mb": round(float(v1_info.get("size_mb") or 0.0), 2),
            "seeks": v1_seeks,
        },
        "v2_workers1": {
            "planned_tier": planned_tier,
            **stats_w1,
            "wall_s": round(v2_w1_wall, 3),
            "preproc_fps": round(frames / v2_w1_wall, 2),
            "realtime_x": round(clip_dur / v2_w1_wall, 2),
            "speedup_vs_v1": round(v1_wall / v2_w1_wall, 2),
            "size_mb": round(float(v2_w1_info.get("size_mb") or 0.0), 2),
            "output_checks": {
                "is_hdr": bool(v2_w1_info.get("is_hdr")),
                "is_vfr": bool(v2_w1_info.get("is_vfr")),
                "height": v2_w1_info.get("height"),
                "color_primaries": v2_w1_info.get("color_primaries"),
                "pix_fmt": v2_w1_info.get("pix_fmt"),
                "duration_s": round(float(v2_w1_info.get("duration") or 0.0), 2),
            },
            "seeks": v2_w1_seeks,
        },
    }

    # ── Nuevo v2 (workers=2) cuando no es stream_copy y dura >=10 s ───────
    if run_w2 and stats_w1["used_tier"] != "stream_copy" and clip_dur >= 10.0:
        v2_w2_dir = scen_dir / "v2_w2"
        v2_w2_dir.mkdir(exist_ok=True)
        v2_w2_in = v2_w2_dir / src_video.name
        _link_or_copy(src_video, v2_w2_in)

        t_start = time.perf_counter()
        stats_w2 = {}
        v2_w2_out = vp.preprocess_video(
            v2_w2_in,
            stats=stats_w2,
            max_height=max_height,
            start_s=start_s,
            end_s=end_s,
            encoder=encoder,
            faststart=False,
            timeout_s=0,
            workers=2,
        )
        v2_w2_wall = max(1e-6, time.perf_counter() - t_start)
        v2_w2_info = vp.get_video_info(v2_w2_out)
        result["v2_workers2"] = {
            "planned_tier": planned_tier,
            **stats_w2,
            "wall_s": round(v2_w2_wall, 3),
            "preproc_fps": round(frames / v2_w2_wall, 2),
            "realtime_x": round(clip_dur / v2_w2_wall, 2),
            "speedup_vs_v1": round(v1_wall / v2_w2_wall, 2),
            "speedup_vs_w1": round(v2_w1_wall / v2_w2_wall, 2),
            "size_mb": round(float(v2_w2_info.get("size_mb") or 0.0), 2),
            "duration_s": round(float(v2_w2_info.get("duration") or 0.0), 2),
        }
        v2_w2_out.unlink(missing_ok=True)

    v1_out.unlink(missing_ok=True)
    v2_w1_out.unlink(missing_ok=True)
    return result


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description="Benchmark A/B de video_preprocessor v2 en GPU/CPU.")
    p.add_argument("--out", required=True, help="Directorio donde escribir benchmark_preproc.json.")
    p.add_argument("--raw-video", default=None, help="Video raw real opcional; si se omite genera suite sintética 4K 60fps.")
    p.add_argument("--seconds", type=int, default=20, help="Segundos por clip sintético o tramo de video raw (default: 20).")
    p.add_argument("--encoder", choices=["auto", "nvenc", "cpu"], default="auto")
    p.add_argument("--max-height", type=int, default=1080)
    args = p.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg no encontrado en PATH.")

    vp._clear_capabilities_cache()
    caps = vp._probe_ffmpeg_capabilities(ffmpeg_bin)
    resolved_codec = vp._resolve_video_encoder(args.encoder, ffmpeg_bin)
    gpu = _gpu_info()
    git_sha = os.environ.get("CLARA_GIT_SHA", "unknown")

    scenarios: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="clara_preproc_bench_", dir=str(out_dir)) as tmp:
        work = Path(tmp)
        if args.raw_video:
            raw_path = Path(args.raw_video)
            raw_info = vp.get_video_info(raw_path)
            raw_dur = float(raw_info.get("duration") or 0.0)
            end_s = min(raw_dur, float(args.seconds)) if (args.seconds and raw_dur > args.seconds) else None
            scenarios.append(
                _run_scenario(
                    "raw_match_video",
                    raw_path,
                    work,
                    ffmpeg_bin=ffmpeg_bin,
                    encoder=args.encoder,
                    resolved_codec=resolved_codec,
                    max_height=args.max_height,
                    start_s=0.0 if end_s is not None else None,
                    end_s=end_s,
                    run_w2=True,
                )
            )
        else:
            clips = _generate_synthetic_clips(
                work, ffmpeg_bin, seconds=args.seconds, use_nvenc=(resolved_codec == "h264_nvenc")
            )
            scenarios.append(
                _run_scenario(
                    "4k_hdr10_to_1080p",
                    clips["4k_hdr10"],
                    work,
                    ffmpeg_bin=ffmpeg_bin,
                    encoder=args.encoder,
                    resolved_codec=resolved_codec,
                    max_height=args.max_height,
                    run_w2=True,
                )
            )
            scenarios.append(
                _run_scenario(
                    "4k_sdr_to_1080p",
                    clips["4k_sdr"],
                    work,
                    ffmpeg_bin=ffmpeg_bin,
                    encoder=args.encoder,
                    resolved_codec=resolved_codec,
                    max_height=args.max_height,
                    run_w2=True,
                )
            )
            trim_end = min(float(args.seconds), 15.0)
            trim_start = min(5.0, max(0.0, trim_end - 5.0))
            scenarios.append(
                _run_scenario(
                    "1080p_sdr_trim",
                    clips["1080p_sdr"],
                    work,
                    ffmpeg_bin=ffmpeg_bin,
                    encoder=args.encoder,
                    resolved_codec=resolved_codec,
                    max_height=args.max_height,
                    start_s=trim_start,
                    end_s=trim_end,
                    run_w2=False,
                )
            )

    passed = all(
        (not s["v2_workers1"]["output_checks"]["is_hdr"])
        and (s["v2_workers1"]["speedup_vs_v1"] >= 1.0)
        for s in scenarios
    )

    report = {
        "mode": "preproc_bench_v2",
        "git_sha": git_sha,
        "passed": passed,
        "gpu": gpu,
        "vcpus": os.cpu_count(),
        "resolved_codec": resolved_codec,
        "ffmpeg_caps": {k: (sorted(v) if isinstance(v, frozenset) else v) for k, v in caps.items()},
        "scenarios": scenarios,
    }
    out_json = out_dir / "benchmark_preproc.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n================ BENCHMARK PREPROCESSOR A/B (v1 vs v2) ================")
    print(f"GPU: {gpu['gpu_name']} (x{gpu['gpu_count']}) | vCPUs: {os.cpu_count()} | codec: {resolved_codec}")
    for sc in scenarios:
        v1 = sc["v1_baseline"]
        v2 = sc["v2_workers1"]
        w2 = sc.get("v2_workers2")
        line = (
            f"  {sc['scenario']:20s} | tier={v2['used_tier']:16s} | "
            f"v1={v1['wall_s']:6.2f}s ({v1['preproc_fps']:6.1f} fps) -> "
            f"v2(w1)={v2['wall_s']:6.2f}s ({v2['preproc_fps']:6.1f} fps, {v2['speedup_vs_v1']:.2f}x)"
        )
        if w2:
            line += f" | v2(w2)={w2['wall_s']:6.2f}s ({w2['preproc_fps']:6.1f} fps, {w2['speedup_vs_v1']:.2f}x)"
        print(line)
    print(f"Reporte JSON: {out_json}")
    print("=======================================================================\n")


if __name__ == "__main__":
    main()
