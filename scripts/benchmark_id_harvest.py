#!/usr/bin/env python3
"""Reproducible synthetic benchmark harness for JerseyIdentifier.observe() and deferred PNG prep.

Designed to compare an explicit baseline source tree against a candidate
(patched) source tree on the same Google Cloud VM in separate processes using
identical deterministic inputs, scratch-disk storage, and OpenCV settings.

Usage (on Google Cloud VM):
    python scripts/benchmark_id_harvest.py \
        --source-tree /path/to/baseline_checkout \
        --label baseline \
        --spill-root /mnt/scratch/bench_tmp \
        --reps 3 \
        --json-out /mnt/scratch/bench_baseline.json

    python scripts/benchmark_id_harvest.py \
        --source-tree /path/to/patched_checkout \
        --label patched \
        --spill-root /mnt/scratch/bench_tmp \
        --reps 3 \
        --compare /mnt/scratch/bench_baseline.json \
        --json-out /mnt/scratch/bench_patched.json
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

import cv2
import numpy as np

DEFAULT_SOURCE_TREE = Path(__file__).resolve().parents[1]

FRAME_W = 1920
FRAME_H = 1080
NUM_FRAMES = 1000
NUM_PLAYERS = 12
LOGICAL_FPS = 60.0
EXT4_BLOCK_BYTES = 4096


def _resolve_jersey_module_path(source_tree: Path) -> tuple[Path, Path]:
    """Resolve `(repo_root_hint, jersey_id_py_path)` from an explicit source tree.

    Accepts either a repository root containing `src/jersey_id.py` or a `src/`
    directory containing `jersey_id.py` directly.
    """
    resolved = source_tree.expanduser().resolve()
    direct = resolved / "jersey_id.py"
    nested = resolved / "src" / "jersey_id.py"
    if nested.is_file():
        return resolved, nested
    if direct.is_file():
        return resolved.parent, direct
    raise FileNotFoundError(
        f"No se encontró jersey_id.py ni src/jersey_id.py en --source-tree={resolved}"
    )


def _load_jersey_id_module(mod_path: Path) -> Any:
    """Explicitly load `jersey_id` from `mod_path` and verify its loaded `__file__`."""
    src_dir = str(mod_path.parent)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    spec = importlib.util.spec_from_file_location("jersey_id", str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"No se pudo crear ModuleSpec para {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["jersey_id"] = mod
    spec.loader.exec_module(mod)
    loaded = Path(getattr(mod, "__file__", "")).resolve()
    if loaded != mod_path.resolve():
        raise RuntimeError(
            f"Ruta de módulo inesperada: solicitado {mod_path.resolve()}, cargado {loaded}"
        )
    return mod


def _inspect_git_state(repo_dir: Path) -> dict[str, Any]:
    """Record best-effort read-only git revision and tracked dirty state."""
    info: dict[str, Any] = {
        "revision": "unavailable",
        "dirty_tracked_files": None,
    }
    try:
        rev = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        if rev.returncode == 0 and rev.stdout.strip():
            info["revision"] = rev.stdout.strip()
        st = subprocess.run(
            ["git", "-C", str(repo_dir), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=False,
        )
        if st.returncode == 0:
            dirty = [ln.strip() for ln in st.stdout.splitlines() if ln.strip()]
            info["dirty_tracked_files"] = dirty
    except OSError:
        pass
    return info


def _make_player_specs() -> list[dict[str, Any]]:
    """Build 12 deterministic non-overlapping players on a 1920x1080 court frame.

    6 far-court players (smaller bboxes: 76x184) + 6 near-court players
    (larger bboxes: 116x272) to approximate realistic volleyball crop scales.
    """
    specs: list[dict[str, Any]] = []
    # Row 0: far court (6 players)
    for i in range(6):
        tid = i + 1
        x1 = 220 + i * 260
        y1 = 150
        w, h = 76, 184
        specs.append({
            "tid": tid,
            "jersey": str(tid + 10),
            "bbox": (float(x1), float(y1), float(x1 + w), float(y1 + h)),
            "court_row": "far",
        })
    # Row 1: near court (6 players)
    for i in range(6):
        tid = i + 7
        x1 = 140 + i * 290
        y1 = 560
        w, h = 116, 272
        specs.append({
            "tid": tid,
            "jersey": str(tid + 20),
            "bbox": (float(x1), float(y1), float(x1 + w), float(y1 + h)),
            "court_row": "near",
        })
    return specs


def _make_pose_for_bbox(
    ji: Any,
    bbox: tuple[float, float, float, float],
    *,
    arm_occluded: bool = False,
) -> dict[str, Any]:
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    cx = 0.5 * (x1 + x2)
    kp = [[0.0, 0.0] for _ in range(17)]
    sc = [0.0 for _ in range(17)]

    kp[ji.NOSE] = [cx, y1 + 0.11 * bh]
    sc[ji.NOSE] = 0.95
    kp[ji.L_SHOULDER] = [x1 + 0.24 * bw, y1 + 0.24 * bh]
    sc[ji.L_SHOULDER] = 0.95
    kp[ji.R_SHOULDER] = [x1 + 0.76 * bw, y1 + 0.24 * bh]
    sc[ji.R_SHOULDER] = 0.95
    kp[ji.L_HIP] = [x1 + 0.30 * bw, y1 + 0.59 * bh]
    sc[ji.L_HIP] = 0.95
    kp[ji.R_HIP] = [x1 + 0.70 * bw, y1 + 0.59 * bh]
    sc[ji.R_HIP] = 0.95

    if arm_occluded:
        # Forearm crossing inner torso box -> rejected by _has_arm_occlusion.
        kp[ji.L_ELBOW] = [x1 + 0.28 * bw, y1 + 0.42 * bh]
        sc[ji.L_ELBOW] = 0.92
        kp[ji.L_WRIST] = [x1 + 0.66 * bw, y1 + 0.39 * bh]
        sc[ji.L_WRIST] = 0.92
    else:
        kp[ji.L_ELBOW] = [x1 + 0.08 * bw, y1 + 0.42 * bh]
        sc[ji.L_ELBOW] = 0.90
        kp[ji.L_WRIST] = [x1 + 0.05 * bw, y1 + 0.58 * bh]
        sc[ji.L_WRIST] = 0.90

    kp[ji.R_ELBOW] = [x1 + 0.92 * bw, y1 + 0.42 * bh]
    sc[ji.R_ELBOW] = 0.90
    kp[ji.R_WRIST] = [x1 + 0.95 * bw, y1 + 0.58 * bh]
    sc[ji.R_WRIST] = 0.90
    return {"kp": kp, "sc": sc}


def _render_court_frame(
    specs: list[dict[str, Any]],
    *,
    blur_sigma: float = 0.0,
    contrast_scale: float = 1.0,
) -> np.ndarray:
    """Render a deterministic 1920x1080 synthetic BGR frame with 12 players."""
    rng = np.random.default_rng(20261010)
    frame = np.full((FRAME_H, FRAME_W, 3), 42, dtype=np.uint8)
    # Subtle deterministic floor texture outside player torsos.
    noise = rng.integers(0, 12, size=(FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame = cv2.add(frame, noise)

    for sp in specs:
        x1, y1, x2, y2 = (int(v) for v in sp["bbox"])
        bw, bh = x2 - x1, y2 - y1
        tx1 = x1 + int(0.14 * bw)
        tx2 = x2 - int(0.14 * bw)
        ty1 = y1 + int(0.20 * bh)
        ty2 = y1 + int(0.62 * bh)

        bg_val = int(min(255, max(90, round(130 + 105 * contrast_scale))))
        fg_val = int(max(10, min(120, round(125 - 110 * contrast_scale))))
        cv2.rectangle(frame, (tx1, ty1), (tx2, ty2), (bg_val, bg_val, bg_val), -1)

        font_scale = 0.95 if sp["court_row"] == "far" else 1.45
        thickness = 2 if sp["court_row"] == "far" else 3
        cv2.putText(
            frame,
            sp["jersey"],
            (tx1 + int(0.10 * (tx2 - tx1)), ty1 + int(0.66 * (ty2 - ty1))),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (fg_val, fg_val, fg_val),
            thickness,
            cv2.LINE_AA,
        )

    if blur_sigma > 0.0:
        frame = cv2.GaussianBlur(frame, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
    return frame


def _build_identifier(ji: Any, spill_root: Path, call_fn=None) -> Any:
    sig = inspect.signature(ji.JerseyIdentifier.__init__)
    kwargs: dict[str, Any] = {
        "max_workers": 1,
        "spill_root": spill_root,
        "call_fn": call_fn,
    }
    if "fps" in sig.parameters:
        kwargs["fps"] = LOGICAL_FPS
    return ji.JerseyIdentifier(**kwargs)


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _run_harvest_pass(
    ident: Any,
    frames: list[np.ndarray],
    per_frame_inputs: list[list[tuple[int, tuple[float, float, float, float], dict[str, Any]]]],
) -> tuple[list[float], float]:
    """Run 1,000 frames x 12 players through observe() and return per-frame ms + CPU ms."""
    frame_ms: list[float] = []
    cpu_t0 = time.process_time()
    for fidx in range(len(frames)):
        frame = frames[fidx]
        players = per_frame_inputs[fidx]
        t0 = time.perf_counter()
        for tid, bbox, pose in players:
            ident.observe(tid, frame, bbox, pose=pose, frame_idx=fidx)
        t1 = time.perf_counter()
        frame_ms.append((t1 - t0) * 1000.0)
    cpu_ms = (time.process_time() - cpu_t0) * 1000.0
    return frame_ms, cpu_ms


def _run_counting_pass(
    ji: Any,
    spill_root: Path,
    frames: list[np.ndarray],
    per_frame_inputs: list[list[tuple[int, tuple[float, float, float, float], dict[str, Any]]]],
    *,
    frame_causes: list[str] | None = None,
) -> dict[str, Any]:
    """Run one deterministic instrumented pass to collect exact counts & disk sizes."""
    orig_extract = ji.extract_torso_variants
    orig_prep = ji.prepare_crop_png

    counts = {
        "calls": 0,
        "extractions": 0,
        "skips": 0,
        "rejections": 0,
        "near_neighbor_skips": 0,
        "stored_pairs": 0,
        "observe_png_encodes": 0,
    }
    cause_stats: dict[str, dict[str, int]] = {}
    if frame_causes is not None:
        for cause_name in sorted(set(frame_causes)):
            if cause_name != "valid":
                cause_stats[cause_name] = {
                    "evaluated_events": 0,
                    "rejections": 0,
                    "recoveries": 0,
                }
    pending_recovery_cause: dict[int, str] = {}
    crop_dims: list[dict[str, Any]] = []

    def _wrapped_extract(*args, **kwargs):
        counts["extractions"] += 1
        res = orig_extract(*args, **kwargs)
        if res is None:
            counts["rejections"] += 1
        elif len(crop_dims) < NUM_PLAYERS:
            crop_dims.append({
                "tight_shape": list(res.tight_bgr.shape),
                "wide_shape": list(res.wide_bgr.shape),
            })
        return res

    def _wrapped_prep(*args, **kwargs):
        counts["observe_png_encodes"] += 1
        return orig_prep(*args, **kwargs)

    ji.extract_torso_variants = _wrapped_extract
    ji.prepare_crop_png = _wrapped_prep
    ident = _build_identifier(ji, spill_root)
    try:
        per_frame_extractions: list[int] = []
        for fidx in range(len(frames)):
            frame = frames[fidx]
            players = per_frame_inputs[fidx]
            cause = frame_causes[fidx] if frame_causes is not None else "valid"
            ext_before_frame = counts["extractions"]
            for tid, bbox, pose in players:
                counts["calls"] += 1
                ext_before = counts["extractions"]
                rej_before = counts["rejections"]
                ok = ident.observe(tid, frame, bbox, pose=pose, frame_idx=fidx)
                extracted = counts["extractions"] > ext_before
                rejected = counts["rejections"] > rej_before
                if not extracted:
                    counts["skips"] += 1
                elif ok:
                    counts["stored_pairs"] += 1
                    if cause == "valid" and tid in pending_recovery_cause:
                        prev_cause = pending_recovery_cause.pop(tid)
                        if prev_cause in cause_stats:
                            cause_stats[prev_cause]["recoveries"] += 1
                elif not rejected:
                    counts["near_neighbor_skips"] += 1

                if extracted and cause != "valid" and cause in cause_stats:
                    cause_stats[cause]["evaluated_events"] += 1
                    if rejected:
                        cause_stats[cause]["rejections"] += 1
                        pending_recovery_cause[tid] = cause
            per_frame_extractions.append(counts["extractions"] - ext_before_frame)

        hdir = ident._harvest_dir
        retained_files = list(hdir.iterdir()) if (hdir is not None and hdir.is_dir()) else []
        retained_bytes = sum(p.stat().st_size for p in retained_files if p.is_file())
        retained_pairs = sum(len(v) for v in ident._candidates.values())
        pair_sizes_bytes: list[int] = []
        file_suffixes = sorted({p.suffix for p in retained_files if p.is_file()})
        by_tid_sizes: dict[int, list[int]] = {}
        for tid, cands in ident._candidates.items():
            for c in cands:
                if hdir is not None and c.tight_file and c.wide_file:
                    tb = (hdir / c.tight_file).stat().st_size
                    wb = (hdir / c.wide_file).stat().st_size
                    pair_sizes_bytes.append(tb + wb)
                    by_tid_sizes.setdefault(tid, []).append(tb + wb)

        far_pair_bytes = [
            sz for tid, szs in by_tid_sizes.items() if tid <= 6 for sz in szs
        ]
        near_pair_bytes = [
            sz for tid, szs in by_tid_sizes.items() if tid > 6 for sz in szs
        ]

        burst_frames = sum(1 for c in per_frame_extractions if c == NUM_PLAYERS)
        zero_frames = sum(1 for c in per_frame_extractions if c == 0)
        partial_frames = len(per_frame_extractions) - burst_frames - zero_frames

        out = {
            **counts,
            "retained_pairs": retained_pairs,
            "retained_files": len(retained_files),
            "retained_bytes": retained_bytes,
            "file_suffixes": file_suffixes,
            "mean_pair_bytes": round(statistics.mean(pair_sizes_bytes), 1) if pair_sizes_bytes else 0.0,
            "far_pair_bytes": round(statistics.mean(far_pair_bytes), 1) if far_pair_bytes else 0.0,
            "near_pair_bytes": round(statistics.mean(near_pair_bytes), 1) if near_pair_bytes else 0.0,
            "burst_profile": {
                "all_12_extraction_frames": burst_frames,
                "zero_extraction_frames": zero_frames,
                "partial_extraction_frames": partial_frames,
                "max_extractions_in_single_frame": max(per_frame_extractions, default=0),
            },
            "sample_crop_dims": crop_dims,
        }
        if cause_stats:
            out["by_cause"] = cause_stats
        return out
    finally:
        ident.close()
        ji.extract_torso_variants = orig_extract
        ji.prepare_crop_png = orig_prep


def _validate_scenario_counts(
    ji: Any,
    name: str,
    counts: dict[str, Any],
    required_causes: tuple[str, ...] = (),
) -> None:
    """Fail loudly if a benchmark scenario did not exercise its required paths."""
    expected_calls = NUM_FRAMES * NUM_PLAYERS
    if counts["calls"] != expected_calls:
        raise RuntimeError(
            f"Escenario {name!r} inválido: calls={counts['calls']} != {expected_calls}"
        )
    if name == "all_valid":
        if counts["rejections"] != 0:
            raise RuntimeError(
                f"Escenario all_valid inválido: rejections={counts['rejections']} != 0"
            )
        sig = inspect.signature(ji.JerseyIdentifier.__init__)
        if "fps" in sig.parameters:
            if (
                counts["extractions"] != 504
                or counts["skips"] != 11496
                or counts["observe_png_encodes"] != 0
            ):
                raise RuntimeError(
                    "Escenario all_valid parcheado fuera de expectativa "
                    f"(esperado 504 extractions / 11496 skips / 0 PNGs, "
                    f"observado {counts['extractions']} / {counts['skips']} / "
                    f"{counts['observe_png_encodes']})"
                )
    if required_causes:
        by_cause = counts.get("by_cause") or {}
        for cause in required_causes:
            st = by_cause.get(cause)
            if not st:
                raise RuntimeError(
                    f"Escenario {name!r} inválido: falta telemetría de causa {cause!r}"
                )
            if st["evaluated_events"] <= 0 or st["rejections"] <= 0 or st["recoveries"] <= 0:
                raise RuntimeError(
                    f"Escenario {name!r} inválido para causa {cause!r}: "
                    f"evaluated={st['evaluated_events']}, "
                    f"rejections={st['rejections']}, "
                    f"recoveries={st['recoveries']} (todos deben ser > 0)"
                )


def _benchmark_scenario(
    ji: Any,
    name: str,
    frames: list[np.ndarray],
    per_frame_inputs: list[list[tuple[int, tuple[float, float, float, float], dict[str, Any]]]],
    spill_parent: Path,
    reps: int,
    *,
    frame_causes: list[str] | None = None,
    required_causes: tuple[str, ...] = (),
) -> dict[str, Any]:
    # Warm-up (excluded from timing)
    warm_dir = spill_parent / f"{name}_warmup"
    warm_dir.mkdir(parents=True, exist_ok=True)
    warm_ident = _build_identifier(ji, warm_dir)
    try:
        _run_harvest_pass(warm_ident, frames[:120], per_frame_inputs[:120])
    finally:
        warm_ident.close()

    all_frame_ms: list[float] = []
    rep_means: list[float] = []
    rep_p95s: list[float] = []
    rep_p99s: list[float] = []
    rep_cpu_ms_per_1k: list[float] = []
    total_calls = len(frames) * NUM_PLAYERS

    for rep in range(reps):
        rep_dir = spill_parent / f"{name}_rep_{rep}"
        rep_dir.mkdir(parents=True, exist_ok=True)
        ident = _build_identifier(ji, rep_dir)
        try:
            f_ms, cpu_ms = _run_harvest_pass(ident, frames, per_frame_inputs)
        finally:
            ident.close()
        s_ms = sorted(f_ms)
        all_frame_ms.extend(f_ms)
        rep_means.append(statistics.mean(f_ms))
        rep_p95s.append(_percentile(s_ms, 95.0))
        rep_p99s.append(_percentile(s_ms, 99.0))
        rep_cpu_ms_per_1k.append(cpu_ms / (total_calls / 1000.0))

    pooled_sorted = sorted(all_frame_ms)

    # Exact counts & disk sizes via separate deterministic pass (excluded from timing)
    count_dir = spill_parent / f"{name}_counts"
    count_dir.mkdir(parents=True, exist_ok=True)
    counts = _run_counting_pass(
        ji,
        count_dir,
        frames,
        per_frame_inputs,
        frame_causes=frame_causes,
    )
    _validate_scenario_counts(ji, name, counts, required_causes=required_causes)

    burst_ms: list[float] = []
    non_burst_ms: list[float] = []
    if name == "all_valid":
        probe_ident = _build_identifier(ji, count_dir)
        gap = getattr(probe_ident, "_harvest_gap_frames", 1)
        probe_ident.close()
        for rep_idx in range(reps):
            base = rep_idx * len(frames)
            for fidx in range(len(frames)):
                val = all_frame_ms[base + fidx]
                if fidx % gap == 0:
                    burst_ms.append(val)
                else:
                    non_burst_ms.append(val)

    result: dict[str, Any] = {
        "scenario": name,
        "synthetic": True,
        "repetitions": reps,
        "frames": len(frames),
        "players_per_frame": NUM_PLAYERS,
        "logical_fps": LOGICAL_FPS,
        "elapsed_clock": "time.perf_counter()",
        "cpu_clock": "time.process_time()",
        "elapsed_ms_per_frame": {
            "mean": round(statistics.mean(all_frame_ms), 4),
            "p50": round(_percentile(pooled_sorted, 50.0), 4),
            "p95": round(_percentile(pooled_sorted, 95.0), 4),
            "p99": round(_percentile(pooled_sorted, 99.0), 4),
            "max": round(pooled_sorted[-1], 4),
            "rep_means": [round(v, 4) for v in rep_means],
            "rep_p95s": [round(v, 4) for v in rep_p95s],
            "rep_p99s": [round(v, 4) for v in rep_p99s],
        },
        "cpu_ms_per_1000_calls": {
            "mean": round(statistics.mean(rep_cpu_ms_per_1k), 4),
            "reps": [round(v, 4) for v in rep_cpu_ms_per_1k],
        },
        "counts": counts,
    }
    if burst_ms:
        burst_sorted = sorted(burst_ms)
        non_burst_sorted = sorted(non_burst_ms) if non_burst_ms else []
        result["synchronized_burst_check"] = {
            "burst_frame_mean_ms": round(statistics.mean(burst_ms), 4),
            "burst_frame_p95_ms": round(_percentile(burst_sorted, 95.0), 4),
            "burst_frame_max_ms": round(burst_sorted[-1], 4),
            "non_burst_frame_mean_ms": round(statistics.mean(non_burst_ms), 4) if non_burst_ms else 0.0,
            "non_burst_frame_p95_ms": round(_percentile(non_burst_sorted, 95.0), 4) if non_burst_sorted else 0.0,
        }
    return result


def _benchmark_deferred_resolve(
    ji: Any,
    frames: list[np.ndarray],
    per_frame_inputs: list[list[tuple[int, tuple[float, float, float, float], dict[str, Any]]]],
    spill_parent: Path,
    reps: int,
) -> dict[str, Any]:
    """Measure deferred PNG preparation inside resolve() separately with mock OCR."""
    tracks_meta = {
        tid: {"side": "A" if tid <= 6 else "B", "frames": set(range(len(frames)))}
        for tid in range(1, NUM_PLAYERS + 1)
    }

    seed_dir = spill_parent / "resolve_seed"
    seed_dir.mkdir(parents=True, exist_ok=True)
    seed_ident = _build_identifier(ji, seed_dir)
    for fidx in range(len(frames)):
        frame = frames[fidx]
        for tid, bbox, pose in per_frame_inputs[fidx]:
            seed_ident.observe(tid, frame, bbox, pose=pose, frame_idx=fidx)
    seed_hdir = seed_ident._harvest_dir
    seed_cands = {tid: copy.deepcopy(cands) for tid, cands in seed_ident._candidates.items()}

    def _run_mode(escalate: bool) -> dict[str, Any]:
        orig_prep = ji.prepare_crop_png
        wall_ms_reps: list[float] = []
        cpu_ms_reps: list[float] = []
        png_encodes_last = 0
        ocr_crops_bytes_last = 0
        ocr_crops_files_last = 0

        for rep in range(reps):
            rep_dir = spill_parent / f"resolve_{'p2' if escalate else 'p1'}_rep_{rep}"
            rep_dir.mkdir(parents=True, exist_ok=True)
            out_dir = rep_dir / "out"
            crops_dir = out_dir / "ocr_crops"

            def _mock_call(crops: list[Any], pass_num: int, thinking_budget: int) -> dict[str, Any]:
                num = 10 + (crops[0].frame % 80) + 1
                conf = 0.60 if (escalate and pass_num == 1) else 0.95
                per_img = [
                    {
                        "idx": c.idx,
                        "frame": c.frame,
                        "reading": num if (not escalate or pass_num == 2 or i == 0) else None,
                        "legible": (not escalate or pass_num == 2 or i == 0),
                        "view": "back",
                    }
                    for i, c in enumerate(crops)
                ]
                return {
                    "per_image": per_img,
                    "number": num,
                    "second_choice": None,
                    "confidence": conf,
                    "mixed_identities": False,
                    "distinct_numbers": [num],
                    "reason": "Synthetic mock OCR.",
                }

            ident = _build_identifier(ji, rep_dir, call_fn=_mock_call)
            cloned_hdir = rep_dir / "harvest_clone"
            if seed_hdir is not None and seed_hdir.is_dir():
                shutil.copytree(seed_hdir, cloned_hdir)
                ident._harvest_dir = cloned_hdir
            for tid, cands in seed_cands.items():
                ident._candidates[tid] = copy.deepcopy(cands)

            encodes = {"n": 0}

            def _counting_prep(*args, **kwargs):
                encodes["n"] += 1
                return orig_prep(*args, **kwargs)

            ji.prepare_crop_png = _counting_prep
            try:
                t0 = time.perf_counter()
                c0 = time.process_time()
                ident.resolve(
                    tracks_meta=tracks_meta,
                    crops_out_dir=crops_dir,
                    out_root=out_dir,
                    fps=LOGICAL_FPS,
                )
                c1 = time.process_time()
                t1 = time.perf_counter()
            finally:
                ji.prepare_crop_png = orig_prep
                ident.close()

            wall_ms_reps.append((t1 - t0) * 1000.0)
            cpu_ms_reps.append((c1 - c0) * 1000.0)
            png_encodes_last = encodes["n"]
            png_files = list(crops_dir.rglob("*.png")) if crops_dir.exists() else []
            ocr_crops_files_last = len(png_files)
            ocr_crops_bytes_last = sum(p.stat().st_size for p in png_files)

        mean_png_bytes = (
            ocr_crops_bytes_last / ocr_crops_files_last if ocr_crops_files_last else 0.0
        )
        return {
            "mode": "pass1_and_pass2_escalated" if escalate else "pass1_only",
            "synthetic": True,
            "tracks": NUM_PLAYERS,
            "wall_ms_total_mean": round(statistics.mean(wall_ms_reps), 3),
            "wall_ms_per_track_mean": round(statistics.mean(wall_ms_reps) / NUM_PLAYERS, 3),
            "cpu_ms_total_mean": round(statistics.mean(cpu_ms_reps), 3),
            "deferred_png_encodes": png_encodes_last,
            "deferred_png_encodes_per_track": round(png_encodes_last / NUM_PLAYERS, 2),
            "ocr_crops_files": ocr_crops_files_last,
            "ocr_crops_total_bytes": ocr_crops_bytes_last,
            "ocr_crops_mean_png_bytes": round(mean_png_bytes, 1),
        }

    try:
        return {
            "pass1_only": _run_mode(escalate=False),
            "pass1_and_pass2_escalated": _run_mode(escalate=True),
        }
    finally:
        seed_ident.close()


def _benchmark_short_track_coverage(
    ji: Any,
    specs: list[dict[str, Any]],
    spill_parent: Path,
) -> list[dict[str, Any]]:
    """Compare short-track candidate coverage and selected quality scores across durations."""
    tier_frames = [
        _render_court_frame(specs, blur_sigma=blur, contrast_scale=contrast)
        for blur, contrast in (
            (1.2, 0.55),
            (0.8, 0.70),
            (0.5, 0.85),
            (0.0, 0.95),
            (0.0, 1.00),
        )
    ]
    sp = specs[6]  # near-court player
    bbox = sp["bbox"]
    pose = _make_pose_for_bbox(ji, bbox)

    durations = [15, 30, 60, 120, 300]  # 0.25s, 0.5s, 1.0s, 2.0s, 5.0s @ 60fps
    rows: list[dict[str, Any]] = []
    for n_frames in durations:
        sdir = spill_parent / f"short_track_{n_frames}"
        sdir.mkdir(parents=True, exist_ok=True)
        ident = _build_identifier(ji, sdir)
        try:
            for fidx in range(n_frames):
                tier = int(round(2.0 + 2.0 * math.sin(2.0 * math.pi * fidx / 18.0)))
                tier = max(0, min(len(tier_frames) - 1, tier))
                ident.observe(100, tier_frames[tier], bbox, pose=pose, frame_idx=fidx)
            cands = list(ident._candidates.get(100, []))
            selected = ji.select_diverse_candidates(cands, max_crops=12)
            pass1 = ji.select_diverse_candidates(selected, max_crops=4)
            span = (selected[-1].frame - selected[0].frame) if len(selected) >= 2 else 0
            rows.append({
                "duration_frames": n_frames,
                "duration_s_at_60fps": round(n_frames / LOGICAL_FPS, 2),
                "harvested_candidates": len(cands),
                "selected_count": len(selected),
                "pass1_count": len(pass1),
                "temporal_span_frames": span,
                "selected_quality_mean": round(statistics.mean(c.quality_score for c in selected), 4) if selected else 0.0,
                "selected_quality_max": round(max(c.quality_score for c in selected), 4) if selected else 0.0,
                "pass1_quality_mean": round(statistics.mean(c.quality_score for c in pass1), 4) if pass1 else 0.0,
            })
        finally:
            ident.close()
    return rows


def _round_up_block(size_bytes: float, block_size: int = EXT4_BLOCK_BYTES) -> int:
    return int(math.ceil(size_bytes / block_size) * block_size)


def _compute_55min_storage_estimate(
    all_valid_counts: dict[str, Any],
    resolve_bench: dict[str, Any],
) -> dict[str, Any]:
    """Estimate 55-minute match storage from measured crop pair & PNG byte sizes."""
    match_seconds = 55 * 60  # 3,300 s
    total_frames_60fps = int(match_seconds * LOGICAL_FPS)  # 198,000 frames
    gap_60fps = max(3, int(round(LOGICAL_FPS * 0.4)))  # 24 frames
    harvests_per_stable_id = (total_frames_60fps - 1) // gap_60fps + 1  # 8,250

    mean_pair_bytes = float(all_valid_counts["mean_pair_bytes"])
    far_pair_bytes = float(all_valid_counts["far_pair_bytes"])
    near_pair_bytes = float(all_valid_counts["near_pair_bytes"])
    mean_single_file_bytes = mean_pair_bytes / 2.0
    allocated_single_file_bytes = _round_up_block(mean_single_file_bytes)
    allocated_pair_bytes = allocated_single_file_bytes * 2

    # Peak retained after temporal thinning (max_candidates_per_fragment = 24)
    stable_12_pairs = 12 * 24  # 288 pairs -> 576 files
    cap_4000_pairs = 4000 * 24  # 96,000 pairs -> 192,000 files

    # Cumulative writes over 55 min: scaled from measured stored_pairs rate AND at gap=24
    observed_pairs_per_frame = float(all_valid_counts["stored_pairs"]) / float(NUM_FRAMES)
    cum_pairs_observed_rate = int(round(observed_pairs_per_frame * total_frames_60fps))
    cum_pairs_12_stable_gap24 = 12 * harvests_per_stable_id  # 99,000 pairs -> 198,000 files

    mean_png_bytes = float(resolve_bench["pass1_and_pass2_escalated"]["ocr_crops_mean_png_bytes"])

    def _mb(b: float) -> float:
        return round(b / (1024.0 * 1024.0), 2)

    def _gb(b: float) -> float:
        return round(b / (1024.0 ** 3), 3)

    return {
        "is_estimate": True,
        "projection_method": "mean_sized_estimate_from_synthetic_crops",
        "size_assumptions": {
            "match_duration_min": 55,
            "fps": LOGICAL_FPS,
            "total_frames": total_frames_60fps,
            "harvest_gap_frames_target": gap_60fps,
            "harvests_per_stable_id_at_gap_24": harvests_per_stable_id,
            "max_candidates_per_fragment": 24,
            "max_raw_fragments": 4000,
            "file_suffixes": all_valid_counts["file_suffixes"],
            "sample_crop_dims": all_valid_counts["sample_crop_dims"],
            "measured_mean_pair_bytes": mean_pair_bytes,
            "measured_far_pair_bytes": far_pair_bytes,
            "measured_near_pair_bytes": near_pair_bytes,
            "filesystem_block_bytes": EXT4_BLOCK_BYTES,
            "allocated_pair_bytes_ext4_4k": allocated_pair_bytes,
            "note": (
                "Mean-sized analytic storage estimate from measured synthetic crop pairs "
                "(does not fill VM disk). Real matches vary with player distance/scale; "
                "ext4/XFS directory & inode metadata add minor overhead."
            ),
        },
        "retained_files": {
            "stable_12_ids": {
                "pairs": stable_12_pairs,
                "files": stable_12_pairs * 2,
                "estimated_logical_mb": _mb(stable_12_pairs * mean_pair_bytes),
                "estimated_allocated_ext4_4k_mb": _mb(stable_12_pairs * allocated_pair_bytes),
            },
            "worst_case_4000_fragments": {
                "pairs": cap_4000_pairs,
                "files": cap_4000_pairs * 2,
                "estimated_logical_mb": _mb(cap_4000_pairs * mean_pair_bytes),
                "estimated_logical_gb": _gb(cap_4000_pairs * mean_pair_bytes),
                "estimated_allocated_ext4_4k_mb": _mb(cap_4000_pairs * allocated_pair_bytes),
                "estimated_allocated_ext4_4k_gb": _gb(cap_4000_pairs * allocated_pair_bytes),
                "inodes_required": cap_4000_pairs * 2 + 1,
            },
        },
        "transient_pair": {
            "max_in_flight_pairs": 1,
            "max_in_flight_files": 2,
            "estimated_logical_bytes": round(mean_pair_bytes, 1),
            "estimated_allocated_ext4_4k_bytes": allocated_pair_bytes,
            "note": (
                "At most one transient pair (2 files) exists on disk before immediate "
                "unlinking during temporal thinning or fragment eviction."
            ),
        },
        "cumulative_writes_55min_estimate": {
            "scaled_from_measured_12_id_rate": {
                "pairs_written": cum_pairs_observed_rate,
                "files_written": cum_pairs_observed_rate * 2,
                "estimated_logical_mb": _mb(cum_pairs_observed_rate * mean_pair_bytes),
                "estimated_logical_gb": _gb(cum_pairs_observed_rate * mean_pair_bytes),
            },
            "stable_12_ids_at_gap_24": {
                "pairs_written": cum_pairs_12_stable_gap24,
                "files_written": cum_pairs_12_stable_gap24 * 2,
                "estimated_logical_mb": _mb(cum_pairs_12_stable_gap24 * mean_pair_bytes),
                "estimated_logical_gb": _gb(cum_pairs_12_stable_gap24 * mean_pair_bytes),
            },
        },
        "optional_ocr_crops_output_estimate": {
            "measured_mean_png_bytes": mean_png_bytes,
            "tracks_12_pass1_4png": {
                "files": 12 * 4,
                "estimated_logical_mb": _mb(12 * 4 * mean_png_bytes),
            },
            "tracks_12_pass2_12png": {
                "files": 12 * 12,
                "estimated_logical_mb": _mb(12 * 12 * mean_png_bytes),
            },
            "tracks_40_pass2_12png": {
                "files": 40 * 12,
                "estimated_logical_mb": _mb(40 * 12 * mean_png_bytes),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproducible synthetic Google Cloud VM benchmark for JerseyIdentifier harvest."
    )
    parser.add_argument(
        "--source-tree",
        type=Path,
        default=DEFAULT_SOURCE_TREE,
        help="Explicit baseline or candidate checkout root (or src/ directory containing jersey_id.py).",
    )
    parser.add_argument(
        "--label",
        default="run",
        help="Label for this benchmark run (e.g. baseline or patched).",
    )
    parser.add_argument(
        "--reps",
        type=int,
        default=3,
        help="Number of timed repetitions (>= 3).",
    )
    parser.add_argument(
        "--spill-root",
        type=Path,
        default=None,
        help="Parent directory on VM scratch disk for temporary harvest I/O (default: CLARA_TMP_DIR or system tmp).",
    )
    parser.add_argument(
        "--cv2-threads",
        type=int,
        default=None,
        help="Optional explicit cv2.setNumThreads() value to match baseline & candidate runs.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to save full JSON report.",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Optional baseline JSON report to compute relative speedup.",
    )
    parser.add_argument(
        "--baseline-unavailable-reason",
        default=None,
        help="Optional explanation recorded when matching baseline source/image is unavailable.",
    )
    args = parser.parse_args()

    if args.cv2_threads is not None:
        cv2.setNumThreads(int(args.cv2_threads))

    repo_root_hint, mod_path = _resolve_jersey_module_path(args.source_tree)
    git_state = _inspect_git_state(repo_root_hint)
    ji = _load_jersey_id_module(mod_path)
    loaded_module_path = str(Path(ji.__file__).resolve())

    reps = max(3, int(args.reps))
    specs = _make_player_specs()
    sharp_frame = _render_court_frame(specs, blur_sigma=0.0, contrast_scale=1.0)
    blurry_frame = _render_court_frame(specs, blur_sigma=12.0, contrast_scale=0.3)

    valid_poses = {sp["tid"]: _make_pose_for_bbox(ji, sp["bbox"], arm_occluded=False) for sp in specs}
    occl_poses = {sp["tid"]: _make_pose_for_bbox(ji, sp["bbox"], arm_occluded=True) for sp in specs}

    # Scenario 1: all-valid (1,000 frames indexed 0..999 x 12 stable player IDs, stride 1, 60 fps)
    all_valid_frames = [sharp_frame] * NUM_FRAMES
    all_valid_inputs = [
        [(sp["tid"], sp["bbox"], valid_poses[sp["tid"]]) for sp in specs]
        for _ in range(NUM_FRAMES)
    ]

    # Scenario 2: blur and arm occlusion followed by recovery.
    # Each degraded window spans 30 frames (> 24-frame 60 fps harvest gap) every
    # 120 frames, alternating motion blur and arm occlusion so BOTH causes are
    # guaranteed to reach extract_torso_variants(), reject, and recover in both
    # baseline and gated implementations.
    recov_frames: list[np.ndarray] = []
    recov_inputs: list[list[tuple[int, tuple[float, float, float, float], dict[str, Any]]]] = []
    recov_causes: list[str] = []
    for fidx in range(NUM_FRAMES):
        cycle = fidx // 120
        in_window = (fidx % 120) < 30
        use_blur = in_window and (cycle % 2 == 0)
        use_occl = in_window and (cycle % 2 == 1)
        recov_frames.append(blurry_frame if use_blur else sharp_frame)
        recov_causes.append(
            "blur" if use_blur else ("arm_occlusion" if use_occl else "valid")
        )
        row = []
        for sp in specs:
            pose = occl_poses[sp["tid"]] if use_occl else valid_poses[sp["tid"]]
            row.append((sp["tid"], sp["bbox"], pose))
        recov_inputs.append(row)

    spill_base: str | None = None
    if args.spill_root is not None:
        args.spill_root.mkdir(parents=True, exist_ok=True)
        spill_base = str(args.spill_root.resolve())
    elif os.environ.get("CLARA_TMP_DIR", "").strip():
        env_tmp = Path(os.environ["CLARA_TMP_DIR"].strip())
        env_tmp.mkdir(parents=True, exist_ok=True)
        spill_base = str(env_tmp.resolve())

    with tempfile.TemporaryDirectory(prefix="clara_harvest_bench_", dir=spill_base) as tmp_dir:
        tmp_root = Path(tmp_dir)
        print(
            f"[bench:{args.label}] module={loaded_module_path} rev={git_state['revision']}",
            file=sys.stderr,
            flush=True,
        )
        print(f"[bench:{args.label}] running all_valid ({reps} reps)...", file=sys.stderr, flush=True)
        all_valid_res = _benchmark_scenario(
            ji, "all_valid", all_valid_frames, all_valid_inputs, tmp_root, reps
        )
        print(
            f"[bench:{args.label}] running blur_occlusion_recovery ({reps} reps)...",
            file=sys.stderr,
            flush=True,
        )
        recov_res = _benchmark_scenario(
            ji,
            "blur_occlusion_recovery",
            recov_frames,
            recov_inputs,
            tmp_root,
            reps,
            frame_causes=recov_causes,
            required_causes=("blur", "arm_occlusion"),
        )
        print(f"[bench:{args.label}] running deferred_resolve ({reps} reps)...", file=sys.stderr, flush=True)
        resolve_res = _benchmark_deferred_resolve(
            ji, all_valid_frames, all_valid_inputs, tmp_root, reps=reps
        )
        print(f"[bench:{args.label}] running short_track_coverage...", file=sys.stderr, flush=True)
        short_tracks_res = _benchmark_short_track_coverage(ji, specs, tmp_root)
        storage_est = _compute_55min_storage_estimate(all_valid_res["counts"], resolve_res)

    report: dict[str, Any] = {
        "label": args.label,
        "synthetic": True,
        "synthetic_note": (
            "Synthetic direct JerseyIdentifier.observe()/resolve() benchmark outside "
            "the full YOLO/VballNet inference loop; do not equate with end-to-end video FPS."
        ),
        "source": {
            "source_tree": str(args.source_tree.expanduser().resolve()),
            "loaded_module_path": loaded_module_path,
            "git_revision": git_state["revision"],
            "git_dirty_tracked_files": git_state["dirty_tracked_files"],
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "cv2_version": cv2.__version__,
            "cv2_num_threads": cv2.getNumThreads(),
            "cv2_optimized": cv2.useOptimized(),
            "numpy_version": np.__version__,
            "spill_root": spill_base or tempfile.gettempdir(),
        },
        "scenarios": {
            "all_valid": all_valid_res,
            "blur_occlusion_recovery": recov_res,
        },
        "deferred_resolve_mock_ocr": resolve_res,
        "short_track_coverage": short_tracks_res,
        "storage_estimate_55min": storage_est,
    }

    if args.compare is not None:
        if not args.compare.is_file():
            raise FileNotFoundError(f"Baseline JSON no encontrado: {args.compare}")
        base = json.loads(args.compare.read_text(encoding="utf-8"))
        speedups: dict[str, Any] = {}
        for sc_name in ("all_valid", "blur_occlusion_recovery"):
            b_sc = base["scenarios"][sc_name]
            p_sc = report["scenarios"][sc_name]
            b_mean = b_sc["elapsed_ms_per_frame"]["mean"]
            p_mean = p_sc["elapsed_ms_per_frame"]["mean"]
            b_p95 = b_sc["elapsed_ms_per_frame"]["p95"]
            p_p95 = p_sc["elapsed_ms_per_frame"]["p95"]
            b_p99 = b_sc["elapsed_ms_per_frame"]["p99"]
            p_p99 = p_sc["elapsed_ms_per_frame"]["p99"]
            b_cpu = b_sc["cpu_ms_per_1000_calls"]["mean"]
            p_cpu = p_sc["cpu_ms_per_1000_calls"]["mean"]
            speedups[sc_name] = {
                "elapsed_mean_speedup_x": round(b_mean / max(p_mean, 1e-9), 2),
                "elapsed_p95_speedup_x": round(b_p95 / max(p_p95, 1e-9), 2),
                "elapsed_p99_speedup_x": round(b_p99 / max(p_p99, 1e-9), 2),
                "cpu_per_1000_calls_speedup_x": round(b_cpu / max(p_cpu, 1e-9), 2),
            }
        report["relative_speedup_vs_baseline"] = {
            "synthetic": True,
            "baseline_label": base.get("label"),
            "baseline_loaded_module_path": (base.get("source") or {}).get("loaded_module_path"),
            "baseline_git_revision": (base.get("source") or {}).get("git_revision"),
            "candidate_loaded_module_path": loaded_module_path,
            "candidate_git_revision": git_state["revision"],
            "scenarios": speedups,
        }
    elif args.baseline_unavailable_reason:
        report["relative_speedup_vs_baseline"] = {
            "status": "unavailable",
            "reason": args.baseline_unavailable_reason,
        }

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
