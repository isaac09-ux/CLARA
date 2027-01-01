#!/usr/bin/env python3
"""pack_shards.py — Empaquetador de shards `.safetensors` con split estricto por `match_id`.

Une ventanas de múltiples partidos (dumpeadas o etiquetadas con SoM/HITL), divide
`train` / `val` / `test` **estrictamente por `match_id`** (cero fuga de rallies del
mismo partido entre splits) y empaqueta bloques de hasta `2048` muestras en:
  - `shards/train_0000.safetensors`, `shards/val_0000.safetensors`, `shards/test_0000.safetensors`
    con exactamente las 9 claves que espera `train_interaction_scorer.py`:
      `ball_seq`, `player_seq`, `player_mask`, `audio_seq`, `event_vec`,
      `target_who`, `target_action`, `sample_weight`, `is_parallax`.
  - `manifest.parquet` (si `pyarrow` está instalado; respaldo limpio a `manifest.jsonl`).
  - `vocab.json` (clases WHO/ACTION, contrato de shapes/dtypes y conteos por split).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
for p in (str(ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rally_engine.config import MAX_PLAYERS, WINDOW_FRAMES  # noqa: E402
from rally_engine.interaction_scorer import (  # noqa: E402
    ACTION_NONE,
    ALL_ACTIONS,
    NUM_ACTION_CLASSES,
    NUM_WHO_CLASSES,
    WHO_CLASS_NAMES,
    WHO_FALSE_CP,
)
try:
    from .build_som_labels import apply_hitl_overrides
except ImportError:  # pragma: no cover — ejecución directa como script
    from tools.dataset_builder.build_som_labels import apply_hitl_overrides

SHARD_TENSOR_KEYS: tuple[str, ...] = (
    "ball_seq",
    "player_seq",
    "player_mask",
    "audio_seq",
    "event_vec",
    "target_who",
    "target_action",
    "sample_weight",
    "is_parallax",
)


def split_matches_strict(
    match_ids: list[str] | set[str],
    *,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, str]:
    """Asigna cada `match_id` único exactamente a un split (`train`, `val` o `test`).

    Garantiza 0 fuga de partidos entre splits (`train ∩ val = ∅`, `train ∩ test = ∅`,
    `val ∩ test = ∅`).
    """
    unique_ids = sorted({str(m) for m in match_ids})
    n = len(unique_ids)
    if n == 0:
        return {}

    rng = random.Random(int(seed))
    shuffled = list(unique_ids)
    rng.shuffle(shuffled)

    if n == 1:
        return {shuffled[0]: "train"}

    if n == 2:
        if val_ratio > 0:
            return {shuffled[0]: "train", shuffled[1]: "val"}
        if test_ratio > 0:
            return {shuffled[0]: "train", shuffled[1]: "test"}
        return {shuffled[0]: "train", shuffled[1]: "train"}

    n_val = max(1, int(round(n * val_ratio))) if val_ratio > 0 else 0
    n_test = max(1, int(round(n * test_ratio))) if test_ratio > 0 else 0
    while n_val + n_test >= n:
        if n_test >= n_val and n_test > 0:
            n_test -= 1
        elif n_val > 0:
            n_val -= 1
        else:
            break

    val_set = set(shuffled[:n_val])
    test_set = set(shuffled[n_val : n_val + n_test])
    train_set = set(shuffled[n_val + n_test :])

    assert train_set.isdisjoint(val_set), "Fuga detectada entre train y val"
    assert train_set.isdisjoint(test_set), "Fuga detectada entre train y test"
    assert val_set.isdisjoint(test_set), "Fuga detectada entre val y test"

    mapping: dict[str, str] = {}
    for mid in train_set:
        mapping[mid] = "train"
    for mid in val_set:
        mapping[mid] = "val"
    for mid in test_set:
        mapping[mid] = "test"
    return mapping


def discover_match_pairs(input_dir: str | Path) -> list[tuple[Path, Path]]:
    """Descubre pares `(windows_npz, meta_jsonl)` en `input_dir`, priorizando archivos etiquetados."""
    root = Path(input_dir)
    labeled: dict[str, tuple[Path, Path]] = {}
    raw: dict[str, tuple[Path, Path]] = {}

    for meta_p in sorted(root.glob("*_labeled_meta.jsonl")):
        mid = meta_p.name[: -len("_labeled_meta.jsonl")]
        npz_cand = root / f"{mid}_windows_labeled.npz"
        if not npz_cand.is_file():
            npz_cand = root / f"{mid}_windows.npz"
        if npz_cand.is_file():
            labeled[mid] = (npz_cand, meta_p)

    for meta_p in sorted(root.glob("*_meta.jsonl")):
        if meta_p.name.endswith("_labeled_meta.jsonl"):
            continue
        mid = meta_p.name[: -len("_meta.jsonl")]
        if mid in labeled:
            continue
        npz_cand = root / f"{mid}_windows.npz"
        if npz_cand.is_file():
            raw[mid] = (npz_cand, meta_p)

    merged = {**raw, **labeled}
    return [merged[k] for k in sorted(merged.keys())]


def _save_safetensors_shard(tensors_np: dict[str, np.ndarray], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        from safetensors.torch import save_file

        tensors_pt = {
            k: torch.from_numpy(np.ascontiguousarray(v))
            for k, v in tensors_np.items()
        }
        save_file(tensors_pt, str(dest))
    except ImportError:
        from safetensors.numpy import save_file as np_save_file

        np_save_file({k: np.ascontiguousarray(v) for k, v in tensors_np.items()}, str(dest))


def _write_manifest(
    manifest_rows: list[dict[str, Any]],
    out_dir: Path,
    manifest_format: str = "auto",
) -> Path:
    fmt = manifest_format.lower().strip()
    if fmt in ("auto", "parquet"):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq

            pq_path = out_dir / "manifest.parquet"
            table = pa.Table.from_pylist(manifest_rows)
            pq.write_table(table, pq_path)
            return pq_path
        except ImportError:
            if fmt == "parquet":
                raise RuntimeError("Se solicitó --manifest-format parquet pero `pyarrow` no está instalado.")

    jsonl_path = out_dir / "manifest.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in manifest_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return jsonl_path


def build_vocab_payload(split_matches: dict[str, list[str]], split_counts: dict[str, int]) -> dict[str, Any]:
    """Construye `vocab.json` con clases, contrato de shapes y distribución de splits."""
    return {
        "version": "1.0.0",
        "window_frames": WINDOW_FRAMES,
        "center_frame_index": WINDOW_FRAMES // 2,
        "max_players": MAX_PLAYERS,
        "num_who_classes": NUM_WHO_CLASSES,
        "who_classes": {str(i): name for i, name in enumerate(WHO_CLASS_NAMES)},
        "num_action_classes": NUM_ACTION_CLASSES,
        "action_classes": {str(i): name for i, name in enumerate(ALL_ACTIONS)},
        "tensor_contract": {
            "ball_seq": {"shape": [WINDOW_FRAMES, 10], "dtype": "float16"},
            "player_seq": {"shape": [WINDOW_FRAMES, MAX_PLAYERS, 78], "dtype": "float16"},
            "player_mask": {"shape": [WINDOW_FRAMES, MAX_PLAYERS], "dtype": "bool"},
            "audio_seq": {"shape": [WINDOW_FRAMES, 4], "dtype": "float16"},
            "event_vec": {"shape": [10], "dtype": "float16"},
            "target_who": {"shape": [], "dtype": "int64"},
            "target_action": {"shape": [], "dtype": "int64"},
            "sample_weight": {"shape": [], "dtype": "float32"},
            "is_parallax": {"shape": [], "dtype": "bool"},
        },
        "splits": {
            split: {
                "n_matches": len(mids),
                "matches": sorted(mids),
                "n_samples": int(split_counts.get(split, 0)),
            }
            for split, mids in split_matches.items()
        },
    }


def pack_shards(
    match_pairs: list[tuple[str | Path, str | Path]],
    out_dir: str | Path,
    *,
    shard_size: int = 2048,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    hitl_review_paths: list[str | Path] | None = None,
    manifest_format: str = "auto",
) -> dict[str, Any]:
    """Empaqueta múltiples partidos en shards `.safetensors` sin fuga de `match_id`."""
    if shard_size < 1:
        raise ValueError("shard_size debe ser >= 1")

    dest = Path(out_dir)
    shards_dir = dest / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    # Cargar HITL opcionales para garantizar prioridad absoluta (`sample_weight = 1.0`)
    hitl_payloads = [
        json.loads(Path(hp).read_text(encoding="utf-8"))
        for hp in (hitl_review_paths or [])
        if Path(hp).is_file()
    ]

    records_by_match: dict[str, list[tuple[dict[str, np.ndarray], dict[str, Any]]]] = defaultdict(list)

    for npz_p, meta_p in match_pairs:
        npz_path, meta_path = Path(npz_p), Path(meta_p)
        with np.load(npz_path) as data:
            arrays = {k: np.array(data[k], copy=False) for k in data.files}

        meta_rows = [
            json.loads(line)
            for line in meta_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for row in meta_rows:
            row.setdefault("target_who", int(row.get("viterbi_who", WHO_FALSE_CP)))
            row.setdefault("target_action", int(row.get("viterbi_action", ACTION_NONE)))
            row.setdefault("label_source", "viterbi_auto")
            row.setdefault("drop", False)

        for hp in hitl_payloads:
            apply_hitl_overrides(meta_rows, hp)

        n_arr = int(arrays["ball_seq"].shape[0])
        for i, row in enumerate(meta_rows):
            if i >= n_arr or row.get("drop"):
                continue
            who = int(row["target_who"])
            act = int(row["target_action"])
            if not (0 <= who < NUM_WHO_CLASSES) or not (0 <= act < NUM_ACTION_CLASSES):
                continue
            mid = str(row["match_id"])
            sample_tensors = {
                "ball_seq": arrays["ball_seq"][i].astype(np.float16),
                "player_seq": arrays["player_seq"][i].astype(np.float16),
                "player_mask": arrays["player_mask"][i].astype(bool),
                "audio_seq": arrays["audio_seq"][i].astype(np.float16),
                "event_vec": arrays["event_vec"][i].astype(np.float16),
            }
            records_by_match[mid].append((sample_tensors, row))

    match_to_split = split_matches_strict(
        list(records_by_match.keys()),
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    split_buckets: dict[str, list[tuple[dict[str, np.ndarray], dict[str, Any]]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    split_matches: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for mid in sorted(records_by_match.keys()):
        sp = match_to_split[mid]
        split_matches[sp].append(mid)
        split_buckets[sp].extend(records_by_match[mid])

    # Barajar muestras dentro de cada split (nunca entre splits)
    rng = random.Random(int(seed) + 1)
    manifest_rows: list[dict[str, Any]] = []
    shard_files: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    split_counts: dict[str, int] = {}

    for split_name in ("train", "val", "test"):
        bucket = split_buckets[split_name]
        if split_name == "train":
            rng.shuffle(bucket)
        split_counts[split_name] = len(bucket)

        for shard_idx, start in enumerate(range(0, len(bucket), shard_size)):
            chunk = bucket[start : start + shard_size]
            if not chunk:
                continue
            shard_name = f"{split_name}_{shard_idx:04d}.safetensors"
            shard_path = shards_dir / shard_name

            packed = {
                "ball_seq": np.stack([t["ball_seq"] for t, _ in chunk], axis=0).astype(np.float16),
                "player_seq": np.stack([t["player_seq"] for t, _ in chunk], axis=0).astype(np.float16),
                "player_mask": np.stack([t["player_mask"] for t, _ in chunk], axis=0).astype(bool),
                "audio_seq": np.stack([t["audio_seq"] for t, _ in chunk], axis=0).astype(np.float16),
                "event_vec": np.stack([t["event_vec"] for t, _ in chunk], axis=0).astype(np.float16),
                "target_who": np.array([int(r["target_who"]) for _, r in chunk], dtype=np.int64),
                "target_action": np.array([int(r["target_action"]) for _, r in chunk], dtype=np.int64),
                "sample_weight": np.array([float(r.get("sample_weight", 1.0)) for _, r in chunk], dtype=np.float32),
                "is_parallax": np.array([bool(r.get("is_parallax", False)) for _, r in chunk], dtype=bool),
            }
            assert tuple(packed.keys()) == SHARD_TENSOR_KEYS
            _save_safetensors_shard(packed, shard_path)
            shard_files[split_name].append(str(shard_path))

            for idx_in_shard, (_, r) in enumerate(chunk):
                manifest_rows.append({
                    "split": split_name,
                    "shard_file": f"shards/{shard_name}",
                    "index_in_shard": idx_in_shard,
                    "match_id": str(r["match_id"]),
                    "rally_id": int(r.get("rally_id", -1)),
                    "frame_idx": int(r["frame_idx"]),
                    "target_who": int(r["target_who"]),
                    "target_action": int(r["target_action"]),
                    "sample_weight": float(r.get("sample_weight", 1.0)),
                    "is_parallax": bool(r.get("is_parallax", False)),
                    "tier": str(r.get("tier") or "unknown"),
                    "label_source": str(r.get("label_source") or "viterbi_auto"),
                })

    manifest_path = _write_manifest(manifest_rows, dest, manifest_format=manifest_format)
    vocab_path = dest / "vocab.json"
    vocab_payload = build_vocab_payload(split_matches, split_counts)
    vocab_path.write_text(json.dumps(vocab_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "out_dir": str(dest),
        "manifest_path": str(manifest_path),
        "vocab_path": str(vocab_path),
        "shard_files": shard_files,
        "split_matches": split_matches,
        "split_counts": split_counts,
        "total_samples": sum(split_counts.values()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Empaquetador de shards .safetensors con split estricto por match_id (Ola 5)"
    )
    ap.add_argument("--input-dir", required=True, help="Directorio con <match_id>_windows.npz y *_meta.jsonl")
    ap.add_argument("--out-dir", required=True, help="Directorio destino del dataset (shards/, manifest, vocab.json)")
    ap.add_argument("--shard-size", type=int, default=2048, help="Máximo de muestras por shard (default: 2048)")
    ap.add_argument("--val-ratio", type=float, default=0.15, help="Proporción de partidos para val (default: 0.15)")
    ap.add_argument("--test-ratio", type=float, default=0.15, help="Proporción de partidos para test (default: 0.15)")
    ap.add_argument("--seed", type=int, default=42, help="Semilla determinista de split por partido")
    ap.add_argument(
        "--hitl-review", action="append", default=[],
        help="Archivo(s) de revisión HITL opcionales (pueden pasarse múltiples veces)",
    )
    ap.add_argument(
        "--manifest-format", choices=("auto", "parquet", "jsonl"), default="auto",
        help="Formato del manifiesto (default: auto → parquet si hay pyarrow, si no jsonl)",
    )
    args = ap.parse_args(argv)

    pairs = discover_match_pairs(args.input_dir)
    if not pairs:
        print(f"ERROR: no se encontraron pares (*_windows.npz + *_meta.jsonl) en {args.input_dir}", file=sys.stderr)
        return 2

    summary = pack_shards(
        pairs,
        args.out_dir,
        shard_size=args.shard_size,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        hitl_review_paths=args.hitl_review,
        manifest_format=args.manifest_format,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
