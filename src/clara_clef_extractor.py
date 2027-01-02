"""clara_clef_extractor.py — Extractor de casos `clara_clef_v1` desde tracking de CLARA.

Exporta desde `scouting_data.json` (+ video original o recortes existentes) hacia un
JSONL `clara_clef_v1` 100 % validado y recortes de torso respetando privacidad (debajo
de la nariz cuando hay pose):
  1. Ventanas de `dorsal`: prioriza casos escalados/difíciles (`review`, `provisional`,
     `unresolved`, `conflict`, `mixed_identities`, baja confianza o cercanía a red),
     construyendo lista corta de candidatos reales del partido + distractores confusos.
  2. Pares de `continuidad`:
       - `entre_tramos`: track que se corta y reaparece cerca en el mismo ámbito
         (o sugerido por `player_registry` / `ocr_stitch_candidates`), con `coseno_radio`
         si ambos tienen embedding C-RADIOv4.
       - `frontera_interna`: alrededor de cruces/oclusiones o switches sospechosos dentro
         de un mismo track (`tracking_continuity.identity_switches`, `mixed_identities`
         o saltos físicos).

Sin dorsales observados ni plantilla, o con --solo-recortes, solo se guarda el índice
privado para revisión. El MP4 original debe corresponder al mismo intervalo y encuadre.
Si faltan imágenes sin --video se devuelve un plan. Los casos para Clef se emiten con `targets = null` listos para etiquetado manual o cascada
Clef, con cero claves prohibidas dentro de `record.state`. El mapeo privado
(`caso -> track_id`) se guarda en un archivo índice separado `<partido>_clef_index.json`.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Sequence

import numpy as np

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from clara_clef_data import (  # noqa: E402
    build_continuity_record,
    build_dorsal_record,
    save_jsonl,
    validate_jsonl_records,
)

# Mapa de distractores difíciles para enriquecer listas cortas de candidatos `n_<X>`
HARD_DISTRACTORS: dict[int, tuple[int, ...]] = {
    1: (11, 7, 10),
    2: (8, 12, 22),
    3: (23, 8, 13),
    6: (16, 8, 9),
    7: (1, 17, 11),
    8: (2, 3, 18),
    11: (1, 14, 17),
    16: (6, 19, 18),
    18: (19, 8, 16),
    19: (18, 16, 10),
    23: (3, 13, 28),
}

NOSE_KP = 0
L_SHOULDER_KP, R_SHOULDER_KP = 5, 6
L_HIP_KP, R_HIP_KP = 11, 12


def _sanitize_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "partido")).strip("_")
    return cleaned or "partido"


def _unit_cosine(a: Sequence[float] | None, b: Sequence[float] | None) -> float | None:
    if not a or not b or len(a) != len(b):
        return None
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-8 or nb < 1e-8 or not (math.isfinite(na) and math.isfinite(nb)):
        return None
    cos = float(np.dot(va, vb) / (na * nb))
    if not math.isfinite(cos):
        return None
    return max(-1.0, min(1.0, cos))


def _resolve_ambito(row: dict[str, Any]) -> str:
    ident = row.get("identity") or {}
    scope = ident.get("identity_scope")
    if isinstance(scope, str) and scope.strip():
        return scope.strip()
    side = row.get("side")
    if side in ("A", "B"):
        epoch = row.get("orientation_epoch")
        return f"side:{side}:epoch:{epoch}" if epoch is not None else f"side:{side}"
    team = row.get("team")
    if isinstance(team, str) and team.strip():
        return f"team:{team.strip()}"
    return "cancha:general"


def _select_evenly_spaced(samples: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
    if not samples or k <= 0:
        return []
    if len(samples) <= k:
        return list(samples)
    if k == 1:
        return [samples[len(samples) // 2]]
    indices = sorted({int(round(i * (len(samples) - 1) / (k - 1))) for i in range(k)})
    return [samples[idx] for idx in indices]


def _torso_crop_box(
    sample: dict[str, Any],
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int] | None:
    """Calcula recorte de torso respetando la regla de privacidad (strictly below nose)."""
    bbox = sample.get("bbox")
    pose = sample.get("pose") or {}
    kp = pose.get("kp") or []
    sc = pose.get("sc") or []

    x1 = y1 = x2 = y2 = None
    if len(kp) >= 13 and len(sc) >= 13:
        pts_torso = [kp[i] for i in (L_SHOULDER_KP, R_SHOULDER_KP, L_HIP_KP, R_HIP_KP) if sc[i] >= 0.3]
        if len(pts_torso) >= 2:
            xs = [float(p[0]) for p in pts_torso]
            ys = [float(p[1]) for p in pts_torso]
            tw = max(max(xs) - min(xs), 16.0)
            th = max(max(ys) - min(ys), 20.0)
            x1 = min(xs) - 0.30 * tw
            x2 = max(xs) + 0.30 * tw
            y1 = min(ys) - 0.15 * th
            y2 = max(ys) + 0.25 * th

    if (x1 is None or y1 is None or x2 is None or y2 is None) and isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        bx1, by1, bx2, by2 = map(float, bbox[:4])
        bh = max(by2 - by1, 1.0)
        x1, x2 = bx1, bx2
        # Excluir cabeza (20 % superior de la caja) cuando no hay pose
        y1 = by1 + 0.20 * bh
        y2 = by1 + 0.70 * bh

    if x1 is None or y1 is None or x2 is None or y2 is None:
        return None

    # Regla de privacidad de CLARA: nunca incluir cara si la nariz es visible
    if len(kp) > NOSE_KP and len(sc) > NOSE_KP and sc[NOSE_KP] >= 0.25:
        nose_y = float(kp[NOSE_KP][1])
        y1 = max(y1, nose_y + 4.0)

    ix1 = max(0, min(frame_w - 2, int(round(x1))))
    iy1 = max(0, min(frame_h - 2, int(round(y1))))
    ix2 = max(ix1 + 2, min(frame_w, int(round(x2))))
    iy2 = max(iy1 + 2, min(frame_h, int(round(y2))))
    if ix2 - ix1 < 4 or iy2 - iy1 < 4:
        return None
    return ix1, iy1, ix2, iy2


def _attach_raw_samples(requests, wanted, raw_tracks):
    """Cruce exacto por pista de origen y cuadro, incluso si cambió el ID final."""
    if not wanted:
        return
    if raw_tracks is None:
        raise ValueError("Faltan cajas de torso. Proporciona raw_tracks.json de la misma corrida.")
    if not isinstance(raw_tracks, dict):
        from rally_engine.poses import load_raw_tracks_for_frames
        raw_tracks = load_raw_tracks_for_frames(raw_tracks, {k[1] for k in wanted}, max_gap=0)
    hits = {}
    for raw_id, samples in raw_tracks.items():
        for sample in samples:
            key = (int(raw_id), int(sample["frame"]))
            if key in wanted:
                if key in hits:
                    raise ValueError(f"Muestra de raw_tracks.json duplicada {key}")
                hits[key] = sample
    for key, paths in wanted.items():
        if key not in hits:
            raise ValueError(f"Falta la muestra original {key} en raw_tracks.json")
        for path in paths:
            requests[key[1]].append((path, hits[key]))


def _frames_by_time(video_path, frames, fps, total_frames):
    """El original VFR puede tener otro número de cuadros. Buscar el PTS más próximo."""
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("Para el MP4 original instala PyAV o usa el video procesado a los FPS de CLARA.") from exc
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        origin, unit = stream.start_time or 0, float(stream.time_base)
        if total_frames and stream.duration and abs(stream.duration * unit - total_frames / fps) > 2 / fps:
            raise ValueError("El intervalo del original no coincide con el del tracking")
        decoded = before = after = None
        previous = -1.
        for idx in frames:
            t = idx / fps
            if decoded is None or t - previous > .6:
                container.seek(origin + int(t / unit), stream=stream, backward=True)
                decoded = container.decode(stream)
                before = after = None
            while after is None or after[0] < t - 1e-7:
                frame = next(decoded, None)
                if frame is None:
                    break
                if frame.pts is not None:
                    before, after = after, ((frame.pts - origin) * unit, frame)
            choices = [x for x in (before, after) if x is not None]
            if not choices:
                raise ValueError(f"No se pudo decodificar el cuadro {idx}")
            sec, nearest = min(choices, key=lambda x: abs(x[0] - t))
            if abs(sec - t) * fps > 1.05:
                raise ValueError(f"Desfase de más de un cuadro al extraer la muestra {idx}")
            previous = t
            yield idx, nearest.to_ndarray(format="bgr24")


def _tracking_frames(video_path, indices, fps, total_frames, size):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"No se pudo abrir el video para extraer recortes de {video_path}")
    try:
        wh = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if (size and tuple(size) != wh) or abs(cap.get(cv2.CAP_PROP_FPS) - fps) > .001:
            cap.release()
            yield from _frames_by_time(video_path, indices, fps, total_frames)
            return
        if total_frames and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) != total_frames:
            raise ValueError("El número de cuadros del video no coincide con el tracking")
        for idx in indices:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, idx):
                raise ValueError(f"No se pudo buscar el cuadro {idx}")
            ok, img = cap.read()
            if not ok or img is None or abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - idx - 1) > .5:
                raise ValueError(f"No se pudo verificar el cuadro {idx}")
            yield idx, img
    finally:
        cap.release()


def _extract_crops_from_video(video_path, requests_by_frame, *, fps, total_frames, size):
    """Validar las referencias antes de publicar el índice de la corrida."""
    import cv2

    written = set()
    indices = sorted(requests_by_frame)
    if not math.isfinite(fps) or fps <= 0 or indices[0] < 0 or (total_frames and indices[-1] >= total_frames):
        raise ValueError("Tiempo de tracking inválido para extraer recortes")
    for idx, img in _tracking_frames(video_path, indices, fps, total_frames, size):
        fh, fw = img.shape[:2]
        w, h = size or (fw, fh)
        if min(w, h) <= 0 or fw * h != fh * w:
            raise ValueError("El encuadre del video difiere del tracking")
        for dest_path, sample in requests_by_frame[idx]:
            box = _torso_crop_box(sample, w, h)
            if box is None:
                raise ValueError(f"Falta una caja de torso válida en el cuadro {idx}")
            x1, y1, x2, y2 = box
            crop = img[round(y1*fh/h):round(y2*fh/h), round(x1*fw/w):round(x2*fw/w)]
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            if not crop.size or not cv2.imwrite(str(dest_path), crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                raise RuntimeError(f"No se pudo escribir el recorte {dest_path}")
            written.add(dest_path)
    return written


def _collect_match_dorsal_pool(
    tracks: list[dict[str, Any]],
    roster_numbers: Sequence[int] = (),
) -> dict[str, list[int]]:
    """Agrupa dorsales reales observados por ámbito (más roster) para listas cortas."""
    by_scope: dict[str, set[int]] = defaultdict(set)
    global_nums: set[int] = {int(n) for n in roster_numbers if 1 <= int(n) <= 99}

    for row in tracks:
        scope = _resolve_ambito(row)
        ident = row.get("identity") or {}
        for key in ("number", "proposed_number", "second_choice"):
            val = ident.get(key)
            if isinstance(val, int) and 1 <= val <= 99:
                by_scope[scope].add(val)
                global_nums.add(val)
        for val in ident.get("distinct_numbers") or ():
            if isinstance(val, int) and 1 <= val <= 99:
                by_scope[scope].add(val)
                global_nums.add(val)

    out: dict[str, list[int]] = {"__global__": sorted(global_nums)}
    for scope, nums in by_scope.items():
        out[scope] = sorted(nums)
    return out


def _build_candidate_shortlist(
    row: dict[str, Any],
    scope_pool: dict[str, list[int]],
    *,
    max_candidates: int = 8,
) -> list[int]:
    """Construye lista corta realista de dorsales del partido + distractores difíciles."""
    scope = _resolve_ambito(row)
    ident = row.get("identity") or {}

    seeds: list[int] = []
    for key in ("number", "proposed_number", "second_choice"):
        val = ident.get(key)
        if isinstance(val, int) and 1 <= val <= 99 and val not in seeds:
            seeds.append(val)
    for val in ident.get("distinct_numbers") or ():
        if isinstance(val, int) and 1 <= val <= 99 and val not in seeds:
            seeds.append(val)

    # Añadir distractores confusos para los candidatos semilla
    candidates: list[int] = list(seeds)
    for s in seeds:
        for dist_n in HARD_DISTRACTORS.get(s, ()):
            if dist_n not in candidates:
                candidates.append(dist_n)

    # Completar con dorsales reales del mismo ámbito y luego globales del partido
    for n in scope_pool.get(scope, ()):
        if n not in candidates:
            candidates.append(n)
    for n in scope_pool.get("__global__", ()):
        if n not in candidates:
            candidates.append(n)

    return sorted(candidates[:max_candidates])


def _dorsal_priority_score(row: dict[str, Any], samples: list[dict[str, Any]], net_y: float) -> tuple[int, float]:
    """Prioriza casos difíciles/escalados (obstáculos de red, baja conf, mixtos, review)."""
    ident = row.get("identity") or {}
    status = str(row.get("player_status") or "")
    score = 0
    if ident.get("mixed_identities") or status == "unresolved":
        score += 50
    if ident.get("needs_review") or status in ("review", "conflict"):
        score += 40
    if ident.get("continuity_pending"):
        score += 35
    if status == "provisional" or ident.get("number") is None:
        score += 30
    conf = float(ident.get("confidence") or 0.0)
    if conf < 0.90:
        score += 20
    # Cercanía a la red (alta probabilidad de obstáculo `red` u `ocultacion`)
    ys = [float(s["court_y"]) for s in samples if s.get("court_y") is not None]
    if ys and min(abs(y - net_y) for y in ys) <= 1.6:
        score += 15
    return score, float(len(samples))


def _find_internal_switch_frames(
    row: dict[str, Any],
    samples: list[dict[str, Any]],
    switch_events: dict[str, Any],
    *,
    fps: float,
    stride: int,
) -> list[tuple[int, int]]:
    """Localiza `(cut_frame, delta_cuadros)` sospechosos dentro de un mismo track."""
    tid = row["id"]
    found: list[tuple[int, int]] = []
    ev = switch_events.get(str(tid)) or switch_events.get(tid)
    if isinstance(ev, dict):
        cuts = []
        if isinstance(ev.get("cuts"), list) and ev["cuts"]:
            cuts = [int(c) for c in ev["cuts"] if c is not None]
        elif ev.get("cut") is not None:
            cuts = [int(ev["cut"])]
        elif ev.get("start") is not None and ev.get("end") is not None:
            cuts = [int((int(ev["start"]) + int(ev["end"])) // 2)]
        for c in cuts:
            before = [s["frame"] for s in samples if s["frame"] < c]
            after = [s["frame"] for s in samples if s["frame"] >= c]
            if before and after:
                found.append((c, max(0, int(after[0]) - int(before[-1]))))
        if found:
            return found

    # Heurística física para fronteras internas sospechosas (cruce/salto o hueco + mixed_identities)
    ident = row.get("identity") or {}
    is_suspicious = bool(ident.get("mixed_identities") or ident.get("continuity_pending"))
    best_jump: tuple[float, int, int] | None = None
    for a, b in zip(samples, samples[1:]):
        df = int(b["frame"]) - int(a["frame"])
        if df <= 0:
            continue
        ax, ay = a.get("court_x"), a.get("court_y")
        bx, by = b.get("court_x"), b.get("court_y")
        jump_m = (
            math.hypot(float(bx) - float(ax), float(by) - float(ay))
            if (ax is not None and ay is not None and bx is not None and by is not None)
            else 0.0
        )
        speed_mps = jump_m / max(df / max(fps, 1.0), 1e-3)
        gap_s = (df - stride) / max(fps, 1.0)
        if (speed_mps >= 5.5 and jump_m >= 0.75) or (is_suspicious and gap_s >= 0.12):
            metric = speed_mps + gap_s * 5.0
            if best_jump is None or metric > best_jump[0]:
                best_jump = (metric, int(b["frame"]), df)

    if best_jump is not None:
        found.append((best_jump[1], best_jump[2]))
    return found


def extract_clef_cases(
    scouting_data: dict[str, Any],
    *,
    out_dir: str | Path,
    partido: str | None = None,
    video_path: str | Path | None = None,
    raw_tracks: str | Path | dict | None = None,
    crops_only: bool = False,
    roster_numbers: Sequence[int] = (),
    max_dorsal_cases: int = 40,
    max_continuity_pairs: int = 40,
    max_internal_boundaries: int = 20,
    views_per_dorsal: int = 4,
    views_per_side_continuity: int = 3,
    max_gap_s: float = 5.0,
    max_gap_dist_m: float = 4.5,
    net_y: float = 9.0,
) -> dict[str, Any]:
    """Extrae casos `dorsal` y `continuidad` (`clara_clef_v1`, `targets=null`) y valida el JSONL."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)

    match_name = _sanitize_id(
        partido
        or scouting_data.get("match_id")
        or Path(str(scouting_data.get("video") or "partido")).stem
    )
    fps = float(scouting_data.get("fps") or 60.0)
    stride = max(1, int(scouting_data.get("stride") or 1))
    eff_net_y = float(scouting_data.get("net_y") or net_y)

    tracks = list(scouting_data.get("tracks") or [])
    rows_by_id = {int(r["id"]): r for r in tracks if r.get("id") is not None}
    samples_by_id: dict[int, list[dict[str, Any]]] = {}
    for grp in scouting_data.get("track_samples") or []:
        if grp.get("id") is None:
            continue
        ss = sorted(grp.get("samples") or [], key=lambda s: int(s["frame"]))
        if ss:
            samples_by_id[int(grp["id"])] = ss

    scope_pool = _collect_match_dorsal_pool(tracks, roster_numbers=roster_numbers)

    # Mantener separadas las imágenes de revisión y las destinadas a clasificación.
    crop_requests: dict[int, list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    use_video = video_path is not None
    if use_video and not Path(video_path).is_file():
        raise FileNotFoundError(video_path)
    if crops_only and not use_video:
        raise ValueError("--solo-recortes requiere --video")
    review_only = crops_only or not scope_pool["__global__"]
    crop_folder = "review_crops" if review_only else "crops"
    wanted = defaultdict(list)

    def _register_crop(caso: str, v_idx: int, sample: dict[str, Any], tid: int) -> str:
        rel_path = f"{crop_folder}/{caso}_v{v_idx}.jpg"
        abs_path = dest / rel_path
        if use_video:
            frame = int(sample["frame"])
            if sample.get("bbox") or (sample.get("pose") or {}).get("kp"):
                crop_requests[frame].append((abs_path, sample))
            else:
                ids = [int(raw) for raw, first, last in rows_by_id[tid].get("raw_spans", [])
                       if first <= frame <= last]
                if len(ids) != 1:
                    raise ValueError(f"Se requiere un origen único en raw_spans para T{tid}, cuadro {frame}")
                wanted[ids[0], frame].append(abs_path)
        return rel_path

    records: list[dict[str, Any]] = []
    private_index: dict[str, dict[str, Any]] = {}

    # ── 1. Casos de tarea `dorsal` ────────────────────────────────────────
    dorsal_candidates = [
        (tid, rows_by_id[tid], samples_by_id[tid])
        for tid in sorted(rows_by_id.keys())
        if tid in samples_by_id and len(samples_by_id[tid]) >= 2
    ]
    dorsal_candidates.sort(
        key=lambda item: (-_dorsal_priority_score(item[1], item[2], eff_net_y)[0],
                          -_dorsal_priority_score(item[1], item[2], eff_net_y)[1],
                          item[0])
    )

    n_dorsal = 0
    for tid, row, ss in dorsal_candidates[:max_dorsal_cases]:
        picked = _select_evenly_spaced(ss, views_per_dorsal)
        if not picked:
            continue
        caso = f"{match_name}_dorsal_{n_dorsal:04d}"
        ambito = _resolve_ambito(row)
        vistas: list[dict[str, Any]] = []
        image_refs: list[str] = []
        for idx_v, s in enumerate(picked):
            ref = _register_crop(caso, idx_v, s, tid)
            image_refs.append(ref)
            vista: dict[str, Any] = {
                "indice": idx_v,
                "cuadro": int(s["frame"]),
                "tiempo_s": round(int(s["frame"]) / fps, 3),
            }
            if s.get("court_y") is not None:
                vista["cerca_red"] = abs(float(s["court_y"]) - eff_net_y) <= 1.6
            vistas.append(vista)

        if not review_only:
            records.append(build_dorsal_record(
                caso=caso, partido=match_name, vistas=vistas, image_refs=image_refs,
                candidate_numbers=_build_candidate_shortlist(row, scope_pool),
                ambito=ambito, targets=None,
            ))
        private_index[caso] = {
            "tarea": "dorsal",
            "track_id": tid,
            "player_id": row.get("player_id"),
            "frames": [int(s["frame"]) for s in picked],
        }
        n_dorsal += 1

    # ── 2. Casos de tarea `continuidad` (`entre_tramos`) ──────────────────
    seen_pairs: set[tuple[int, int]] = set()
    pair_candidates: list[tuple[float, int, int, int, float | None]] = []

    # 2a. Semillas desde player_registry (appearance_suggestions / long_absence_suggestions)
    reg = scouting_data.get("player_registry") or {}
    for prop in (reg.get("appearance_suggestions") or []) + (reg.get("long_absence_suggestions") or []):
        t_prov = prop.get("provisional_track_id")
        t_conf = prop.get("confirmed_track_id")
        if t_conf is None and prop.get("confirmed_track_ids"):
            t_conf = prop["confirmed_track_ids"][0]
        if t_prov is None or t_conf is None:
            continue
        ta, tb = int(t_prov), int(t_conf)
        if ta not in samples_by_id or tb not in samples_by_id:
            continue
        if samples_by_id[ta][0]["frame"] > samples_by_id[tb][0]["frame"]:
            ta, tb = tb, ta
        dt = int(samples_by_id[tb][0]["frame"]) - int(samples_by_id[ta][-1]["frame"])
        if dt > 0 and (ta, tb) not in seen_pairs:
            cos = prop.get("cosine") or prop.get("raw_cosine") or _unit_cosine(
                rows_by_id[ta].get("appearance_embedding"),
                rows_by_id[tb].get("appearance_embedding"),
            )
            seen_pairs.add((ta, tb))
            pair_candidates.append((0.0, ta, tb, dt, cos))

    # 2b. Pares por proximidad temporal y espacial en el mismo ámbito
    max_gap_frames = max(1, int(round(max_gap_s * fps)))
    tids_sorted = sorted(tid for tid in rows_by_id if tid in samples_by_id)
    for ta in tids_sorted:
        ss_a = samples_by_id[ta]
        end_a = ss_a[-1]
        amb_a = _resolve_ambito(rows_by_id[ta])
        for tb in tids_sorted:
            if tb == ta or (ta, tb) in seen_pairs:
                continue
            if _resolve_ambito(rows_by_id[tb]) != amb_a:
                continue
            ss_b = samples_by_id[tb]
            start_b = ss_b[0]
            dt = int(start_b["frame"]) - int(end_a["frame"])
            if dt <= 0 or dt > max_gap_frames:
                continue
            ax, ay = end_a.get("court_x"), end_a.get("court_y")
            bx, by = start_b.get("court_x"), start_b.get("court_y")
            dist_m = (
                math.hypot(float(bx) - float(ax), float(by) - float(ay))
                if (ax is not None and ay is not None and bx is not None and by is not None)
                else 1.0
            )
            if dist_m > max_gap_dist_m:
                continue
            cos = _unit_cosine(
                rows_by_id[ta].get("appearance_embedding"),
                rows_by_id[tb].get("appearance_embedding"),
            )
            seen_pairs.add((ta, tb))
            pair_candidates.append((dist_m + (dt / fps), ta, tb, dt, cos))

    pair_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    n_entre = 0
    for _, ta, tb, dt, cos in pair_candidates[:max_continuity_pairs]:
        ss_a = samples_by_id[ta]
        ss_b = samples_by_id[tb]
        left_picks = _select_evenly_spaced(ss_a[-max(views_per_side_continuity * 3, 6):], views_per_side_continuity)
        right_picks = _select_evenly_spaced(ss_b[:max(views_per_side_continuity * 3, 6)], views_per_side_continuity)
        if not left_picks or not right_picks:
            continue

        caso = f"{match_name}_cont_tramo_{n_entre:04d}"
        vistas = []
        image_refs = []
        idx_v = 0
        for s in left_picks:
            image_refs.append(_register_crop(caso, idx_v, s, ta))
            vistas.append({"indice": idx_v, "tramo": "antes", "cuadro": int(s["frame"])})
            idx_v += 1
        for s in right_picks:
            image_refs.append(_register_crop(caso, idx_v, s, tb))
            vistas.append({"indice": idx_v, "tramo": "despues", "cuadro": int(s["frame"])})
            idx_v += 1

        rec = build_continuity_record(
            caso=caso,
            partido=match_name,
            modo="entre_tramos",
            fps=fps,
            delta_cuadros=int(dt),
            ambito=_resolve_ambito(rows_by_id[ta]),
            vistas=vistas,
            image_refs=image_refs,
            coseno_radio=cos,
            targets=None,
        )
        records.append(rec)
        private_index[caso] = {
            "tarea": "continuidad",
            "modo": "entre_tramos",
            "track_id_antes": ta,
            "track_id_despues": tb,
            "frames": [int(v["cuadro"]) for v in vistas],
        }
        n_entre += 1

    # ── 3. Casos de tarea `continuidad` (`frontera_interna`) ──────────────
    switch_events = (scouting_data.get("tracking_continuity") or {}).get("identity_switches") or {}
    n_frontera = 0
    for tid in tids_sorted:
        if n_frontera >= max_internal_boundaries:
            break
        row = rows_by_id[tid]
        ss = samples_by_id[tid]
        if len(ss) < 4:
            continue
        cuts = _find_internal_switch_frames(row, ss, switch_events, fps=fps, stride=stride)
        for cut_frame, dt in cuts:
            if n_frontera >= max_internal_boundaries:
                break
            before_ss = [s for s in ss if int(s["frame"]) < cut_frame]
            after_ss = [s for s in ss if int(s["frame"]) >= cut_frame]
            if not before_ss or not after_ss:
                continue
            left_picks = _select_evenly_spaced(
                before_ss[-max(views_per_side_continuity * 3, 6):], views_per_side_continuity
            )
            right_picks = _select_evenly_spaced(
                after_ss[:max(views_per_side_continuity * 3, 6)], views_per_side_continuity
            )
            caso = f"{match_name}_cont_front_{n_frontera:04d}"
            vistas = []
            image_refs = []
            idx_v = 0
            for s in left_picks:
                image_refs.append(_register_crop(caso, idx_v, s, tid))
                vistas.append({"indice": idx_v, "tramo": "antes", "cuadro": int(s["frame"])})
                idx_v += 1
            for s in right_picks:
                image_refs.append(_register_crop(caso, idx_v, s, tid))
                vistas.append({"indice": idx_v, "tramo": "despues", "cuadro": int(s["frame"])})
                idx_v += 1

            rec = build_continuity_record(
                caso=caso,
                partido=match_name,
                modo="frontera_interna",
                fps=fps,
                delta_cuadros=max(0, int(dt)),
                ambito=_resolve_ambito(row),
                vistas=vistas,
                image_refs=image_refs,
                coseno_radio=None,
                targets=None,
            )
            records.append(rec)
            private_index[caso] = {
                "tarea": "continuidad",
                "modo": "frontera_interna",
                "track_id": tid,
                "cut_frame": int(cut_frame),
                "frames": [int(v["cuadro"]) for v in vistas],
            }
            n_frontera += 1

    if not review_only:
        validate_jsonl_records(records)
    refs = set()
    for key, entry in private_index.items():
        entry["image_refs"] = [f"{crop_folder}/{key}_v{i}.jpg" for i in range(len(entry["frames"]))]
        refs.update(dest / name for name in entry["image_refs"])
    crops_written = 0
    if use_video and refs:
        _attach_raw_samples(crop_requests, wanted, raw_tracks)
        written = _extract_crops_from_video(
            Path(video_path), crop_requests, fps=fps, total_frames=scouting_data.get("total_frames"),
            size=scouting_data.get("frame_size_px"))
        if written != refs:
            raise RuntimeError("Los archivos de recortes no coinciden con las vistas solicitadas")
        crops_written = len(written)

    # Sin evidencia de números, entregar solo el índice privado para revisión.
    # Un plan sin video ni recortes previos tampoco debe circular como entrada de Clef.
    ready = use_video or all(p.is_file() and p.stat().st_size for p in refs)
    jsonl_path = None
    if not review_only and ready:
        jsonl_path = save_jsonl(dest / f"{match_name}_clef_cases.jsonl", records, validate=True)
    suffix = "clef_review" if review_only else "clef_index"
    index_path = dest / f"{match_name}_{suffix}.json"
    index_path.write_text(json.dumps(private_index, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "partido": match_name,
        "jsonl_path": str(jsonl_path) if jsonl_path is not None else None,
        "index_path": str(index_path),
        "mode": "plan" if not ready else ("review" if review_only else "clef"),
        "n_total": len(private_index),
        "n_dorsal": n_dorsal,
        "n_continuidad_entre_tramos": n_entre,
        "n_continuidad_frontera_interna": n_frontera,
        "crops_written": crops_written,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Extractor de casos clara_clef_v1 desde tracking de CLARA"
    )
    ap.add_argument("scouting_json", help="Ruta a scouting_data.json")
    ap.add_argument("--out-dir", required=True, help="Directorio destino para JSONL, índice privado y recortes")
    ap.add_argument("--partido", default=None, help="Identificador de partido (default: stem del video)")
    ap.add_argument("--video", default=None, help="Video fuente opcional para extraer recortes de torso JPG")
    ap.add_argument("--raw-tracks", help="raw_tracks.json de la corrida (por defecto, junto al scouting)")
    ap.add_argument("--solo-recortes", action="store_true", help="Revisión privada sin candidatos ni JSONL")
    ap.add_argument("--roster", default=None, help="roster.json opcional para enriquecer candidatos reales")
    ap.add_argument("--max-dorsal", type=int, default=40)
    ap.add_argument("--max-entre-tramos", type=int, default=40)
    ap.add_argument("--max-frontera-interna", type=int, default=20)
    ap.add_argument("--max-gap-s", type=float, default=5.0)
    args = ap.parse_args(argv)

    scouting_data = json.loads(Path(args.scouting_json).read_text(encoding="utf-8"))
    roster_nums: list[int] = []
    if args.roster:
        r_raw = json.loads(Path(args.roster).read_text(encoding="utf-8"))
        players = r_raw.get("players", r_raw) if isinstance(r_raw, dict) else {}
        for k in players:
            try:
                num = int(k)
                if 1 <= num <= 99:
                    roster_nums.append(num)
            except (TypeError, ValueError):
                continue

    raw_path = Path(args.raw_tracks) if args.raw_tracks else Path(args.scouting_json).with_name("raw_tracks.json")
    summary = extract_clef_cases(
        scouting_data,
        out_dir=args.out_dir,
        partido=args.partido,
        video_path=args.video,
        raw_tracks=raw_path if args.raw_tracks or raw_path.is_file() else None,
        crops_only=args.solo_recortes,
        roster_numbers=roster_nums,
        max_dorsal_cases=args.max_dorsal,
        max_continuity_pairs=args.max_entre_tramos,
        max_internal_boundaries=args.max_frontera_interna,
        max_gap_s=args.max_gap_s,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
