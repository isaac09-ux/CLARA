#!/usr/bin/env python3
"""build_som_labels.py — Auto-etiquetado Set-of-Mark (SoM) + fusión HITL para Ola 5.

Flujo:
  1. Lee `<match_id>_windows.npz` y `<match_id>_meta.jsonl` producidos por `--dump-windows`.
  2. Para eventos `tier2_vlm_gold`, renderiza micro-clips de 2.0 s (`[-30, +30]` cuadros
     anotados centrados en `frame_idx`) conservando la pista de audio intacta vía `ffmpeg`,
     con overlay minimalista Set-of-Mark:
       - Badges `[1]`, `[2]`, `[3]`, `[4]` sobre `top4_slots`.
       - Anillo sutil sobre el balón en `t = -2..+2`.
  3. Consulta al cliente VLM de CLARA (`GEMINI_API_KEY` solo vía entorno, cero secretos
     en código) exigiendo JSON cerrado:
       `{winner_mark, action, contact_frame_offset, audio_impact_heard, confidence, reason}`.
  4. Filtra contradicciones:
       - Descarta `UNCERTAIN` y `OTHER_PLAYER`.
       - Valida consistencia secuencial FIVB usando `rally_decoder.RallyDecoder`.
       - Re-centra la ventana de 31 cuadros cuando `contact_frame_offset != 0`.
  5. Fusión HITL (`src/fragment_review.py`): si se provee un archivo de revisión humana
     (`scouting_data.reviewed.json` o overrides de toques), sus correcciones sobrescriben
     cualquier etiqueta automática con `sample_weight = 1.0`.
"""
from __future__ import annotations

import argparse
import base64
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.error
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "src"
for p in (str(ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from rally_engine.ballistics_3d import Changepoint3D  # noqa: E402
from rally_engine.config import MAX_PLAYERS, RallyDecoderConfig  # noqa: E402
from rally_engine.interaction_scorer import (  # noqa: E402
    ACTION_FLOOR_BOUNCE,
    ACTION_NET_TOUCH,
    ACTION_NONE,
    ACTION_NONE_NAME,
    ACTION_TO_IDX,
    ALL_ACTIONS,
    ChangepointScores,
    ENTITY_NONE_FLOOR,
    ENTITY_NONE_NET,
    IDX_TO_ACTION,
    InteractionCandidate,
    WHO_FALSE_CP,
    WHO_NONE_FLOOR,
    WHO_NONE_NET,
)
from rally_engine.rally_decoder import RallyDecoder  # noqa: E402
from rally_engine.window_dumper import TIER_VLM_GOLD  # noqa: E402

MODELO_SOM_DEFAULT = "gemini-3.5-flash-lite"
HTTP_REINTENTABLES = {429, 500, 502, 503, 504}

SOM_ALLOWED_MARKS: frozenset[str] = frozenset({
    "1", "2", "3", "4",
    "NONE_NET", "NONE_FLOOR", "FALSE_CP",
    "OTHER_PLAYER", "UNCERTAIN",
})
SOM_ALLOWED_ACTIONS: frozenset[str] = frozenset(ALL_ACTIONS)
SOM_BADGE_COLORS_BGR: tuple[tuple[int, int, int], ...] = (
    (40, 220, 255),   # [1] amarillo vivo
    (255, 190, 40),   # [2] cian brillante
    (120, 240, 120),  # [3] verde lima
    (220, 110, 255),  # [4] magenta claro
)

SOM_PROMPT = (
    "Micro-clip de voleibol de 2.0 segundos con audio original y etiquetas Set-of-Mark "
    "[1], [2], [3], [4] sobre las 4 jugadoras candidatas (y un anillo sutil sobre el balón "
    "en el instante central t=0). Identifica QUIÉN hace contacto real con el balón en el "
    "evento central (o si es toque de red, bote en piso o vuelo libre sin contacto).\n"
    "Usa el audio de impacto y el movimiento 3D/salto para resolver paralaje.\n"
    "Responde ÚNICAMENTE con un objeto JSON válido con exactamente estas 6 claves:\n"
    "{\n"
    '  "winner_mark": "1|2|3|4|NONE_NET|NONE_FLOOR|FALSE_CP|OTHER_PLAYER|UNCERTAIN",\n'
    '  "action": "SERVE|RECEPTION|SET|ATTACK|BLOCK|DIG|FREEBALL|NONE",\n'
    '  "contact_frame_offset": integer en [-15, 15] (0 si ocurre en el cuadro central),\n'
    '  "audio_impact_heard": boolean,\n'
    '  "confidence": number en [0.0, 1.0],\n'
    '  "reason": "explicación breve en una frase"\n'
    "}\n"
    "Si winner_mark es NONE_NET, NONE_FLOOR, FALSE_CP, OTHER_PLAYER o UNCERTAIN, usa action=\"NONE\"."
)


def _extract_json_from_gemini(payload: dict[str, Any]) -> dict[str, Any] | None:
    try:
        from video_judge import _extraer_json_de_respuesta
        return _extraer_json_de_respuesta(payload)
    except Exception:
        candidates = payload.get("candidates") or [{}]
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        for part in parts:
            text = part.get("text") or ""
            j = text[text.find("{"): text.rfind("}") + 1]
            if not j:
                continue
            try:
                return json.loads(j)
            except json.JSONDecodeError:
                continue
        return None


def validate_som_response(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Valida el contrato JSON cerrado del juez Set-of-Mark."""
    if not isinstance(raw, dict):
        return None, "respuesta_no_es_objeto"

    mark_raw = raw.get("winner_mark")
    if isinstance(mark_raw, int) and not isinstance(mark_raw, bool) and 1 <= mark_raw <= 4:
        mark = str(mark_raw)
    elif isinstance(mark_raw, str):
        mark = mark_raw.strip().upper()
    else:
        return None, "winner_mark_invalido"
    if mark not in SOM_ALLOWED_MARKS:
        return None, f"winner_mark_desconocido:{mark}"

    act_raw = raw.get("action")
    if not isinstance(act_raw, str):
        return None, "action_no_string"
    action = act_raw.strip().upper()
    if action not in SOM_ALLOWED_ACTIONS:
        return None, f"action_invalida:{action}"

    offset = raw.get("contact_frame_offset")
    if type(offset) is not int or not (-15 <= offset <= 15):
        return None, "contact_frame_offset_invalido"

    audio_heard = raw.get("audio_impact_heard")
    if type(audio_heard) is not bool:
        return None, "audio_impact_heard_no_booleano"

    conf = raw.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)) or not math.isfinite(float(conf)):
        return None, "confidence_invalida"
    conf_f = float(conf)
    if not (0.0 <= conf_f <= 1.0):
        return None, "confidence_fuera_de_rango"

    reason = raw.get("reason")
    if not isinstance(reason, str):
        return None, "reason_invalido"

    # Coherencia entre marca sin jugadora y acción
    if mark in ("NONE_NET", "NONE_FLOOR", "FALSE_CP") and action != ACTION_NONE_NAME:
        return None, "accion_incompatible_con_marca_no_jugadora"
    if mark in ("1", "2", "3", "4") and action == ACTION_NONE_NAME:
        return None, "jugadora_con_accion_none"

    return {
        "winner_mark": mark,
        "action": action,
        "contact_frame_offset": int(offset),
        "audio_impact_heard": bool(audio_heard),
        "confidence": round(conf_f, 4),
        "reason": reason.strip(),
    }, None


def recenter_window_tensors(
    tensors: dict[str, np.ndarray],
    offset: int,
) -> dict[str, np.ndarray]:
    """Re-centra la ventana temporal `T=31` cuando `contact_frame_offset != 0`.

    Mueve el índice `15 + offset` al centro exacto `t = 15`, rellenando con ceros
    (y `player_mask = False`) los bordes descubiertos.
    """
    off = int(offset)
    out = {k: np.array(v, copy=True) for k, v in tensors.items()}
    if off == 0:
        return out

    T = int(out["ball_seq"].shape[0])
    if abs(off) >= T:
        return out

    def _shift_time(arr: np.ndarray, pad_val: Any = 0) -> np.ndarray:
        shifted = np.full_like(arr, pad_val)
        if off > 0:
            shifted[: T - off] = arr[off:]
        else:
            k = -off
            shifted[k:] = arr[: T - k]
        return shifted

    out["ball_seq"] = _shift_time(out["ball_seq"], 0)
    out["player_seq"] = _shift_time(out["player_seq"], 0)
    out["player_mask"] = _shift_time(out["player_mask"], False)
    out["audio_seq"] = _shift_time(out["audio_seq"], 0)

    # Actualizar posición central de `event_vec` si el balón es válido en el nuevo t=15
    center_t = T // 2
    if float(out["ball_seq"][center_t, 9]) > 0.5:
        ev = out["event_vec"].astype(np.float32).copy()
        ev[0:3] = out["ball_seq"][center_t, 0:3].astype(np.float32)
        out["event_vec"] = ev.astype(out["event_vec"].dtype)
    return out


def _draw_som_overlay(
    frame_bgr: np.ndarray,
    *,
    rel_frame: int,
    top4_slots: list[int],
    slot_anchors_uv: dict[str, list[float]],
    ball_uv_window: dict[str, list[float]],
) -> np.ndarray:
    """Dibuja overlay minimalista Set-of-Mark: badges `[1]..[4]` y anillo de balón en `t=-2..+2`."""
    import cv2

    img = frame_bgr.copy()
    h, w = img.shape[:2]

    # Badges [1]..[4] sobre los top-4 candidatos biomecánicos
    for badge_idx, slot in enumerate(top4_slots[:4], start=1):
        uv = slot_anchors_uv.get(str(slot))
        if not uv or len(uv) < 2:
            continue
        x = int(round(max(18.0, min(float(w - 28), float(uv[0])))))
        y = int(round(max(22.0, min(float(h - 14), float(uv[1])))))
        color = SOM_BADGE_COLORS_BGR[(badge_idx - 1) % len(SOM_BADGE_COLORS_BGR)]
        label = f"[{badge_idx}]"
        cv2.rectangle(img, (x - 16, y - 16), (x + 22, y + 8), (15, 15, 15), thickness=-1)
        cv2.rectangle(img, (x - 16, y - 16), (x + 22, y + 8), color, thickness=2)
        cv2.putText(
            img, label, (x - 13, y + 3),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
        )

    # Anillo sutil sobre el balón únicamente en t = -2..+2
    if -2 <= rel_frame <= 2:
        buv = ball_uv_window.get(str(rel_frame)) or ball_uv_window.get("0")
        if buv and len(buv) >= 2:
            bx = int(round(max(0.0, min(float(w - 1), float(buv[0])))))
            by = int(round(max(0.0, min(float(h - 1), float(buv[1])))))
            ring_color = (0, 255, 255) if rel_frame == 0 else (200, 240, 255)
            cv2.circle(img, (bx, by), 16, ring_color, thickness=2, lineType=cv2.LINE_AA)

    return img


def render_som_clip(
    video_path: str | Path,
    frame_idx: int,
    fps: float,
    dest_mp4: str | Path,
    *,
    top4_slots: list[int],
    slot_anchors_uv: dict[str, list[float]],
    ball_uv_window: dict[str, list[float]],
    half_overlay_frames: int = 30,
    clip_duration_s: float = 2.0,
    ffmpeg_bin: str | None = None,
) -> tuple[bool, str | None]:
    """Renderiza micro-clip de 2.0 s (`[-30, +30]` anotados) conservando audio con `ffmpeg`."""
    dest = Path(dest_mp4)
    if dest.is_file() and dest.stat().st_size > 0:
        return True, None
    dest.parent.mkdir(parents=True, exist_ok=True)

    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, f"no se pudo abrir video {video_path}"

    vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or fps or 30.0)
    if vid_fps <= 0:
        vid_fps = float(fps or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    half_span = max(int(half_overlay_frames), int(round((clip_duration_s * 0.5) * vid_fps)))
    start_f = max(0, int(frame_idx) - half_span)
    end_f = int(frame_idx) + half_span
    if total_frames > 0:
        end_f = min(total_frames - 1, end_f)

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    frames_out: list[tuple[int, np.ndarray]] = []
    cur = start_f
    while cur <= end_f:
        ok, frm = cap.read()
        if not ok or frm is None:
            break
        rel = cur - int(frame_idx)
        if abs(rel) <= half_overlay_frames:
            frm = _draw_som_overlay(
                frm,
                rel_frame=rel,
                top4_slots=top4_slots,
                slot_anchors_uv=slot_anchors_uv,
                ball_uv_window=ball_uv_window,
            )
        frames_out.append((cur, frm))
        cur += 1
    cap.release()

    if not frames_out:
        return False, f"sin cuadros legibles en [{start_f}, {end_f}]"

    h, w = frames_out[0][1].shape[:2]
    t0_s = max(0.0, float(start_f) / vid_fps)
    dur_s = max(float(len(frames_out)) / vid_fps, 0.2)

    if ffmpeg_bin is None:
        try:
            from audio_events import _ffmpeg_bin
            ffmpeg_bin = _ffmpeg_bin()
        except Exception:
            ffmpeg_bin = None

    with tempfile.TemporaryDirectory() as tmpdir:
        raw_vid = Path(tmpdir) / "som_video_only.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_vid), fourcc, vid_fps, (w, h))
        if not writer.isOpened():
            return False, "cv2.VideoWriter no pudo inicializarse"
        for _, frm in frames_out:
            writer.write(frm)
        writer.release()

        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin, "-y",
                "-i", str(raw_vid),
                "-ss", f"{t0_s:.3f}",
                "-t", f"{dur_s:.3f}",
                "-i", str(video_path),
                "-map", "0:v:0",
                "-map", "1:a?",
                "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-b:a", "128k",
                "-shortest",
                str(dest),
            ]
            proc = subprocess.run(cmd, capture_output=True)
            if proc.returncode == 0 and dest.is_file() and dest.stat().st_size > 0:
                return True, None
            # Fallback limpio si el video fuente tiene audio corrupto o falta codec
            err_tail = (proc.stderr or b"").decode(errors="replace")[-240:]
            return False, f"ffmpeg mux falló: {err_tail}"

        # Sin ffmpeg en PATH: guardar video anotado directo (avisando al llamador)
        dest.write_bytes(raw_vid.read_bytes())
        return True, "sin_ffmpeg_audio_no_muxado"


def query_vlm_som(
    clip_path: str | Path,
    *,
    model: str = MODELO_SOM_DEFAULT,
    api_key: str | None = None,
    retries: int = 5,
    thinking: str = "medium",
) -> dict[str, Any]:
    """Consulta Gemini VLM sobre un micro-clip SoM exigiendo JSON cerrado.

    Respeta gestión segura de credenciales: lee `GEMINI_API_KEY` del entorno y
    nunca escribe ni imprime la llave.
    """
    key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return {"error": "falta_GEMINI_API_KEY"}

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    b64 = base64.b64encode(Path(clip_path).read_bytes()).decode("ascii")
    t_cfg = {"thinkingLevel": {"off": "minimal"}.get(thinking, thinking)}
    body = {
        "contents": [{
            "parts": [
                {"inline_data": {"mime_type": "video/mp4", "data": b64}},
                {"text": SOM_PROMPT},
            ],
        }],
        "generationConfig": {
            "temperature": 0.15,
            "responseMimeType": "application/json",
            "thinkingConfig": t_cfg,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": key,
        },
    )
    for attempt in range(retries):
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            if exc.code in HTTP_REINTENTABLES and attempt < retries - 1:
                time.sleep(min(60, 5 * (2 ** attempt)) + random.uniform(0.0, 2.5))
                continue
            return {"error": f"HTTP {exc.code}"}
        except Exception as exc:  # noqa: BLE001
            return {"error": str(exc)[:120]}

        raw = _extract_json_from_gemini(data)
        if raw is None:
            return {"error": "sin_json_en_respuesta"}
        parsed, err = validate_som_response(raw)
        if parsed is None:
            return {"error": f"som_invalido:{err}"}
        return {**parsed, "ms": int((time.monotonic() - t0) * 1000)}
    return {"error": "reintentos_agotados"}


def _map_som_mark_to_who(mark: str, top4_slots: list[int]) -> int | None:
    if mark in ("1", "2", "3", "4"):
        idx = int(mark) - 1
        if 0 <= idx < len(top4_slots):
            slot = int(top4_slots[idx])
            if 0 <= slot < MAX_PLAYERS:
                return slot
        return None
    if mark == "NONE_NET":
        return WHO_NONE_NET
    if mark == "NONE_FLOOR":
        return WHO_NONE_FLOOR
    if mark == "FALSE_CP":
        return WHO_FALSE_CP
    return None


def _check_rally_fivb_consistency(
    rally_rows: list[dict[str, Any]],
    *,
    fps: float = 60.0,
    net_y: float = 9.0,
) -> set[int]:
    """Ejecuta `RallyDecoder` sobre las etiquetas propuestas de un rally.

    Devuelve el conjunto de `window_idx` marcados por SoM que producen una
    contradicción FIVB imposible (p. ej. `four_hits`, `double_contact` o falta
    de líbero en un rally cuya secuencia vecina era consistente).
    """
    active = [
        r for r in rally_rows
        if not r.get("drop") and int(r.get("target_who", WHO_FALSE_CP)) != WHO_FALSE_CP
    ]
    if len(active) < 2:
        return set()
    active.sort(key=lambda r: int(r["frame_idx"]))

    scores_seq: list[ChangepointScores] = []
    for row in active:
        who = int(row["target_who"])
        act_idx = int(row["target_action"])
        act_name = IDX_TO_ACTION.get(act_idx, ACTION_NONE_NAME)
        slots_tid = row.get("slot_to_track_id") or [-1] * MAX_PLAYERS
        slots_pid = row.get("slot_to_player_id") or [None] * MAX_PLAYERS
        slots_side = row.get("slot_sides") or [None] * MAX_PLAYERS

        cands: list[InteractionCandidate] = []
        nn_p, nf_p = 1e-4, 1e-4
        if who == WHO_NONE_NET:
            nn_p = 0.99
            cands.append(InteractionCandidate(
                ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, nn_p, math.log(nn_p)
            ))
            cands.append(InteractionCandidate(
                ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.01, math.log(0.01)
            ))
        elif who == WHO_NONE_FLOOR:
            nf_p = 0.99
            cands.append(InteractionCandidate(
                ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, nf_p, math.log(nf_p)
            ))
            cands.append(InteractionCandidate(
                ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.01, math.log(0.01)
            ))
        elif 0 <= who < MAX_PLAYERS:
            tid = int(slots_tid[who]) if who < len(slots_tid) else who
            pid = slots_pid[who] if who < len(slots_pid) else None
            side = slots_side[who] if who < len(slots_side) else None
            if act_name == ACTION_NONE_NAME:
                act_name = "FREEBALL"
            cands.append(InteractionCandidate(
                f"T{tid}", tid, pid, side, False, act_name, 0.998, math.log(0.998)
            ))
            cands.append(InteractionCandidate(
                ENTITY_NONE_NET, None, None, None, False, ACTION_NET_TOUCH, 0.001, math.log(0.001)
            ))
            cands.append(InteractionCandidate(
                ENTITY_NONE_FLOOR, None, None, None, False, ACTION_FLOOR_BOUNCE, 0.001, math.log(0.001)
            ))
        else:
            continue

        side_hint = slots_side[who] if (0 <= who < len(slots_side)) else None
        ball_y = 4.5 if side_hint == "A" else (13.5 if side_hint == "B" else net_y)
        ball_z = 2.6 if act_name in ("ATTACK", "BLOCK") else 1.4
        cp = Changepoint3D(
            frame_idx=int(row["frame_idx"]),
            time_s=float(row.get("time_s") or (int(row["frame_idx"]) / max(fps, 1.0))),
            img_x=0.0,
            img_y=0.0,
            pos_3d=(4.5, ball_y, ball_z),
            vel_in_3d=(0.0, 0.0, 0.0),
            vel_out_3d=(0.0, 0.0, 0.0),
            impulse_vec_3d=(0.0, 0.0, 0.0),
            ballistic_residual=0.0,
            changepoint_confidence=1.0,
            changepoint_type=str(row.get("changepoint_type") or "player_contact"),
            bic_gain=100.0,
        )
        scores_seq.append(ChangepointScores(
            changepoint=cp,
            backend="som_check",
            window_shapes={},
            candidates=cands,
            player_action_probs=np.zeros((MAX_PLAYERS, 7), dtype=np.float32),
            none_net_prob=nn_p,
            none_floor_prob=nf_p,
            entropy=0.02,
            top_player_prob=0.998 if 0 <= who < MAX_PLAYERS else 0.0,
            total_player_prob=0.998 if 0 <= who < MAX_PLAYERS else 0.0,
            audio_onset_score=0.0,
        ))

    if len(scores_seq) < 2:
        return set()
    decoder = RallyDecoder(RallyDecoderConfig(beam_width=8, top_k=2))
    decoded = decoder.decode_rally(scores_seq, rally_id=int(active[0].get("rally_id", 0)), fps=fps, net_y=net_y)
    best = decoded.best_beam
    if best is None or not best.has_fault:
        return set()

    contradictions: set[int] = set()
    for row, step in zip(active, best.steps):
        if step.state_after.fault_reason is not None and row.get("label_source") == "som_vlm":
            contradictions.add(int(row["window_idx"]))
    return contradictions


def _load_hitl_payload(hitl_path: str | Path) -> dict[str, Any]:
    return json.loads(Path(hitl_path).read_text(encoding="utf-8"))


def apply_hitl_overrides(
    meta_rows: list[dict[str, Any]],
    hitl_data: dict[str, Any] | list[dict[str, Any]],
    *,
    frame_tol: int = 3,
) -> int:
    """Fusiona correcciones humanas HITL (`fragment_review` o touch overrides) con `sample_weight = 1.0`.

    Soporta:
      1) `scouting_data.reviewed.json` generado por `src/fragment_review.save_reviewed(...)`:
         - Respeta `human_review.excluded_ids` (tracks descartados por el humano → `WHO_FALSE_CP`).
         - Propaga toques verificados/editados (`touches` con `source == 'human'`,
           `label_source == 'human'`, `human_verified == True` o `verified == True`).
      2) Archivo directo de overrides de toques (`touch_overrides` / `overrides` / lista):
         - Cada entrada `{frame_idx|frame, match_id?, who_slot?|who?|track_id?|player_id?,
           action?|label?, is_false_cp?}` sobrescribe cualquier etiqueta previa con `sample_weight = 1.0`.
    """
    overrides: list[dict[str, Any]] = []
    excluded_track_ids: set[int] = set()

    if isinstance(hitl_data, list):
        overrides = [x for x in hitl_data if isinstance(x, dict)]
    elif isinstance(hitl_data, dict):
        hr = hitl_data.get("human_review")
        if isinstance(hr, dict):
            for tid in hr.get("excluded_ids") or []:
                try:
                    excluded_track_ids.add(int(tid))
                except (TypeError, ValueError):
                    pass
        if isinstance(hitl_data.get("touch_overrides"), list):
            overrides.extend(x for x in hitl_data["touch_overrides"] if isinstance(x, dict))
        if isinstance(hitl_data.get("overrides"), list):
            overrides.extend(x for x in hitl_data["overrides"] if isinstance(x, dict))
        # Toques explícitamente verificados o editados dentro de scouting_data.reviewed.json
        for t in hitl_data.get("touches") or []:
            if not isinstance(t, dict):
                continue
            if (
                t.get("human_verified") is True
                or t.get("verified") is True
                or str(t.get("source") or "").lower() == "human"
                or str(t.get("label_source") or "").lower() == "human"
            ):
                overrides.append(t)

    applied = 0
    # 1) Excluir tracks marcados por fragment_review como ajenos/excluidos
    if excluded_track_ids:
        for row in meta_rows:
            who = int(row.get("target_who", row.get("viterbi_who", WHO_FALSE_CP)))
            slots_tid = row.get("slot_to_track_id") or []
            if 0 <= who < len(slots_tid) and int(slots_tid[who]) in excluded_track_ids:
                row["target_who"] = WHO_FALSE_CP
                row["target_action"] = ACTION_NONE
                row["sample_weight"] = 1.0
                row["tier"] = "hitl_gold"
                row["label_source"] = "hitl_override"
                row["drop"] = False
                applied += 1

    # 2) Aplicar overrides explícitos de toque/etiqueta (prioridad absoluta, sample_weight = 1.0)
    for ov in overrides:
        f_val = ov.get("frame_idx")
        if f_val is None:
            f_val = ov.get("frame")
        if f_val is None:
            continue
        ov_frame = int(f_val)
        ov_match = ov.get("match_id")

        # Buscar la ventana más cercana dentro de `frame_tol`
        best_row = None
        best_df = frame_tol + 1
        for row in meta_rows:
            if ov_match and str(row.get("match_id")) != str(ov_match):
                continue
            df = abs(int(row["frame_idx"]) - ov_frame)
            if df < best_df:
                best_df = df
                best_row = row
        if best_row is None:
            continue

        slots_tid = best_row.get("slot_to_track_id") or [-1] * MAX_PLAYERS
        slots_pid = best_row.get("slot_to_player_id") or [None] * MAX_PLAYERS

        new_who: int | None = None
        if ov.get("is_false_cp") is True:
            new_who = WHO_FALSE_CP
        elif ov.get("who_slot") is not None:
            new_who = int(ov["who_slot"])
        elif ov.get("who") is not None:
            w_raw = ov["who"]
            if isinstance(w_raw, int):
                new_who = w_raw
            else:
                w_str = str(w_raw).strip().upper()
                if w_str == "NONE_NET":
                    new_who = WHO_NONE_NET
                elif w_str == "NONE_FLOOR":
                    new_who = WHO_NONE_FLOOR
                elif w_str == "FALSE_CP":
                    new_who = WHO_FALSE_CP
                elif w_str.startswith("P") and w_str[1:].isdigit():
                    new_who = int(w_str[1:])
        elif ov.get("track_id") is not None:
            t_target = int(ov["track_id"])
            for s_idx, s_tid in enumerate(slots_tid):
                if int(s_tid) == t_target:
                    new_who = s_idx
                    break
        elif ov.get("player_id") is not None:
            p_target = str(ov["player_id"])
            for s_idx, s_pid in enumerate(slots_pid):
                if s_pid is not None and str(s_pid) == p_target:
                    new_who = s_idx
                    break

        act_raw = ov.get("action")
        if act_raw is None:
            act_raw = ov.get("label")
        new_act: int | None = None
        if new_who in (WHO_NONE_NET, WHO_NONE_FLOOR, WHO_FALSE_CP):
            new_act = ACTION_NONE
        elif isinstance(act_raw, int):
            new_act = act_raw
        elif isinstance(act_raw, str) and act_raw.strip():
            new_act = ACTION_TO_IDX.get(act_raw.strip().upper())

        if new_who is None and new_act is None:
            continue

        if new_who is not None:
            best_row["target_who"] = int(new_who)
        if new_act is not None:
            best_row["target_action"] = int(new_act)
        best_row["sample_weight"] = 1.0
        best_row["tier"] = "hitl_gold"
        best_row["label_source"] = "hitl_override"
        best_row["drop"] = False
        applied += 1

    return applied


def build_som_labels(
    windows_npz: str | Path,
    meta_jsonl: str | Path,
    *,
    video_path: str | Path | None = None,
    out_dir: str | Path | None = None,
    clips_dir: str | Path | None = None,
    hitl_review_path: str | Path | None = None,
    model: str = MODELO_SOM_DEFAULT,
    vlm_fn: Callable[[Path, dict[str, Any]], dict[str, Any]] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Ejecuta el flujo completo SoM + filtro FIVB + re-centrado + fusión HITL para un partido."""
    npz_path = Path(windows_npz)
    meta_path = Path(meta_jsonl)
    dest_dir = Path(out_dir) if out_dir is not None else meta_path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    with np.load(npz_path) as data:
        arrays = {k: np.array(data[k], copy=True) for k in data.files}

    rows: list[dict[str, Any]] = []
    for line in meta_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        r.setdefault("target_who", int(r.get("viterbi_who", WHO_FALSE_CP)))
        r.setdefault("target_action", int(r.get("viterbi_action", ACTION_NONE)))
        r.setdefault("label_source", "viterbi_auto")
        r.setdefault("drop", False)
        rows.append(r)

    match_id = str(rows[0]["match_id"]) if rows else npz_path.stem.replace("_windows", "")
    clip_root = Path(clips_dir) if clips_dir is not None else (dest_dir / f"som_clips_{match_id}")

    n_tier2 = 0
    n_labeled_som = 0
    n_discarded = 0
    n_recentered = 0

    for idx, row in enumerate(rows):
        if row.get("tier") != TIER_VLM_GOLD:
            continue
        n_tier2 += 1
        if dry_run:
            continue

        clip_path = clip_root / f"{match_id}_w{idx:05d}_f{int(row['frame_idx'])}.mp4"
        if video_path is not None and Path(video_path).is_file():
            ok, err = render_som_clip(
                video_path,
                frame_idx=int(row["frame_idx"]),
                fps=float(row.get("fps") or 60.0),
                dest_mp4=clip_path,
                top4_slots=list(row.get("top4_slots") or []),
                slot_anchors_uv=dict(row.get("slot_anchors_uv") or {}),
                ball_uv_window=dict(row.get("ball_uv_window") or {}),
            )
            if not ok:
                row["som_status"] = f"clip_error:{err}"
                continue
        elif vlm_fn is None:
            row["som_status"] = "skipped_no_video"
            continue

        raw_resp = (
            vlm_fn(clip_path, row)
            if vlm_fn is not None
            else query_vlm_som(clip_path, model=model)
        )
        if not isinstance(raw_resp, dict) or "error" in raw_resp:
            row["som_status"] = f"vlm_error:{(raw_resp or {}).get('error', 'unknown')}"
            continue

        parsed, err = validate_som_response(raw_resp)
        if parsed is None:
            row["som_status"] = f"invalid_json:{err}"
            row["drop"] = True
            n_discarded += 1
            continue

        row["som_response"] = parsed
        mark = parsed["winner_mark"]
        if mark in ("UNCERTAIN", "OTHER_PLAYER"):
            row["som_status"] = f"discarded_{mark.lower()}"
            row["drop"] = True
            n_discarded += 1
            continue

        mapped_who = _map_som_mark_to_who(mark, list(row.get("top4_slots") or []))
        if mapped_who is None:
            row["som_status"] = "discarded_unmapped_mark"
            row["drop"] = True
            n_discarded += 1
            continue

        mapped_act = ACTION_TO_IDX.get(parsed["action"], ACTION_NONE)
        row["target_who"] = int(mapped_who)
        row["target_action"] = int(mapped_act)
        row["label_source"] = "som_vlm"
        row["som_status"] = "accepted"
        # Peso en [0.85, 1.0] escalado por confianza del juez SoM
        row["sample_weight"] = round(0.85 + 0.15 * float(parsed["confidence"]), 4)
        n_labeled_som += 1

        # Re-centrado de ventana cuando contact_frame_offset != 0
        offset = int(parsed["contact_frame_offset"])
        if offset != 0 and idx < arrays["ball_seq"].shape[0]:
            single = {k: arrays[k][idx] for k in ("ball_seq", "player_seq", "player_mask", "audio_seq", "event_vec")}
            shifted = recenter_window_tensors(single, offset)
            for k, val in shifted.items():
                arrays[k][idx] = val
            row["recentered_from_frame"] = int(row["frame_idx"])
            row["contact_frame_offset"] = offset
            row["frame_idx"] = int(row["frame_idx"]) + offset
            n_recentered += 1

    # Filtro de consistencia FIVB por rally con RallyDecoder
    rallies_grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        rid = int(r.get("rally_id", -1))
        if rid >= 0:
            rallies_grouped[rid].append(r)

    n_fivb_contradictions = 0
    for rid, r_rows in rallies_grouped.items():
        fps_r = float(r_rows[0].get("fps") or 60.0)
        bad_indices = _check_rally_fivb_consistency(r_rows, fps=fps_r)
        for r in r_rows:
            if int(r["window_idx"]) in bad_indices:
                r["drop"] = True
                r["som_status"] = "discarded_fivb_contradiction"
                n_fivb_contradictions += 1
                n_discarded += 1

    # Integración HITL (`src/fragment_review.py`): sobrescribe cualquier etiqueta previa con weight = 1.0
    n_hitl_applied = 0
    if hitl_review_path is not None and Path(hitl_review_path).is_file():
        hitl_payload = _load_hitl_payload(hitl_review_path)
        n_hitl_applied = apply_hitl_overrides(rows, hitl_payload)

    out_npz = dest_dir / f"{match_id}_windows_labeled.npz"
    out_meta = dest_dir / f"{match_id}_labeled_meta.jsonl"
    np.savez_compressed(out_npz, **arrays)
    with out_meta.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "match_id": match_id,
        "windows_npz": str(out_npz),
        "meta_jsonl": str(out_meta),
        "n_total": len(rows),
        "n_tier2": n_tier2,
        "n_labeled_som": n_labeled_som,
        "n_recentered": n_recentered,
        "n_fivb_contradictions": n_fivb_contradictions,
        "n_discarded": n_discarded,
        "n_hitl_overrides": n_hitl_applied,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Auto-etiquetado Set-of-Mark (SoM) + filtro FIVB + fusión HITL (Ola 5)"
    )
    ap.add_argument("--windows-npz", required=True, help="Ruta a <match_id>_windows.npz")
    ap.add_argument("--meta-jsonl", required=True, help="Ruta a <match_id>_meta.jsonl")
    ap.add_argument("--video", default=None, help="Video original del partido (conserva audio)")
    ap.add_argument("--out-dir", default=None, help="Directorio de salida para ventanas etiquetadas")
    ap.add_argument("--clips-dir", default=None, help="Directorio de cache para micro-clips SoM")
    ap.add_argument("--hitl-review", default=None, help="Archivo HITL (scouting_data.reviewed.json u overrides)")
    ap.add_argument("--model", default=MODELO_SOM_DEFAULT, help=f"Modelo Gemini VLM (default: {MODELO_SOM_DEFAULT})")
    ap.add_argument("--dry-run", action="store_true", help="Aplica HITL y valida sin llamar a la API VLM")
    args = ap.parse_args(argv)

    summary = build_som_labels(
        args.windows_npz,
        args.meta_jsonl,
        video_path=args.video,
        out_dir=args.out_dir,
        clips_dir=args.clips_dir,
        hitl_review_path=args.hitl_review,
        model=args.model,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
