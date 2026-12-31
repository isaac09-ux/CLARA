"""Revisión de zonas para el coach, sin servidor ni dependencias de visión.

python src/coach_zones.py out/partido/scouting_data_enriched.json --video partido.mp4

Propone ubicación de la JUGADORA al contacto desde su track de piso, nunca
desde la proyección del balón aéreo. Conserva seis zonas y añade nueve.
El HTML guarda revisiones aparte; no modifica el scouting ni afirma acciones.
"""
import argparse
from bisect import bisect_left
from collections import Counter
import hashlib
import json
import math
from pathlib import Path


VERSION = 1
ZONE6 = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 5, 8: 6, 9: 1}


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def zones_at(x, y, court_size=(9, 18), half_court=False, net_y=None):
    """Zonas geométricas {zone6, zone9}, con orientación de clara.py.

    Fuera de cancha o sin orientación conocida: None. En media cancha la
    red debe identificarse explícitamente en uno de los dos fondos.
    Las fronteras de seis zonas coinciden con zone_for_court_pos (sin margen).
    """
    w, h = court_size
    if not all(_finite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
        return None
    if not (0 <= x <= w and 0 <= y <= h):
        return None
    if half_court:
        if not _finite(net_y):
            return None
        if math.isclose(net_y, h, abs_tol=1e-6):
            x, y = w - x, h - y
        elif not math.isclose(net_y, 0, abs_tol=1e-6):
            return None
        side = "A"
        front = y < h / 3
        middle = y < 2 * h / 3
    else:
        split_y = float(net_y) if (_finite(net_y) and 0.0 < float(net_y) < float(h)) else h / 2.0
        side = "A" if y <= split_y else "B"
        attack_dist = h / 6.0
        if side == "B":
            x = w - x
            if math.isclose(split_y, h / 2.0, abs_tol=1e-9):
                y_loc = h - y
                front = y_loc > h / 3
                middle = y_loc > h / 6
            else:
                d_net = y - split_y
                back_span = max(h - split_y - attack_dist, 1e-9)
                front = d_net < attack_dist
                middle = (not front) and (d_net < attack_dist + 0.5 * back_span)
        else:
            if math.isclose(split_y, h / 2.0, abs_tol=1e-9):
                front = y > h / 3
                middle = y > h / 6
            else:
                d_net = split_y - y
                back_span = max(split_y - attack_dist, 1e-9)
                front = d_net < attack_dist
                middle = (not front) and (d_net < attack_dist + 0.5 * back_span)
    col = 0 if x < w / 3 else (1 if x < 2 * w / 3 else 2)
    # At column boundaries, B's existing six-zone convention chooses the
    # column in original image coordinates before mirroring its number.
    if not half_court and side == "B":
        original_x = w - x
        col = 2 - (0 if original_x < w / 3 else (1 if original_x < 2 * w / 3 else 2))
    row = (4, 3, 2) if front else ((7, 8, 9) if middle else (5, 6, 1))
    z9 = row[col]
    return {"zone6": f"{side}{ZONE6[z9]}", "zone9": f"{side}{z9}"}


def build_review(data, source_sha256=None, max_gap_s=0.2):
    """Vista compacta de contactos y ocupación; no modifica el dict de entrada."""
    fps = data.get("fps")
    if not _finite(fps) or fps <= 0:
        raise ValueError("El scouting necesita sus FPS reales para sincronizar el video.")
    video_offset = data.get("video_time_offset_s", 0)
    if not _finite(video_offset) or video_offset < 0:
        raise ValueError("El inicio del fragmento dentro del video debe ser un tiempo válido.")
    court = data.get("court_size_m")
    if not isinstance(court, (list, tuple)) or len(court) != 2 or not all(
        _finite(v) and v > 0 for v in court
    ):
        raise ValueError("Falta el tamaño de cancha de la calibración.")
    if source_sha256 is None:
        source_sha256 = hashlib.sha256(json.dumps(
            data, sort_keys=True, ensure_ascii=True, allow_nan=False
        ).encode()).hexdigest()
    half = bool(data.get("half_court"))
    net = data.get("net_y")
    if net is None:
        net = (data.get("calibration") or {}).get("net_y")
    samples = data.get("track_samples") or []
    if isinstance(samples, dict):
        samples = [{"id": k, "samples": v} for k, v in samples.items()]
    tracks = {str(t["id"]): t for t in data.get("tracks", [])}
    indexed = {}
    occupancy = []
    for track in samples:
        ss = sorted((s for s in track.get("samples", []) if _finite(s.get("frame"))),
                    key=lambda s: s["frame"])
        indexed[str(track["id"])] = ([s["frame"] for s in ss], ss)
        counts6, counts9 = Counter(), Counter()
        for s in ss:
            zones = zones_at(s.get("court_x"), s.get("court_y"), court, half, net)
            if zones:
                counts6[zones["zone6"]] += 1
                counts9[zones["zone9"]] += 1
        occupancy.append({"track_id": track["id"], "samples_in_court": sum(counts9.values()),
                          "zone6_counts": dict(counts6), "zone9_counts": dict(counts9)})
    events = []
    for index, touch in enumerate(data.get("touches") or []):
        frame = touch.get("frame")
        if not _finite(frame) or frame < 0 or int(frame) != frame:
            raise ValueError(f"Contacto {index + 1}: frame inválido.")
        tid = touch.get("track_id")
        proposed, sample_frame = None, None
        frames, ss = indexed.get(str(tid), ([], [])) if tid is not None else ([], [])
        if frames:
            i = bisect_left(frames, frame)
            choices = [j for j in (i - 1, i) if 0 <= j < len(ss)]
            best = min(choices, key=lambda j: abs(frames[j] - frame))
            if abs(frames[best] - frame) / fps <= max_gap_s:
                sample = ss[best]
                proposed = zones_at(sample.get("court_x"), sample.get("court_y"), court, half, net)
                sample_frame = frames[best]
        identity = (tracks.get(str(tid), {}).get("identity") or {})
        events.append({
            "id": f"{source_sha256[:16]}:{index}", "source_index": index,
            "frame": int(frame), "clip_time_s": frame / fps,
            "time_s": video_offset + frame / fps, "track_id": tid,
            "player_number": identity.get("number"),
            "player_name": identity.get("name"), "rally_id": touch.get("rally_id"),
            "proposed": proposed, "sample_frame": sample_frame,
            "position_source": "player_ground_anchor" if proposed else None,
        })
    events.sort(key=lambda e: (e["frame"], e["source_index"]))
    return {"version": VERSION, "source_sha256": source_sha256,
            "source_run_id": (data.get("run") or {}).get("run_id"),
            "video": data.get("video", ""), "fps": fps, "half_court": half,
            "video_time_offset_s": video_offset,
            "scope": "player_position_at_candidate_contact", "max_sample_gap_s": max_gap_s,
            "occupancy": occupancy, "events": events}


def generate_review(json_path, output_path=None, video_path=None, video_url=None,
                    preview_seconds=None, video_offset_seconds=None):
    source = Path(json_path).resolve()
    raw = source.read_bytes()
    data = json.loads(raw)
    if video_offset_seconds is not None:
        data = {**data, "video_time_offset_s": video_offset_seconds}
    model = build_review(data, hashlib.sha256(raw).hexdigest())
    if preview_seconds is not None:
        if not _finite(preview_seconds) or preview_seconds <= 0:
            raise ValueError("La duración de prueba debe ser positiva.")
        model["events"] = [e for e in model["events"] if e["clip_time_s"] < preview_seconds]
        model["preview_seconds"] = preview_seconds
    duration = data.get("duration_s")
    if _finite(duration) and duration > 0:
        length = min(duration, preview_seconds) if preview_seconds is not None else duration
        model["analysis_window_s"] = [model["video_time_offset_s"],
                                      model["video_time_offset_s"] + length]
    model["video_url"] = None
    if video_path:
        video = Path(video_path).resolve()
        if not video.is_file():
            raise ValueError(f"No encontré el video: {video}")
        model["video_url"] = video.as_uri()
    else:
        # Scouting stores a basename. Only try the adjacent file, never guess
        # a different match or the full recording of a cropped/stabilized clip.
        video = source.parent / Path(str(data.get("video") or "")).name
        if video.is_file() and video != source:
            model["video_url"] = video.as_uri()
    if video_url:
        if not video_url.startswith("/") or video_url.startswith("//"):
            raise ValueError("La URL de video debe ser una ruta local de MIRA.")
        model["video_url"] = video_url
    output = Path(output_path).resolve() if output_path else source.with_name("coach_zones.html")
    if output == source or (video_path and output == Path(video_path).resolve()):
        raise ValueError("El HTML debe guardarse aparte del scouting y del video.")
    payload = json.dumps(model, ensure_ascii=True, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("coach_zones.html").read_text(encoding="utf-8")
    output.write_text(template.replace("__COACH_DATA__", payload), encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description="Revisa zonas con video y un clic, sin servidor.")
    parser.add_argument("scouting_json")
    parser.add_argument("--video", help="El mismo clip usado para el scouting")
    parser.add_argument("--out", help="HTML de salida")
    parser.add_argument("--video-url", help="Ruta del video servido por MIRA, por ejemplo /clara/partido.mp4")
    parser.add_argument("--preview-seconds", type=float, help="Limitar a los primeros segundos de una prueba")
    parser.add_argument("--video-offset-seconds", type=float,
                        help="Inicio del fragmento analizado dentro del video completo")
    args = parser.parse_args()
    try:
        result = generate_review(args.scouting_json, args.out, args.video,
                                 args.video_url, args.preview_seconds, args.video_offset_seconds)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(result)


if __name__ == "__main__":
    main()
