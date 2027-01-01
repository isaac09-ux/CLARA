"""Carga streaming acotada en RAM y mapeo canónico de poses (`raw_tracks.json`).

Reemplaza las utilidades de carga que antes residían en `touch_gate.py`,
manteniendo el mapeo exacto por `raw_spans` (identidad original + intervalo)
para no mezclar poses tras cortes por cruce o cambio de identidad.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
import json
from pathlib import Path


def load_raw_tracks(path: str | Path) -> dict[str, list[dict]]:
    """Lee un `raw_tracks.json` completo (útil en clips cortos o pruebas)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, list[dict]] = {}
    for tid, samples in data.items():
        if isinstance(samples, list) and samples:
            out[str(tid)] = sorted(samples, key=lambda s: (s.get("frame") or 0))
    return out


def _frame_near_targets(frame: int, sorted_targets: list[int], max_gap: int) -> bool:
    pos = bisect_left(sorted_targets, frame)
    if pos < len(sorted_targets) and abs(sorted_targets[pos] - frame) <= max_gap:
        return True
    if pos > 0 and abs(frame - sorted_targets[pos - 1]) <= max_gap:
        return True
    return False


def load_raw_tracks_for_frames(
    path: str | Path,
    target_frames: list[int] | set[int],
    max_gap: int,
    chunk_bytes: int = 4 * 1024 * 1024,
) -> dict[str, list[dict]]:
    """Lector streaming acotado en RAM para `raw_tracks.json` de partidos largos (4–5 GB).

    Retiene únicamente las muestras a `<= max_gap` cuadros de algún evento en
    `target_frames`, evitando cargar millones de esqueletos completos en RAM.
    """
    targets = sorted({int(f) for f in (target_frames or ()) if f is not None})
    if not targets:
        return {}
    decoder = json.JSONDecoder()
    out: dict[str, list[dict]] = {}
    buf = ""
    pos = 0
    eof = False

    def refill(fh) -> bool:
        nonlocal buf, pos, eof
        if pos > 0:
            buf = buf[pos:]
            pos = 0
        if eof:
            return False
        chunk = fh.read(chunk_bytes)
        if not chunk:
            eof = True
            return False
        buf += chunk
        return True

    def skip_ws(fh) -> None:
        nonlocal pos
        while True:
            n = len(buf)
            while pos < n and buf[pos] in " \t\r\n":
                pos += 1
            if pos < n:
                return
            if not refill(fh):
                return

    def decode_next(fh):
        nonlocal pos
        while True:
            skip_ws(fh)
            try:
                val, end = decoder.raw_decode(buf, pos)
                pos = end
                return val
            except json.JSONDecodeError:
                if not refill(fh):
                    raise

    def expect_char(fh, ch: str) -> None:
        nonlocal pos
        skip_ws(fh)
        if pos >= len(buf):
            refill(fh)
            skip_ws(fh)
        if pos >= len(buf) or buf[pos] != ch:
            got = buf[pos:pos + 1] if pos < len(buf) else "<EOF>"
            raise ValueError(f"JSON inválido en raw_tracks: esperaba {ch!r}, encontré {got!r}")
        pos += 1

    with open(path, "r", encoding="utf-8") as fh:
        expect_char(fh, "{")
        while True:
            skip_ws(fh)
            if pos >= len(buf) and not refill(fh):
                break
            skip_ws(fh)
            if pos < len(buf) and buf[pos] == "}":
                pos += 1
                break
            tid = str(decode_next(fh))
            expect_char(fh, ":")
            expect_char(fh, "[")
            kept: list[dict] = []
            while True:
                skip_ws(fh)
                if pos >= len(buf) and not refill(fh):
                    break
                skip_ws(fh)
                if pos < len(buf) and buf[pos] == "]":
                    pos += 1
                    break
                sample = decode_next(fh)
                if isinstance(sample, dict):
                    fr = sample.get("frame")
                    if fr is not None and _frame_near_targets(int(fr), targets, max_gap):
                        kept.append(sample)
                skip_ws(fh)
                if pos < len(buf) and buf[pos] == ",":
                    pos += 1
            if kept:
                kept.sort(key=lambda s: (s.get("frame") or 0))
                out[tid] = kept
            skip_ws(fh)
            if pos < len(buf) and buf[pos] == ",":
                pos += 1
    return out


def canonical_poses(
    raw_tracks: dict[str, list[dict]],
    scouting: dict,
) -> dict[str, list[dict]]:
    """Remapea poses pre-cosido a IDs canónicos finales respetando `raw_spans` y exclusiones."""
    rows = scouting.get("tracks")
    if not isinstance(rows, list) or not any("raw_spans" in r for r in rows):
        return raw_tracks
    out: dict[str, list[dict]] = {}
    frames: dict[str, list[int]] = {}
    for row in rows:
        samples: list[dict] = []
        for raw_id, start, end in row.get("raw_spans", ()):
            key = str(raw_id)
            source = raw_tracks.get(key, ())
            if key not in frames:
                frames[key] = [int(s["frame"]) for s in source]
            keys = frames[key]
            samples.extend(source[bisect_left(keys, int(start)):bisect_right(keys, int(end))])
        if samples:
            samples.sort(key=lambda s: int(s.get("frame") or 0))
            out[str(row["id"])] = samples
    return out
