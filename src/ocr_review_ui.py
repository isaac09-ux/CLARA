#!/usr/bin/env python3
"""ocr_review_ui.py — Fast 30-second human-supervision UI for CLARA jersey OCR.

Launches a lightweight local HTTP server + single-page HTML review UI over a
CLARA output directory (`<out_dir>/scouting_data.json` + `<out_dir>/ocr_crops/`):
  - Priority triage: floats mixed-ID, conflict, low-confidence (< 0.85), and
    NULL tracks to the top in red/yellow; clean high-confidence tracks (>= 0.85,
    no conflict/mix) appear pre-checked in green.
  - Shows individual lossless PNG crops per track with per-image readings,
    frame numbers, court side (A/B), duration, and Helium's reasoning.
  - One-click actions per track: Confirm, Edit jersey (1-99), Set NULL, or
    Mark Mixed ID.
  - Atomic save back into `scouting_data.json` with `source="human_verified"`,
    preserving the original automated prediction under `auto_identity`,
    updating `roster_detected` (and `ocr_stitch_candidates`), and regenerating
    a static XSS-safe audit summary (`ocr_audit_summary.html`).

Usage:
    python src/ocr_review_ui.py out/my_match
    python src/ocr_review_ui.py out/my_match --port 8765 --no-browser
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import html
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any
from urllib.parse import unquote, urlparse
import webbrowser

_SRC_DIR = str(Path(__file__).resolve().parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from jersey_id import (  # noqa: E402
    build_roster,
    find_stitch_candidates,
    is_valid_jersey_number,
    load_roster,
)

HIGH_CONF_THRESHOLD = 0.85
AUDIT_SUMMARY_FILENAME = "ocr_audit_summary.html"
PRIMARY_SCOUTING_FILENAMES = ("scouting_data_enriched.json", "scouting_data.json")
RIVAL_SCOUTING_FILENAME = "scouting_rival.json"
MAX_POST_BYTES = 5 * 1024 * 1024


def resolve_primary_scouting_path(out_dir: str | Path) -> Path:
    """Return the highest-priority scouting JSON in `out_dir` (matches LUCIA inbox.py).

    Prefers `scouting_data_enriched.json` over `scouting_data.json` so human
    review always starts from the same file LUCIA ingests.
    """
    base = Path(out_dir)
    for fname in PRIMARY_SCOUTING_FILENAMES:
        candidate = base / fname
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"No se encontró scouting_data_enriched.json ni scouting_data.json en {base}"
    )


def triage_track(track: dict[str, Any]) -> dict[str, Any]:
    """Compute triage severity (`red`, `yellow`, `green`), sort rank, and flags."""
    ident = track.get("identity") or {}
    num = ident.get("number")
    conf = float(ident.get("confidence") or 0.0)
    mixed = bool(ident.get("mixed_identities", False))
    conflict = ident.get("conflict_note")
    source = ident.get("source") or "auto_ocr"

    reasons: list[str] = []
    if mixed:
        reasons.append("mixed_identities")
    if conflict:
        reasons.append("conflict")
    if num is None:
        reasons.append("null_number")
    elif conf < HIGH_CONF_THRESHOLD:
        reasons.append("low_confidence")

    if mixed or conflict:
        severity = "red"
        rank = 0
    elif num is None or conf < HIGH_CONF_THRESHOLD:
        severity = "yellow"
        rank = 1
    else:
        severity = "green"
        rank = 2

    return {
        "severity": severity,
        "rank": rank,
        "reasons": reasons,
        "prechecked": (severity == "green" or source == "human_verified"),
    }


def sort_tracks_for_triage(tracks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return tracks ordered red -> yellow -> green, then by longest duration."""
    return sorted(
        tracks,
        key=lambda t: (
            triage_track(t)["rank"],
            -int(t.get("samples") or 0),
            int(t.get("id") or 0),
        ),
    )


def _discover_track_crops(out_dir: Path, track: dict[str, Any]) -> list[dict[str, Any]]:
    """Attach safe relative `/crops/...` URLs to each `per_image` entry (or discover PNGs)."""
    crops_root = out_dir / "ocr_crops"
    tid = track.get("id")
    ident = track.get("identity") or {}
    per_image = ident.get("per_image") or []
    items: list[dict[str, Any]] = []
    seen_files: set[str] = set()

    for idx, entry in enumerate(per_image):
        if not isinstance(entry, dict):
            continue
        crop_rel = entry.get("crop_file")
        url = None
        if isinstance(crop_rel, str) and crop_rel.strip():
            norm = crop_rel.replace("\\", "/").lstrip("/")
            if norm.startswith("ocr_crops/"):
                sub = norm[len("ocr_crops/"):]
            else:
                sub = norm
            candidate = (crops_root / sub).resolve()
            if crops_root.exists() and candidate.is_relative_to(crops_root.resolve()) and candidate.is_file():
                url = f"/crops/{sub}"
                seen_files.add(str(candidate))
        items.append({
            "idx": entry.get("idx", idx),
            "frame": entry.get("frame"),
            "reading": entry.get("reading"),
            "legible": bool(entry.get("legible", False)),
            "view": entry.get("view") or "unknown",
            "variant": entry.get("variant") or "tight",
            "url": url,
        })

    # Fallback: discover any PNGs saved under ocr_crops/track_<tid>/ not already listed.
    track_dir = crops_root / f"track_{tid}"
    if track_dir.is_dir():
        for png in sorted(track_dir.glob("*.png")):
            resolved = str(png.resolve())
            if resolved in seen_files:
                continue
            rel = png.relative_to(crops_root).as_posix()
            items.append({
                "idx": len(items),
                "frame": None,
                "reading": None,
                "legible": False,
                "view": "crop",
                "variant": "wide" if "wide" in png.stem else "tight",
                "url": f"/crops/{rel}",
            })
    return items


def _snapshot_auto_identity(ident: dict[str, Any]) -> dict[str, Any]:
    """Capture a clean snapshot of the original automated OCR prediction."""
    snap_keys = (
        "number",
        "name",
        "confidence",
        "votes",
        "weight",
        "total_crops",
        "second_choice",
        "mixed_identities",
        "distinct_numbers",
        "conflict_note",
        "per_image",
        "reason",
        "pass_used",
        "engine",
        "source",
    )
    return {k: deepcopy(ident.get(k)) for k in snap_keys if k in ident}


def apply_human_reviews(
    scouting_data: dict[str, Any],
    decisions: dict[int | str, dict[str, Any]],
    roster: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Apply human review decisions in-memory to a copy of `scouting_data`.

    Each entry in `decisions` maps `track_id` ->:
      {"action": "confirm" | "edit" | "null" | "mixed", "number": int | None, "note": str | None}

    Preserves the original automated prediction in `identity["auto_identity"]`,
    sets `identity["source"] = "human_verified"`, updates `roster_detected`,
    and refreshes `ocr_stitch_candidates` when `track_samples` are available.
    """
    roster = roster or {}
    updated = deepcopy(scouting_data)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    norm_decisions: dict[int, dict[str, Any]] = {}
    for k, v in (decisions or {}).items():
        if not isinstance(v, dict):
            continue
        norm_decisions[int(k)] = v

    tracks = updated.get("tracks") or []
    for track in tracks:
        tid = int(track["id"])
        dec = norm_decisions.get(tid)
        if dec is None:
            continue

        action = str(dec.get("action") or "").strip().lower()
        if action not in ("confirm", "edit", "null", "mixed"):
            raise ValueError(f"Acción inválida para track #{tid}: {action!r}")

        ident = track.get("identity")
        if not isinstance(ident, dict):
            ident = {
                "number": None,
                "name": "desconocida",
                "confidence": 0.0,
                "votes": 0,
                "weight": 0.0,
                "total_crops": 0,
                "second_choice": None,
                "mixed_identities": False,
                "distinct_numbers": [],
                "conflict_note": None,
                "per_image": [],
                "reason": "",
                "engine": updated.get("id_model") or "gemini-helium",
                "source": "auto_ocr",
            }
            track["identity"] = ident

        # Preserve original automated prediction once (never overwrite on re-reviews).
        if "auto_identity" not in ident:
            ident["auto_identity"] = _snapshot_auto_identity(ident)

        if action == "confirm":
            cur_num = ident.get("number")
            if is_valid_jersey_number(cur_num):
                num = int(cur_num)
                ident["number"] = num
                ident["name"] = roster.get(num, ident.get("name") or f"#{num}")
                ident["confidence"] = 1.0
                ident["mixed_identities"] = False
                ident["conflict_note"] = None
            else:
                ident["number"] = None
                ident["name"] = "desconocida"
                ident["confidence"] = 0.0
        elif action == "edit":
            raw_num = dec.get("number")
            if not is_valid_jersey_number(raw_num):
                raise ValueError(
                    f"Número de jersey inválido para track #{tid}: {raw_num!r} (debe ser 1-99)."
                )
            num = int(raw_num)
            ident["number"] = num
            ident["name"] = roster.get(num, f"#{num}")
            ident["confidence"] = 1.0
            ident["votes"] = max(1, int(ident.get("votes") or 0))
            ident["weight"] = round(float(ident["votes"]), 3)
            ident["mixed_identities"] = False
            ident["conflict_note"] = None
        elif action == "null":
            ident["number"] = None
            ident["name"] = "desconocida"
            ident["confidence"] = 0.0
            ident["votes"] = 0
            ident["weight"] = 0.0
            ident["mixed_identities"] = False
        elif action == "mixed":
            ident["number"] = None
            ident["name"] = "desconocida"
            ident["confidence"] = 0.0
            ident["votes"] = 0
            ident["weight"] = 0.0
            ident["mixed_identities"] = True

        note = dec.get("note")
        if note is not None and str(note).strip():
            ident["review_note"] = str(note).strip()
        ident["source"] = "human_verified"
        ident["reviewed_at"] = now_iso

    # Recompute top-level roster_detected.
    id_map = {
        int(t["id"]): t["identity"]
        for t in tracks
        if isinstance(t.get("identity"), dict)
    }
    sides_map = {int(t["id"]): t.get("side") for t in tracks}
    updated["roster_detected"] = build_roster(id_map, sides_by_tid=sides_map)

    # Recompute post-conflict stitch candidates if track_samples exist.
    ts_list = updated.get("track_samples")
    if isinstance(ts_list, list) and ts_list:
        frames_by_tid = {
            int(ts["id"]): {int(s["frame"]) for s in ts.get("samples", []) if "frame" in s}
            for ts in ts_list
            if isinstance(ts, dict) and "id" in ts
        }
        tracks_meta = {
            tid: {"side": sides_map.get(tid), "frames": frames_by_tid.get(tid, set())}
            for tid in id_map
        }
        updated["ocr_stitch_candidates"] = find_stitch_candidates(
            id_map, tracks_meta, fps=updated.get("fps")
        )

    if "player_registry" in updated:
        from player_registry import rebuild
        rebuild(updated)
    return updated


def _esc(val: Any) -> str:
    return html.escape("" if val is None else str(val), quote=True)


def render_audit_summary_html(scouting_data: dict[str, Any]) -> str:
    """Render a self-contained static HTML audit summary with all dynamic text escaped."""
    video_name = _esc(scouting_data.get("video") or "unknown")
    id_model = _esc(scouting_data.get("id_model") or scouting_data.get("id_engine") or "gemini-helium")
    tracks = sort_tracks_for_triage(list(scouting_data.get("tracks") or []))
    roster = scouting_data.get("roster_detected") or []
    stitch_cands = scouting_data.get("ocr_stitch_candidates") or []

    n_verified = sum(
        1 for t in tracks if (t.get("identity") or {}).get("source") == "human_verified"
    )
    n_named = sum(
        1 for t in tracks if (t.get("identity") or {}).get("number") is not None
    )
    n_mixed = sum(
        1 for t in tracks if (t.get("identity") or {}).get("mixed_identities")
    )

    roster_rows = []
    for slot in roster:
        sides_txt = ", ".join(str(s) for s in (slot.get("sides") or [])) or "-"
        roster_rows.append(
            "<tr>"
            f"<td><strong>#{_esc(slot.get('number'))}</strong></td>"
            f"<td>{_esc(slot.get('name'))}</td>"
            f"<td>{_esc(sides_txt)}</td>"
            f"<td>{_esc(slot.get('tracks'))}</td>"
            f"<td>{_esc(slot.get('confidence'))}</td>"
            f"<td>{_esc(slot.get('weight'))}</td>"
            "</tr>"
        )
    roster_html = (
        "\n".join(roster_rows)
        if roster_rows
        else "<tr><td colspan='6'>Sin jugadoras identificadas.</td></tr>"
    )

    track_rows = []
    for t in tracks:
        ident = t.get("identity") or {}
        auto = ident.get("auto_identity") or {}
        tri = triage_track(t)
        final_num = ident.get("number")
        auto_num = auto.get("number") if auto else final_num
        flags = []
        if ident.get("mixed_identities"):
            flags.append(f"MIXED {ident.get('distinct_numbers') or []}")
        if ident.get("conflict_note"):
            flags.append(str(ident.get("conflict_note")))
        if ident.get("review_note"):
            flags.append(f"Note: {ident.get('review_note')}")
        track_rows.append(
            f"<tr class='sev-{_esc(tri['severity'])}'>"
            f"<td>#{_esc(t.get('id'))}</td>"
            f"<td>{_esc(t.get('side') or '-')}</td>"
            f"<td>{_esc(t.get('seconds_tracked'))}s ({_esc(t.get('samples'))}f)</td>"
            f"<td><strong>{_esc(f'#{final_num}' if final_num is not None else 'NULL')}</strong></td>"
            f"<td>{_esc(f'#{auto_num}' if auto_num is not None else 'NULL')}</td>"
            f"<td>{_esc(ident.get('confidence'))}</td>"
            f"<td>{_esc(ident.get('source') or 'auto_ocr')}</td>"
            f"<td>{_esc(' | '.join(flags) if flags else '-')}</td>"
            f"<td>{_esc(ident.get('reason') or '')}</td>"
            "</tr>"
        )
    tracks_html = "\n".join(track_rows)

    stitch_rows = []
    for sc in stitch_cands:
        stitch_rows.append(
            "<li>"
            f"Side {_esc(sc.get('side') or '-')} · <strong>#{_esc(sc.get('number'))}</strong> · "
            f"tracks {_esc(sc.get('track_ids'))} · gap {_esc(sc.get('gap_frames'))}f "
            f"({_esc(sc.get('gap_s'))}s)"
            "</li>"
        )
    stitch_html = (
        f"<ul>{''.join(stitch_rows)}</ul>"
        if stitch_rows
        else "<p>Sin sugerencias de cosido post-conflicto.</p>"
    )

    return f"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <title>CLARA OCR Audit — {video_name}</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f1117; color: #e6e8ef; margin: 24px; }}
    h1, h2 {{ color: #f7f8fb; }}
    .stats {{ display: flex; gap: 16px; margin: 16px 0; flex-wrap: wrap; }}
    .pill {{ background: #1c2130; padding: 8px 14px; border-radius: 8px; border: 1px solid #2c3347; }}
    table {{ width: 100%; border-collapse: collapse; margin: 14px 0 28px; font-size: 14px; }}
    th, td {{ border: 1px solid #2b3144; padding: 8px 10px; text-align: left; vertical-align: top; }}
    th {{ background: #1a2030; }}
    tr.sev-red {{ background: rgba(220, 53, 69, 0.16); }}
    tr.sev-yellow {{ background: rgba(255, 193, 7, 0.14); }}
    tr.sev-green {{ background: rgba(40, 167, 69, 0.10); }}
  </style>
</head>
<body>
  <h1>CLARA OCR Audit Summary</h1>
  <div class="stats">
    <div class="pill">Video: <strong>{video_name}</strong></div>
    <div class="pill">Engine: <strong>{id_model}</strong></div>
    <div class="pill">Tracks: <strong>{len(tracks)}</strong></div>
    <div class="pill">Named: <strong>{n_named}</strong></div>
    <div class="pill">Human Verified: <strong>{n_verified}</strong></div>
    <div class="pill">Mixed IDs: <strong>{n_mixed}</strong></div>
  </div>
  <h2>Roster Detected</h2>
  <table>
    <thead><tr><th>Jersey</th><th>Name</th><th>Side(s)</th><th>Tracks</th><th>Max Conf</th><th>Weight</th></tr></thead>
    <tbody>{roster_html}</tbody>
  </table>
  <h2>Tracks (Triaged)</h2>
  <table>
    <thead><tr><th>Track</th><th>Side</th><th>Duration</th><th>Final</th><th>Auto</th><th>Conf</th><th>Source</th><th>Flags</th><th>Reason</th></tr></thead>
    <tbody>{tracks_html}</tbody>
  </table>
  <h2>Post-Conflict Stitch Suggestions</h2>
  {stitch_html}
</body>
</html>
"""


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (2 ** attempt))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _propagate_to_sibling_scouting(
    sibling_path: Path,
    verified_by_tid: dict[int, dict[str, Any]],
    roster_detected: list[dict[str, Any]],
    ocr_stitch_candidates: list[dict[str, Any]],
) -> None:
    """Atomically sync verified track identities + roster + stitch candidates
    into a sibling `scouting_data*.json` file without dropping its extra keys."""
    sibling = json.loads(sibling_path.read_text(encoding="utf-8"))
    for track in sibling.get("tracks") or []:
        if not isinstance(track, dict) or "id" not in track:
            continue
        tid = int(track["id"])
        if tid in verified_by_tid:
            track["identity"] = deepcopy(verified_by_tid[tid])
    sibling["roster_detected"] = deepcopy(roster_detected)
    sibling["ocr_stitch_candidates"] = deepcopy(ocr_stitch_candidates)
    _atomic_write_text(sibling_path, json.dumps(sibling, ensure_ascii=False, separators=(",", ":")))


def _propagate_to_scouting_rival(
    rival_path: Path,
    verified_by_tid: dict[int, dict[str, Any]],
    roster_detected: list[dict[str, Any]],
    ocr_stitch_candidates: list[dict[str, Any]],
) -> None:
    """Atomically sync verified track identities + roster + stitch candidates
    into `scouting_rival.json` (team_a/team_b metrics_per_player)."""
    rival = json.loads(rival_path.read_text(encoding="utf-8"))
    for team_key in ("team_a", "team_b"):
        team_block = rival.get(team_key)
        if not isinstance(team_block, dict):
            continue
        per_player = team_block.get("metrics_per_player")
        if not isinstance(per_player, dict):
            continue
        for tid_str, entry in per_player.items():
            if not isinstance(entry, dict):
                continue
            try:
                tid = int(tid_str)
            except (TypeError, ValueError):
                continue
            if tid in verified_by_tid:
                entry["identity"] = deepcopy(verified_by_tid[tid])
    rival["roster_detected"] = deepcopy(roster_detected)
    rival["ocr_stitch_candidates"] = deepcopy(ocr_stitch_candidates)
    _atomic_write_text(rival_path, json.dumps(rival, indent=2, ensure_ascii=False))


def save_reviewed_scouting(
    out_dir: str | Path,
    decisions: dict[int | str, dict[str, Any]],
    roster_path: str | Path | None = None,
) -> dict[str, Any]:
    """Persist verified identities atomically into the highest-priority scouting
    JSON AND propagate them to ALL existing scouting JSON files in `<out_dir>`
    (`scouting_data_enriched.json`, `scouting_data.json`, `scouting_rival.json`),
    then regenerate `<out_dir>/ocr_audit_summary.html`."""
    base = Path(out_dir)
    primary_path = resolve_primary_scouting_path(base)

    scouting_data = json.loads(primary_path.read_text(encoding="utf-8"))
    source = base / "scouting_data.json"
    if (scouting_data.get("human_review") or (source.is_file() and source != primary_path
            and json.loads(source.read_text(encoding="utf-8")).get("human_review"))):
        raise ValueError("Usa revision.html y fragment_review.py para revisar por tramos.")
    roster = load_roster(roster_path) if roster_path is not None else {}
    updated = apply_human_reviews(scouting_data, decisions, roster=roster)

    _atomic_write_text(
        primary_path,
        json.dumps(updated, ensure_ascii=False, separators=(",", ":")),
    )
    updated_files = [primary_path.name]

    verified_by_tid = {
        int(t["id"]): deepcopy(t["identity"])
        for t in (updated.get("tracks") or [])
        if isinstance(t, dict) and "id" in t and isinstance(t.get("identity"), dict)
    }
    roster_detected = updated.get("roster_detected", [])
    stitch_candidates = updated.get("ocr_stitch_candidates", [])

    # Propagate to any other primary scouting JSON (e.g., scouting_data.json alongside enriched).
    for fname in PRIMARY_SCOUTING_FILENAMES:
        sibling_path = base / fname
        if sibling_path != primary_path and sibling_path.is_file():
            _propagate_to_sibling_scouting(
                sibling_path, verified_by_tid, roster_detected, stitch_candidates
            )
            updated_files.append(sibling_path.name)

    # Propagate to scouting_rival.json if present.
    rival_path = base / RIVAL_SCOUTING_FILENAME
    if rival_path.is_file():
        _propagate_to_scouting_rival(
            rival_path, verified_by_tid, roster_detected, stitch_candidates
        )
        updated_files.append(rival_path.name)

    audit_path = base / AUDIT_SUMMARY_FILENAME
    _atomic_write_text(audit_path, render_audit_summary_html(updated))

    return {
        "ok": True,
        "saved_tracks": len(decisions or {}),
        "primary_file": primary_path.name,
        "updated_files": updated_files,
        "roster_detected": roster_detected,
        "ocr_stitch_candidates": stitch_candidates,
        "audit_summary": AUDIT_SUMMARY_FILENAME,
    }


def build_ui_payload(out_dir: str | Path) -> dict[str, Any]:
    """Build the triaged JSON payload served to the single-page review UI."""
    base = Path(out_dir)
    scouting_path = resolve_primary_scouting_path(base)
    data = json.loads(scouting_path.read_text(encoding="utf-8"))
    ordered = sort_tracks_for_triage(list(data.get("tracks") or []))

    enriched_tracks = []
    for t in ordered:
        tri = triage_track(t)
        ident = t.get("identity") or {}
        enriched_tracks.append({
            "id": t.get("id"),
            "side": t.get("side"),
            "team": t.get("team"),
            "samples": t.get("samples"),
            "seconds_tracked": t.get("seconds_tracked"),
            "dominant_zone": t.get("dominant_zone"),
            "triage": tri,
            "identity": {
                "number": ident.get("number"),
                "name": ident.get("name"),
                "confidence": ident.get("confidence", 0.0),
                "votes": ident.get("votes", 0),
                "weight": ident.get("weight", 0.0),
                "total_crops": ident.get("total_crops", 0),
                "second_choice": ident.get("second_choice"),
                "mixed_identities": bool(ident.get("mixed_identities", False)),
                "distinct_numbers": ident.get("distinct_numbers") or [],
                "conflict_note": ident.get("conflict_note"),
                "reason": ident.get("reason") or "",
                "pass_used": ident.get("pass_used"),
                "engine": ident.get("engine"),
                "source": ident.get("source") or "auto_ocr",
                "auto_identity": ident.get("auto_identity"),
            },
            "crops": _discover_track_crops(base, t),
        })

    return {
        "video": data.get("video"),
        "primary_file": scouting_path.name,
        "id_model": data.get("id_model") or data.get("id_engine") or "gemini-helium",
        "roster_detected": data.get("roster_detected") or [],
        "ocr_stitch_candidates": data.get("ocr_stitch_candidates") or [],
        "tracks": enriched_tracks,
    }


REVIEW_APP_HTML = r"""<!DOCTYPE html>
<html lang="es">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>CLARA — 30s OCR Human Review</title>
  <style>
    :root {
      --bg: #0c0f16; --panel: #151a24; --border: #283044; --text: #edf0f7; --muted: #98a2b8;
      --red: #e5484d; --yellow: #f5a524; --green: #30a46c; --accent: #3b82f6;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
    header {
      position: sticky; top: 0; z-index: 20; background: rgba(12, 15, 22, 0.96);
      border-bottom: 1px solid var(--border); padding: 12px 20px;
      display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
    }
    .title { font-size: 18px; font-weight: 700; }
    .sub { color: var(--muted); font-size: 13px; }
    .counters { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    .badge { padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }
    .badge.red { background: rgba(229,72,77,.2); color: #ff8a8e; border: 1px solid var(--red); }
    .badge.yellow { background: rgba(245,165,36,.2); color: #ffd180; border: 1px solid var(--yellow); }
    .badge.green { background: rgba(48,164,108,.2); color: #8be2b4; border: 1px solid var(--green); }
    button {
      cursor: pointer; border: 1px solid var(--border); background: #1e2536; color: var(--text);
      padding: 7px 12px; border-radius: 8px; font-weight: 600; font-size: 13px;
    }
    button:hover { border-color: #4f5f82; }
    button.primary { background: var(--green); border-color: var(--green); color: #06140c; padding: 9px 18px; font-size: 14px; }
    button.active-confirm { background: var(--green); color: #06140c; border-color: var(--green); }
    button.active-edit { background: var(--accent); color: #fff; border-color: var(--accent); }
    button.active-null { background: #64748b; color: #fff; border-color: #64748b; }
    button.active-mixed { background: var(--red); color: #fff; border-color: var(--red); }
    main { max-width: 1280px; margin: 18px auto 60px; padding: 0 18px; display: flex; flex-direction: column; gap: 14px; }
    .status-bar { padding: 10px 14px; border-radius: 8px; background: var(--panel); border: 1px solid var(--border); display: none; }
    .card {
      background: var(--panel); border-radius: 12px; border: 1px solid var(--border);
      border-left: 5px solid var(--border); padding: 14px 16px;
    }
    .card.sev-red { border-left-color: var(--red); }
    .card.sev-yellow { border-left-color: var(--yellow); }
    .card.sev-green { border-left-color: var(--green); }
    .card-head { display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; }
    .meta { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    .track-id { font-size: 16px; font-weight: 800; }
    .pred { font-size: 18px; font-weight: 800; padding: 2px 10px; border-radius: 6px; background: #20283a; }
    .alert { margin-top: 8px; padding: 7px 10px; border-radius: 6px; font-size: 13px; background: rgba(229,72,77,.15); border: 1px solid rgba(229,72,77,.45); }
    .reason { margin-top: 6px; color: var(--muted); font-size: 13px; }
    .actions { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-top: 10px; }
    .edit-wrap { display: inline-flex; gap: 4px; align-items: center; }
    input.jersey-input {
      width: 68px; padding: 6px 8px; border-radius: 6px; border: 1px solid var(--border);
      background: #0d111a; color: var(--text); font-weight: 700; font-size: 14px;
    }
    .crop-strip { display: flex; gap: 10px; overflow-x: auto; padding: 10px 0 4px; }
    .crop-tile {
      flex: 0 0 auto; width: 124px; background: #0d111a; border: 1px solid var(--border);
      border-radius: 8px; overflow: hidden; font-size: 11px;
    }
    .crop-tile img { display: block; width: 124px; height: 124px; object-fit: contain; background: #07090e; }
    .crop-cap { padding: 5px 6px; color: var(--muted); line-height: 1.35; }
    .crop-cap strong { color: var(--text); }
    a { color: #8ab4f8; }
  </style>
</head>
<body>
  <header>
    <div>
      <div class="title" id="hdr-title">CLARA — 30s OCR Review</div>
      <div class="sub" id="hdr-sub">Cargando datos...</div>
    </div>
    <div class="counters" id="hdr-counters"></div>
    <div>
      <button class="primary" id="btn-save" type="button">Save Verified Identities</button>
    </div>
  </header>
  <main>
    <div class="status-bar" id="status-bar"></div>
    <div id="track-list"></div>
  </main>
  <script>
    function escHtml(val) {
      return String(val === null || val === undefined ? "" : val)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }

    const state = { tracks: [], decisions: {} };

    function initDefaultDecision(t) {
      const ident = t.identity || {};
      if (t.triage && t.triage.prechecked) {
        if (ident.mixed_identities) return { action: "mixed" };
        if (ident.number !== null && ident.number !== undefined) return { action: "confirm" };
        return { action: "null" };
      }
      return null;
    }

    function updateCounters() {
      const counts = { red: 0, yellow: 0, green: 0, decided: 0 };
      for (const t of state.tracks) {
        counts[t.triage.severity] = (counts[t.triage.severity] || 0) + 1;
        if (state.decisions[t.id]) counts.decided += 1;
      }
      const box = document.getElementById("hdr-counters");
      box.innerHTML =
        '<span class="badge red">Red: ' + escHtml(counts.red) + '</span>' +
        '<span class="badge yellow">Yellow: ' + escHtml(counts.yellow) + '</span>' +
        '<span class="badge green">Green: ' + escHtml(counts.green) + '</span>' +
        '<span class="sub">Reviewed: ' + escHtml(counts.decided) + '/' + escHtml(state.tracks.length) + '</span>';
    }

    function setDecision(tid, dec) {
      state.decisions[tid] = dec;
      renderTracks();
      updateCounters();
    }

    function renderTracks() {
      const container = document.getElementById("track-list");
      container.textContent = "";
      for (const t of state.tracks) {
        const ident = t.identity || {};
        const dec = state.decisions[t.id];
        const card = document.createElement("section");
        const sev = ["red", "yellow", "green"].includes(t.triage && t.triage.severity) ? t.triage.severity : "yellow";
        card.className = "card sev-" + sev;

        const head = document.createElement("div");
        head.className = "card-head";

        const meta = document.createElement("div");
        meta.className = "meta";
        const numLabel = ident.number !== null && ident.number !== undefined ? ("#" + ident.number) : "NULL";
        meta.innerHTML =
          '<span class="track-id">Track #' + escHtml(t.id) + '</span>' +
          '<span class="badge ' + escHtml(t.triage.severity) + '">' + escHtml(t.triage.severity.toUpperCase()) + '</span>' +
          '<span class="pred">' + escHtml(numLabel) + '</span>' +
          '<span class="sub">Side ' + escHtml(t.side || "-") + ' · ' + escHtml(t.seconds_tracked) + 's (' + escHtml(t.samples) + 'f)</span>' +
          '<span class="sub">conf=' + escHtml(ident.confidence) + ' · agree=' + escHtml(ident.votes) + '/' + escHtml(ident.total_crops) +
          (ident.second_choice ? (' · 2nd=#' + escHtml(ident.second_choice)) : '') +
          ' · src=' + escHtml(ident.source) + '</span>';
        head.appendChild(meta);
        card.appendChild(head);

        if (ident.mixed_identities) {
          const al = document.createElement("div");
          al.className = "alert";
          al.textContent = "MIXED IDENTITIES (possible ID switch): distinct numbers = [" + (ident.distinct_numbers || []).join(", ") + "]";
          card.appendChild(al);
        }
        if (ident.conflict_note) {
          const al = document.createElement("div");
          al.className = "alert";
          al.textContent = "CONFLICT: " + ident.conflict_note;
          card.appendChild(al);
        }
        if (ident.reason) {
          const rs = document.createElement("div");
          rs.className = "reason";
          rs.textContent = "Helium: " + ident.reason;
          card.appendChild(rs);
        }

        const strip = document.createElement("div");
        strip.className = "crop-strip";
        for (const c of (t.crops || [])) {
          const tile = document.createElement("div");
          tile.className = "crop-tile";
          if (c.url && String(c.url).startsWith("/crops/")) {
            const img = document.createElement("img");
            img.src = c.url;
            img.alt = "Track " + t.id + " frame " + (c.frame ?? "");
            img.loading = "lazy";
            tile.appendChild(img);
          }
          const cap = document.createElement("div");
          cap.className = "crop-cap";
          const rTxt = c.legible && c.reading !== null ? ("#" + c.reading) : "—";
          cap.innerHTML =
            '<strong>' + escHtml(rTxt) + '</strong> · f' + escHtml(c.frame ?? "?") + '<br>' +
            escHtml(c.variant || "tight") + ' · ' + escHtml(c.view || "");
          tile.appendChild(cap);
          strip.appendChild(tile);
        }
        card.appendChild(strip);

        const acts = document.createElement("div");
        acts.className = "actions";

        const btnConfirm = document.createElement("button");
        btnConfirm.type = "button";
        btnConfirm.textContent = "Confirm " + numLabel;
        if (dec && dec.action === "confirm") btnConfirm.className = "active-confirm";
        btnConfirm.addEventListener("click", () => setDecision(t.id, { action: "confirm" }));
        acts.appendChild(btnConfirm);

        const editWrap = document.createElement("span");
        editWrap.className = "edit-wrap";
        const inp = document.createElement("input");
        inp.type = "number";
        inp.min = "1";
        inp.max = "99";
        inp.placeholder = "1-99";
        inp.className = "jersey-input";
        if (dec && dec.action === "edit" && dec.number) inp.value = String(dec.number);
        const btnEdit = document.createElement("button");
        btnEdit.type = "button";
        btnEdit.textContent = "Set Jersey";
        if (dec && dec.action === "edit") btnEdit.className = "active-edit";
        const applyEdit = () => {
          const n = parseInt(inp.value, 10);
          if (!Number.isInteger(n) || n < 1 || n > 99) {
            inp.focus();
            return;
          }
          setDecision(t.id, { action: "edit", number: n });
        };
        btnEdit.addEventListener("click", applyEdit);
        inp.addEventListener("keydown", (e) => { if (e.key === "Enter") applyEdit(); });
        editWrap.appendChild(inp);
        editWrap.appendChild(btnEdit);
        acts.appendChild(editWrap);

        const btnNull = document.createElement("button");
        btnNull.type = "button";
        btnNull.textContent = "Set NULL";
        if (dec && dec.action === "null") btnNull.className = "active-null";
        btnNull.addEventListener("click", () => setDecision(t.id, { action: "null" }));
        acts.appendChild(btnNull);

        const btnMixed = document.createElement("button");
        btnMixed.type = "button";
        btnMixed.textContent = "Mark Mixed ID";
        if (dec && dec.action === "mixed") btnMixed.className = "active-mixed";
        btnMixed.addEventListener("click", () => setDecision(t.id, { action: "mixed" }));
        acts.appendChild(btnMixed);

        card.appendChild(acts);
        container.appendChild(card);
      }
    }

    async function loadData() {
      const resp = await fetch("/api/data");
      const data = await resp.json();
      state.tracks = data.tracks || [];
      state.decisions = {};
      for (const t of state.tracks) {
        const def = initDefaultDecision(t);
        if (def) state.decisions[t.id] = def;
      }
      document.getElementById("hdr-title").textContent = "CLARA OCR Review — " + (data.video || "");
      document.getElementById("hdr-sub").textContent = "Engine: " + (data.id_model || "gemini-helium") + " · High-confidence green tracks are pre-checked.";
      renderTracks();
      updateCounters();
    }

    document.getElementById("btn-save").addEventListener("click", async () => {
      const bar = document.getElementById("status-bar");
      bar.style.display = "block";
      bar.textContent = "Saving verified identities...";
      try {
        const resp = await fetch("/api/save", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ decisions: state.decisions }),
        });
        const res = await resp.json();
        if (!resp.ok) throw new Error(res.error || "Save failed");
        bar.innerHTML =
          "Saved " + escHtml(res.saved_tracks) + " reviewed tracks to " +
          escHtml((res.updated_files || ["scouting_data.json"]).join(", ")) + " · " +
          "Roster: " + escHtml((res.roster_detected || []).length) + " players · " +
          '<a href="/audit" target="_blank" rel="noopener">Open Audit Summary</a>';
        await loadData();
      } catch (err) {
        bar.textContent = "Error: " + err.message;
      }
    });

    loadData();
  </script>
</body>
</html>
"""


def make_review_handler(out_dir: Path, roster_path: Path | None = None):
    """Create a request handler bound to `out_dir` (and optional `roster_path`)."""
    base_dir = out_dir.resolve()
    crops_root = (base_dir / "ocr_crops").resolve()

    class _ReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return  # Keep terminal output concise.

        def _send_bytes(self, status: int, content_type: str, payload: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(payload)

        def _send_json(self, status: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", raw)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path in ("/", "/index.html"):
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    REVIEW_APP_HTML.encode("utf-8"),
                )
                return

            if path == "/api/data":
                try:
                    self._send_json(HTTPStatus.OK, build_ui_payload(base_dir))
                except Exception as exc:
                    self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                return

            if path == "/audit":
                audit_path = base_dir / AUDIT_SUMMARY_FILENAME
                if not audit_path.is_file():
                    scouting_path = resolve_primary_scouting_path(base_dir)
                    data = json.loads(scouting_path.read_text(encoding="utf-8"))
                    _atomic_write_text(audit_path, render_audit_summary_html(data))
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    audit_path.read_bytes(),
                )
                return

            if path.startswith("/crops/"):
                rel = unquote(path[len("/crops/"):]).lstrip("/")
                target = (crops_root / rel).resolve()
                if (
                    not crops_root.is_dir()
                    or not target.is_relative_to(crops_root)
                    or not target.is_file()
                    or target.suffix.lower() != ".png"
                ):
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "Crop not found"})
                    return
                self._send_bytes(HTTPStatus.OK, "image/png", target.read_bytes())
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path != "/api/save":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                if length < 0 or length > MAX_POST_BYTES:
                    self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Payload too large"})
                    return
                body = self.rfile.read(length)
                payload = json.loads(body.decode("utf-8"))
                decisions = payload.get("decisions") if isinstance(payload, dict) else None
                if not isinstance(decisions, dict):
                    raise ValueError("Se esperaba objeto JSON {'decisions': {...}}.")
                result = save_reviewed_scouting(base_dir, decisions, roster_path=roster_path)
                self._send_json(HTTPStatus.OK, result)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})

    return _ReviewHandler


def serve_review_ui(
    out_dir: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    roster_path: str | Path | None = None,
    open_browser: bool = True,
) -> None:
    """Start the local HTTP review server and block until Ctrl-C."""
    base = Path(out_dir)
    resolve_primary_scouting_path(base)

    handler_cls = make_review_handler(
        base, roster_path=(Path(roster_path) if roster_path else None)
    )
    server = ThreadingHTTPServer((host, int(port)), handler_cls)
    actual_port = server.server_address[1]
    url = f"http://{host}:{actual_port}/"
    print(f"[ocr_review_ui] Sirviendo {base} en {url} (Ctrl-C para salir)")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[ocr_review_ui] Detenido.")
    finally:
        server.server_close()


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="CLARA 30-second interactive human-review UI for jersey OCR.",
    )
    p.add_argument(
        "out_dir",
        help="Directorio de salida de CLARA que contiene scouting_data.json y ocr_crops/.",
    )
    p.add_argument("--host", default="127.0.0.1", help="Host local (default: 127.0.0.1).")
    p.add_argument("--port", type=int, default=8765, help="Puerto HTTP local (default: 8765).")
    p.add_argument(
        "--roster",
        default=None,
        help="roster.json opcional para mapear números editados a nombres.",
    )
    p.add_argument(
        "--no-browser",
        action="store_true",
        help="No abrir el navegador automáticamente.",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = _build_argparser().parse_args(argv)
    serve_review_ui(
        args.out_dir,
        host=args.host,
        port=args.port,
        roster_path=args.roster,
        open_browser=not args.no_browser,
    )


if __name__ == "__main__":
    main()
