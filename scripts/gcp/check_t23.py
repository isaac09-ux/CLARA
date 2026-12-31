"""Verifica el cruce de los dorsales 11 y 23 leyendo dos JSON del clip de 60 a 90 s."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from fragment_review import readings  # noqa: E402
from identity_switch import _candidate, _corroborate_return  # noqa: E402
from player_registry import MAX_GAP_S, _motion_rejection, _scope, _unit, rebuild  # noqa: E402


# Historical manual review of frames 4152, 4157, 4184 and 4196. Evaluation
# only. Never pass these labels, times, coordinates or track IDs to the detector.
CLIP = "55b2058c9b28fc18302c230249b320e47a22c6f5f5fc294a1c7149434f4eefa8"
BEFORE = {552: (3.54, 10.59), 557: (3.50, 10.47)}
AFTER = {584: (2.12, 8.90), 596: (3.73, 10.94)}


def _locate(groups, reference):
    matches = []
    for tid, samples in groups.items():
        points = {s["frame"]: (s.get("court_x"), s.get("court_y")) for s in samples
                  if s["frame"] in reference}
        if all(f in points and None not in points[f] and math.dist(points[f], xy) <= .2
               for f, xy in reference.items()):
            matches.append(tid)
    if len(matches) != 1:
        raise ValueError("Falta una correspondencia espacial única con la revisión anterior")
    return matches[0]


def _replay(row, samples, event, fps, stride):
    """Re-evaluate only the saved ambiguous gap, without inventing pixels or peers."""
    track = [dict(s, _fragment=s["fragment"]) for s in samples]
    tid, ident = row["id"], row["identity"]
    candidate = _candidate(track, ident)
    if (not candidate or candidate["cut"] is not None or "review_gap" not in event
            or any(candidate[k] != event[k] for k in ("start", "end"))):
        return None
    hint = event["review_gap"]
    if "possible_source" in hint:
        return None  # A competing source requires the original multi-track geometry.
    candidate["review_gap"] = dict(hint)
    _corroborate_return(tid, candidate, {tid: track}, {tid: ident}, fps, stride)
    return candidate["cut"]


def _distances(t, u, rows, groups):
    """Nearest observed endpoints for inspection only. No tracking decisions."""
    left, right = groups[t], groups[u]
    i = j = 0
    best = None
    while i < len(left) and j < len(right):
        a, b = left[i], right[j]
        diff = a["frame"] - b["frame"]
        if best is None or abs(diff) < best[0]:
            best = abs(diff), a, b
        if diff < 0:
            i += 1
        else:
            j += 1
    delta, a, b = best
    xy = [(s.get("court_x"), s.get("court_y")) for s in (a, b)]
    meters = None
    if all(v is not None and math.isfinite(v) for pt in xy for v in pt):
        meters = round(math.dist(*xy), 3)
    x, y = (_unit(rows[k].get("appearance_embedding")) for k in (t, u))
    cos = None
    if x and len(x) == len(y):
        cos = round(math.fsum(a*b for a, b in zip(x, y)), 5)
    return dict(id=u, cuadros=[a["frame"], b["frame"]], delta=delta, metros=meters, coseno=cos)


def _boundaries(unknown, known, fps, stride):
    """Inspect both sides independently, including the side that vetoed a gap."""
    def edge(left, right):
        result = {}
        result["rechazo"] = _motion_rejection(left, right, stride, fps, result)
        return result

    if unknown[-1]["frame"] < known[0]["frame"]:
        return {"directo": edge(unknown, known)}
    if known[-1]["frame"] < unknown[0]["frame"]:
        return {"directo": edge(known, unknown)}
    # No observed frame is shared here. Interleaved trajectories may span
    # several holes, in which case no single pair of boundaries is sufficient.
    i = next((k for k, s in enumerate(known) if s["frame"] >= unknown[0]["frame"]), len(known))
    if not 0 < i < len(known) or known[i]["frame"] <= unknown[-1]["frame"]:
        return {"rechazo": "sin_hueco_unico_en_confirmado"}
    return {"entrada": edge(known[:i], unknown), "salida": edge(unknown, known[i:])}


def _audit_links(rows, groups, trace, fps, stride=1):
    """Classify every provisional/confirmed pair, without emitting nearest matches."""
    known = [t for t, r in rows.items() if r["player_status"] == "confirmed"]
    audit = []
    by_player = {}
    for u in known:
        by_player.setdefault(rows[u]["player_id"], []).append(u)
    frames = {t: {s["frame"] for s in ss} for t, ss in groups.items()}
    scopes = {t: _scope(r, r.get("identity") or {}) for t, r in rows.items()}
    for t, row in rows.items():
        if row["player_status"] != "provisional":
            continue
        why, overlap = Counter(), Counter()
        inspect = []
        for u in known:
            a, b = sorted((t, u), key=lambda i: groups[i][0]["frame"])
            delta = groups[b][0]["frame"] - groups[a][-1]["frame"]
            if delta <= 0:
                reason = trace.get((a, b), "intervalos_solapados")
                overlap["con_cuadros_comunes" if frames[t] & frames[u] else "sin_cuadros_comunes"] += 1
            elif delta > MAX_GAP_S*fps:
                reason = "hueco_largo"
            else:
                reason = trace[a, b]
            # Independent, offline-only inspection. Never publish a match.
            members = by_player[rows[u]["player_id"]]
            if (not row.get("side") or not scopes[t]
                    or any(scopes[m] != scopes[t] or frames[m] & frames[t]
                           or any(rows[m].get(k) != row.get(k) for k in ("side", "team"))
                           for m in members)):
                why[reason] += 1
                continue
            limits = _boundaries(groups[t], groups[u], fps, stride)
            if reason == "intervalos_solapados":
                reason = (limits.get("rechazo") or limits.get("entrada", {}).get("rechazo")
                          or limits.get("salida", {}).get("rechazo") or reason)
            why[reason] += 1
            inspect.append(dict(_distances(t, u, rows, groups), filtro=reason, movimiento=limits))
        inspect.sort(key=lambda item: (item["delta"], item["id"]))
        audit.append(dict(id=t, lado=row.get("side"), observaciones=len(groups[t]), pares=dict(why),
                          solapes=dict(overlap), sin_simultaneidad=inspect))
    return sorted(audit, key=lambda r: (-r["observaciones"], r["id"]))


def _piece_ok(row, status, expected, anchor, frames):
    """Old cuts abstain. A new independent OCR pass must stand on its own."""
    ident = row.get("identity") or {}
    if row.get("side") != "B":
        return False
    if ident.get("number") is None:
        return status in ("review", "unresolved") and anchor == expected
    return (status == row.get("player_status") == "confirmed" and ident.get("number") == expected
            and ident.get("re_resolved_after_switch") is True and row.get("player_id") is not None
            and not ident.get("continuity_pending") and anchor in (None, expected)
            and len({f for f, n in readings(ident.get("per_image") or ())
                     if n == expected and f in frames}) >= 2)


def _check_cut(data, rows, groups, saved, saved_ids):
    a, b = _locate(groups, BEFORE), _locate(groups, AFTER)
    events = data["tracking_continuity"]["identity_switches"]
    event = events.get(str(a), {})
    last, first = max(BEFORE), min(AFTER)
    gap = any(last < s["frame"] < first for t in {a, b} for s in groups[t])
    replay = None
    if a == b and not gap and event.get("cut") is None:
        replay = _replay(rows[a], groups[a], event, data["fps"], data["stride"])
    votes = {t: dict(readings((rows[t].get("identity") or {}).get("per_image") or [])) for t in {a, b}}
    observed = [votes[a].get(min(BEFORE)), votes[b].get(max(AFTER))]
    boundary = (a != b and not gap and groups[a][-1]["frame"] == last
                and groups[b][0]["frame"] == first and event.get("cut") == first
                and set(event.get("segments", [])) == {a, b})
    separate = not saved_ids[a] or saved_ids[a] != saved_ids[b]
    verified = all(_piece_ok(rows[t], original_status, number, anchor, {s["frame"] for s in groups[t]})
                   for t, number, anchor, original_status in (
                       (a, 11, observed[0], saved[a]), (b, 23, observed[1], saved[b])))
    return dict(tramos=[a, b], lecturas_en_anclas=observed, corte_guardado=event.get("cut"),
                corte_recalculado_sobre_hueco=replay, corte_verificado=boundary,
                referencia_coincide=boundary and separate and verified)


def check(report, payload, *, links_only=False):
    if (report.get("mode") != "etapa3_ids" or report.get("clip_sha256") != CLIP
            or report.get("intervalo_s") != [60, 90] or report.get("error")
            or hashlib.sha256(payload).hexdigest() != report.get("scouting_sha256")):
        raise ValueError("Verifica el intervalo, la huella del clip y el JSON de la misma ejecución")
    data = json.loads(payload)
    if data["fps"] != 60 or data["stride"] != 1 or data["total_frames"] != 1800:
        raise ValueError("El clip no coincide con el perfil revisado")
    rows = {t["id"]: t for t in data["tracks"]}
    groups = {g["id"]: g["samples"] for g in data["track_samples"]}
    saved = {tid: row["player_status"] for tid, row in rows.items()}
    saved_ids = {tid: row.get("player_id") for tid, row in rows.items()}
    # Evaluate suggestions only with stored descriptors. Never rewrite the report.
    trace = {}
    suggestions = rebuild(data, visual_trace=trace)["appearance_suggestions"]
    review = []
    for tid, row in rows.items():
        if row["player_status"] != "review":
            continue
        identity = row.get("identity") or {}
        numbers = readings(identity.get("per_image") or ())
        review.append(dict(id=tid, lado=row.get("side"), observaciones=len(groups[tid]),
                           lecturas=dict(Counter(n for _, n in numbers)),
                           motivo=identity.get("review_reason") or "pendiente"))
    details = _audit_links(rows, groups, trace, data["fps"], data["stride"])
    totals, overlaps = Counter(), Counter()
    for item in details:
        totals.update(item["pares"])
        overlaps.update(item["solapes"])
    result = dict(propuestas_con_vectores_guardados=suggestions,
                  total_pares=sum(totals.values()), motivos=dict(totals), solapes=dict(overlaps),
                  provisionales=details,
                  revision=sorted(review, key=lambda r: (-r["observaciones"], r["id"])))
    if not links_only:
        result.update(_check_cut(data, rows, groups, saved, saved_ids))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--carpeta", type=Path)
    group.add_argument("--run", help="Nombre de la VM de etapa 3. Por omisión se toma la última.")
    p.add_argument("--solo-asociaciones", action="store_true",
                   help="Explica los pares sin exigir las coordenadas históricas de T23.")
    options = p.parse_args()
    try:
        if options.carpeta:
            def read(name):
                return (options.carpeta / name).read_bytes()
        else:
            run = options.run or (Path.home() / ".clara_etapa3.ultima").read_text().strip()
            if not re.fullmatch(r"clara-ids-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}", run):
                raise ValueError("Nombre de ejecución inválido")
            bucket = os.getenv("BUCKET")
            if not bucket:
                project = os.getenv("PROJECT_ID") or subprocess.check_output(
                    ["gcloud", "config", "get-value", "project"], text=True).strip()
                bucket = "clara-scouting-" + project

            def read(name):
                return subprocess.check_output(["gcloud", "storage", "cat", f"gs://{bucket}/benchmarks/{run}/{name}"])

        result = check(json.loads(read("benchmark.json")), read("con_ocr/scouting_data.json"),
                       links_only=options.solo_asociaciones)
    except (OSError, KeyError, ValueError, TypeError, subprocess.CalledProcessError) as exc:
        p.error(str(exc))
    print(json.dumps(result, ensure_ascii=False))
    return 0 if options.solo_asociaciones or result["referencia_coincide"] else 1


if __name__ == "__main__":
    sys.exit(main())
