"""CLARA. Local evidence, offline review and non-destructive adjudication.

The CLI only needs the Python standard library. The inference process supplies
the existing OCR eligibility check and optional in-memory video frames.
"""
import argparse
import base64
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from statistics import median

VERSION = 1


def readings(entries):
    """A pair of variants of the same crop cannot confirm two observations."""
    pairs = set()
    for e in entries:
        value = str(e.get("reading"))
        if (e.get("legible") is True and value.isascii() and value.isdigit()
                and 1 <= int(value) <= 99 and e.get("frame") is not None):
            pairs.add((int(e["frame"]), int(value)))
    return sorted(pairs)


def _mixed_boundary(samples, evidence, fps, stride):
    runs = [(num, list(items)) for num, items in groupby(evidence, key=lambda v: v[1])]
    if len(runs) != 2 or min(len(items) for _, items in runs) < 2:
        return None
    left, right = runs[0][1][-1][0], runs[1][1][0][0]
    options = []
    for a, b in zip(samples, samples[1:]):
        if left <= a["frame"] < b["frame"] <= right:
            missing = b["frame"] - a["frame"] - stride
            boundary = a["_fragment"] != b["_fragment"]
            if boundary or missing >= max(1, round(.08 * fps)):
                options.append((boundary, missing, b["frame"]))
    if not options:
        return None
    options.sort(reverse=True)
    if len(options) > 1 and options[0][:2] == options[1][:2]:
        return None
    return options[0][2]


def _sideline(samples, fps, stride, width):
    """A static position outside the sideline merits review, never deletion."""
    if not width or len(samples) < max(3, round(.6 * fps / stride)):
        return False
    xy = [(s["court_x"], s["court_y"]) for s in samples]
    x, y = median(p[0] for p in xy), median(p[1] for p in xy)
    return ((x < 0 or x > width)
            and sum(abs(a - x) < .2 and abs(b - y) < .2 for a, b in xy) >= .8 * len(xy))


def _pieces(ss, ident, fps, stride, width):
    evidence = readings(ident.get("per_image") or [])
    mixed = ident.get("mixed_identities")
    boundary = _mixed_boundary(ss, evidence, fps, stride)
    mixed = mixed or boundary is not None
    limit = max(2, round(2 * fps / stride))
    exact = {f for f, n in evidence if n == ident.get("number")}
    spans = []
    for _, group in groupby(ss, key=lambda s: (s["_fragment"],
                                              boundary is not None and s["frame"] >= boundary)):
        block = list(group)
        start = 0
        # Split a stationary line judge from a player inheriting the raw ID.
        if width:
            for j in range(1, len(block)):
                a, b = block[j - 1], block[j]
                if (b["frame"] - a["frame"] >= stride + round(.08 * fps)
                        and abs(b["court_x"] - a["court_x"]) > 1.
                        and _sideline(block[start:j], fps, stride, width)):
                    spans.append((block[start:j], "sideline"))
                    start = j
        part = block[start:]
        local = any(s["frame"] in exact for s in part)
        if mixed:
            reason = "switch" if boundary is not None else "mixed"
        elif not local and _sideline(part, fps, stride, width):
            reason = "sideline"
        elif not local and len(part) < limit:
            reason = "unsupported"
        elif not local:
            reason = "unread"
        else:
            reason = None
        # Never bridge an uncertain piece when combining adjacent good pieces.
        if spans and reason is None and spans[-1][1] is None:
            spans[-1][0].extend(part)
        else:
            spans.append((part, reason))
    return spans


def partition(tracks, identities, meta, origins, fps, stride, width, net, confirmed,
              *, switches=None, switches_only=False):
    """Split before identity stitch. All measured samples survive exactly once."""
    new, ids, metadata, source = {}, {}, {}, {}
    next_id = max([0, *tracks, *origins, *origins.values()]) + 1
    for tid in sorted(tracks):
        ident = identities.get(tid) or {}
        ss = sorted(tracks[tid], key=lambda s: s["frame"])
        event = (switches or {}).get(tid)
        if event:
            raw_cuts = event.get("cuts")
            if isinstance(raw_cuts, list) and raw_cuts:
                cuts = sorted({int(c) for c in raw_cuts if c is not None})
            elif event.get("cut") is not None:
                cuts = [int(event["cut"])]
            else:
                cuts = []
            if not cuts:
                pieces = [(ss, "mixed")]
            else:
                bounds = [None, *cuts, None]
                pieces = []
                for lo_c, hi_c in zip(bounds, bounds[1:]):
                    part = [
                        s for s in ss
                        if (lo_c is None or s["frame"] >= lo_c)
                        and (hi_c is None or s["frame"] < hi_c)
                    ]
                    pieces.append((part, "switch"))
                if not all(part for part, _ in pieces):
                    raise ValueError("Corte fuera de las muestras observadas")
        elif switches_only:
            new[tid], metadata[tid], source[tid] = ss, meta[tid], tid
            if tid in identities:
                ids[tid] = identities[tid]
            continue
        else:
            pieces = _pieces(ss, ident, fps, stride, width)
        primary = 0 if event else max(range(len(pieces)), key=lambda k: (
            pieces[k][1] is None, len(pieces[k][0])))
        for k, (part, reason) in enumerate(pieces):
            id_ = tid if k == primary else next_id
            if k != primary:
                next_id += 1
            frames = {s["frame"] for s in part}
            info = dict(meta[tid], frames=frames)
            if net is not None:
                side = "A" if median(s["court_y"] for s in part) <= net else "B"
                if info.get("side") != side:
                    reason = "side_change"
                prev_scope = str(info.get("identity_scope") or "")
                epoch_suffix = ""
                if ":epoch:" in prev_scope:
                    epoch_suffix = ":epoch:" + prev_scope.split(":epoch:", 1)[1]
                elif info.get("orientation_epoch") is not None:
                    epoch_suffix = f":epoch:{info['orientation_epoch']}"
                info.update(side=side, identity_scope=f"side:{side}{epoch_suffix}")
            entries = []
            for i, entry in enumerate(ident.get("per_image") or []):
                if entry.get("frame") in frames:
                    item = dict(entry)
                    item.setdefault("source_track_id", tid)
                    item.setdefault("source_idx", item.get("idx", i))
                    item["idx"] = len(entries)
                    entries.append(item)
            local = readings(entries)
            values = sorted({n for _, n in local})
            if reason == "mixed" and len(values) <= 1:
                reason = "inherited"
            num = ident.get("number")
            votes = sum(n == num for _, n in local)
            current = dict(ident, per_image=entries, confirmed_frames=votes,
                           identity_scope=info.get("identity_scope"),
                           scope_stable=bool(info.get("scope_stable")),
                           review_source_id=tid)
            if len(pieces) > 1:
                current.update(votes=votes, total_crops=len(entries), distinct_numbers=values,
                               weight=round(float(ident.get("weight") or 0) * votes /
                                            max(1, sum(n == num for _, n in
                                                       readings(ident.get("per_image") or []))), 4))
            if any(n != num and not (n < 10 and str(n) in str(num)) for n in values):
                reason = reason or "conflict"
            if reason or votes < 2 or confirmed(ident) is None or confirmed(current) is None:
                proposal = values[0] if len(values) == 1 else num
                current.update(proposed_number=proposal, number=None, name=None,
                               parent_mixed=bool(ident.get("mixed_identities")),
                               mixed_identities=bool(len(values) > 1 and (
                                   ident.get("mixed_identities") or reason in ("mixed", "switch"))),
                               needs_review=True, auto_merge_eligible=False,
                               review_reason=reason or "weak", review_status="pending")
            if event:
                # A localization does not validate either dorsal. Never reuse
                # the parent's confidence, appearance, or global proposal.
                info.update(team=None, team_sep=0.)
                if net is None and not info.get("side"):
                    info.update(identity_scope=None, scope_stable=False)
                current.update(continuity_pending=True, confidence=0., weight=0., votes=0,
                               confirmed_frames=0, second_choice=None, distinct_numbers=values,
                               identity_scope=info.get("identity_scope"),
                               scope_stable=bool(info.get("scope_stable")),
                               proposed_number=values[0] if len(values) == 1 else None)
            new[id_], ids[id_], metadata[id_], source[id_] = part, current, info, tid
    return new, ids, metadata, source


def review_cases(rows, tracks):
    """Pending and single-fragment confirmed tracks can be inspected separately."""
    cases = []
    for row in rows:
        tid, ident = row["id"], row.get("identity") or {}
        ss = tracks[tid]
        pending = ident.get("review_status") == "pending"
        if not pending and len({s["_fragment"] for s in ss}) > 1:
            continue
        cases.append(dict(id=tid, side=row.get("side"), start=ss[0]["frame"],
                          end=ss[-1]["frame"], n=len(ss), pending=pending,
                          number=ident.get("number") or ident.get("proposed_number"),
                          reason=ident.get("review_reason", "control"),
                          reads=readings(ident.get("per_image") or [])))
    urgent = {"sideline", "mixed", "switch", "conflict", "side_change"}
    return sorted(cases, key=lambda c: (not c["pending"], c["reason"] not in urgent,
                                       c["start"], c["id"]))


def _gap(frames, reads, stride):
    """Offer an inspection point only. A gap alone does not establish a switch."""
    gaps = []
    for (a, n), (b, m) in zip(reads, reads[1:]):
        if n != m:
            gaps.extend((y - x, x, y) for x, y in zip(frames, frames[1:])
                        if a <= x < y <= b and y - x > stride)
    gaps.sort(reverse=True)
    if gaps and (len(gaps) == 1 or gaps[0][0] > gaps[1][0]):
        return gaps[0][1:]
    return None


class Previews:
    """Collect small JPEGs in the existing decode pass, with a fixed memory cap."""
    def __init__(self, cases, tracks):
        self.at = defaultdict(list)
        self.images = defaultdict(dict)
        for case in cases[:150]:
            tid = case["id"]
            ss = tracks[tid]
            reads = [f for f, n in case["reads"]]
            picks = {reads[0], reads[-1]} if reads else set()
            if len({n for _, n in case["reads"]}) > 1:
                picks.update(_gap([s["frame"] for s in ss], case["reads"], 1) or ())
                picks.update(reads[1:3])
            for idx in (len(ss) // 2, len(ss) // 5, len(ss) * 4 // 5):
                if len(picks) < 3:
                    picks.add(ss[idx]["frame"])
            for s in ss:
                if s["frame"] in picks and s.get("bbox") is not None:
                    self.at[s["frame"]].append((tid, s["bbox"]))

    def capture(self, frame, img, cv2):
        for tid, box in self.at.get(frame, ()):
            x, y, r, b = map(int, box)
            p = max(4, int((b - y) * .12))
            crop = img[max(0, y-p):b+p, max(0, x-p):r+p]
            if not crop.size:
                continue
            scale = min(1., 320 / max(crop.shape[:2]))
            if scale < 1:
                crop = cv2.resize(crop, None, fx=scale, fy=scale)
            ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if ok:
                self.images[tid][frame] = base64.b64encode(buf).decode("ascii")

    def capture_from_video(self, video_path):
        """Captura miniaturas JPEG por lectura dispersa (útil cuando `--no-annotate` está activo)."""
        if not self.at or not video_path:
            return
        import cv2
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return
        try:
            for target_f in sorted(self.at):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(target_f))
                ok, frame = cap.read()
                if ok and frame is not None:
                    self.capture(int(target_f), frame, cv2)
        finally:
            cap.release()


def _scope(row):
    ident = row.get("identity") or {}
    if ident.get("scope_stable") and ident.get("identity_scope"):
        return ident["identity_scope"]
    return "side:" + str(row["side"]) if row.get("side") else "unknown"


def _rectangles(samples, size):
    """Percent coordinates for the local full video. Never extrapolate a lost box."""
    if not size or min(size) <= 0:
        return {}
    w, h = size
    rectangles = {}
    for sample in samples:
        if sample.get("bbox") is None:
            continue
        x, y, right, bottom = map(float, sample["bbox"])
        if right > x and bottom > y:
            rectangles[sample["frame"]] = [
                round(100 * value, 3) for value in
                (x / w, y / h, (right - x) / w, (bottom - y) / h)]
    return rectangles


def _visual_proposals_by_track(metrics):
    """Recopila propuestas visuales (C-RADIOv4 corto y ausencia larga) indexadas por track_id."""
    reg = metrics.get("player_registry") or {}
    players_by_pid = {
        p.get("player_id"): p
        for p in (reg.get("players") or ())
        if isinstance(p, dict) and p.get("player_id")
    }
    out = {}
    for prop in (reg.get("appearance_suggestions") or ()):
        tid = prop.get("provisional_track_id")
        pid = prop.get("candidate_player_id")
        num = (players_by_pid.get(pid) or {}).get("number")
        if tid is not None and num is not None:
            out[int(tid)] = dict(
                kind="appearance",
                player_id=pid,
                number=int(num),
                cosine=round(float(prop.get("cosine") or 0.0), 3),
                gap_s=None,
            )
    for prop in (reg.get("long_absence_suggestions") or ()):
        tid = prop.get("provisional_track_id")
        pid = prop.get("candidate_player_id")
        num = (players_by_pid.get(pid) or {}).get("number")
        if tid is not None and num is not None and int(tid) not in out:
            out[int(tid)] = dict(
                kind="long_absence",
                player_id=pid,
                number=int(num),
                cosine=round(float(prop.get("centered_cosine") or prop.get("raw_cosine") or 0.0), 3),
                gap_s=round(float(prop.get("gap_seconds") or 0.0), 1),
            )
    return out


def write_review(out, metrics, images, clips=None, *, tracks=None):
    src = out / "scouting_data.json"
    review = metrics["human_review"]
    samples = {g["id"]: [s["frame"] for s in g["samples"]] for g in metrics["track_samples"]}
    scopes = {t["id"]: _scope(t) for t in metrics["tracks"]}
    rows = {t["id"]: t for t in metrics["tracks"]}
    size = metrics.get("frame_size_px")
    visual_props = _visual_proposals_by_track(metrics)
    cases = []
    for c in review["cases"]:
        frames = samples[c["id"]]
        reason = c["reason"]
        if reason == "mixed" and len({n for f, n in c["reads"]}) <= 1:
            reason = "inherited"  # Support existing exports without changing their digest.
        boxes = _rectangles(tracks[c["id"]], size) if tracks is not None else {}
        row = rows[c["id"]]
        vprop = visual_props.get(int(c["id"]))
        cases.append(dict(c, reason=reason, frames=frames, scope=scopes[c["id"]], rects=boxes,
                          player_id=row.get("player_id"), player_status=row.get("player_status"),
                          visual_proposal=vprop,
                          gap=_gap(frames, c["reads"], metrics.get("stride", 1))))
    fixed = [dict(id=t["id"], scope=scopes[t["id"]], frames=samples[t["id"]],
                  number=t["identity"]["number"])
             for t in metrics["tracks"] if (t.get("identity") or {}).get("number")]
    payload = dict(version=VERSION, digest=hashlib.sha256(src.read_bytes()).hexdigest(),
                   video=metrics["video"], fps=metrics["fps"], total=metrics["total_frames"],
                   cases=cases, images=images, clips=clips or {}, fixed=fixed,
                   suggestions_by_track={str(k): v for k, v in visual_props.items()},
                   note=metrics.get("demo", ""), size=size)
    template = Path(__file__).with_name("revision.html").read_text(encoding="utf-8")
    if template.count('id="review-data">/*PAYLOAD*/</script>') != 1:
        raise ValueError("La plantilla de revisión no está vacía o está incompleta.")
    encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False).replace("<", r"\u003c")
    (out / "revision.html").write_text(template.replace("/*PAYLOAD*/", encoded), encoding="utf-8")


def _roster(tracks):
    groups = {}
    for row in tracks:
        ident = row.get("identity") or {}
        num = ident.get("number")
        if num is None or ident.get("needs_review") or ident.get("mixed_identities"):
            continue
        scope = ident.get("identity_scope") if ident.get("scope_stable") else None
        side = row.get("side")
        key = (num, scope or f"unknown_track:{row['id']}")
        slot = groups.setdefault(key, dict(number=num, name=ident.get("name") or f"#{num}",
                                            weight=0., confidence=0., tracks=0))
        slot["tracks"] += 1
        slot["weight"] += float(ident.get("weight") or 0.)
        slot["confidence"] = max(slot["confidence"], float(ident.get("confidence") or 0.))
        if scope:
            slot["scope"] = scope
        if side:
            slot["sides"] = sorted(set(slot.get("sides", [])) | {side})
        if ident.get("review_status") == "verified":
            slot["human_verified"] = True
    for slot in groups.values():
        slot["weight"] = round(slot["weight"], 3)
        slot["confidence"] = round(slot["confidence"], 3)
    return [groups[k] for k in sorted(groups)]


def _parts(decision, frames, case):
    """Validate a complete partition by observed samples, including across gaps."""
    split = decision.get("action") == "split"
    parts = decision.get("parts") if split else [decision]
    if (not frames or frames != sorted(set(frames)) or not isinstance(parts, list)
            or (split and (not 2 <= len(parts) <= len(frames) or decision.get("number") is not None))
            or (not split and "parts" in decision)):
        raise ValueError("División inválida.")
    index = {f: i for i, f in enumerate(frames)}
    offset = 0
    for part in parts:
        if not isinstance(part, dict):
            raise ValueError("Parte inválida.")
        start = part.get("start") if split else frames[0]
        end = part.get("end") if split else frames[-1]
        if (type(start) is not int or type(end) is not int or index.get(start) != offset
                or end not in index or end < start):
            raise ValueError("El corte debe cubrir cada muestra una sola vez y en orden.")
        number, action = part.get("number"), part.get("action")
        override = part.get("override", False)
        if type(override) is not bool:
            raise ValueError("Validación de identidad inválida.")
        if action == "confirm":
            if type(number) is not int or not 1 <= number <= 99:
                raise ValueError("Dorsal fuera de 1–99.")
            if len({n for f, n in case["reads"] if start <= f <= end}) > 1 and not override:
                raise ValueError("Hay lecturas distintas. Verifica la continuidad o divide el tramo.")
        elif action not in ("unknown", "exclude") or number is not None or override:
            raise ValueError("Decisión inválida.")
        nxt = index[end] + 1
        yield offset, nxt, dict(start=start, end=end, action=action, number=number,
                                override=override)
        offset = nxt
    if offset != len(frames):
        raise ValueError("Faltan muestras al final de la división.")


def _clip_row(row, samples, fps, stride):
    """Only transfer evidence belonging to this slice. Drop whole-track estimates."""
    first, last = samples[0]["frame"], samples[-1]["frame"]
    spans = [[r, max(a, first), min(b, last)] for r, a, b in row.get("raw_spans", [])
             if a <= last and b >= first]
    segments = []
    for sample in samples:
        f = sample["frame"]
        if not segments or f - segments[-1][1] > stride:
            segments.append([f, f])
        else:
            segments[-1][1] = f
    obs_s = sum(b - a for a, b in segments) / fps if fps else 0.0
    row.update(samples=len(samples), raw_spans=spans, segments=segments,
               seconds_tracked=round(obs_s, 1),
               overall_span_s=round((last-first) / fps, 1))
    # Recalcular métricas espaciales del tramo desde sus muestras (sin heredar del padre).
    pts = [(float(s["court_x"]), float(s["court_y"]), int(s["frame"]))
           for s in samples
           if s.get("court_x") is not None and s.get("court_y") is not None]
    if pts:
        dist_m = 0.0
        for (x1, y1, f1), (x2, y2, f2) in zip(pts, pts[1:]):
            if f2 - f1 <= stride:
                dist_m += ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        if "distance_m" in row:
            row["distance_m"] = round(dist_m, 1)
        if "avg_speed_m_per_s" in row:
            row["avg_speed_m_per_s"] = round(dist_m / obs_s, 2) if obs_s > 0 else None
        if "avg_court_pos_m" in row:
            row["avg_court_pos_m"] = [
                round(sum(p[0] for p in pts) / len(pts), 2),
                round(sum(p[1] for p in pts) / len(pts), 2),
            ]
    else:
        for key in ("distance_m", "avg_speed_m_per_s", "avg_court_pos_m"):
            if key in row:
                row[key] = None
    for key in ("reliability", "dominant_zone", "zone_profile_pct",
                "avg_img_pos_px", "pose_stats", "appearance_embedding"):
        if key in row:
            row[key] = None


def adjudicate(raw, decisions):
    """Each decision is bound to the exact bytes downloaded from this run."""
    data = json.loads(raw)
    review = data["human_review"]
    digest = hashlib.sha256(raw).hexdigest()
    if (not isinstance(decisions, dict) or type(decisions.get("version")) is not int
            or decisions.get("version") != VERSION or review.get("version") != VERSION
            or decisions.get("digest") != digest or review.get("applied_at")):
        raise ValueError("La revisión no corresponde a este archivo original.")
    cases = {c["id"]: c for c in review["cases"]}
    rows = {t["id"]: t for t in data["tracks"]}
    groups = {g["id"]: g for g in data["track_samples"]}
    reserved = set(rows) | {r for t in rows.values() for r, _, _ in t.get("raw_spans", [])}
    reserved.update(i for t in rows.values() for i in t.get("source_track_ids", []))
    reserved.update(int(i) for i in review.get("sources", {}))
    reserved.update(int(i) for i in data.get("identity_merge_aliases", {}))
    next_id = max(reserved, default=0) + 1
    changed, excluded, touched = {}, set(), set()
    if not isinstance(decisions.get("changes"), list) or not decisions["changes"]:
        raise ValueError("Faltan decisiones.")
    counts = dict(verified=0, unknown=0, excluded=0)
    for decision in decisions["changes"]:
        if not isinstance(decision, dict):
            raise ValueError("Decisión inválida.")
        tid, action = decision.get("id"), decision.get("action")
        if type(tid) is not int or tid not in cases or tid in changed:
            raise ValueError("Tramo ajeno o repetido.")
        parent = rows[tid]
        original = parent.get("identity") or {}
        samples = groups[tid]["samples"]
        parts = list(_parts(decision, [s["frame"] for s in samples], cases[tid]))
        audit = dict(id=tid, action=action, number=decision.get("number"), original=original,
                     parts=[])
        changed[tid] = audit
        if action == "split":
            data.get("pose_stats", {}).pop(str(tid), None)
        for k, (a, b, part) in enumerate(parts):
            current = tid if k == 0 else next_id
            if k:
                next_id += 1
            touched.add(current)
            subset = samples[a:b]
            number = part["number"]
            audit["parts"].append(dict(part, id=current, samples=len(subset)))
            if part["action"] == "exclude":
                excluded.add(current)
                counts["excluded"] += len(subset)
                rows.pop(current, None)
                groups.pop(current, None)
                data.get("pose_stats", {}).pop(str(current), None)
                continue
            status = "verified" if number else "unknown"
            counts[status] += len(subset)
            frames = {s["frame"] for s in subset}
            entries = []
            for i, item in enumerate(original.get("per_image") or []):
                if item.get("frame") in frames:
                    entry = dict(item)
                    entry.setdefault("source_idx", entry.get("idx", i))
                    entry.setdefault("source_track_id", tid)
                    entry["idx"] = len(entries)
                    entries.append(entry)
            ident = dict(number=number, name=f"#{number}" if number else None, source="human",
                         review_status=status, needs_review=False, weight=0., confidence=0.,
                         votes=0, confirmed_frames=0, auto_merge_eligible=False,
                         identity_scope=original.get("identity_scope"),
                         scope_stable=original.get("scope_stable"),
                         mixed_identities=bool(not number and original.get("mixed_identities")),
                         per_image=entries)
            row = dict(parent, id=current, identity=ident)
            if action == "split":
                row["review_parent_id"] = tid
                _clip_row(row, subset, data["fps"], data.get("stride", 1))
            rows[current] = row
            groups[current] = dict(id=current, samples=subset)
            if k and str(tid) in review.get("sources", {}):
                review["sources"][str(current)] = review["sources"][str(tid)]
    data["tracks"] = list(rows.values())
    data["track_samples"] = list(groups.values())
    occupied = defaultdict(dict)
    for group in data["track_samples"]:
        tid = group["id"]
        ident = rows[tid].get("identity") or {}
        if ident.get("number") is None or tid in excluded:
            continue
        used = occupied[_scope(rows[tid]), ident["number"]]
        for sample in group["samples"]:
            frame = sample["frame"]
            other = used.setdefault(frame, tid)
            if other != tid and (other in touched or tid in touched):
                raise ValueError(f"El dorsal #{ident['number']} coincide en T{tid} y T{other}, "
                                 f"frame {frame}. Corrige el conflicto antes de guardar.")
    data["filtered_tracks"] = len(data["tracks"])
    data["roster_detected"] = _roster(data["tracks"])
    data["ocr_stitch_candidates"] = [
        item for item in data.get("ocr_stitch_candidates", [])
        if not changed.keys() & set(item["track_ids"])]
    review.update(applied_at=datetime.now(timezone.utc).isoformat(), original_sha256=digest,
                  changes=list(changed.values()), excluded_ids=sorted(excluded),
                  pending_ids=sorted(i for i, c in cases.items() if c["pending"] and i not in changed),
                  reviewed_samples=counts, aggregates_source="original_run")
    if "player_registry" in data:
        from player_registry import rebuild
        rebuild(data)
    return data


def save_reviewed(folder, path, *, overwrite: bool = False):
    raw = (folder / "scouting_data.json").read_bytes()
    result = adjudicate(raw, json.loads(path.read_bytes()))
    target = folder / "scouting_data.reviewed.json"
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # Publish atomically; preserve non-destructive default (`overwrite=False`), allow explicit re-save.
    import tempfile
    tmp = tempfile.NamedTemporaryFile(dir=folder, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(payload.encode("utf-8"))
        if overwrite:
            os.replace(tmp_path, target)
        else:
            os.link(tmp_path, target)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aplicar una revisión de CLARA en una copia.")
    parser.add_argument("folder", type=Path, help="Directorio con scouting_data.json")
    parser.add_argument("decisions", type=Path, help="decisiones.json descargado de revision.html")
    parser.add_argument("--overwrite", action="store_true",
                        help="Reemplaza atómicamente una revisión previa (scouting_data.reviewed.json).")
    args = parser.parse_args()
    try:
        print(save_reviewed(args.folder, args.decisions, overwrite=args.overwrite))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
