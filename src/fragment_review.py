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


def partition(tracks, identities, meta, origins, fps, stride, width, net, confirmed):
    """Split before identity stitch. All measured samples survive exactly once."""
    new, ids, metadata, source = {}, {}, {}, {}
    next_id = max([0, *tracks, *origins, *origins.values()]) + 1
    for tid in sorted(tracks):
        ident = identities.get(tid) or {}
        ss = sorted(tracks[tid], key=lambda s: s["frame"])
        pieces = _pieces(ss, ident, fps, stride, width)
        primary = max(range(len(pieces)), key=lambda k: (pieces[k][1] is None, len(pieces[k][0])))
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
                info.update(side=side, identity_scope="side:" + side)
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
                               mixed_identities=bool(ident.get("mixed_identities") or reason == "switch"),
                               needs_review=True, auto_merge_eligible=False,
                               review_reason=reason or "weak", review_status="pending")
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


def write_review(out, metrics, images):
    src = out / "scouting_data.json"
    review = metrics["human_review"]
    payload = dict(version=VERSION, digest=hashlib.sha256(src.read_bytes()).hexdigest(),
                   video=metrics["video"], fps=metrics["fps"], total=metrics["total_frames"],
                   cases=review["cases"], images=images)
    template = Path(__file__).with_name("revision.html").read_text(encoding="utf-8")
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


def adjudicate(raw, decisions):
    """Each decision is bound to the exact bytes downloaded from this run."""
    data = json.loads(raw)
    review = data["human_review"]
    digest = hashlib.sha256(raw).hexdigest()
    if (decisions.get("version") != VERSION or review.get("version") != VERSION
            or decisions.get("digest") != digest or review.get("applied_at")):
        raise ValueError("La revisión no corresponde a este archivo original.")
    cases = {c["id"]: c for c in review["cases"]}
    rows = {t["id"]: t for t in data["tracks"]}
    changed, excluded = {}, set()
    if not isinstance(decisions.get("changes"), list) or not decisions["changes"]:
        raise ValueError("Faltan decisiones.")
    for decision in decisions["changes"]:
        tid, action = decision["id"], decision["action"]
        if type(tid) is not int or tid not in cases or tid in changed:
            raise ValueError("Tramo ajeno o repetido.")
        ident = rows[tid]["identity"] or {}
        number = decision.get("number")
        if action == "confirm":
            if type(number) is not int or not 1 <= number <= 99:
                raise ValueError("Dorsal fuera de 1–99.")
            if cases[tid]["reason"] == "mixed":
                raise ValueError(f"T{tid} sigue mezclado, no se puede asignar un dorsal global.")
        elif action not in ("unknown", "exclude") or number is not None:
            raise ValueError("Decisión inválida.")
        if action == "exclude":
            excluded.add(tid)
        changed[tid] = dict(id=tid, action=action, number=number, original=ident)
        # Keep the prediction intact in the audit history. A manual decision
        # is not a new observation, a perfect OCR score or a new merge permit.
        rows[tid]["identity"] = dict(
            number=number, name=f"#{number}" if number else None, source="human",
            review_status="verified" if number else "unknown", needs_review=False,
            weight=0., confidence=0., votes=0, confirmed_frames=0, auto_merge_eligible=False,
            identity_scope=ident.get("identity_scope"), scope_stable=ident.get("scope_stable"),
            mixed_identities=bool(not number and ident.get("mixed_identities")),
            per_image=ident.get("per_image", []))
    occupied = defaultdict(dict)
    for group in data["track_samples"]:
        tid = group["id"]
        ident = rows[tid].get("identity") or {}
        if ident.get("number") is None or tid in excluded:
            continue
        scope = ident.get("identity_scope") if ident.get("scope_stable") else None
        if not scope:
            scope = rows[tid].get("side") or "unknown"
        used = occupied[scope, ident["number"]]
        for sample in group["samples"]:
            frame = sample["frame"]
            other = used.setdefault(frame, tid)
            if other != tid and (other in changed or tid in changed):
                raise ValueError(f"El dorsal #{ident['number']} coincide en T{tid} y T{other}, "
                                 f"frame {frame}. Corrige el conflicto antes de guardar.")
    data["tracks"] = [r for r in data["tracks"] if r["id"] not in excluded]
    data["track_samples"] = [s for s in data["track_samples"] if s["id"] not in excluded]
    for tid in excluded:
        data.get("pose_stats", {}).pop(str(tid), None)
    data["filtered_tracks"] = len(data["tracks"])
    data["roster_detected"] = _roster(data["tracks"])
    data["ocr_stitch_candidates"] = [
        item for item in data.get("ocr_stitch_candidates", [])
        if not changed.keys() & set(item["track_ids"])]
    review.update(applied_at=datetime.now(timezone.utc).isoformat(), original_sha256=digest,
                  changes=list(changed.values()), excluded_ids=sorted(excluded),
                  pending_ids=sorted(i for i, c in cases.items() if c["pending"] and i not in changed),
                  aggregates_source="original_run")
    return data


def save_reviewed(folder, path):
    raw = (folder / "scouting_data.json").read_bytes()
    result = adjudicate(raw, json.loads(path.read_bytes()))
    target = folder / "scouting_data.reviewed.json"
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    # Publish atomically, including on a concurrent second invocation.
    import tempfile
    tmp = tempfile.NamedTemporaryFile(dir=folder, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(payload.encode("utf-8"))
        os.link(tmp_path, target)
    finally:
        tmp_path.unlink()
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aplicar una revisión de CLARA en una copia.")
    parser.add_argument("folder", type=Path, help="Directorio con scouting_data.json")
    parser.add_argument("decisions", type=Path, help="decisiones.json descargado de revision.html")
    args = parser.parse_args()
    try:
        print(save_reviewed(args.folder, args.decisions))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))
