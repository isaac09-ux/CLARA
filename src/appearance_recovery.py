"""Recover missing appearance evidence after physical splits, before identity merges.

The original per-ID sampler, team clustering and raw export are untouched.
Reuse per-frame evidence where possible. Only read missing boxes from the video.
"""
from collections import Counter, defaultdict
from math import isfinite
from time import perf_counter

import numpy as np

from radio_embedder import MAX_BATCH, RADIO_DIM
from tracking_continuity import _overlap


def _plan(tracks, candidates, scene, stride):
    """Prefer an interior observation of a continuous, unoccluded fragment."""
    by_frame = defaultdict(list)
    for tid in candidates:
        for sample in tracks[tid]:
            if (sample.get("bbox") and "_dive_anchor" not in sample
                    and all(isfinite(v) for v in sample["bbox"])):
                by_frame[sample["frame"]].append((tid, sample))
    blocked = set()
    for samples in scene.values():
        for other in samples:
            if not other.get("bbox"):
                continue
            for tid, sample in by_frame.get(other["frame"], ()):
                if (sample["_fragment"] != other["_fragment"]
                        and _overlap(sample["bbox"], other["bbox"]) >= .28):
                    blocked.add((tid, sample["frame"]))
    # A single burst per missing track, never across a seam or a missing frame.
    plan = defaultdict(list)
    for tid in sorted(candidates):
        ss = tracks[tid]
        best = None
        for i in range(1, len(ss)-1):
            a, b, c = ss[i-1:i+2]
            if (a["_fragment"] != b["_fragment"] or b["_fragment"] != c["_fragment"]
                    or b["frame"]-a["frame"] != stride or c["frame"]-b["frame"] != stride):
                continue
            burst = (a, b, c)
            if any((tid, s["frame"]) in blocked or "_dive_anchor" in s
                   or not s.get("bbox") or not all(isfinite(v) for v in s["bbox"]) for s in burst):
                continue
            score = (min(s.get("conf", 0.) for s in burst), min(i, len(ss)-1-i))
            if best is None or score > best[0]:
                best = score, burst
        if best:
            for s in best[1]:
                plan[s["frame"]].append((tid, s["bbox"]))
    return plan


def _read(video, plan, fps):
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            return
        pos = 0
        for f in sorted(plan):
            if f - pos > fps:
                if not cap.set(cv2.CAP_PROP_POS_FRAMES, f):
                    return
                pos = f
            while pos < f:
                if not cap.grab():
                    return
                pos += 1
            if not abs(cap.get(cv2.CAP_PROP_POS_FRAMES) - f) < .1:
                return
            ok, frame = cap.read()
            if not ok or frame is None:
                return
            pos += 1
            for tid, box in plan[f]:
                x, y, r, b = (max(0, int(v)) for v in box)
                crop = frame[y:b, x:r]
                if min(crop.shape[:2]) >= 8:
                    yield tid, f, crop.copy()
    finally:
        cap.release()


def recover(video, tracks, scene, identities, embeddings, model, fps, stride,
            switches, sources):
    """Return the per-piece vectors and an audit trail. Never transfer a parent."""
    start = perf_counter()
    counts = Counter(sources.values())
    unresolved = {
        t for t, event in switches.items()
        if event.get("cut") is None
        or any(tr.get("cut") is None for tr in (event.get("transitions") or ()))
    }
    kept, excluded = {}, []
    for tid in sorted(tracks):
        parent = sources.get(tid, tid)
        ident = identities.get(tid) or {}
        if (parent in unresolved or ident.get("mixed_identities")
                or (ident.get("continuity_pending") and parent not in switches)):
            excluded.append(tid)
        elif tid in embeddings and parent not in switches and counts[parent] <= 1:
            kept[tid] = embeddings[tid]

    missing = tracks.keys() - kept.keys() - set(excluded)
    plan = _plan(tracks, missing, scene, stride) if missing else {}
    # A selected observation may already have its own descriptor from
    # AppearanceBuffer.flush. Only trust the exact sample, never a parent median.
    features = defaultdict(list)
    cached = {(tid, s["frame"]): s["vit_emb"] for tid in missing for s in tracks[tid]
              if s["frame"] in plan and s.get("vit_emb") is not None}
    to_read = defaultdict(list)
    for frame, items in plan.items():
        for tid, box in items:
            vec = cached.get((tid, frame))
            if (vec is not None and np.shape(vec) == (RADIO_DIM,)
                    and np.isclose(np.linalg.norm(vec), 1., atol=.003)):
                features[tid].append((frame, vec))
            else:
                to_read[frame].append((tid, box))
    reused = sum(map(len, features.values()))
    batch = []
    inference_s = 0.

    def flush():
        nonlocal inference_s
        t0 = perf_counter()
        vecs = model.embed_batch([crop for _, _, crop in batch])
        inference_s += perf_counter() - t0
        if vecs.shape != (len(batch), RADIO_DIM) or not np.isfinite(vecs).all():
            raise ValueError("Lote de recuperación C-RADIO inválido")
        for (tid, frame, _), vec in zip(batch, vecs):
            if not np.isclose(np.linalg.norm(vec), 1., atol=.003):
                raise ValueError("Descriptor C-RADIO sin normalizar")
            features[tid].append((frame, vec))
        batch.clear()

    if to_read:
        for item in _read(video, to_read, fps):
            batch.append(item)
            if len(batch) == MAX_BATCH:
                flush()
        if batch:
            flush()

    frames = {}
    for tid, observations in features.items():
        if len(observations) != 3:
            continue
        observations.sort(key=lambda pair: pair[0])
        vectors = np.stack([v for _, v in observations])
        if (vectors @ vectors.T).min() < .95:
            continue
        center = np.median(vectors, axis=0)
        norm = np.linalg.norm(center)
        if norm > 1e-6:
            kept[tid] = center / norm
            frames[tid] = [f for f, _ in observations]
    return kept, dict(requested=len(missing), recovered=len(frames), frames_by_track=frames,
                      excluded=excluded, unavailable=sorted(missing - frames.keys()),
                      reused_crops=reused, valid_crops=sum(map(len, features.values()))-reused,
                      embedding_s=round(inference_s, 6),
                      wall_s=round(perf_counter()-start, 6))
