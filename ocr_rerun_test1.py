"""Re-OCR standalone: corre SOLO el reconocimiento de número de jersey sobre los
tracks ya detectados (raw_tracks.json del run Test1), pero sacando los recortes
del 1080p NATIVO (no del 720p downscaleado) → números ~1.5x más grandes.

Salida: out/Test1/jersey_numbers_Test1.json — lista {track_id: numero, conf, votos}.
Modo ABIERTO (sin roster): descubre cualquier número 1-99 que lea el OCR.
"""
import sys, json, time
sys.path.insert(0, "src")
import cv2
import numpy as np
from jersey_id import JerseyIdentifier

CLIP_1080 = "out/Test1_clip_1080.mp4"   # misma ventana que Test1_clip, 1080p30
RAW = "out/Test1/raw_tracks.json"
OUT = "out/Test1/jersey_numbers_Test1.json"
SCALE = 1.5   # 720p -> 1080p (1280->1920, 720->1080)

raw = json.load(open(RAW))
# frame_idx -> [(tid, bbox_720)]
by_frame = {}
for tid, seq in raw.items():
    if not isinstance(seq, list):
        continue
    for it in seq:
        bb = it.get("bbox")
        f = it.get("frame")
        if bb and f is not None:
            by_frame.setdefault(int(f), []).append((tid, bb))
print(f"tracks={len(raw)}  frames con obs={len(by_frame)}")

idf = JerseyIdentifier(
    roster_path=None,        # modo abierto: descubre números
    engine="cascade",        # PARSeq + GLM
    max_obs_per_track=20,    # acota PARSeq por track
    max_strong_per_track=6,  # acota GLM (caro en CPU)
)
print(f"motores: {'+'.join(idf.engines)}")

cap = cv2.VideoCapture(CLIP_1080)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fidx = 0
t0 = time.time()
done_caps = set()
while True:
    ok, frame = cap.read()
    if not ok:
        break
    obs = by_frame.get(fidx)
    if obs:
        for tid, bb in obs:
            if tid in done_caps:
                continue
            if idf._obs[tid] >= idf.max_obs_per_track:
                done_caps.add(tid)
                continue
            bb1080 = [bb[0]*SCALE, bb[1]*SCALE, bb[2]*SCALE, bb[3]*SCALE]
            try:
                idf.observe(tid, frame, bb1080)
            except Exception as e:
                pass
    fidx += 1
    if fidx % 900 == 0:
        print(f"  frame {fidx}/{total} ({100*fidx/total:.0f}%) · "
              f"tracks con lectura={sum(1 for v in idf._obs.values() if v>0)} · "
              f"{time.time()-t0:.0f}s")
cap.release()

ids = idf.resolve()
# Lista solo de tracks con número leído
numbers = {tid: v for tid, v in ids.items() if v and v.get("number") is not None}
out = {
    "source": CLIP_1080,
    "mode": "open-set re-OCR @1080p nativo",
    "engines": idf.engines,
    "n_tracks_total": len(raw),
    "n_tracks_con_numero": len(numbers),
    "numbers": {tid: {"number": v["number"], "confidence": round(v.get("confidence", 0), 3),
                      "votes": v.get("votes"), "weight": round(v.get("weight", 0), 2)}
                for tid, v in numbers.items()},
}
json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)
print(f"\n== {len(numbers)}/{len(raw)} tracks con número ==")
for tid, v in sorted(numbers.items(), key=lambda kv: -kv[1].get("weight", 0)):
    print(f"  track {tid}: #{v['number']} conf={v.get('confidence',0):.2f} "
          f"peso={v.get('weight',0):.1f} votos={v.get('votes')}")
print(f"\nguardado: {OUT}")
