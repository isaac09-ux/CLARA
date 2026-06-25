"""Prueba del modelo TEMPORAL de jersey (Akashpaul123/...-temporal) sobre los
tracks del run Test1, con crops del 1080p NATIVO. Compara vs PARSeq+GLM.

Por track: muestrea 8 frames a lo largo de su vida, recorta el torso (donde va
el número) del 1080p, 128x128, normaliza ImageNet, y corre el BiLSTM temporal.
"""
import sys, json
sys.path.insert(0, "src")
sys.path.insert(0, "models/jersey_temporal")
import numpy as np
import cv2
import torch
from model_architecture import load_model
from jersey_id import torso_crop

CLIP = "out/Test1_clip_1080.mp4"
RAW = "out/Test1/raw_tracks.json"
CKPT = "models/jersey_temporal/best_model.pth"
OUT = "out/Test1/jersey_numbers_temporal.json"
SCALE = 1.5
SEQ = 8
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

raw = json.load(open(RAW))
# Por track: lista (frame, bbox). Elegimos 8 frames uniformes.
need = {}        # frame_idx -> [(tid, bbox)]
plan = {}        # tid -> set de frame_idx que necesita
for tid, seq in raw.items():
    if not isinstance(seq, list) or len(seq) < 4:
        continue
    obs = [(it["frame"], it["bbox"]) for it in seq if it.get("bbox") and it.get("frame") is not None]
    if len(obs) < 4:
        continue
    idx = np.linspace(0, len(obs) - 1, SEQ).round().astype(int)
    plan[tid] = {}
    for i in idx:
        f, bb = obs[i]
        need.setdefault(int(f), []).append((tid, bb))
        plan[tid][int(f)] = None   # se llenará con el crop
print(f"tracks elegibles={len(plan)}  frames a leer={len(need)}")

cap = cv2.VideoCapture(CLIP)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fidx = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    for tid, bb in need.get(fidx, []):
        bb1080 = [bb[0]*SCALE, bb[1]*SCALE, bb[2]*SCALE, bb[3]*SCALE]
        crop = torso_crop(frame, bb1080)
        if crop is None or crop.size == 0:
            continue
        rgb = cv2.cvtColor(cv2.resize(crop, (128, 128)), cv2.COLOR_BGR2RGB)
        t = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
        plan[tid][fidx] = t.transpose(2, 0, 1)  # CHW
    fidx += 1
cap.release()

device = "cpu"
model = load_model(CKPT, device=device)
print("modelo temporal cargado")

results = {}
for tid, crops_by_f in plan.items():
    crops = [c for c in crops_by_f.values() if c is not None]
    if len(crops) < 4:
        continue
    while len(crops) < SEQ:        # pad repitiendo el último
        crops.append(crops[-1])
    crops = crops[:SEQ]
    x = torch.from_numpy(np.stack(crops)[None])  # (1,8,3,128,128)
    with torch.no_grad():
        tens_logits, units_logits = model(x)
        pt = torch.softmax(tens_logits, 1); pu = torch.softmax(units_logits, 1)
        tens = int(pt.argmax()); units = int(pu.argmax())
        conf = float(pt[0, tens] * pu[0, units])
    num = tens * 10 + units
    results[tid] = {"number": num, "confidence": round(conf, 3),
                    "tens": tens, "units": units}

# Cargar baseline si existe, para comparar
base = {}
try:
    bj = json.load(open(OUT.replace("temporal", "Test1")))
    base = bj.get("numbers", {})
except Exception:
    pass

out = {"source": CLIP, "model": "Akashpaul123/jersey-number-recognition-temporal",
       "n_tracks": len(results), "numbers": results}
json.dump(out, open(OUT, "w"), indent=2, ensure_ascii=False)

print(f"\n== TEMPORAL: {len(results)} tracks con número ==")
for tid, v in sorted(results.items(), key=lambda kv: -kv[1]["confidence"])[:25]:
    b = base.get(tid, {})
    bn = f"  | PARSeq+GLM: #{b['number']}({b.get('confidence')})" if b else ""
    print(f"  track {tid}: #{v['number']:02d} conf={v['confidence']:.2f}{bn}")
print(f"\nguardado: {OUT}")
