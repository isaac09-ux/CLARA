# -*- coding: utf-8 -*-
"""
extraer_pareado_1056.py — experimento pareado de RESOLUCIÓN (hipótesis
de Isaac 2026-08-02): ¿Alba caza las jugadas que falla, si le damos
1056×576 en vez de 640×360?

Extrae de los videos FUENTE, con los MISMOS offsets de cosecha_frames
(12 frames en ±1.5s), las ventanas elegidas del split val — incluidas
las 6 exactas que falló en la sonda (semilla 11) y las 5 de cordura
(semilla 7), reproducidas aquí bit a bit.

Salida: dataset_gemma/pareado_1056.zip  (frames/<id>/f0..f11.jpg +
        ventanas.jsonl con el target de cada una)
"""
import json
import random
import sys
import zipfile
from pathlib import Path

import cv2

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
BUNDLE = RAIZ / "dataset_gemma" / "alba_v1_bundle.zip"
MANIFIESTO = RAIZ / "scratchpad" / "manifiesto_ventanas.jsonl"
VIDEOS = RAIZ / "data" / "videos"
DEST = RAIZ / "dataset_gemma" / "pareado_1056.zip"
N_PLAY, N_NONE = 24, 12
ANCHO, ALTO = 1056, 576
CALIDAD = 82

# ---- val del bundle (mismo orden que en Colab) ----
z = zipfile.ZipFile(BUNDLE)
val = [json.loads(x) for x in
       z.read("val.jsonl").decode("utf-8").splitlines() if x.strip()]
print(f"val: {len(val)} ventanas")

solo_play = [f for f in val if f["target"].get("contact_type") == "play"]
solo_none = [f for f in val if f["target"].get("contact_type") == "none"]

# ---- las MISMAS que falló (reproducción exacta de las semillas) ----
rng = random.Random(11)
fallidas = rng.sample(solo_play, 6)
rng2 = random.Random(7)
cordura = rng2.sample(val, 5)
print("ventanas de la sonda reproducidas:",
      [f["id"][-14:] for f in fallidas])

# ---- completar la muestra ----
rng3 = random.Random(20260803)
extra_play = [f for f in solo_play if f not in fallidas]
rng3.shuffle(extra_play)
extra_none = [f for f in solo_none if f not in cordura]
rng3.shuffle(extra_none)

elegidas, vistos = [], set()
for f in fallidas + cordura + extra_play + extra_none:
    if f["id"] in vistos:
        continue
    tipo = f["target"].get("contact_type")
    n_p = sum(1 for e in elegidas if e["target"].get("contact_type") == "play")
    n_o = len(elegidas) - n_p
    if (tipo == "play" and n_p < N_PLAY) or (tipo != "play" and n_o < N_NONE):
        elegidas.append(f)
        vistos.add(f["id"])
print(f"elegidas: {len(elegidas)} "
      f"({sum(1 for e in elegidas if e['target'].get('contact_type')=='play')} play)")

# ---- manifiesto: video + frame de cada ventana ----
man = {}
for x in MANIFIESTO.read_text(encoding="utf-8").splitlines():
    if x.strip():
        m = json.loads(x)
        man[m["id"].replace(":", "_")] = m

offsets = [-1.5 + i * (3.0 / 11) for i in range(12)]
por_video = {}
for f in elegidas:
    m = man.get(f["id"])
    if not m or not m.get("video"):
        print("  ! sin manifiesto:", f["id"])
        continue
    por_video.setdefault(m["video"], []).append((f, m))

n_img = 0
with zipfile.ZipFile(DEST, "w", zipfile.ZIP_STORED) as zo:
    lineas = []
    for video, items in sorted(por_video.items()):
        ruta = VIDEOS / video
        if not ruta.exists():
            print("  ! falta video:", video)
            continue
        cap = cv2.VideoCapture(str(ruta))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        print(f"{video}: {len(items)} ventanas", flush=True)
        for f, m in sorted(items, key=lambda t: t[1]["frame"]):
            ok_pack = True
            imgs = []
            for i, dt in enumerate(offsets):
                cap.set(cv2.CAP_PROP_POS_FRAMES,
                        max(0, int(m["frame"] + dt * fps)))
                ok, fr = cap.read()
                if not ok:
                    ok_pack = False
                    break
                fr = cv2.resize(fr, (ANCHO, ALTO),
                                interpolation=cv2.INTER_LANCZOS4)
                imgs.append(cv2.imencode(
                    ".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, CALIDAD])[1])
            if not ok_pack:
                print("  ! pack incompleto:", f["id"])
                continue
            for i, enc in enumerate(imgs):
                zo.writestr(f"frames/{f['id']}/f{i}.jpg", enc.tobytes())
                n_img += 1
            lineas.append(json.dumps(
                {"id": f["id"], "target": f["target"],
                 "video": m.get("video"), "frame": m.get("frame")},
                ensure_ascii=False))
        cap.release()
    zo.writestr("ventanas.jsonl", "\n".join(lineas) + "\n")

mb = DEST.stat().st_size / 1e6
print(f"\nPAREADO: {DEST.name} · {len(lineas)} ventanas · {n_img} imgs "
      f"· {mb:.0f} MB")
print(f"bytes exactos: {DEST.stat().st_size}")
