# -*- coding: utf-8 -*-
"""
exportar_colab_alba.py — bundle de entrenamiento de Alba v1 (Empleo A:
filtro play/junk/none) para Colab.

Contenido del zip (alba_v1_bundle.zip):
  frames/<id>/f0..f11.jpg   (re-encode q72, 640px — packs de la ola)
  train.jsonl / val.jsonl / test.jsonl
  META.json                 (contrato, splits, conteos, sha del consolidado)

SPLITS POR SESIÓN (vara de planes: cero leakage):
  test  (UN SOLO USO, gate final): p1 + p2 + hormigas + tokio_bizutec
  val   (selección de checkpoint): sesión 20260705_115746
  train: todo lo demás (5 sesiones 0705 + seg1 halcones + ensayo)

Target = el JSON del maestro tal cual (contact/contact_type/action/
visibility) — destilación fiel, formato de producción.
"""
import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import cv2

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
FRAMES = RAIZ / "dataset_gemma" / "frames"
CONS = RAIZ / "dataset_gemma" / "etiquetas_consolidadas.jsonl"
DEST = RAIZ / "dataset_gemma" / "alba_v1_bundle.zip"
CALIDAD = 72

TEST_PREF = ("20260712_p1", "20260712_p2", "20260721_kioto",
             "20260722_tokio")
VAL_PREF = ("20260705_115746",)


def split_de(video):
    v = video or ""
    if any(v.startswith(p) for p in TEST_PREF):
        return "test"
    if any(v.startswith(p) for p in VAL_PREF):
        return "val"
    return "train"


def main():
    filas = [json.loads(x) for x in CONS.read_text(encoding="utf-8")
             .splitlines() if x.strip()]
    usables = [f for f in filas if f.get("visibility") != "poor"
               and (FRAMES / f["id"] / "f11.jpg").exists()]
    print(f"usables: {len(usables)} de {len(filas)}")

    splits = {"train": [], "val": [], "test": []}
    for f in usables:
        splits[split_de(f.get("video"))].append(f)
    for s, fs in splits.items():
        c = Counter("play" if f.get("contact")
                    and f.get("contact_type") == "play" else "no-play"
                    for f in fs)
        print(f"  {s}: {len(fs)} ({dict(c)})")

    sha = hashlib.sha256(CONS.read_bytes()).hexdigest()[:16]
    n_img = 0
    with zipfile.ZipFile(DEST, "w", zipfile.ZIP_STORED) as z:
        for s, fs in splits.items():
            lineas = []
            for f in fs:
                target = {k: f.get(k) for k in
                          ("contact", "contact_type", "action",
                           "visibility", "description")}
                lineas.append(json.dumps({
                    "id": f["id"], "video": f.get("video"),
                    "tier": f.get("tier"), "vista": f.get("vista"),
                    "maestro": f.get("maestro"), "target": target,
                }, ensure_ascii=False))
            z.writestr(f"{s}.jsonl", "\n".join(lineas) + "\n")
        todos = [f for fs in splits.values() for f in fs]
        for k, f in enumerate(todos, 1):
            d = FRAMES / f["id"]
            for i in range(12):
                img = cv2.imread(str(d / f"f{i}.jpg"))
                okj, enc = cv2.imencode(
                    ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, CALIDAD])
                z.writestr(f"frames/{f['id']}/f{i}.jpg", enc.tobytes())
                n_img += 1
            if k % 500 == 0:
                print(f"  [zip] {k}/{len(todos)} ventanas", flush=True)
        z.writestr("META.json", json.dumps({
            "version": "alba_v1_empleoA", "fecha": "2026-08-01",
            "consolidado_sha16": sha, "calidad_jpg": CALIDAD,
            "frames_por_ventana": 12, "ancho_px": 640,
            "splits": {s: len(fs) for s, fs in splits.items()},
            "regla_split": "por SESION; test=p1+p2+hormigas+tokio "
                           "(UN SOLO USO); val=115746",
            "contrato": "target = JSON del maestro (contact/"
                        "contact_type/action/visibility/description)",
            "prompt_produccion": "PROMPT_V3 de maestro_etiquetas.py; "
                                 "al servir: IMAGENES antes del texto, "
                                 "temp 1.0",
        }, ensure_ascii=False, indent=2))
    print(f"\nBUNDLE: {DEST} ({DEST.stat().st_size / 1e9:.2f} GB, "
          f"{n_img} imágenes)")


if __name__ == "__main__":
    main()
