# -*- coding: utf-8 -*-
"""
rebundle_v2.py — bundle v2 de Alba: MISMOS frames y etiquetas, split
ESTRATIFICADO POR VISTA (hallazgo 2026-08-02: el split por sesión dejó
train 94% lateral-piso y test 100% vistas nunca vistas; el gate medía
transferencia de ángulo, no generalización a partidos).

Regla: partición por VIDEO (cero fuga) pero garantizando que CADA vista
aparezca en train, val y test. La vista elevada solo tiene 2 videos del
mismo partido: p1 va a train y p2 se parte temporalmente val/test con
un hueco de 200 frames entre bloques.
"""
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
ORIG = RAIZ / "dataset_gemma" / "alba_v1_bundle.zip"
DEST = RAIZ / "dataset_gemma" / "alba_v2_bundle.zip"

# ---- asignación por video, cubriendo las 3 vistas en cada split ----
ASIGNA = {
    # lateral-piso-madera (5 videos, 5250 ventanas)
    "20260705_093011": "train", "20260705_094531": "train",
    "20260705_113312": "train", "20260705_115746": "val",
    "20260705_134010": "test",
    # detras (3 videos, 736)
    "20260721_kioto_vs_hormigas": "train", "20260722_tokio": "val",
    "20260720_seg1": "test",
    # lateral-elevada (2 videos del MISMO partido, 723)
    "20260712_p1": "train", "20260712_p2": "PARTIR",
    # sobrantes
    "ensayo_113312": "train",
}
HUECO = 200          # frames de separación al partir p2


def bolsa(video, frame, corte):
    for pref, dest in ASIGNA.items():
        if video and video.startswith(pref):
            if dest != "PARTIR":
                return dest
            if frame < corte - HUECO:
                return "val"
            if frame > corte + HUECO:
                return "test"
            return None          # zona muerta del hueco
    return "train"


def main():
    man = {}
    for x in (RAIZ / "scratchpad" / "manifiesto_ventanas.jsonl").read_text(
            encoding="utf-8").splitlines():
        if x.strip():
            m = json.loads(x)
            man[m["id"].replace(":", "_")] = m

    z = zipfile.ZipFile(ORIG)
    filas = []
    for split in ("train", "val", "test"):
        for x in z.read(f"{split}.jsonl").decode("utf-8").splitlines():
            if x.strip():
                filas.append(json.loads(x))
    print(f"ventanas del bundle v1: {len(filas)}")

    # corte temporal de p2 (mediana de sus frames)
    p2 = sorted(man[f["id"]]["frame"] for f in filas
                if (man.get(f["id"], {}).get("video") or "").startswith("20260712_p2"))
    corte = p2[len(p2) // 2] if p2 else 0
    print(f"corte temporal de p2: frame {corte} (±{HUECO} de hueco)")

    nuevos = defaultdict(list)
    descartadas = 0
    for f in filas:
        m = man.get(f["id"], {})
        b = bolsa(m.get("video"), m.get("frame", 0), corte)
        if b is None:
            descartadas += 1
            continue
        f = dict(f)
        f["vista"] = m.get("vista")
        f["video"] = m.get("video")
        nuevos[b].append(f)

    print(f"\ndescartadas por el hueco temporal: {descartadas}")
    for b in ("train", "val", "test"):
        fs = nuevos[b]
        vistas = Counter(x.get("vista") for x in fs)
        play = sum(1 for x in fs
                   if x["target"].get("contact_type") == "play")
        print(f"\n{b}: {len(fs)} ventanas · {play} play ({play/max(len(fs),1):.0%})")
        for v, c in vistas.most_common():
            print(f"    {v}: {c} ({c/len(fs):.0%})")

    with zipfile.ZipFile(DEST, "w", zipfile.ZIP_STORED) as zo:
        for b in ("train", "val", "test"):
            zo.writestr(f"{b}.jsonl", "\n".join(
                json.dumps(x, ensure_ascii=False) for x in nuevos[b]) + "\n")
        n = 0
        for nombre in z.namelist():
            if nombre.startswith("frames/"):
                wid = nombre.split("/")[1]
                if any(wid == x["id"] for b in nuevos for x in nuevos[b]) \
                        if False else True:
                    zo.writestr(nombre, z.read(nombre))
                    n += 1
                    if n % 10000 == 0:
                        print(f"  [zip] {n} imágenes", flush=True)
        zo.writestr("META.json", json.dumps({
            "version": "alba_v2_split_estratificado",
            "fecha": "2026-08-02",
            "splits": {b: len(nuevos[b]) for b in nuevos},
            "regla_split": "por VIDEO con cobertura de las 3 vistas en "
                           "train/val/test; p2 (elevada) partido temporalmente "
                           f"en el frame {corte} con hueco de {HUECO}",
            "motivo": "el split v1 (por sesión) dejó train 94% lateral-piso "
                      "y test 100% vistas nunca entrenadas",
        }, ensure_ascii=False, indent=2))
    print(f"\nBUNDLE v2: {DEST.name} · {DEST.stat().st_size/1e9:.2f} GB")
    print(f"bytes exactos: {DEST.stat().st_size}")


if __name__ == "__main__":
    main()
