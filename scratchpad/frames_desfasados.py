# -*- coding: utf-8 -*-
"""frames_desfasados.py — genera la tubería de frames DESFASADA media
muestra, para el R5 de visión (reforma v4.2, 2026-08-09).

Por qué: en el examen por frames cada ventana es una llamada de API
INDEPENDIENTE (no hay contexto entre ventanas), así que "barajar el orden
de las ventanas" es un no-op — a diferencia del R5-texto de julio, donde
el orden dentro del reporte sí cambiaba el input. El análogo honesto del
barajado aquí es cambiar la PRESENTACIÓN sin cambiar la verdad:

  frames_careo_v2  : fps=12/3=4 → t = 0.000, 0.250, 0.500 ... (12 frames)
  frames_careo_v2f : los mismos 12 pasos, corridos MEDIO paso (0.125 s)

Un juez cuyo score dependa de qué 12 fotogramas le tocaron está midiendo
suerte de muestreo, no capacidad. Implementación: se extrae a 8 fps (24
frames) y se toman los IMPARES — exactamente el punto medio entre los
frames originales, garantizando 12 (el -ss de ffmpeg dejaba 11).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

BASE = Path(r"C:\Users\isaac\CLARA\out\scout_20260712_p1")
FROZEN = Path(r"C:\Users\isaac\CLARA\scratchpad\bateria_v3_congelada.json")
DEST = BASE / "frames_careo_v2f"
TMP = BASE / "_tmp_desfase"
N_FRAMES, SCALE, FPS_FINO = 12, "960", 8
sys.stdout.reconfigure(encoding="utf-8")


def main():
    d = json.loads(FROZEN.read_text(encoding="utf-8"))
    clips = BASE / d["clips_dir"]
    ventanas = [w for w in d["windows"]
                if isinstance(w.get("juez"), dict) and "error" not in w["juez"]]
    hechos = saltados = 0
    for w in ventanas:
        wid = w["window_id"]
        destino = DEST / wid
        if len(sorted(destino.glob("f*.jpg"))) >= N_FRAMES:
            saltados += 1
            continue
        destino.mkdir(parents=True, exist_ok=True)
        tmp = TMP / wid
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        subprocess.run(
            ["ffmpeg", "-y", "-i", str(clips / f"{wid}.mp4"), "-vf",
             f"fps={FPS_FINO},scale={SCALE}:-2", "-q:v", "2",
             str(tmp / "g%03d.jpg")],
            capture_output=True, check=True)
        finos = sorted(tmp.glob("g*.jpg"))
        # ffmpeg numera desde 1: g001 = t0. Los IMPARES en índice 0-based
        # (g002, g004, ...) caen a medio paso de los originales.
        impares = finos[1::2][:N_FRAMES]
        if len(impares) < N_FRAMES:
            print(f"  ! {wid}: solo {len(impares)} frames desfasados "
                  f"(de {len(finos)} finos) — se usa lo que hay")
        for i, f in enumerate(impares, 1):
            shutil.copy2(f, destino / f"f{i:02d}.jpg")
        shutil.rmtree(tmp)
        hechos += 1
        print(f"  [{hechos}] {wid}: {len(impares)} frames desfasados",
              flush=True)
    if TMP.exists():
        shutil.rmtree(TMP, ignore_errors=True)
    print(f"\nlisto: {hechos} ventanas nuevas, {saltados} ya estaban → {DEST}")


if __name__ == "__main__":
    main()
