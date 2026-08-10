# -*- coding: utf-8 -*-
"""recortar_60_v43.py — re-corta las 60 ventanas firmadas a la ventana v4.3
(5 s / 20 fotogramas / nativo), para rescatar las 33 que quedaron FUERA.

Por qué: Isaac firmó las 60 sobre clips de 3 s y **33 salieron FUERA** —
rally vivo pero el toque cae fuera de la ventana. No son ventanas malas: son
ventanas mal cortadas. Con 5 s casi todas deberían volverse decidibles y la
batería nueva pasa de 27 a ~60 útiles, que es la n que falta para decidir la
sucesión sin coronar por ruido.

CANDADOS que se conservan:
- fps POR VENTANA del manifiesto del pool (59.912 / 30.0 / ...), nunca 30.
- resolución NATIVA, sin escalar (el filtro solo puede bajar, nunca subir).
- material aparte (`frames_v43/`), tag aparte: NO se pisan los frames de 3 s
  ni las fichas medidas sobre ellos. Las dos ventanas conviven y se comparan.
"""
import json
import subprocess
import sys
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
VIDEOS = RAIZ / "data/videos"
POOL = RAIZ / "scratchpad/bateria_nueva_pool.json"
CAND = RAIZ / "scratchpad/candidatos_bateria/candidatos.jsonl"
DEST = RAIZ / "out/bateria_nueva/frames_v43"
SALIDA = RAIZ / "scratchpad/bateria_v43_pool.json"
N_FRAMES, DUR = 20, 5.0
sys.stdout.reconfigure(encoding="utf-8")


def main():
    origen = {w["window_id"]: w["origen"]
              for w in json.loads(POOL.read_text(encoding="utf-8"))["windows"]}
    ids = [json.loads(x)["id"]
           for x in CAND.read_text(encoding="utf-8").splitlines() if x.strip()]
    print(f"ventanas a re-cortar: {len(ids)} · {DUR:g}s · {N_FRAMES} frames "
          f"({N_FRAMES/DUR:g} fps) · nativo")

    ventanas, fallos = [], 0
    for i, wid in enumerate(ids, 1):
        m = origen[wid]
        dst = DEST / wid
        if len(sorted(dst.glob("f*.jpg"))) < N_FRAMES:
            dst.mkdir(parents=True, exist_ok=True)
            t0 = max(0.0, m["frame"] / m["fps"] - DUR / 2)   # candado fps
            r = subprocess.run(
                ["ffmpeg", "-y", "-ss", f"{t0:.3f}", "-i",
                 str(VIDEOS / m["video"]), "-t", f"{DUR}",
                 "-vf", f"fps={N_FRAMES}/{DUR:g}", "-q:v", "2",
                 "-frames:v", str(N_FRAMES), str(dst / "f%02d.jpg")],
                capture_output=True)
            hechos = sorted(dst.glob("f*.jpg"))
            if r.returncode or len(hechos) < N_FRAMES:
                print(f"  ! {wid}: {len(hechos)}/{N_FRAMES} frames — descartada")
                fallos += 1
                continue
        ventanas.append({"window_id": wid, "tipo": "pool",
                         "origen": m,
                         "juez": {"fuente": "bateria_v43", "sin_verdad": True}})
        if i % 20 == 0:
            print(f"  [{i}/{len(ids)}]", flush=True)

    SALIDA.write_text(json.dumps({
        "clips_dir": "../bateria_nueva/frames_v43",
        "_nota": ("Re-corte v4.3: 5 s / 20 fotogramas / resolución nativa. "
                  "Rescata las 33 ventanas que con 3 s quedaron FUERA. "
                  "SIN VERDAD: la firma de 3 s NO aplica (2 s más pueden "
                  "revelar un toque) — Isaac re-firma."),
        "_clip_s": DUR, "_n_frames": N_FRAMES,
        "windows": ventanas}, ensure_ascii=False, indent=1), encoding="utf-8")

    peso = sum(f.stat().st_size for f in DEST.rglob("*.jpg")) / 1e6
    print(f"\nlisto: {len(ventanas)} ventanas ({fallos} fallidas) · {peso:.0f} MB")
    print(f"manifiesto: {SALIDA}")


if __name__ == "__main__":
    main()
