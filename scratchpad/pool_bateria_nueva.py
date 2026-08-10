# -*- coding: utf-8 -*-
"""pool_bateria_nueva.py — arma el POOL multi-gimnasio para CRECER la
batería del examen de 22 a 60-100 (reforma v4.2, pendiente diferido a D).

Problema que resuelve: la batería congelada son 22 ventanas de UN partido
(20260712_p1), UNA vista (lateral-elevada), UN gimnasio. Cualquier score
sobre ella mide "juez en p1", no "juez". Y con n=22 la banda binomial es
σ≈2.35 — media docena de puestos caben dentro del ruido.

Diseño:
  - Fuente: scratchpad/manifiesto_ventanas.jsonl (11,719 ventanas), filtrado
    a los videos que SIGUEN en disco y EXCLUYENDO p1 entero (la batería
    congelada sale de ahí; el set de crecimiento se mantiene disjunto para
    que sirva de validación, no de repaso).
  - Estratificado por TIER × VISTA. El tier NEG (negativas del detector) va
    sobre-representado a propósito: ahí vive el hueco de recall (v4.1 #6,
    "las negativas donde el maestro dice sí"), que es justo lo que una
    batería hecha de positivos del detector nunca puede medir.
  - CANDADO FPS: cada ventana trae su propio fps en el manifiesto (59.912,
    30.0, ...). NUNCA se asume. El clip de 3 s se centra en el frame.
  - NO se guardan clips (disco al 98%): los 12 frames @960 se extraen
    directo del video fuente a la misma tubería del examen, así que
    careo_grok_frames.py los encuentra ya listos y nunca pide el .mp4.
  - NO ESCRIBE VERDAD. Produce candidatos; la firma es de Isaac.

Salida:
  out/bateria_nueva/frames/<wid>/f01..f12.jpg
  scratchpad/bateria_nueva_pool.json   (formato que consume el examen)
"""
import json
import random
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
MANIF = RAIZ / "scratchpad/manifiesto_ventanas.jsonl"
VIDEOS = RAIZ / "data/videos"
DEST = RAIZ / "out/bateria_nueva"
# RESOLUCIÓN NATIVA (2026-08-09, orden de Isaac "todo a resolución real"):
# la primera versión extraía a 960 desde fuentes 1920 — no era upscale, pero
# seguía tirando la mitad de la información. SCALE=None = nativa, sin filtro
# de escala. Si algún día se pone techo, va con min(iw,N) para que solo baje.
FRAMES = DEST / "frames_nativo"
POOL = RAIZ / "scratchpad/bateria_nueva_pool.json"
N_FRAMES, SCALE, DUR = 12, None, 3.0
SEMILLA = 20260809
# cuotas por tier: NEG y B son escasos y valiosos; C es el relleno masivo
CUOTA = {"NEG": 50, "B": 50, "C": 50}
sys.stdout.reconfigure(encoding="utf-8")


def cargar():
    presentes = {p.name for p in VIDEOS.glob("*.mp4")}
    filas = []
    for x in MANIF.read_text(encoding="utf-8").splitlines():
        if not x.strip():
            continue
        m = json.loads(x)
        v = m.get("video")
        if (v in presentes
                and not str(v).startswith("20260712_p1")   # batería congelada
                and m.get("fps") and m.get("frame") is not None):
            filas.append(m)
    return filas


def muestrear(filas):
    rnd = random.Random(SEMILLA)
    por_tier = defaultdict(list)
    for m in filas:
        por_tier[m.get("tier") or "C"].append(m)
    sel = []
    for tier, cuota in CUOTA.items():
        # dentro del tier, repartir parejo por (vista, video) para no
        # sobre-muestrear el video más largo
        grupos = defaultdict(list)
        for m in por_tier.get(tier, []):
            grupos[(m.get("vista"), m.get("video"))].append(m)
        if not grupos:
            print(f"  ! tier {tier}: sin ventanas disponibles")
            continue
        for g in grupos.values():
            rnd.shuffle(g)
        claves, i = sorted(grupos), 0
        while len([s for s in sel if (s.get("tier") or "C") == tier]) < cuota:
            k = claves[i % len(claves)]
            i += 1
            if grupos[k]:
                sel.append(grupos[k].pop())
            elif all(not grupos[c] for c in claves):
                break
    return sel


def extraer(m, wid):
    destino = FRAMES / wid
    if len(sorted(destino.glob("f*.jpg"))) >= N_FRAMES:
        return True
    destino.mkdir(parents=True, exist_ok=True)
    t_centro = m["frame"] / m["fps"]          # CANDADO: fps de la ventana
    t0 = max(0.0, t_centro - DUR / 2)
    vf = f"fps={N_FRAMES}/{DUR:g}"
    if SCALE:                                 # solo BAJA, nunca upscalea
        vf += f",scale='min(iw,{SCALE})':-2"
    r = subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{t0:.3f}", "-i", str(VIDEOS / m["video"]),
         "-t", f"{DUR}", "-vf", vf,
         "-q:v", "2", "-frames:v", str(N_FRAMES),
         str(destino / "f%02d.jpg")],
        capture_output=True)
    hechos = sorted(destino.glob("f*.jpg"))
    if r.returncode or len(hechos) < N_FRAMES:
        print(f"  ! {wid}: {len(hechos)}/{N_FRAMES} frames "
              f"(rc={r.returncode}) — descartada")
        for f in hechos:
            f.unlink()
        destino.rmdir()
        return False
    return True


def main():
    filas = cargar()
    print(f"ventanas elegibles (videos en disco, sin p1): {len(filas)}")
    sel = muestrear(filas)
    print(f"muestreadas: {len(sel)}")

    ventanas, descartadas = [], 0
    for i, m in enumerate(sel, 1):
        wid = "n_" + m["id"].replace(":", "_")
        if not extraer(m, wid):
            descartadas += 1
            continue
        ventanas.append({
            "window_id": wid,
            "tipo": "pool",                 # ni control ni sonda: sin verdad
            "origen": {k: m.get(k) for k in
                       ("id", "video", "frame", "fps", "vista", "tier")},
            # el examen exige un dict 'juez' sin 'error' para incluir la
            # ventana; aquí solo declara procedencia — NO es verdad.
            "juez": {"fuente": "pool_bateria_nueva", "sin_verdad": True},
        })
        if i % 25 == 0:
            print(f"  [{i}/{len(sel)}] frames listos: {len(ventanas)}",
                  flush=True)

    POOL.write_text(json.dumps({
        "clips_dir": "../bateria_nueva/frames",   # nunca se usa: frames listos
        "_nota": ("POOL SIN VERDAD para crecer la batería. Multi-gimnasio, "
                  "multi-vista, p1 excluido. La verdad la firma Isaac tras "
                  "la preselección por desacuerdo."),
        "_semilla": SEMILLA,
        "windows": ventanas,
    }, ensure_ascii=False, indent=1), encoding="utf-8")

    porv, port = defaultdict(int), defaultdict(int)
    for w in ventanas:
        porv[w["origen"]["vista"]] += 1
        port[w["origen"]["tier"]] += 1
    print(f"\npool: {len(ventanas)} ventanas ({descartadas} descartadas)")
    print(f"  por vista: {dict(porv)}")
    print(f"  por tier:  {dict(port)}")
    print(f"  frames en {FRAMES}")
    print(f"  manifiesto del pool en {POOL}")
    print("\nNO contiene verdad. Siguiente: ≥2 jueces sobre este pool, "
          "luego preseleccion_desacuerdo.py, luego firma de Isaac.")


if __name__ == "__main__":
    main()
