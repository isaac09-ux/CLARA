# -*- coding: utf-8 -*-
"""despachador.py — corre una batería con VARIOS jueces, cada carril a SU
ritmo, y salta de carril cuando uno se cae.

Motivo (Isaac, 2026-08-11): *"eso de rutear lo hacemos a mano... y quisiera
que cada corrida llevara su ritmo"*. Hoy perdimos 131 ventanas por correr
todos los carriles a la misma velocidad y por no tener a quién saltar:

    DNS caído a media corrida        62 ventanas   (relancé yo)
    Token Plan con 429               60 ventanas   (esperé y corrí en serie)
    Xiaomi sin saldo                  9 ventanas   (cambié de carril yo)

Las tres se recuperaron porque yo estaba mirando. El 29 de agosto, a media
jornada de torneo, nadie va a estar mirando.

Lo que este despachador NO es: un router genérico tipo NeMo Switchyard.
Aquel elige "el modelo más capaz" según benchmarks públicos — que en nuestra
cancha habría enrutado a gemini-3.6-flash (#7 mundial, 4/11 de recall) o a
muse-spark (top-10, portero). **El conocimiento de a quién mandarle qué es
nuestro expediente**, y por eso vive en carriles.json como dato medido.

Reglas que implementa:
  1. RITMO POR CARRIL, no por modelo. Dos jueces del mismo proveedor
     comparten el límite — ahí estuvo la falla del 08-10 (qwen3.8-max y
     qwen3.6-flash juntos en el Token Plan).
  2. Carriles DISTINTOS corren en paralelo; el mismo carril, en fila.
  3. Si un juez se cae por infraestructura (429 / 402 / 5xx / red), salta a
     su `respaldo` declarado y lo DECLARA en el reporte. Nunca en silencio:
     una ficha corrida por un respaldo no es la misma ficha.

Uso:
  despachador.py --bateria scratchpad/bateria_v43_pool.json \
                 --jueces qwen3.8-max gemini-3.5-flash-lite \
                 --tag v43 --frames ../bateria_nueva/frames_v43 \
                 --n-frames 20 --clip-s 5 --scale 1920 [--v4] [--dry-run]
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
CAT = RAIZ / "scratchpad/carriles.json"
PY = RAIZ / ".venv/Scripts/python.exe"
EXAMEN = RAIZ / "scratchpad/careo_grok_frames.py"
sys.stdout.reconfigure(encoding="utf-8")

# errores que significan "el carril está caído", no "el modelo se equivocó"
INFRA = ("HTTP 429", "HTTP 402", "HTTP 5", "getaddrinfo", "timed out",
         "Connection reset", "Remote end closed", "urlopen error")


def es_infra(err):
    return any(s in str(err) for s in INFRA)


def cargar():
    d = json.loads(CAT.read_text(encoding="utf-8"))
    return d["carriles"], d["jueces"]


def clave_de(carril, carriles):
    env = carriles[carril]["key_env"]
    v = os.environ.get(env)
    if v:
        return v
    try:                                    # HKCU, donde viven de verdad
        import winreg
        k = winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment")
        return winreg.QueryValueEx(k, env)[0]
    except Exception:
        return None


def correr(juez, carril, carriles, args, log):
    """Una corrida completa del examen, en el ritmo del carril."""
    c = carriles[carril]
    key = clave_de(carril, carriles)
    if not key:
        return {"ok": False, "motivo": f"sin key ({c['key_env']})"}
    env = dict(os.environ,
               CAREO_BASE_URL=c["base_url"], CAREO_API_KEY=key,
               CAREO_N_FRAMES=str(args.n_frames), CAREO_CLIP_S=str(args.clip_s),
               CAREO_SCALE=str(args.scale), CAREO_FRAMES_DIR=args.frames,
               CAREO_FINDINGS=args.bateria, CAREO_TAG=args.tag,
               CAREO_TIMEOUT="600", CAREO_RITMO_S=str(c.get("gap_s", 0)),
               PYTHONIOENCODING="utf-8")
    env["CAREO_V4" if args.v4 else "CAREO_V3"] = "1"
    env.pop("CAREO_V3" if args.v4 else "CAREO_V4", None)
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n=== {juez} via {carril} · ritmo {c.get('gap_s',0)}s ===\n")
        r = subprocess.run([str(PY), str(EXAMEN), juez], env=env,
                           stdout=f, stderr=subprocess.STDOUT)
    return {"ok": r.returncode == 0}


def salud(juez, args):
    """Lee la ficha en disco y separa fallo de INFRAESTRUCTURA de fallo del
    modelo. Es la señal que decide si vale la pena saltar de carril."""
    slug = juez.split("/")[-1].replace(":", "_").replace(".", "")
    f = (RAIZ / "out/scout_20260712_p1" /
         f"careo_frames_{slug}_{args.tag}.json")
    if not f.exists():
        return 0, 0, 0
    casos = json.loads(f.read_text(encoding="utf-8")).get("casos", {})
    ok = sum(1 for r in casos.values() if isinstance(r, dict) and "error" not in r)
    inf = sum(1 for r in casos.values()
              if isinstance(r, dict) and es_infra(r.get("error")))
    return len(casos), ok, inf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bateria", required=True)
    p.add_argument("--jueces", nargs="+", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--frames", required=True)
    p.add_argument("--n-frames", type=int, default=12)
    p.add_argument("--clip-s", type=float, default=3)
    p.add_argument("--scale", default="1920")
    p.add_argument("--v4", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    carriles, jueces = cargar()
    faltan = [j for j in args.jueces if j not in jueces]
    if faltan:
        sys.exit(f"jueces sin ficha en carriles.json: {faltan}")

    # agrupar por carril: mismo carril = fila; carriles distintos = paralelo
    por_carril = defaultdict(list)
    for j in args.jueces:
        por_carril[jueces[j]["carril"]].append(j)

    print(f"batería: {args.bateria} · tag {args.tag} · "
          f"{args.n_frames} frames / {args.clip_s:g}s @{args.scale}")
    for carril, js in por_carril.items():
        c = carriles[carril]
        print(f"  {carril:20s} ritmo {c.get('gap_s',0)}s · "
              f"max {c.get('max_concurrente',1)} · {c['costo']}")
        for j in js:
            print(f"      → {j}  [{jueces[j]['puesto']}]")
        if c.get("estado"):
            print(f"      ⚠ {c['estado']}")
        if c.get("vence"):
            print(f"      ⚠ el carril vence {c['vence']}")
    if args.dry_run:
        print("\n(dry-run: no se corrió nada)")
        return

    reporte = {}

    def trabajar(carril, lista):
        for j in lista:                       # en FILA dentro del carril
            usado, intentos = carril, [carril]
            correr(j, usado, carriles, args,
                   RAIZ / f"scratchpad/desp_{args.tag}_{j.split('/')[-1]}.log")
            tot, ok, inf = salud(j, args)
            # ¿se cayó el carril? -> saltar al respaldo DECLARADO
            while inf and ok < tot * 0.5 and jueces[j].get("respaldo"):
                alt = jueces[j]["respaldo"][0]
                usado = jueces[alt]["carril"]
                if usado in intentos:
                    break
                intentos.append(usado)
                print(f"  ⚠ {j}: {inf} fallos de infraestructura en {carril} "
                      f"→ salto a {alt} por {usado}")
                correr(alt, usado, carriles, args,
                       RAIZ / f"scratchpad/desp_{args.tag}_{alt}.log")
                j = alt
                tot, ok, inf = salud(j, args)
            reporte[j] = {"carril_usado": usado, "vistas": tot,
                          "validas": ok, "infra": inf,
                          "salto": len(intentos) > 1}

    hilos = [threading.Thread(target=trabajar, args=(c, js))
             for c, js in por_carril.items()]
    t0 = time.time()
    for h in hilos:
        h.start()
    for h in hilos:
        h.join()

    print(f"\n=== reporte ({time.time()-t0:.0f}s) ===")
    for j, r in reporte.items():
        s = " ⚠ CORRIDO POR RESPALDO" if r["salto"] else ""
        print(f"  {j:34s} {r['validas']:3d}/{r['vistas']:<3d} válidas · "
              f"{r['infra']:2d} infra · vía {r['carril_usado']}{s}")


if __name__ == "__main__":
    main()
