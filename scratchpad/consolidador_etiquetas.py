# -*- coding: utf-8 -*-
"""
consolidador_etiquetas.py — funde las salidas de las 5 aulas en UN dataset.

Consumidores: touch_eval.py (Fase B, mapa+sweep) y el Colab de Alba.
Regla de fusión: por id gana la ÚLTIMA fila sin error (reintentos pisan
fallos); filas error solo cuentan como pendiente si nadie más lo logró.
Las particiones son md5 aleatorio => las distribuciones por tier/vista son
comparables entre aulas: la tabla por-maestro es un A/B natural de sesgo.

Uso: consolidador_etiquetas.py [--out ruta.jsonl]
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
DG = RAIZ / "dataset_gemma"
MANIFIESTO = RAIZ / "scratchpad" / "manifiesto_ventanas.jsonl"
AULAS = ["etiquetas_maestro.jsonl", "etiquetas_maestro_b.jsonl",
         "etiquetas_qwen_paralelo.jsonl", "etiquetas_mimo_paralelo.jsonl"]
SALIDA = DG / "etiquetas_consolidadas.jsonl"
if "--out" in sys.argv:
    SALIDA = Path(sys.argv[sys.argv.index("--out") + 1])


def cargar():
    manifiesto = {}
    for x in MANIFIESTO.read_text(encoding="utf-8").splitlines():
        if x.strip():
            f = json.loads(x)
            manifiesto[f["id"].replace(":", "_")] = f

    mejores, errores = {}, {}
    for nombre in AULAS:
        ruta = DG / nombre
        if not ruta.exists():
            continue
        for x in ruta.read_text(encoding="utf-8").splitlines():
            if not x.strip():
                continue
            try:
                fila = json.loads(x)
            except json.JSONDecodeError:
                print(f"  ! línea rota en {nombre} (ignorada)")
                continue
            i = fila["id"]
            if fila.get("error"):
                errores.setdefault(i, fila)
            else:
                mejores[i] = fila       # última buena gana
    return manifiesto, mejores, errores


def main():
    manifiesto, mejores, errores = cargar()
    solo_error = {i for i in errores if i not in mejores}
    huerfanas = [i for i in mejores if i not in manifiesto]

    filas_out = []
    for i, fila in sorted(mejores.items()):
        m = manifiesto.get(i, {})
        # drift de vocabulario auditado 2026-07-31: "defense" (13, todas
        # de flash-lite) son digs de libro -> normalizar SIEMPRE
        accion = fila.get("action")
        if accion == "defense":
            accion = "dig"
        filas_out.append({
            "id": i, "video": m.get("video"), "frame": m.get("frame"),
            "tier": m.get("tier"), "vista": m.get("vista"),
            "contact": fila.get("contact"),
            "contact_type": fila.get("contact_type"),
            "action": accion,
            "visibility": fila.get("visibility"),
            "description": fila.get("description"),
            "maestro": fila.get("modelo"), "lat": fila.get("lat"),
        })
    with SALIDA.open("w", encoding="utf-8") as fh:
        for f in filas_out:
            fh.write(json.dumps(f, ensure_ascii=False) + "\n")

    n_man = len(manifiesto)
    print(f"consolidadas: {len(filas_out)} / {n_man} ventanas del "
          f"manifiesto ({len(filas_out) / n_man:.0%})")
    print(f"solo-error (pendientes de reintento): {len(solo_error)}")
    if huerfanas:
        print(f"  ! {len(huerfanas)} ids fuera del manifiesto "
              f"(p.ej. {huerfanas[:3]})")

    # ---- sesgo por maestro (partición aleatoria => comparable) ----
    print("\nplay-rate por maestro y tier (n):")
    por = defaultdict(Counter)
    for f in filas_out:
        alias = (f["maestro"] or "?").split("/")[-1]
        clave = (alias, f["tier"] or "?")
        por["n"][clave] += 1
        if f["contact"] and f["contact_type"] == "play":
            por["play"][clave] += 1
        if f["visibility"] == "poor":
            por["poor"][clave] += 1
    maestros = sorted({k[0] for k in por["n"]})
    tiers = sorted({k[1] for k in por["n"]})
    for ma in maestros:
        partes = []
        for t in tiers:
            n = por["n"][(ma, t)]
            if not n:
                continue
            pr = por["play"][(ma, t)] / n
            partes.append(f"{t}: {pr:.0%} ({n})")
        poor = sum(por["poor"][(ma, t)] for t in tiers)
        print(f"  {ma:26s} {' · '.join(partes)} · poor {poor}")

    # ---- acuerdo con el segundo lector (semillas dobles) ----
    seg = DG / "etiquetas_segundo_lector.jsonl"
    if seg.exists():
        pares = ac = 0
        for x in seg.read_text(encoding="utf-8").splitlines():
            if not x.strip():
                continue
            s = json.loads(x)
            p = mejores.get(s["id"])
            if p and not s.get("error"):
                pares += 1
                if bool(p.get("contact")) == bool(s.get("contact")) and \
                        p.get("contact_type") == s.get("contact_type"):
                    ac += 1
        if pares:
            print(f"\nsemillas dobles: {ac}/{pares} acuerdo "
                  f"contact+tipo ({ac / pares:.0%})")
    print(f"\nguardado: {SALIDA}")


if __name__ == "__main__":
    main()
