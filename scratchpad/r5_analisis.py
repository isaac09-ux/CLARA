# -*- coding: utf-8 -*-
"""r5_analisis.py — R5 de VISIÓN: consistencia de un juez, medida en serio.

Por qué no es "barajar el orden": en el examen por frames cada ventana es
una llamada de API INDEPENDIENTE (no hay contexto entre ventanas), así que
permutar el orden no cambia ni un byte del input — sería un no-op
disfrazado de prueba. El R5-texto de julio SÍ barajaba de verdad (el orden
dentro de un mismo reporte cambiaba el input). Aquí el análogo honesto son
dos pruebas distintas:

  (a) REPETICIÓN  — mismos frames, otra corrida  → varianza de muestreo
  (b) DESFASE     — frames corridos medio paso   → robustez a QUÉ 12
      fotogramas le tocaron (frames_desfasados.py). Un score que no
      sobrevive el desfase era suerte de tubería, no capacidad.

Reporta, por par de corridas: flip-rate global, flips que CUESTAN (los que
cambian el acierto contra la verdad congelada) y el detalle por ventana.
Un juez con 21/22 y 20% de flip no es mejor que uno con 18/22 estable —
es un volado con buena racha, y esta tabla lo enseña.

Uso: r5_analisis.py slug=tag,tag2 [slug2=tag,tag2 ...]
  p.ej.  r5_analisis.py qwen38-max-preview=v3hd2,v3hd3,v3hdF
"""
import json
import sys
from itertools import combinations
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
BASE = RAIZ / "out/scout_20260712_p1"
sys.stdout.reconfigure(encoding="utf-8")

# Verdad congelada — MISMA fuente que el scorer oficial (capas válidas:
# _ronda2_fps_correcto + _sondas_verdad_humana; las de nivel superior son
# la capa zombie anulada).
d = json.loads((RAIZ / "scratchpad/vara_v3_verdad_humana.json")
               .read_text(encoding="utf-8"))
VERDAD = {}
for capa in ("_ronda2_fps_correcto", "_sondas_verdad_humana"):
    for k, v in d.get(capa, {}).items():
        VERDAD[k] = v["clase"] == "JUEGO"
assert sum(VERDAD.values()) == 11 and len(VERDAD) == 22, "batería no es 11/11"


def vector(slug, tag):
    f = BASE / f"careo_frames_{slug}_{tag}.json"
    if not f.exists():
        return None
    casos = json.loads(f.read_text(encoding="utf-8")).get("casos", {})
    if any(isinstance(r, dict) and r.get("CIEGO") for r in casos.values()):
        print(f"  ⚠ {slug}_{tag}: marcado CIEGO — ficha nula, no se analiza")
        return None
    return {w: r["contact"] for w, r in casos.items()
            if isinstance(r, dict) and isinstance(r.get("contact"), bool)}


def score(v):
    return sum(1 for w, t in VERDAD.items() if v.get(w) is t)


def main():
    for arg in sys.argv[1:]:
        slug, _, tags = arg.partition("=")
        tags = [t for t in tags.split(",") if t]
        vecs = {t: vector(slug, t) for t in tags}
        vecs = {t: v for t, v in vecs.items() if v}
        if len(vecs) < 2:
            print(f"\n### {slug}: hacen falta ≥2 corridas presentes "
                  f"(hay {list(vecs)})")
            continue
        print(f"\n### {slug}")
        for t, v in vecs.items():
            falt = 22 - len(v)
            print(f"  {t:<8} {score(v)}/22"
                  + (f"  ({falt} sin respuesta)" if falt else ""))
        print(f"  {'par':<18}{'flip':>8}{'flips que cuestan':>20}")
        for a, b in combinations(vecs, 2):
            va, vb = vecs[a], vecs[b]
            comunes = [w for w in VERDAD if w in va and w in vb]
            flips = [w for w in comunes if va[w] != vb[w]]
            # "cuesta" = el flip cambia acertar/fallar contra la verdad
            cuestan = [w for w in flips
                       if (va[w] is VERDAD[w]) != (vb[w] is VERDAD[w])]
            pct = 100 * len(flips) / len(comunes) if comunes else 0
            print(f"  {a}↔{b:<10} {len(flips):>2}/{len(comunes)} "
                  f"({pct:4.1f}%) {len(cuestan):>10}"
                  + ("   ← >10%: REPRUEBA R5" if pct > 10 else ""))
            for w in flips:
                marca = "cuesta" if w in cuestan else "empata"
                print(f"      {w:<20} {a}={va[w]!s:<5} {b}={vb[w]!s:<5} "
                      f"verdad={'JUEGO' if VERDAD[w] else 'CHATARRA':<8} {marca}")


if __name__ == "__main__":
    main()
