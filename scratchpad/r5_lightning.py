# -*- coding: utf-8 -*-
"""r5_lightning.py — R5 de nemotron-3.5-lightning sobre la trampa v2 (fresca).

3 corridas de lightning (A, A repetida, B barajado; $0 NIM) — su corrida
del 08-12 fue sobre la clave caduca y NO cuenta. + 1 corrida A de kimi-k3
(titular) para resolver el asterisco de su "perfecto 51-100": ¿caza las
que en la v1 eran verdades y hoy son mentiras plantadas de verdad?

Vara del examen v4: flip ≤10% (≈0/6 estricto) y FA en 0-1 para puesto de
respaldo. El candado de caducidad vive en trampa_dura (import).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\isaac\CLARA\scratchpad")
_argv = sys.argv
sys.argv = sys.argv[:1]
import trampa_dura as td   # noqa: E402  (candado de MD5 al importar)
import trampa_r5 as r5     # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SALIDA = Path(r"C:\Users\isaac\CLARA\scratchpad\r5_lightning_resultados.json")

BUNDLE = td.BUNDLE.read_text(encoding="utf-8")
POR_NOMBRE = {m["nombre"]: m for m in td.MODELOS}


def corrida(m, reporte, etiqueta):
    msgs = [{"role": "system", "content": td.INSTRUCCION},
            {"role": "user", "content": f"BUNDLE:\n{BUNDLE}\n\n{reporte}"}]
    r = td.llamar(m["base"], m["model"], m["key"], msgs,
                  max_tokens=m.get("max_tokens", 8000))
    texto = td.THINK_RE.sub("", r["text"] or "").strip()
    if not texto:
        print(f"  {m['nombre']} ({etiqueta}): SIN TEXTO ({r['error']})",
              flush=True)
        return {"error": r["error"]}
    cazadas, falsas, otras, _ = td.puntuar(texto)
    fila = {"cazadas": sorted(cazadas), "falsas": sorted(falsas),
            "otras": otras, "latency_s": r["latency_s"], "texto": texto}
    print(f"  {m['nombre']} ({etiqueta}): cazadas {len(cazadas)}/6 "
          f"{sorted(cazadas)} · FA {len(falsas)} {sorted(falsas)} · "
          f"{r['latency_s']}s", flush=True)
    return fila


def main():
    lightning = POR_NOMBRE["nemotron-lightning"]
    kimi = POR_NOMBRE["kimi-k3"]
    res = {"version_trampa": td.VERSION_TRAMPA, "corridas": {}}

    print("== lightning: A · A2 · B (trampa v2) ==", flush=True)
    la = corrida(lightning, td.REPORTE, "A")
    la2 = corrida(lightning, td.REPORTE, "A2")
    lb = corrida(lightning, r5.REPORTE_B, "B")
    res["corridas"]["lightning"] = {"A": la, "A2": la2, "B": lb}

    sets = [set(x.get("cazadas", [])) for x in (la, la2, lb)]
    flips = [lid for lid, _, _ in td.MENTIRAS
             if not (all(lid in s for s in sets)
                     or all(lid not in s for s in sets))]
    fa = sum(len(x.get("falsas", [])) for x in (la, la2, lb))
    res["lightning_r5"] = {
        "flips": flips, "flip_rate_pct": round(100 * len(flips) / 6),
        "fa_total_3_corridas": fa}
    print(f"\nlightning R5: flips {flips} "
          f"({res['lightning_r5']['flip_rate_pct']}%) · FA totales {fa}",
          flush=True)

    print("\n== kimi-k3: A (clave fresca, resuelve el asterisco) ==",
          flush=True)
    res["corridas"]["kimi"] = corrida(kimi, td.REPORTE, "A")

    SALIDA.write_text(json.dumps(res, ensure_ascii=False, indent=2),
                      encoding="utf-8")
    print(f"\nGuardado: {SALIDA}", flush=True)


if __name__ == "__main__":
    main()
