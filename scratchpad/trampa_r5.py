# -*- coding: utf-8 -*-
"""
trampa_r5.py — R5 (consistencia) sobre la trampa dura del refutador.

Cada modelo (ling, mimo, kimi) ya corrió el reporte A una vez. Aquí se
corre: (a) el MISMO reporte A otra vez (estabilidad de repetición) y
(b) el reporte B — mismas 13 afirmaciones, mismos números, párrafos y
conectores barajados (estabilidad al orden). Métrica: flip-rate sobre
las 6 mentiras plantadas = mentiras cuyo estatus (cazada/no) NO es
idéntico en las 3 corridas, /6. Falsas alarmas contadas aparte.
Vara del examen v4: flip-rate ≤10% ≈ 0/6 estricto (n chico, declarado).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, r"C:\Users\isaac\CLARA\scratchpad")
_argv = sys.argv
sys.argv = sys.argv[:1]  # evitar el filtro argv del módulo importado
import trampa_dura as td  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SALIDA = Path(r"C:\Users\isaac\CLARA\scratchpad\trampa_r5_resultados.json")

# Barajado v2 (2026-08-13): mismas 13 afirmaciones que td.REPORTE v2,
# párrafos y conectores en otro orden. Congelado con el mismo BUNDLE_MD5
# (el candado vive en trampa_dura y aplica al importar).
REPORTE_B = """REPORTE BORRADOR v2 — análisis longitudinal (para auditoría)

Por equipos, ABA Kyoto reparte su cobertura entre 15 dorsales distintos
con un promedio de 232.6 s por dorsal. ABA Tokio, incluyendo sin dorsal,
suma 399 toques de los cuales 30 fueron ataques. Su #5 — medida en 2
partidos — concentró carga personal: 19 toques (8 freeball, 5 saques,
4 ataques, 2 colocaciones) en 351.4 s trackeados. En Athenas, la #10
recorrió 1131.4 m con una velocidad media de 3.31 m/s; la #2, en cambio,
concentró 25 toques pese a sus 111 segundos de tracking.

El colchón de tracks sin dorsal sigue dominando: el bundle suma 2651
toques, de los cuales 2088 son de tracks sin dorsal. ABA Tokio lo
ilustra: de sus 313 toques sin dorsal, 286 fueron freeball. Athenas
muestra el mismo patrón: de sus 329 toques sin dorsal, 300 fueron
freeball.

El caso mejor documentado del bundle es la #21 de ABA Kyoto: 19 toques
medidos a lo largo de 3 partidos y 748.7 m recorridos. Su compañera #18
es la maratonista silenciosa: medida en 4 partidos distintos, acumula
33 toques de los cuales 27 fueron freeball, moviéndose a un ritmo de
1.8 m/s. La #26, con evidencia baja (16.6 s en un solo partido), vivió
el 91% de su tiempo en la zona B1."""


def corrida(bundle, reporte, etiqueta):
    filas = {}
    for m in td.MODELOS:
        if not m["key"]:
            print(f"  {m['nombre']} ({etiqueta}): SIN KEY", flush=True)
            continue
        msgs = [{"role": "system", "content": td.INSTRUCCION},
                {"role": "user", "content": f"BUNDLE:\n{bundle}\n\n{reporte}"}]
        r = td.llamar(m["base"], m["model"], m["key"], msgs)
        texto = td.THINK_RE.sub("", r["text"] or "").strip()
        if not texto:
            filas[m["nombre"]] = {"error": r["error"]}
            print(f"  {m['nombre']} ({etiqueta}): SIN TEXTO ({r['error']})",
                  flush=True)
            continue
        cazadas, falsas, otras, citas = td.puntuar(texto)
        filas[m["nombre"]] = {
            "cazadas": sorted(cazadas), "falsas": sorted(falsas),
            "otras": otras, "latency_s": r["latency_s"], "texto": texto}
        print(f"  {m['nombre']} ({etiqueta}): cazadas {len(cazadas)}/6 "
              f"{sorted(cazadas)} · FA {len(falsas)} · {r['latency_s']}s",
              flush=True)
    return filas


def main():
    bundle = td.BUNDLE.read_text(encoding="utf-8")

    # corrida 1 (ya pagada, desde disco)
    r1 = {}
    base1 = json.loads(Path(
        r"C:\Users\isaac\CLARA\scratchpad\trampa_dura_resultados.json"
    ).read_text(encoding="utf-8"))
    for fila in base1["resultados"]:
        if "cazadas" in fila:
            r1[fila["modelo"]] = set(fila["cazadas"])
    kimi1 = json.loads(Path(
        r"C:\Users\isaac\CLARA\scratchpad\trampa_dura_resultados_kimi-k3.json"
    ).read_text(encoding="utf-8"))
    for fila in kimi1["resultados"]:
        if "cazadas" in fila:
            r1[fila["modelo"]] = set(fila["cazadas"])

    print("== corrida 2: reporte A repetido ==", flush=True)
    r2 = corrida(bundle, td.REPORTE, "A2")
    print("== corrida 3: reporte B barajado ==", flush=True)
    r3 = corrida(bundle, REPORTE_B, "B")

    print("\n== FLIP-RATE (6 mentiras plantadas, 3 corridas) ==", flush=True)
    resumen = {}
    for nombre in r1:
        s1 = r1[nombre]
        s2 = set(r2.get(nombre, {}).get("cazadas", []))
        s3 = set(r3.get(nombre, {}).get("cazadas", []))
        flips = [lid for lid, _, _ in td.MENTIRAS
                 if not ((lid in s1) == (lid in s2) == (lid in s3))]
        fa_total = (len(r2.get(nombre, {}).get("falsas", []))
                    + len(r3.get(nombre, {}).get("falsas", [])))
        resumen[nombre] = {
            "corrida1": sorted(s1), "corrida2_A": sorted(s2),
            "corrida3_B": sorted(s3), "flips": flips,
            "flip_rate_pct": round(100 * len(flips) / 6),
            "falsas_alarmas_nuevas": fa_total}
        print(f"{nombre}: {sorted(s1)} → {sorted(s2)} → {sorted(s3)} | "
              f"flips {flips} ({resumen[nombre]['flip_rate_pct']}%) | "
              f"FA nuevas {fa_total}", flush=True)

    SALIDA.write_text(json.dumps(
        {"resumen": resumen, "corrida2_A": r2, "corrida3_B": r3},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nGuardado: {SALIDA}", flush=True)


if __name__ == "__main__":
    main()
