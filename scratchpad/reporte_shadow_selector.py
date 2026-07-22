"""Reporte SHADOW del selector in-rally sobre partidos históricos (P1.5).

Por partido: fuente de fronteras, sondas legacy vs cuántas caen fuera de
rally (shadow), y qué seleccionaría in-rally. Criterio de aceptación del
plan: las 11/11 sondas inter-rally de seg1 quedan excluidas; las válidas
dentro de rally se conservan.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import rally_intervals as ri          # noqa: E402
import video_judge as vj              # noqa: E402

PARTIDOS = {
    "p1 (20260712)": "out/scout_20260712_p1",
    "p2 (20260712)": "out/scout_20260712_p2",
    "seg1 (20260720)": "out/scout_20260720_kh_seg1",
}
RAIZ = Path(__file__).resolve().parents[1]

for nombre, out in PARTIDOS.items():
    ruta = RAIZ / out / "scouting_data_enriched.json"
    if not ruta.exists():
        print(f"\n== {nombre}: sin enriched, salto ==")
        continue
    e = json.loads(ruta.read_text(encoding="utf-8"))
    fps = e["fps"]
    fronteras = ri.construir_intervalos_auditables(e)
    ivs = fronteras["intervalos"]

    legacy, _ = vj.seleccionar_ventanas(e, 15, 15, fps)
    shadow, ps = vj.seleccionar_ventanas(e, 15, 15, fps,
                                         probe_scope="shadow",
                                         intervalos=ivs)
    inrally, pi = vj.seleccionar_ventanas(e, 15, 15, fps,
                                          probe_scope="in-rally",
                                          intervalos=ivs)
    s_legacy = [w["frame"] for w in legacy if w["tipo"] == "sonda"]
    s_shadow = [w for w in shadow if w["tipo"] == "sonda"]
    fuera = [w["frame"] for w in s_shadow if w.get("shadow_in_rally") is False]
    s_in = [w["frame"] for w in inrally if w["tipo"] == "sonda"]

    print(f"\n== {nombre} ==")
    print(f"  fronteras: {fronteras['source']} ({len(ivs)} intervalos) · "
          f"diag {fronteras['diagnostics']}")
    print(f"  sondas legacy: {len(s_legacy)} → fuera de rally: {len(fuera)} "
          f"({sorted(fuera)})")
    print(f"  sondas in-rally: {len(s_in)} → {sorted(s_in)}")
    d = pi["probe_diag"]
    print(f"  diag in-rally: rechazadas_fuera={d['n_rejected_outside_rally']} "
          f"cerca_de_toque={d['n_rejected_near_touch']} "
          f"sin_candidata={d['n_rejected_without_candidate']}")
