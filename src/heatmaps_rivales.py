"""
heatmaps_rivales — PNG cenital de densidad POR JUGADORA rival (fase M3 de
Minerva, 2026-07-08).

Para cada track FINAL con dorsal leído (identity.number) genera
`heatmap_track_<id>_j<dorsal>.png` en la carpeta del run. Minerva (LUCIA)
los embebe en el plan de partido vía ingest_log — sin contrato nuevo:
solo aparecer junto al enriched.

Retroactivo por diseño: corre sobre cualquier out/scout_* ya existente.

    python src/heatmaps_rivales.py out/scout_093011_v2 [out/scout_...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from birdseye import render_heatmap  # noqa: E402


def generar(scout_dir):
    scout_dir = Path(scout_dir)
    enriched = scout_dir / "scouting_data_enriched.json"
    if not enriched.exists():
        enriched = scout_dir / "scouting_data.json"
    if not enriched.exists():
        print(f"[heatmaps] {scout_dir}: sin scouting_data — se salta")
        return 0
    data = json.loads(enriched.read_text(encoding="utf-8"))
    if not data.get("track_samples"):
        print(f"[heatmaps] {scout_dir}: sin track_samples — se salta")
        return 0
    hechos = 0
    for t in data.get("tracks", []):
        num = (t.get("identity") or {}).get("number")
        if num is None:
            continue
        out = scout_dir / f"heatmap_track_{t['id']}_j{num}.png"
        render_heatmap(data, out_path=str(out), source="players",
                       track_ids=[t["id"]])
        hechos += 1
    print(f"[heatmaps] {scout_dir.name}: {hechos} heatmaps por dorsal")
    return hechos


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    total = sum(generar(d) for d in sys.argv[1:])
    print(f"[heatmaps] total: {total}")
