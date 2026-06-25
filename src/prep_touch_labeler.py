#!/usr/bin/env python3
"""
prep_touch_labeler.py — genera las entradas que el labeler touch_gt.py necesita
(estela del balón + cajas de jugadoras) a partir de una corrida de CLARA.

touch_gt.py (el etiquetador manual de toques) toma:
  --ball-csv     frame,x,y[,conf]                    (estela del balón)
  --players-csv  frame,track_id,x1,y1,x2,y2          (cajas con id)
Este script saca ambos del scouting_data.json (ball_track) y raw_tracks.json
(bbox por sample) de una carpeta de salida de CLARA, para que solo etiquetes
sobre overlays buenos (el quiebre de la estela = el contacto).

Uso:
    python src/prep_touch_labeler.py out/test_wa0006_30s
    # -> out/test_wa0006_30s/ball.csv y players.csv
    # luego:
    python touch_gt.py --video <clip> --ball-csv out/test_wa0006_30s/ball.csv \
        --players-csv out/test_wa0006_30s/players.csv --out touch_gt.json
"""
import sys
import csv
import json
from pathlib import Path


def prep(out_dir):
    out = Path(out_dir)
    sc = json.loads((out / "scouting_data.json").read_text(encoding="utf-8"))
    ball_track = sc.get("ball_track") or []

    ball_csv = out / "ball.csv"
    with open(ball_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "y", "conf"])
        for b in sorted(ball_track, key=lambda d: d["frame"]):
            w.writerow([b["frame"], round(b["img_x"], 1), round(b["img_y"], 1),
                        round(float(b.get("conf", 1.0)), 3)])
    print(f"✓ {ball_csv}  ({len(ball_track)} posiciones de balón)")

    players_csv = out / "players.csv"
    rt_path = out / "raw_tracks.json"
    n = 0
    with open(players_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "track_id", "x1", "y1", "x2", "y2"])
        if rt_path.exists():
            rt = json.loads(rt_path.read_text(encoding="utf-8"))
            for tid, samples in rt.items():
                for s in samples:
                    bb = s.get("bbox")
                    if bb and s.get("frame") is not None:
                        w.writerow([int(s["frame"]), int(tid),
                                    round(bb[0], 1), round(bb[1], 1),
                                    round(bb[2], 1), round(bb[3], 1)])
                        n += 1
    print(f"✓ {players_csv}  ({n} cajas de jugadoras"
          f"{' — sin raw_tracks.json' if not rt_path.exists() else ''})")
    return str(ball_csv), str(players_csv)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    if len(sys.argv) < 2:
        print("uso: python src/prep_touch_labeler.py <carpeta_out_de_CLARA>")
        sys.exit(1)
    prep(sys.argv[1])
