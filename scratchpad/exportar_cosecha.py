# -*- coding: utf-8 -*-
"""
exportar_cosecha.py — manifiesto de las ventanas RESCATADAS con cal
permisiva (runs out/cosecha_*).

Va a un manifiesto APARTE (manifiesto_cosecha.jsonl) para no contaminar
el corpus congelado de la ola. Cada fila lleva la misma forma que el
manifiesto original + "_sin_geometria": true, para que nadie confunda
estas ventanas con material de scouting geométricamente válido.

Uso: exportar_cosecha.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
SALIDA = RAIZ / "scratchpad" / "manifiesto_cosecha.jsonl"

# vista por video, según el censo del manifiesto original
VISTA = {"20260721_kioto_vs_hormigas": "detras",
         "20260720_seg": "detras", "20260722_tokio": "detras",
         "20260529_195308": "gradas"}


def vista_de(video):
    for pref, v in VISTA.items():
        if video and pref in video:
            return v
    return "?"


filas = []
for d in sorted((RAIZ / "out").glob("cosecha_*")):
    enr = d / "scouting_data_enriched.json"
    if not enr.exists():
        print(f"{d.name}: sin enriched (¿falta touch_machine?)")
        continue
    data = json.loads(enr.read_text(encoding="utf-8"))
    video = Path(data.get("video") or "").name
    fps = data.get("fps") or 30.0
    toques = [t for t in (data.get("touches") or [])
              if t.get("source") in (None, "visual")]
    # Sin polígono entran balones de las CANCHAS DEL FONDO. Los runs con
    # cal buena del mismo partido (segC/segE) nunca vieron balón sobre
    # y≈358; marcamos lo que quede arriba de ese umbral como dudoso
    # (auditoría 2026-08-03: 20% en segA, 9% en segB).
    Y_FONDO = 380
    bt = {int(b["frame"]): b.get("img_y")
          for b in (data.get("ball_track") or [])}
    for i, t in enumerate(toques):
        y = bt.get(int(t["frame"]))
        filas.append({
            "id": f"{d.name}:t{i}",
            "out": d.name, "video": video, "frame": int(t["frame"]),
            "fps": fps, "tier": "C", "vista": vista_de(video),
            "track_id": t.get("track_id"),
            "gate": t.get("gate"), "label": t.get("label"),
            "img_y": y,
            "_zona_dudosa": bool(y is not None and y < Y_FONDO),
            "_sin_geometria": True,
        })
    print(f"{d.name}: {len(toques)} ventanas · vista {vista_de(video)} "
          f"· {data.get('duration_min', 0):.1f} min")

if not filas:
    sys.exit("\nsin ventanas: corre touch_machine sobre los out/cosecha_*")

SALIDA.write_text("\n".join(json.dumps(f, ensure_ascii=False)
                            for f in filas) + "\n", encoding="utf-8")
print(f"\nTOTAL: {len(filas)} ventanas -> {SALIDA.name}")
print("  por vista:", dict(Counter(f["vista"] for f in filas)))
print("  con jugadora atribuida:",
      sum(1 for f in filas if f.get("track_id") is not None))
print("\nSiguiente: cosecha de frames (12 @ ±1.5s) y etiquetado con qwen "
      "(Gemini sin crédito).")
