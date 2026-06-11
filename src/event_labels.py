#!/usr/bin/env python3
"""event_labels.py v0.2 — Bootstrap de labels para Precise Event Spotting.

Alineado con el dataset VolleyVision (7 clases) y preparado para exportar a
entrenamiento E2E-Spot / T-DEED en Google Colab.

Clases VolleyVision:
  1. SERVE (saque)
  2. RECEPTION (recepción del saque)
  3. SET (colocada)
  4. ATTACK (remate/ataque)
  5. BLOCK (bloqueo)
  6. DIG (defensa de remate)
  7. FREEBALL (pase fácil o toque no clasificado)

Uso:
    python event_labels.py results/scouting_data_enriched.json --format e2espot
"""

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

VERSION = "0.2"

# ─── Taxonomía VolleyVision ───────────────────────────────────────────

class VolleyVision:
    SERVE = "serve"
    RECEPTION = "reception"
    SET = "set"
    ATTACK = "attack"
    BLOCK = "block"
    DIG = "dig"
    FREEBALL = "freeball"
    
    CLASSES = [SERVE, RECEPTION, SET, ATTACK, BLOCK, DIG, FREEBALL]
    
    @classmethod
    def get_id(cls, label):
        try:
            return cls.CLASSES.index(label)
        except ValueError:
            return -1

# ─── Lógica de Heurística (Weak Labels) ────────────────────────────────

def touches_to_events(touches, label_heuristics=True):
    """
    Convierte `touches[]` en eventos pre-clasificados usando la heurística de
    contexto de rally.
    """
    events = []
    
    # Agrupar por rally para tener contexto secuencial
    rallies = {}
    for t in touches:
        rid = t.get("rally_id", 0)
        if rid not in rallies:
            rallies[rid] = []
        rallies[rid].append(t)
        
    for rid, r_touches in rallies.items():
        r_touches.sort(key=lambda x: x["frame"])
        
        for i, t in enumerate(r_touches):
            label = VolleyVision.FREEBALL # Default
            
            if label_heuristics:
                seq = t.get("seq_in_rally", i)
                
                if seq == 0:
                    label = VolleyVision.SERVE
                elif seq == 1:
                    # El primer toque tras el saque suele ser recepción
                    label = VolleyVision.RECEPTION
                elif seq == 2:
                    # El segundo toque suele ser colocada (set)
                    label = VolleyVision.SET
                elif seq == 3:
                    # El tercer toque suele ser ataque
                    label = VolleyVision.ATTACK
                else:
                    # A partir de aquí es más complejo, pero si es el 1º tras pasar la red...
                    # Por ahora lo dejamos en FREEBALL para revisión manual
                    label = VolleyVision.FREEBALL

            events.append({
                "frame": int(t["frame"]),
                "label": label,
                "track_id": t.get("track_id"),
                "rally_id": rid,
                "seq_in_rally": t.get("seq_in_rally", i)
            })
            
    return sorted(events, key=lambda x: x["frame"])


# ─── Exporters ─────────────────────────────────────────────────────────

def to_e2espot(data, events, video_name=None):
    """Genera la entrada para un video en el formato E2E-Spot."""
    fps, num_frames = _meta(data)
    entry = {
        "video": video_name or data.get("video") or "video",
        "num_frames": num_frames,
        "num_events": len(events),
        "fps": round(fps, 3),
        "events": [
            {
                "frame": e["frame"], 
                "label": e["label"],
                "label_id": VolleyVision.get_id(e["label"]),
                "comment": f"track_{e['track_id']} rally_{e['rally_id']}"
            }
            for e in events
        ],
    }
    return entry

def export_for_colab(data, events, scouting_path, export_dir="colab_training"):
    """
    Prepara la estructura de carpetas para llevarnos el dataset a Google Colab.
    """
    export_path = Path(export_dir)
    export_path.mkdir(parents=True, exist_ok=True)
    
    video_name = data.get("video", scouting_path.stem)
    
    # 1. Guardar metadatos de clases
    classes_file = export_path / "classes.json"
    with open(classes_file, "w") as f:
        json.dump({"classes": VolleyVision.CLASSES}, f, indent=2)
        
    # 2. Generar labels en formato E2E-Spot
    labels_dir = export_path / "labels"
    labels_dir.mkdir(exist_ok=True)
    
    e2e_data = [to_e2espot(data, events, video_name)]
    labels_file = labels_dir / f"{video_name}_labels.json"
    with open(labels_file, "w") as f:
        json.dump(e2e_data, f, indent=2)
        
    print(f"🚀 [colab] Dataset preparado en: {export_dir}")
    print(f"  - Clases: {len(VolleyVision.CLASSES)}")
    print(f"  - Eventos: {len(events)}")
    print(f"  - Instrucción: Sube esta carpeta a tu Google Drive para el notebook T4.")


# ─── Utilidades ───────────────────────────────────────────────────────

def _meta(data):
    fps = data.get("fps", 60.0)
    num_frames = data.get("num_frames")
    if not num_frames and data.get("duration_s"):
        num_frames = int(round(float(data["duration_s"]) * float(fps)))
    return float(fps), int(num_frames or 0)

def label_histogram(events):
    return dict(Counter(e["label"] for e in events))


# ─── Orquestación ────────────────────────────────────────────────────

def run(scouting_path, out_format="both", export_colab=False):
    import device_utils
    device_utils.enable_utf8_stdout()
    
    scouting_path = Path(scouting_path)
    if not scouting_path.exists():
        print(f"❌ No existe: {scouting_path}")
        return

    with open(scouting_path) as f:
        data = json.load(f)

    touches = data.get("touches")
    if not touches:
        print("⚠ El JSON no tiene `touches`. Ejecuta primero touch_machine.py.")
        return

    events = touches_to_events(touches)
    hist = label_histogram(events)
    
    print(f"▸ bootstrapping events: {len(events)}")
    print(f"▸ weak labels distribution: {hist}")

    stem = scouting_path.stem.replace("_enriched", "")
    
    if out_format in ("e2espot", "both"):
        p = scouting_path.with_name(f"{stem}_e2espot.json")
        with open(p, "w") as f:
            json.dump([to_e2espot(data, events)], f, indent=2)
        print(f"✓ {p}")
        
    if export_colab:
        export_for_colab(data, events, scouting_path)

    print("\n💡 Tip: Revisa los labels en un visualizador antes de entrenar.")


def main():
    p = argparse.ArgumentParser(description=f"event_labels v{VERSION}")
    p.add_argument("scouting_json", help="*_enriched.json de touch_machine")
    p.add_argument("--format", choices=["e2espot", "none"], default="e2espot")
    p.add_argument("--colab", action="store_true", help="Exportar estructura para Colab")
    args = p.parse_args()
    
    run(args.scouting_json, args.format, export_colab=args.colab)

if __name__ == "__main__":
    main()
