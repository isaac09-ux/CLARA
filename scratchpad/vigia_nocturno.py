# -*- coding: utf-8 -*-
"""Vigía del turno nocturno 2026-07-30: duerme en ciclos de 10 min y SALE
(con razón impresa) cuando haya que actuar. La salida del proceso es la
campana que despierta a Claude para el cierre de la ola."""
import json
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
DG = RAIZ / "dataset_gemma"
FRAMES = DG / "frames"
ARCHIVOS = ["etiquetas_maestro.jsonl", "etiquetas_maestro_b.jsonl",
            "etiquetas_qwen_paralelo.jsonl", "etiquetas_mimo_paralelo.jsonl"]


def estado():
    v2 = sum(1 for d in FRAMES.iterdir()
             if d.is_dir() and (d / "f11.jpg").exists())
    buenas, con_error = set(), set()
    mtime_max = 0.0
    for nombre in ARCHIVOS:
        ruta = DG / nombre
        if not ruta.exists():
            continue
        mtime_max = max(mtime_max, ruta.stat().st_mtime)
        for x in ruta.read_text(encoding="utf-8").splitlines():
            if not x.strip():
                continue
            try:
                f = json.loads(x)
            except json.JSONDecodeError:
                continue
            (con_error if f.get("error") else buenas).add(f["id"])
    solo_err = len(con_error - buenas)
    edad_min = (time.time() - mtime_max) / 60 if mtime_max else 999
    disco_gb = shutil.disk_usage("C:\\").free / 1e9
    return v2, len(buenas), solo_err, edad_min, disco_gb


def main():
    v2_prev = -1
    estable = 0
    while True:
        v2, buenas, solo_err, edad_min, disco_gb = estado()
        hora = datetime.now().strftime("%H:%M")
        print(f"[{hora}] packs v2={v2} buenas={buenas} soloerr={solo_err} "
              f"frescura={edad_min:.0f}min disco={disco_gb:.1f}GB",
              flush=True)
        estable = estable + 1 if v2 == v2_prev else 0
        v2_prev = v2
        if estable >= 2 and buenas + solo_err >= v2:
            print("RAZON: OLA COMPLETA (cosecha estable y toda ventana "
                  "tiene dictamen o error terminal)", flush=True)
            return
        if edad_min > 30:
            print("RAZON: STALL (30 min sin escrituras de etiquetas)",
                  flush=True)
            return
        if disco_gb < 1.5:
            print("RAZON: DISCO CRITICO", flush=True)
            return
        h = datetime.now()
        tope = int(os.environ.get("VIGIA_TOPE_HORA", "8"))
        if tope <= h.hour < 12:
            print(f"RAZON: FALLBACK HORARIO {tope}:00", flush=True)
            return
        time.sleep(600)


if __name__ == "__main__":
    main()
