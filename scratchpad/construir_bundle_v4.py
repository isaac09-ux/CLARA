# -*- coding: utf-8 -*-
"""
construir_bundle_v4.py — bundle v4 de Alba: el v2 completo + las 805
ventanas de la cosecha de rescate segA/segB (2026-08-03).

Reglas:
  - Las 805 van TODAS a train: su video (20260721_kioto_vs_hormigas)
    ya es video de train en el split v2 -> repartirlas tocaría val/test
    con segmentos del mismo partido (fuga). Cero cambio en val/test:
    el gate sigue midiendo lo mismo que con v2.
  - Solo entran ventanas con las 12 imágenes completas (lección del
    KeyError de madrugada en sanity_empleo_a).
  - Llevan _sin_geometria=true y _zona_dudosa en la fila: quien lea el
    bundle sabe qué puede y qué no (entrenar percepción sí, LUCIA no).
  - Frames byte-idénticos: se copian del zip v2 y de frames_cosecha sin
    recomprimir (ZIP_STORED, igual que v2).
"""
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
DG = RAIZ / "dataset_gemma"
ORIG = DG / "alba_v2_bundle.zip"
DEST = DG / "alba_v4_bundle.zip"
FRAMES_COSECHA = DG / "frames_cosecha"
MANIFIESTO = RAIZ / "scratchpad" / "manifiesto_cosecha.jsonl"

VIDEO_COSECHA = "20260721_kioto_vs_hormigas"   # train en el split v2


def main():
    assert not DEST.exists(), f"{DEST} ya existe — bórralo a mano si quieres rehacerlo"

    # ---- 1. etiquetas de la cosecha (dedup por id, sin errores) ----
    filas = {}
    errs = 0
    for f in sorted(DG.glob("etiquetas_cosecha_qwen*.jsonl")):
        for x in f.read_text(encoding="utf-8").splitlines():
            if not x.strip():
                continue
            try:
                j = json.loads(x)
            except Exception:
                continue
            if j.get("error"):
                errs += 1
            else:
                filas[j["id"]] = j
    print(f"cosecha: {len(filas)} etiquetadas únicas · {errs} errores de API")

    man = {}
    for x in MANIFIESTO.read_text(encoding="utf-8").splitlines():
        if x.strip():
            j = json.loads(x)
            man[j["id"].replace(":", "_")] = j

    # ---- 2. filtro: 12 imágenes completas + manifiesto presente ----
    nuevas = []
    sin_frames, sin_man = [], []
    for wid, j in sorted(filas.items()):
        m = man.get(wid)
        if m is None:
            sin_man.append(wid)
            continue
        d = FRAMES_COSECHA / wid
        if not all((d / f"f{i}.jpg").exists() for i in range(12)):
            sin_frames.append(wid)
            continue
        assert m["video"].startswith(VIDEO_COSECHA), \
            f"{wid}: video inesperado {m['video']} — revisa el split antes de seguir"
        nuevas.append({
            "id": wid,
            "video": m["video"],
            "tier": m.get("tier"),
            "vista": m.get("vista"),
            "maestro": j.get("modelo"),
            "_sin_geometria": True,
            "_zona_dudosa": bool(m.get("_zona_dudosa")),
            "target": {
                "contact": j.get("contact"),
                "contact_type": j.get("contact_type"),
                "action": j.get("action"),
                "visibility": j.get("visibility"),
                "description": j.get("description"),
            },
        })
    print(f"entran: {len(nuevas)} · sin frames completos: {len(sin_frames)}"
          f" · sin manifiesto: {len(sin_man)}")
    if sin_frames[:5]:
        print("   ej. sin frames:", sin_frames[:5])
    clases = Counter(n["target"]["contact_type"] or "none" for n in nuevas)
    print(f"clases de la cosecha que entra: {dict(clases)}")

    # ---- 3. splits del v2 + train aumentado ----
    z = zipfile.ZipFile(ORIG)
    splits = {}
    for b in ("train", "val", "test"):
        splits[b] = [json.loads(x)
                     for x in z.read(f"{b}.jsonl").decode("utf-8").splitlines()
                     if x.strip()]
    ya = {r["id"] for b in splits.values() for r in b}
    choque = [n["id"] for n in nuevas if n["id"] in ya]
    assert not choque, f"ids de cosecha ya presentes en v2: {choque[:5]}"
    splits["train"].extend(nuevas)

    for b in ("train", "val", "test"):
        fs = splits[b]
        play = sum(1 for r in fs if r["target"].get("contact_type") == "play")
        vistas = Counter(r.get("vista") for r in fs)
        print(f"{b}: {len(fs)} ventanas · {play} play · "
              + " · ".join(f"{v}:{c}" for v, c in vistas.most_common()))

    # ---- 4. escribir v4 ----
    with zipfile.ZipFile(DEST, "w", zipfile.ZIP_STORED) as zo:
        for b in ("train", "val", "test"):
            zo.writestr(f"{b}.jsonl", "\n".join(
                json.dumps(r, ensure_ascii=False) for r in splits[b]) + "\n")
        n = 0
        for nombre in z.namelist():
            if nombre.startswith("frames/"):
                zo.writestr(nombre, z.read(nombre))
                n += 1
                if n % 10000 == 0:
                    print(f"  [zip] {n} imágenes del v2", flush=True)
        print(f"  [zip] {n} imágenes del v2 en total")
        for fila in nuevas:
            d = FRAMES_COSECHA / fila["id"]
            for i in range(12):
                zo.writestr(f"frames/{fila['id']}/f{i}.jpg",
                            (d / f"f{i}.jpg").read_bytes())
                n += 1
        print(f"  [zip] {n} imágenes totales")
        zo.writestr("META.json", json.dumps({
            "version": "alba_v4_v2_mas_cosecha_segab",
            "fecha": "2026-08-06",
            "base": "alba_v2_bundle.zip (split estratificado intacto)",
            "splits": {b: len(splits[b]) for b in splits},
            "cosecha": {
                "ventanas": len(nuevas),
                "origen": "20260721_kioto_vs_hormigas segA/segB, cal permisiva",
                "destino": "TODAS a train (su video ya era de train en v2; "
                           "repartirlas seria fuga entre segmentos del mismo "
                           "partido)",
                "clases": dict(clases),
                "_sin_geometria": True,
                "nota": "entrenan percepcion; NO sirven para LUCIA "
                        "(la cal permisiva no es homografia real)",
            },
        }, ensure_ascii=False, indent=2))
    print(f"\nBUNDLE v4: {DEST.name} · {DEST.stat().st_size/1e9:.2f} GB")
    print(f"bytes exactos: {DEST.stat().st_size}")


if __name__ == "__main__":
    main()
