"""Instrumentación del EMBUDO de identificación de dorsales.

Hipótesis a confirmar (problema histórico de OCR en 0 sobre videos largos):
max_obs_per_track se cobra por CADA crop que pasa el filtro de tamaño —
legible o no — así que el presupuesto se quema en los primeros segundos del
track (huddle/espaldas/pelo) y los momentos dorados nunca llegan al OCR. En
clips cortos de validación el presupuesto cubre todo el clip → "funcionaba".

Fase A (censo, sin OCR): recorre TODOS los samples de raw_tracks y clasifica
el crop de cada uno (sin_geometria / <20px / 20-40px / >=40px) + calcula
señales de calidad (altura bbox, quietud). Muestra cuántos crops BUENOS
existen por track y CUÁNDO (¿los primeros 30 eran basura?).

Fase B (OCR selectivo): para los top tracks, corre la cascada REAL
(PARSeq→GLM) sobre los K mejores crops (grandes+quietos, repartidos en el
tiempo) vs K crops "primeros-30" (lo que el pipeline actual habría visto).
Si los dorados leen y los primeros-30 no → hipótesis confirmada y el fix es
selección por calidad + presupuesto que no se cobra con basura.

Uso:
    python scratchpad/ocr_embudo.py out/scout_134010 data/videos/20260705_134010_sdr.mp4
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import device_utils  # noqa: E402
device_utils.enable_utf8_stdout()
from jersey_id import (torso_crop, preprocess_for_ocr, clean_jersey_text,  # noqa: E402
                       ParseqEngine, GlmOcrEngine)

TOP_TRACKS = 10          # tracks con más muestras a analizar en fase B
CROPS_DORADOS = 6        # mejores crops por track (grandes + quietos)
GLM_BUDGET = 30          # tope de llamadas GLM (3-5 s c/u en CPU)


def censo(rt, video):
    cap = cv2.VideoCapture(video)
    stats = defaultdict(int)
    por_track = {}
    for tid, ss in rt.items():
        buenos = []          # (idx, frame, bbox, h, quietud)
        clases = defaultdict(int)
        for i, s in enumerate(ss):
            bb = s["bbox"]
            h = bb[3] - bb[1]
            lado = min(bb[2] - bb[0], h) * 0.5  # aprox: torso ~mitad del bbox
            if lado >= 40:
                clases["ok(>=40px)"] += 1
                # quietud: desplazamiento en cancha vs sample anterior
                if i > 0:
                    d = ((s["court_x"] - ss[i-1]["court_x"]) ** 2 +
                         (s["court_y"] - ss[i-1]["court_y"]) ** 2) ** 0.5
                else:
                    d = 9.9
                buenos.append((i, s["frame"], bb, h, d))
            elif lado >= 20:
                clases["bypass(20-40px)"] += 1
            else:
                clases["chico(<20px)"] += 1
        for k, v in clases.items():
            stats[k] += v
        por_track[tid] = {"n": len(ss), "clases": dict(clases),
                          "buenos": buenos}
    cap.release()
    return stats, por_track


def main():
    out_dir = Path(sys.argv[1])
    video = sys.argv[2]
    rt = json.loads((out_dir / "raw_tracks.json").read_text())
    stats, por_track = censo(rt, video)

    total = sum(stats.values())
    print("== FASE A: censo de crops ==")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v} ({100*v/max(total,1):.0f}%)")

    # ¿El presupuesto (30 primeros) veía crops buenos?
    tracks_top = sorted(por_track.items(), key=lambda kv: -kv[1]["n"])[:TOP_TRACKS]
    print("\n== presupuesto vs realidad (top tracks) ==")
    for tid, info in tracks_top:
        buenos = info["buenos"]
        primeros_30 = [b for b in buenos if b[0] < 30 * 1]  # obs≈samples con id_stride ya aplicado en captura
        print(f"  track {tid}: {info['n']} muestras, {len(buenos)} crops ok; "
              f"de los primeros 30 samples, {len(primeros_30)} eran ok")

    # FASE B
    print("\n== FASE B: cascada real sobre dorados vs primeros ==")
    cap = cv2.VideoCapture(video)
    parseq = ParseqEngine()
    glm = GlmOcrEngine()
    glm_usadas = 0
    crops_dir = out_dir / "embudo_crops"
    crops_dir.mkdir(exist_ok=True)
    from PIL import Image

    def leer(frame_idx, bb, tag):
        nonlocal glm_usadas
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
        ok, fr = cap.read()
        if not ok:
            return None
        crop = torso_crop(fr, bb)
        if crop is None or min(crop.shape[:2]) < 20:
            return ("sin_crop", None, 0.0)
        proc = preprocess_for_ocr(crop, min_side=128, max_side=448)
        pil = Image.fromarray(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))
        cv2.imwrite(str(crops_dir / f"{tag}.jpg"), crop)
        t_f, c_f = parseq.read(pil)
        t_f = clean_jersey_text(t_f)
        if t_f and c_f >= 0.85:
            return ("parseq", t_f, c_f)
        if glm_usadas < GLM_BUDGET:
            glm_usadas += 1
            t_s, c_s = glm.read(pil)
            return ("glm", clean_jersey_text(t_s), c_s)
        return ("parseq_debil", t_f, c_f)

    resumen = []
    for tid, info in tracks_top:
        buenos = info["buenos"]
        if not buenos:
            continue
        # dorados: grandes y quietos, repartidos (ordena por h desc, quietud asc)
        dorados = sorted(buenos, key=lambda b: (-b[3], b[4]))[:CROPS_DORADOS]
        primeros = buenos[:3] if buenos else []
        for etiqueta, lote in (("dorado", dorados), ("primeros", primeros[:3])):
            for j, (i, fr_i, bb, h, d) in enumerate(lote):
                r = leer(fr_i, bb, f"t{tid}_{etiqueta}{j}_f{fr_i}")
                if r:
                    resumen.append((tid, etiqueta, fr_i, int(h), r))
                    print(f"  track {tid} [{etiqueta}] f{fr_i} h={int(h)}px -> "
                          f"{r[0]}: {r[1]!r} conf={r[2]:.2f}")
    cap.release()
    lecturas = [r for r in resumen if r[4][1]]
    print(f"\nlecturas no vacías: {len(lecturas)}/{len(resumen)} | GLM usadas: {glm_usadas}")
    (out_dir / "embudo_resumen.json").write_text(json.dumps(
        [{"track": t, "tipo": e, "frame": f, "h": h,
          "motor": r[0], "texto": r[1], "conf": r[2]}
         for t, e, f, h, r in resumen], indent=2))


if __name__ == "__main__":
    main()
