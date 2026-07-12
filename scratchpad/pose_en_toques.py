"""
pose_en_toques — pase QUIRÚRGICO de pose (piloto del vocabulario biomecánico
de Valeria v3 / fase C-pose, 2026-07-12).

En vez de re-correr el pipeline, lee lo que ya existe:
  - touches[] del enriched (frame + track_id de quien tocó)
  - raw_tracks.json (bbox de esa jugadora en ese frame)
y corre RTMPose SOLO en el momento del contacto (offsets -5/0/+5 frames):
"no carga el peso al pie de adelante" es una propiedad del toque, no de la
caminata entre rallies.

Mejoras del piloto:
  - modo 'balanced' (crops chicos de toma ancha agradecen el modelo mediano)
  - bbox con margen 15% (los estimadores quieren contexto)
  - frames ordenados y decodificación agrupada (el seek era el 70% del costo)
  - score medio de keypoints POR POSE persistido: el futuro vocabulario solo
    aceptará poses confiables como ancla (misma filosofía del portón)

Salida: <scout_dir>/pose_toques.json + QC de esqueletos dibujados.

    python scratchpad/pose_en_toques.py out/scout_093011_v2 data/videos/20260705_093011_sdr.mp4
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

OFFSETS = (-5, 0, 5)      # frames alrededor del contacto
MARGEN = 0.15             # expansión del bbox
MIN_BBOX_H = 60           # crops más chicos no tienen pose confiable
MIN_SCORE_FANTASMA = 0.35 # debajo de esto es pose de piso vacío: NI SE ESCRIBE
MIN_SCORE_USABLE = 0.5    # la aduana del vocabulario (Isaac vio los fantasmas
                          # de 0.22/0.24 en el QC: bbox sin cuerpo)

ESQUELETO = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12),
             (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def bbox_en_frame(raw, tid, frame):
    """El bbox del track en el frame pedido, INTERPOLADO entre las muestras
    vecinas (raw_tracks guarda muestras espaciadas ~12+ frames; sin esto se
    perdían 249/272 toques). Fuera del rango del track (±40): None."""
    ss = raw.get(str(tid), [])
    if not ss:
        return None
    antes = max((s for s in ss if s["frame"] <= frame),
                key=lambda s: s["frame"], default=None)
    despues = min((s for s in ss if s["frame"] >= frame),
                  key=lambda s: s["frame"], default=None)
    if antes and despues and antes is not despues:
        span = despues["frame"] - antes["frame"]
        w = (frame - antes["frame"]) / span if span else 0.0
        return [a + (b - a) * w
                for a, b in zip(antes["bbox"], despues["bbox"])]
    unico = antes or despues
    if unico and abs(unico["frame"] - frame) <= 40:
        return unico["bbox"]
    return None


def main(scout_dir, video):
    scout = Path(scout_dir)
    d = json.loads((scout / "scouting_data_enriched.json").read_text())
    raw = json.loads((scout / "raw_tracks.json").read_text())
    toques = [t for t in d.get("touches", []) if t.get("track_id") is not None]
    print(f"[pose] {len(toques)} toques con autora conocida")

    # plan de trabajo: (frame_objetivo, toque_idx, offset) ordenado por frame
    plan = []
    for i, t in enumerate(toques):
        for off in OFFSETS:
            plan.append((t["frame"] + off, i, off))
    plan.sort()

    def bbox_de_la_tocadora(t, frame_obj):
        """El bbox del CUERPO que tocó: primero por track_id; si su tracklet
        crudo no cubre el frame (stitching: los toques traen IDs finales y
        raw_tracks fragmentos), por PROXIMIDAD al punto del toque — para la
        pose importa el cuerpo, no el ID."""
        bb = bbox_en_frame(raw, t["track_id"], frame_obj)
        if bb is not None:
            return bb
        ix, iy = t.get("img_x"), t.get("img_y")
        if ix is None or iy is None:
            return None
        mejor, mejor_d = None, None
        for tid in raw:
            cand = bbox_en_frame(raw, tid, frame_obj)
            if cand is None:
                continue
            cx, cy = (cand[0] + cand[2]) / 2, (cand[1] + cand[3]) / 2
            d2 = (cx - ix) ** 2 + (cy - iy) ** 2
            if mejor_d is None or d2 < mejor_d:
                mejor, mejor_d = cand, d2
        if mejor is None:
            return None
        # el punto del toque debe caer ENCIMA del cuerpo, no en el mismo
        # código postal (media diagonal: los fantasmas venían de aquí)
        diag2 = (mejor[2] - mejor[0]) ** 2 + (mejor[3] - mejor[1]) ** 2
        return mejor if mejor_d <= diag2 * 0.25 else None

    from rtmlib import Body
    body = Body(mode="balanced", backend="onnxruntime", device="cpu")

    cap = cv2.VideoCapture(video)
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    resultados = defaultdict(dict)
    t0, hechas = time.time(), 0
    frame_actual, img = -10**9, None
    for frame_obj, idx, off in plan:
        t = toques[idx]
        bb = bbox_de_la_tocadora(t, frame_obj)
        if bb is None or (bb[3] - bb[1]) < MIN_BBOX_H:
            continue
        if frame_obj != frame_actual:
            # decodificación agrupada: seek solo si hay salto real
            if frame_obj != frame_actual + 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_obj)
            ok, img = cap.read()
            if not ok:
                continue
            frame_actual = frame_obj
        x1, y1, x2, y2 = bb
        mx, my = (x2 - x1) * MARGEN, (y2 - y1) * MARGEN
        x1, y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
        x2, y2 = min(W, int(x2 + mx)), min(H, int(y2 + my))
        # SIN detector interno: ya TENEMOS el bbox (ByteTrack) — el YOLOX de
        # rtmlib fallaba en crops apretados y tiraba 2/3 de los toques.
        # RTMPose directo sobre el frame completo con el bbox interpolado.
        kpts, scores = body.pose_model(img, bboxes=[[x1, y1, x2, y2]])
        if len(kpts) == 0:
            continue
        k, s = kpts[0], scores[0]
        score = round(float(np.mean(s)), 3)
        if score < MIN_SCORE_FANTASMA:
            continue  # fantasma: pose de piso vacío, ni se persiste
        resultados[idx][off] = {
            "frame": frame_obj,
            "keypoints": [[round(float(x), 1), round(float(y), 1)]
                          for x, y in k],
            "score_medio": score,
            "usable": score >= MIN_SCORE_USABLE,
            "bbox": [x1, y1, x2, y2],
        }
        hechas += 1
    cap.release()
    dt = time.time() - t0

    salida = {
        "video": Path(video).name,
        "modo": "balanced", "offsets": list(OFFSETS),
        "poses": [{"toque_idx": i, "track_id": toques[i]["track_id"],
                   "frame_contacto": toques[i]["frame"],
                   "muestras": m} for i, m in sorted(resultados.items())],
    }
    out = scout / "pose_toques.json"
    out.write_text(json.dumps(salida, ensure_ascii=False), encoding="utf-8")
    todos = [m["score_medio"] for r in resultados.values() for m in r.values()]
    print(f"[pose] {hechas} poses en {dt/60:.1f} min "
          f"({dt/max(hechas,1)*1000:.0f} ms/pose)")
    if todos:
        print(f"[pose] score medio: {np.mean(todos):.2f} | "
              f"p25={np.percentile(todos,25):.2f} "
              f"p75={np.percentile(todos,75):.2f} | "
              f">=0.5: {100*np.mean([s>=0.5 for s in todos]):.0f}%")
    print(f"[pose] -> {out}")

    # ── QC: esqueletos dibujados sobre 4 contactos diversos ──
    if resultados:
        cap = cv2.VideoCapture(video)
        con_centro = [(i, r[0]) for i, r in resultados.items() if 0 in r]
        con_centro.sort(key=lambda x: -x[1]["score_medio"])
        eleccion = (con_centro[:2] + con_centro[-2:]) if len(con_centro) >= 4 else con_centro
        paneles = []
        for i, m in eleccion:
            cap.set(cv2.CAP_PROP_POS_FRAMES, m["frame"])
            ok, img = cap.read()
            if not ok:
                continue
            k = m["keypoints"]
            for a, b in ESQUELETO:
                cv2.line(img, tuple(map(int, k[a])), tuple(map(int, k[b])),
                         (80, 220, 120), 2)
            for x, y in k:
                cv2.circle(img, (int(x), int(y)), 3, (60, 60, 255), -1)
            x1, y1, x2, y2 = m["bbox"]
            mgn = 60
            rec = img[max(0, y1 - mgn):min(H, y2 + mgn),
                      max(0, x1 - mgn):min(W, x2 + mgn)]
            rec = cv2.resize(rec, (240, int(240 * rec.shape[0] / rec.shape[1])))
            rec = cv2.copyMakeBorder(rec, 26, 4, 4, 4,
                                     cv2.BORDER_CONSTANT, value=(18, 18, 20))
            cv2.putText(rec, f"score {m['score_medio']:.2f}", (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
            paneles.append(rec)
        cap.release()
        if paneles:
            h = max(p.shape[0] for p in paneles)
            paneles = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0,
                                          cv2.BORDER_CONSTANT,
                                          value=(18, 18, 20))
                       for p in paneles]
            qc = scout / "pose_toques_qc.jpg"
            cv2.imwrite(str(qc), np.hstack(paneles))
            print(f"[pose] QC -> {qc}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
