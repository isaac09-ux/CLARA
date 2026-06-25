"""
detections_adapter.py — bridge CLARA detections to supervision's sv.Detections.
Adopt the FORMAT and utilities (zones, smoothing, annotators). Do NOT rip out
the already-tuned ByteTrack; keep it and feed/consume sv.Detections around it.

API verificada contra la doc oficial de supervision >=0.29 (jun 2026). NOTAS para
cuando se cableen las utilidades (evitan TypeError con ejemplos viejos):
  - sv.PolygonZone YA NO acepta `frame_resolution_wh` (removido). Constrúyelo así:
      sv.PolygonZone(polygon=np.array(pts, np.int64),
                     triggering_anchors=(sv.Position.BOTTOM_CENTER,))
    Para zonas FIVB, detections_to_court() (abajo) es preferible: proyecta el pie a
    METROS (independiente del warp) en vez de zonas sobre píxeles.
  - sv.BoxAnnotator YA NO dibuja texto (>=0.22). Para etiquetas usa LabelAnnotator
    (labels=[...]) por separado; no pases labels= a BoxAnnotator.
  - VideoSink:  with sv.VideoSink(out, sv.VideoInfo.from_video_path(src)) as s:
                    s.write_frame(frame_bgr)
"""
import numpy as np
import supervision as sv


def players_to_sv(boxes_xyxy, confidences=None, class_ids=None):
    """YOLO26m player boxes -> sv.Detections."""
    xyxy = np.asarray(boxes_xyxy, float).reshape(-1, 4)
    n = len(xyxy)
    conf = np.asarray(confidences, float) if confidences is not None else np.ones(n)
    cls = np.asarray(class_ids, int) if class_ids is not None else np.zeros(n, int)
    return sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls)


def ball_to_sv(center_xy, radius_px=6.0, confidence=1.0):
    """VballNet ball point -> tiny sv.Detections box (composes with zones/annotators)."""
    if center_xy is None or not np.all(np.isfinite(center_xy)):
        return sv.Detections.empty()
    x, y = float(center_xy[0]), float(center_xy[1])
    r = float(radius_px)
    return sv.Detections(xyxy=np.array([[x - r, y - r, x + r, y + r]], float),
                         confidence=np.array([float(confidence)]),
                         class_id=np.array([1]))


def annotate_video(video_path, tracks_by_id, ball_track, out_path):
    """Escribe un video anotado con supervision a partir de las detecciones que
    CLARA YA calculó (jugadoras con tracker_id + balón). CONECTA supervision al
    pipeline: usa sv.Detections + BoxAnnotator/LabelAnnotator + VideoSink (API
    verificada contra la doc de supervision >=0.29). Pura visualización — NO toca
    el scouting_data.json. Devuelve la ruta o None si supervision/IO fallan.

    tracks_by_id: {tid: [samples con 'frame' y 'bbox']}
    ball_track:   [{'frame','img_x','img_y'}, ...]
    """
    try:
        import cv2
        import supervision as sv
        from collections import defaultdict
    except Exception as e:
        print(f"⚠ anotación supervision omitida (import: {e})")
        return None
    try:
        players = defaultdict(list)
        for tid, samples in (tracks_by_id or {}).items():
            for s in samples:
                bb = s.get("bbox")
                if bb and s.get("frame") is not None:
                    players[int(s["frame"])].append((bb, int(tid)))
        ball = {int(b["frame"]): (b["img_x"], b["img_y"])
                for b in (ball_track or []) if b.get("img_x") is not None}

        box = sv.BoxAnnotator(thickness=2)
        lab = sv.LabelAnnotator(text_scale=0.45, text_thickness=1)
        ball_box = sv.BoxAnnotator(color=sv.Color.RED, thickness=2)
        info = sv.VideoInfo.from_video_path(str(video_path))
        cap = cv2.VideoCapture(str(video_path))
        n = 0
        with sv.VideoSink(str(out_path), info) as sink:
            idx = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                items = players.get(idx, [])
                if items:
                    xyxy = np.asarray([it[0] for it in items], float)
                    tids = np.asarray([it[1] for it in items], int)
                    det = sv.Detections(xyxy=xyxy,
                                        class_id=np.zeros(len(items), int),
                                        tracker_id=tids)
                    frame = box.annotate(frame, det)
                    frame = lab.annotate(frame, det, labels=[f"#{t}" for t in tids])
                if idx in ball:
                    frame = ball_box.annotate(frame, ball_to_sv(ball[idx], radius_px=8))
                sink.write_frame(frame)
                idx += 1
                n += 1
        cap.release()
        print(f"[supervision] video anotado: {out_path} ({n} frames)")
        return str(out_path)
    except Exception as e:
        print(f"⚠ anotación supervision falló ({e}); el análisis no se ve afectado")
        return None


def detections_to_court(det, H, ppm):
    """Foot-point (bottom-center of each box) -> métric court coords via homography.

    H mapea PÍXELES de imagen -> topdown px (metros·ppm), la MISMA convención de
    clara.py/court_constants. Devuelve (N,2) en METROS. Recomendado para asignar
    zonas FIVB en espacio métrico (robusto e independiente del warp), como dice
    el prompt de Fase 1.
    """
    import cv2
    if det is None or len(det) == 0:
        return np.empty((0, 2), float)
    xyxy = np.asarray(det.xyxy, float)
    feet = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2.0, xyxy[:, 3]], axis=1)
    pts = feet.reshape(-1, 1, 2).astype(np.float32)
    topdown = cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(-1, 2)
    return topdown / float(ppm)


if __name__ == "__main__":
    # Self-test: round-trip players/ball a sv.Detections + proyección métrica.
    import cv2
    boxes = [[100, 100, 140, 200], [300, 120, 350, 240]]
    det = players_to_sv(boxes, confidences=[0.9, 0.8])
    assert len(det) == 2 and det.confidence.shape == (2,), "players_to_sv mal"
    assert det.class_id.tolist() == [0, 0], "class_id jugador != 0"

    ball = ball_to_sv((640.0, 360.0), radius_px=6.0, confidence=0.7)
    assert len(ball) == 1 and ball.class_id.tolist() == [1], "ball_to_sv mal"
    empty = ball_to_sv(None)
    assert len(empty) == 0, "ball None debe dar Detections vacío"
    empty2 = ball_to_sv((np.nan, 360.0))
    assert len(empty2) == 0, "ball NaN debe dar Detections vacío"

    # Proyección métrica: H identidad escalada por ppm -> pie en (120,200)px / 40
    ppm = 40.0
    H = np.eye(3, dtype=np.float64)
    court = detections_to_court(det, H, ppm)
    assert court.shape == (2, 2), "detections_to_court forma mal"
    # box0 pie = (120, 200) px -> (3.0, 5.0) m con H=I/ppm
    assert abs(court[0, 0] - 3.0) < 1e-6 and abs(court[0, 1] - 5.0) < 1e-6, court[0]
    print("OK")
