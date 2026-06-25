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
