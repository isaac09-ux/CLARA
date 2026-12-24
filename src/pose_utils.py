"""
Pure CPU COCO-17 skeleton biomechanics and visualization utilities for CLARA.

Used with single-pass GPU pose backends (default: `yolo26x-pose`, plus opt-in
RF-DETR Keypoint Preview). All keypoints follow the standard 17-point COCO
ordering:
  0=nose, 1=left_eye, 2=right_eye, 3=left_ear, 4=right_ear,
  5=left_shoulder, 6=right_shoulder, 7=left_elbow, 8=right_elbow,
  9=left_wrist, 10=right_wrist, 11=left_hip, 12=right_hip,
  13=left_knee, 14=right_knee, 15=left_ankle, 16=right_ankle
"""
import cv2
import numpy as np


# COCO 17 keypoint names (index -> name)
COCO_KEYPOINTS = [
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
]

# Skeleton bone pairs for visualization
SKELETON_PAIRS = [
    (5, 7), (7, 9), (6, 8), (8, 10),        # arms
    (5, 11), (6, 12), (11, 12), (5, 6),     # torso
    (11, 13), (13, 15), (12, 14), (14, 16), # legs
]


# ============================================================
#  ANÁLISIS BIOMECÁNICO BÁSICO (CPU, COCO-17)
# ============================================================
def torso_lean_angle(keypoints, scores, min_score=0.5):
    """
    Ángulo de inclinación del torso. Positivo = inclinado hacia adelante.
    Útil para evaluar aproximación al remate.

    Returns None si los keypoints no son confiables.
    """
    L_SH, R_SH, L_HIP, R_HIP = 5, 6, 11, 12
    needed = [L_SH, R_SH, L_HIP, R_HIP]
    if any(scores[i] < min_score for i in needed):
        return None

    shoulder_mid = np.array([
        (keypoints[L_SH][0] + keypoints[R_SH][0]) / 2,
        (keypoints[L_SH][1] + keypoints[R_SH][1]) / 2,
    ])
    hip_mid = np.array([
        (keypoints[L_HIP][0] + keypoints[R_HIP][0]) / 2,
        (keypoints[L_HIP][1] + keypoints[R_HIP][1]) / 2,
    ])
    torso_vec = shoulder_mid - hip_mid
    angle_rad = np.arctan2(torso_vec[0], -torso_vec[1])
    return float(np.degrees(angle_rad))


def stance_width(keypoints, scores, min_score=0.5):
    """
    Ancho de base (distancia entre tobillos) en píxeles.
    Indicador de stance defensiva. Returns None si keypoints débiles.
    """
    L_ANK, R_ANK = 15, 16
    if scores[L_ANK] < min_score or scores[R_ANK] < min_score:
        return None
    dx = keypoints[L_ANK][0] - keypoints[R_ANK][0]
    dy = keypoints[L_ANK][1] - keypoints[R_ANK][1]
    return float(np.hypot(dx, dy))


def knee_flexion(keypoints, scores, side="left", min_score=0.5):
    """
    Ángulo de flexión de rodilla (180 = pierna estirada, <180 = flexionada).
    Indicador de stance defensiva profunda.
    """
    if side == "left":
        hip, knee, ankle = 11, 13, 15
    else:
        hip, knee, ankle = 12, 14, 16
    if any(scores[i] < min_score for i in [hip, knee, ankle]):
        return None

    p_hip = np.array(keypoints[hip])
    p_knee = np.array(keypoints[knee])
    p_ankle = np.array(keypoints[ankle])

    v1 = p_hip - p_knee
    v2 = p_ankle - p_knee
    cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
    cos = np.clip(cos, -1, 1)
    return float(np.degrees(np.arccos(cos)))


def draw_pose(frame, keypoints, scores, min_score=0.40,
              kp_color=(60, 220, 230), bone_color=(40, 40, 165),
              bbox_h=None):
    """Dibuja keypoints + skeleton COCO-17 escalados al tamaño de la jugadora.

    `bbox_h` (alto del bbox en px) escala grosor de hueso y radio de keypoint
    para que jugadoras lejanas no queden cubiertas por puntos grandes.
    """
    if bbox_h is None or bbox_h <= 0:
        vis_y = [float(kp[1]) for kp, sc in zip(keypoints, scores) if sc >= min_score]
        bbox_h = (max(vis_y) - min(vis_y)) if len(vis_y) >= 2 else 150.0

    bone_thick = max(1, min(3, int(round(float(bbox_h) / 110.0))))
    kp_radius = max(1, min(4, int(round(float(bbox_h) / 75.0))))

    for a, b in SKELETON_PAIRS:
        if a < len(keypoints) and b < len(keypoints) and scores[a] >= min_score and scores[b] >= min_score:
            pa = (int(round(keypoints[a][0])), int(round(keypoints[a][1])))
            pb = (int(round(keypoints[b][0])), int(round(keypoints[b][1])))
            cv2.line(frame, pa, pb, bone_color, bone_thick, cv2.LINE_AA)

    for kp, sc in zip(keypoints, scores):
        if sc >= min_score:
            cv2.circle(frame, (int(round(kp[0])), int(round(kp[1]))), kp_radius,
                       kp_color, -1, cv2.LINE_AA)

    return frame
