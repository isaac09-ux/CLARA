"""
VballNet ball detector wrapper for CLARA.

Adapter around asigatchov/fast-volleyball-tracking-inference's VballNet ONNX model.
Reads video, returns list of (frame_idx, x, y, radius) ball detections.

Architecture: TrackNetV4-based, takes 9 consecutive grayscale frames as input,
outputs heatmaps for ball positions. Motion-aware, ignores static objects
(ceiling lights, banners) that confuse single-frame detectors.

Pretrained model file: VballNetV1_seq9_grayscale_148_h288_w512.onnx
  (checkpoint _148 = mejor Acc@5px: 87.25%, vs _2048 85.95%, vs _330 82.35%;
  misma arquitectura seq9 grayscale, solo cambia el epoch del checkpoint)
Download from: https://github.com/asigatchov/fast-volleyball-tracking-inference

Usage:
    from ball_vballnet import detect_balls
    detections = detect_balls("game.mp4", "VballNet.onnx")
    # detections: list of {"frame": int, "x": float, "y": float, "radius": float}
"""
import cv2
import numpy as np
import csv
import argparse
from pathlib import Path

import device_utils

try:
    import onnxruntime as ort
except ImportError as e:
    raise ImportError(
        "onnxruntime no instalado. Instala con: pip install onnxruntime"
    ) from e


# Constantes del modelo VballNet preentrenado
SEQ_LEN = 9          # frames consecutivos en input
MODEL_H = 288        # altura del input al modelo
MODEL_W = 512        # ancho del input
HEATMAP_THRESHOLD = 0.5  # umbral de heatmap para detectar balón
# Deshake: por debajo de este desplazamiento (px del frame original) no
# se toca el frame. Ver _alinear_ventana. Env para barrerlo sin editar.
# Deshake — parámetros calibrados por barrido (ab_deshake, 2026-08-03).
# Ambos en su valor perdedor por env, para poder rebarrer sin editar.
#
#   zona muerta │ ESTABLE (control) │ MOVIDO
#   ────────────┼───────────────────┼──────────────────
#      0.0 px   │  94%   (-6)       │ 26% -> 49%  (+22)
#      1.0 px   │ 100%              │ 26% -> 30%  (+3)
#      2.0 px   │ 100%              │ 26% -> 28%  (+2)
#
# Todo el valor vive en correcciones de ±1 px. Ninguna zona muerta las
# separa de las espurias, porque son la misma magnitud: la diferencia es
# que en material movido son señal y en fijo son ruido.
import os as _os
ZONA_MUERTA_PX = float(_os.environ.get("VBALL_ZONA_MUERTA", "0.0"))
# Ajustar una parábola a los 9 desplazamientos suena bien (el ruido no
# es suave, el movimiento sí) y MIDIÓ -1.1 puntos contra +22.2 en crudo:
# el temblor de una mano es de alta frecuencia, así que suavizar borra
# la señal junto con el ruido. Queda apagado, y queda escrito por qué.
SUAVIZAR = _os.environ.get("VBALL_SUAVIZAR", "0") == "1"


def _a_entrada(gray):
    """Gris (resolución original) -> tensor de entrada del modelo."""
    resized = cv2.resize(gray, (MODEL_W, MODEL_H), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32) / 255.0


def _preprocess_frame(frame_bgr):
    """Convierte un frame BGR a grayscale normalizado y reescalado al input del modelo."""
    return _a_entrada(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))


def _desplazamiento(anterior, actual):
    """Traslación global de `actual` respecto de `anterior`, en píxeles del
    input del modelo. Correlación de fase: subpíxel, robusta a cambios de
    iluminación y ~1 ms a 288x512."""
    (dx, dy), _ = cv2.phaseCorrelate(anterior, actual)
    return dx, dy


def _trasladar(img, dx, dy):
    """Traslación a píxel ENTERO, sin interpolación.

    Medido (ab_deshake, 2026-08-03): con warpAffine + INTER_LINEAR el
    deshake tiraba el recall de 100% a 79% en material ESTABLE. La causa
    no es el alineado sino el subpíxel: interpolar con pesos (0.7, 0.3)
    es un paso-bajo, y aplicado a 8 de cada 9 frames desdibuja el balón,
    que son 3-5 px de alta frecuencia. El error residual de redondear
    (≤0.5 px) daña mucho menos que emborronar cada frame.

    Redondear también da dead-zone gratis: en cámara fija los
    desplazamientos estimados caen a 0 y la ventana queda intacta.
    """
    dx, dy = int(round(dx)), int(round(dy))
    if dx == 0 and dy == 0:
        return img
    h, w = img.shape
    if abs(dx) >= w or abs(dy) >= h:
        return img
    sal = np.empty_like(img)
    # np.roll + reparación de los bordes que dieron la vuelta: replicar
    # el borde en vez de dejar contenido del lado opuesto, que sería
    # movimiento falso justo donde el modelo lo busca.
    sal = np.roll(np.roll(img, dy, axis=0), dx, axis=1)
    if dy > 0:
        sal[:dy, :] = sal[dy:dy + 1, :]
    elif dy < 0:
        sal[dy:, :] = sal[dy - 1:dy, :]
    if dx > 0:
        sal[:, :dx] = sal[:, dx:dx + 1]
    elif dx < 0:
        sal[:, dx:] = sal[:, dx - 1:dx]
    return sal


def _alinear_ventana(grises, procesados, centro, escala_x, escala_y):
    """Alinea los SEQ_LEN frames de la ventana al frame CENTRAL.

    Por qué al central y no al primero: el heatmap que se lee es el del
    central, así que las coordenadas de salida ya quedan en el sistema
    del frame que se reporta — no hace falta transformada inversa, que
    es donde estas cosas se rompen.

    Por qué la ventana y no el video entero: VballNet detecta por
    movimiento entre 9 frames. Lo único que estorba es el movimiento de
    cámara DENTRO de esos 9. Estabilizar el video completo cuesta una
    pasada extra, acumula deriva y recorta encuadre; alinear la ventana
    no hace ninguna de las tres.

    Por qué se traslada en resolución ORIGINAL y no en la del modelo:
    medido (ab_deshake, 2026-08-03), alinear a 288x512 con desplazamiento
    entero daba efecto CERO. El modelo es 3.75x más chico que 1080p, así
    que una ráfaga real de 5 px son 1.3 px de modelo y el redondeo se
    come la corrección. En resolución original 1 px entero = 0.27 px de
    modelo: fino de sobra, y sigue sin interpolar nada.

    Cada frame se ancla DIRECTO contra el central, no encadenando
    estimaciones. Encadenar sale más barato (una correlación por frame en
    vez de ocho por ventana) pero el error camina al azar y se compone:
    medido, hundía el control de estable a 77% y empeoraba el movido en
    4.7 puntos. Anclado no acumula nada.

    Camino rápido: si el desplazamiento redondea a 0 (cámara fija), se
    reusa el preprocesado que ya existe y la ventana no cuesta nada.
    """
    ancla = procesados[centro]
    n = len(procesados)
    crudo = np.zeros((n, 2))
    for i, proc in enumerate(procesados):
        if i == centro:
            continue
        # phaseCorrelate(a, b) = traslación de b respecto de a; para
        # devolver b al sistema de a hay que aplicarle la contraria
        dx, dy = _desplazamiento(ancla, proc)
        crudo[i] = (-dx * escala_x, -dy * escala_y)

    if SUAVIZAR:
        # Una cámara real, en los 0.3 s de la ventana, se mueve suave:
        # su desplazamiento contra el central es casi una parábola en el
        # índice de frame. El ruido de estimación no lo es. Ajustar grado
        # 2 a los 9 puntos conserva el movimiento y aplana el ruido —
        # que es justo lo que la magnitud sola no logra separar (medido:
        # en estable solo 5% de las correcciones se disparan, pero esas
        # espurias cuestan 6 puntos de recall).
        t = np.arange(n, dtype=np.float64) - centro
        for eje in (0, 1):
            crudo[:, eje] = np.polyval(
                np.polyfit(t, crudo[:, eje], 2), t)
        crudo[centro] = 0.0        # el ancla no se mueve, por definición

    salida = []
    for i, (gris, proc) in enumerate(zip(grises, procesados)):
        dx, dy = crudo[i]
        if i == centro or dx * dx + dy * dy < ZONA_MUERTA_PX ** 2:
            salida.append(proc)
        else:
            salida.append(_a_entrada(_trasladar(gris, int(round(dx)),
                                                int(round(dy)))))
    return salida


def _check_compatible_model(session, model_path):
    """Valida que el modelo encaje con el adapter ANTES de procesar.

    El adapter alimenta UN solo input: la secuencia de 9 frames grayscale
    288x512. Falla temprano y claro (en vez de reventar a mitad del run) si el
    modelo no encaja: los VballNet RECURRENTES (V1c piden un input extra 'h0') o
    los GRID (input 'clip' de 432x768) no son compatibles.
    """
    name = Path(model_path).name
    inputs = session.get_inputs()
    if len(inputs) > 1:
        extra = [i.name for i in inputs[1:]]
        raise ValueError(
            f"Modelo VballNet incompatible: {name} pide inputs extra {extra} "
            f"(recurrente tipo V1c con estado 'h0'). El adapter de CLARA solo "
            f"soporta modelos de UN input. Usa uno single-input, p.ej. "
            f"VballNetV1b_seq9_grayscale_best.onnx.")
    shape = inputs[0].shape  # p.ej. ['batch', 9, 288, 512]
    if (len(shape) >= 4 and isinstance(shape[-1], int)
            and isinstance(shape[-2], int)
            and (shape[-2], shape[-1]) != (MODEL_H, MODEL_W)):
        raise ValueError(
            f"Modelo VballNet incompatible: {name} espera input "
            f"{shape[-2]}x{shape[-1]}, pero el adapter preprocesa a "
            f"{MODEL_H}x{MODEL_W} (los modelos Grid usan otra resolución). Usa "
            f"un VballNet seq9 288x512, p.ej. VballNetV1b_seq9_grayscale_best.onnx.")


def _subpixel_offset(left, center, right):
    """Offset sub-píxel del vértice de la parábola que pasa por (left, center, right).

    `center` es el valor en el pico (argmax), así que es >= left y >= right y la
    parábola abre hacia abajo (denominador <= 0). `left`/`right` son None en el
    borde del heatmap → no refinamos en ese eje (offset 0). El resultado se acota
    a [-0.5, 0.5] (el pico real no puede caer en otra celda).
    """
    if left is None or right is None:
        return 0.0
    left = float(left)
    right = float(right)
    center = float(center)
    denom = left + right - 2.0 * center
    if abs(denom) < 1e-6:
        return 0.0
    off = 0.5 * (left - right) / denom
    return max(-0.5, min(0.5, float(off)))


def _postprocess_heatmap(heatmap, threshold=HEATMAP_THRESHOLD,
                          orig_w=None, orig_h=None):
    """
    Convierte un heatmap del modelo en (x, y, radius) en coords originales.
    Returns None si no hay detección sobre el umbral.

    El dict incluye `area` (nº de píxeles del blob) y `peak` (valor máximo del
    heatmap, = confidence): señales de tamaño/deformación del balón que viajan por
    ball_track para que touch_gate/detect_touches las puedan usar aguas abajo.
    """
    if heatmap.max() < threshold:
        return None

    # Pico del cluster más fuerte: argmax entero + refinamiento sub-píxel.
    peak = float(heatmap.max())
    y_idx, x_idx = np.unravel_index(np.argmax(heatmap), heatmap.shape)
    hh, hw = heatmap.shape[:2]

    # Refinamiento sub-píxel: ajusta una parábola 1D a los 3 vecinos del pico en
    # cada eje y toma su vértice. Quita el ruido de cuantización (~0.5px) del
    # argmax — gratis, sin inferencia extra. NO usamos la máscara threshold*0.5
    # para el centroide: un segundo blob (reflejo, segunda jugadora) la corre del
    # pico real. La máscara queda SOLO para estimar el radio.
    dx = _subpixel_offset(heatmap[y_idx, x_idx - 1] if x_idx > 0 else None,
                          peak,
                          heatmap[y_idx, x_idx + 1] if x_idx < hw - 1 else None)
    dy = _subpixel_offset(heatmap[y_idx - 1, x_idx] if y_idx > 0 else None,
                          peak,
                          heatmap[y_idx + 1, x_idx] if y_idx < hh - 1 else None)
    x_sub = float(x_idx) + dx
    y_sub = float(y_idx) + dy

    # Estimar radio basado en cuántos píxeles superan threshold * 0.5
    mask = heatmap > (threshold * 0.5)
    area = int(mask.sum())
    if area > 0:
        # Aproximamos el radio asumiendo un blob ~circular
        radius_model = max(2.0, np.sqrt(area / np.pi))
    else:
        radius_model = 3.0

    # Reescalar a coords originales si se proveen
    if orig_w is not None and orig_h is not None:
        x = x_sub * orig_w / MODEL_W
        y = y_sub * orig_h / MODEL_H
        # El radio escala proporcionalmente al ancho (asumiendo aspect ratio similar)
        radius = float(radius_model) * orig_w / MODEL_W
    else:
        x = x_sub
        y = y_sub
        radius = float(radius_model)

    return {"x": x, "y": y, "radius": radius, "confidence": peak,
            "area": area, "peak": peak}


class VballNetPredictor:
    def __init__(self, model_path, threshold=HEATMAP_THRESHOLD, device=None):
        """
        Predictor de VballNet para procesamiento frame a frame.
        Mantiene un buffer interno de 9 frames para capturar el contexto de movimiento.
        """
        import device_utils
        self.session = device_utils.make_ort_session(model_path, prefer=device)
        _check_compatible_model(self.session, model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.threshold = threshold
        # Anillo con copia contigua: cada ventana de nueve planos es una vista
        # C-contigua. Solo se escribe el plano nuevo en vez de apilar los nueve.
        self._planes = np.empty((2 * SEQ_LEN, MODEL_H, MODEL_W), dtype=np.float32)
        self._next = 0
        self.buffer_indices = []
        self.center = SEQ_LEN // 2

    def warmup(self):
        """Calienta la sesión CUDA sin avanzar el anillo ni los índices del video."""
        if "CUDAExecutionProvider" not in self.session.get_providers():
            return False
        dummy = np.zeros((1, SEQ_LEN, MODEL_H, MODEL_W), dtype=self._planes.dtype)
        for _ in range(2):
            self.session.run(None, {self.input_name: dummy})
        return True

    def update(self, frame, frame_idx):
        """
        Procesa un frame y devuelve la detección del frame central si el buffer está lleno.
        frame: BGR numpy array.
        frame_idx: índice del frame actual en el video original.
        """
        proc = _preprocess_frame(frame)
        self._planes[self._next] = proc
        self._planes[self._next + SEQ_LEN] = proc
        self._next = (self._next + 1) % SEQ_LEN
        self.buffer_indices.append(frame_idx)

        # Mantener solo los últimos SEQ_LEN frames
        if len(self.buffer_indices) > SEQ_LEN:
            self.buffer_indices.pop(0)

        if len(self.buffer_indices) == SEQ_LEN:
            input_tensor = self._planes[None, self._next:self._next + SEQ_LEN]
            output = self.session.run(None, {self.input_name: input_tensor})[0]

            # El frame central tiene contexto pasado y futuro balanceado
            heatmap = output[0, self.center]
            det = _postprocess_heatmap(heatmap, self.threshold, frame.shape[1], frame.shape[0])
            if det is not None:
                det["frame"] = self.buffer_indices[self.center]
                return det
        return None


def detect_balls(video_path, model_path, threshold=HEATMAP_THRESHOLD,
                 stride=1, verbose=True, device=None, deshake=False):
    """
    Corre VballNet en un video y devuelve detecciones de balón frame por frame.

    Args:
        video_path: ruta al video .mp4
        model_path: ruta al modelo VballNet .onnx
        device: prefer de dispositivo (auto|cpu|gpu|cuda|openvino|dml|...).
            None/'auto' reparte el grafo entre la GPU integrada y la CPU.
        threshold: umbral del heatmap (0-1). Default 0.5.
        stride: 1 evalúa todos los frames; >1 alimenta el buffer de 9 frames
            sólo cada N frames del video. Reduce inferencias y RAM ~stride×
            a costa de recall (el balón salta más entre frames del buffer).
        deshake: alinea los 9 frames de cada ventana al central antes de
            inferir. OPT-IN: default False = byte-idéntico al de siempre.

            Medido (ab_deshake, 200 frames, movimiento sintético calibrado
            contra el perfil real de nac_183WwxRkPW):

              material MOVIDO  : recall 26% -> 49%  (+22 puntos)
              material ESTABLE : recall 100% -> 94% ( -6 puntos)
              costo de tiempo  : 1.33x

            O sea: ENCIÉNDELO en material a pulso, APÁGALO en trípode. No
            es un default razonable, es una palanca que depende de cómo
            se grabó. El protocolo S24U del Estatal pide trípode
            justamente para no necesitarla.
        verbose: imprimir progreso.

    Returns:
        List of {"frame": int, "x": float, "y": float, "radius": float,
                 "confidence": float}
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Modelo VballNet no encontrado en {model_path}. "
            f"Descárgalo de https://github.com/asigatchov/fast-volleyball-tracking-inference"
        )

    # Cargar modelo repartiendo el grafo entre la GPU integrada (la que haya)
    # y la CPU. device_utils antepone el EP de la iGPU y deja CPU al final,
    # así ORT manda a CPU los ops que la iGPU no soporta. (Antes había un
    # fallback con CUDA+CPU hardcodeado "por si device_utils no estaba": es un
    # módulo hermano que siempre existe, y ese fallback ignoraba DirectML/
    # OpenVINO — violaba el reparto iGPU+CPU justo en las máquinas objetivo.)
    import device_utils
    session = device_utils.make_ort_session(model_path, prefer=device)
    _check_compatible_model(session, model_path)
    if verbose:
        print(f"[VballNet] Providers: {session.get_providers()}")
    input_name = session.get_inputs()[0].name

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No pude abrir video: {video_path}")

    try:
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if verbose:
            print(f"[VballNet] Video: {orig_w}x{orig_h}, {total} frames "
                  f"(stride={stride})")
            print(f"[VballNet] Modelo: {model_path.name}")

        detections = []
        # Buffer circular de SEQ_LEN frames preprocesados + sus índices originales
        # del video. Cuando stride > 1, los slots del buffer ya no son frames
        # contiguos, así que necesitamos rastrear el frame_idx real de cada uno
        # para reportar la detección en coords de tiempo correctas.
        buffer = []
        buffer_indices = []
        grises = []            # mismos frames en resolución original
        escala_x = orig_w / MODEL_W
        escala_y = orig_h / MODEL_H
        frame_idx = 0
        evaluated = 0  # nº de frames donde corrimos inferencia (denominador correcto del rate)
        center = SEQ_LEN // 2

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Submuestreo opcional: leer todos los frames pero alimentar el buffer
            # sólo cada `stride`. Bajar el costo de inferencia y el footprint del
            # session de ONNX, que es lo que revienta la RAM en clips largos.
            if stride > 1 and frame_idx % stride != 0:
                frame_idx += 1
                continue

            if deshake:
                gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                proc = _a_entrada(gris)
                grises.append(gris)
                if len(grises) > SEQ_LEN:
                    grises.pop(0)
            else:
                proc = _preprocess_frame(frame)
            buffer.append(proc)
            buffer_indices.append(frame_idx)

            # Mantener solo los últimos SEQ_LEN frames muestreados
            if len(buffer) > SEQ_LEN:
                buffer.pop(0)
                buffer_indices.pop(0)

            if len(buffer) == SEQ_LEN:
                ventana = (_alinear_ventana(grises, buffer, center,
                                            escala_x, escala_y)
                           if deshake else buffer)
                # Stack en formato (1, SEQ_LEN, H, W) - channels-first
                input_tensor = np.stack(ventana, axis=0)[np.newaxis, ...]
                output = session.run(None, {input_name: input_tensor})[0]
                evaluated += 1

                # output shape: (1, SEQ_LEN, H, W) — un heatmap por cada frame de la
                # secuencia. El frame central tiene contexto pasado y futuro
                # balanceado; los extremos sólo ven medio contexto y dan peor recall.
                heatmap = output[0, center]

                det = _postprocess_heatmap(heatmap, threshold, orig_w, orig_h)
                if det is not None:
                    det["frame"] = buffer_indices[center]
                    detections.append(det)

            frame_idx += 1
            if verbose and frame_idx % 500 == 0:
                print(f"[VballNet] frame {frame_idx}/{total} | "
                      f"detecciones: {len(detections)}")
    finally:
        cap.release()

    if verbose:
        rate = len(detections) / max(evaluated, 1) * 100
        print(f"[VballNet] ✓ {len(detections)} balones / {evaluated} frames "
              f"evaluados ({rate:.1f}%) — video={frame_idx} frames")

    return detections


def load_balls_from_csv(csv_path):
    """
    Lee un ball.csv generado por el repo asigatchov directamente.
    Útil si ya pre-procesaste el video por separado.

    Formato esperado: Frame,Visibility,X,Y,Radius
    """
    import csv
    detections = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if int(row["Visibility"]) == 1:
                detections.append({
                    "frame": int(row["Frame"]),
                    "x": float(row["X"]),
                    "y": float(row["Y"]),
                    "radius": float(row["Radius"]),
                    "confidence": 1.0,
                })
    return detections


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    import argparse
    p = argparse.ArgumentParser(description="VballNet ball detector standalone")
    p.add_argument("video")
    p.add_argument("--model", required=True, help="Ruta al .onnx de VballNet")
    p.add_argument("--out", default="vballnet_detections.csv",
                   help="CSV de salida")
    p.add_argument("--threshold", type=float, default=HEATMAP_THRESHOLD)
    p.add_argument("--stride", type=int, default=1,
                   help="Submuestreo del buffer (1=todos los frames). "
                        "Subir reduce inferencias y RAM a costa de recall.")
    a = p.parse_args()

    # Reparto iGPU+CPU FIJO (device_utils): no se elige el dispositivo.
    dets = detect_balls(a.video, a.model, threshold=a.threshold,
                        stride=a.stride, device=None)

    import csv
    with open(a.out, "w", newline="") as f:
        # fieldnames desde los datos: detect_balls creció (area, peak) y la
        # lista fija tiraba ValueError con todo el CSV vacío (2026-08-16)
        campos = list(dets[0].keys()) if dets else [
            "frame", "x", "y", "radius", "confidence"]
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(dets)
    print(f"✓ Guardado en {a.out}")
