"""
jersey_id.py — Identificación de jugadora por número de jersey.

CLARA ya asigna IDs de track persistentes (ByteTrack), pero esos IDs son
anónimos y se reinician en cada video: el track #5 de hoy no es el track #5
de mañana. Este módulo convierte un track anónimo en una jugadora con nombre
leyendo el número del jersey y cruzándolo contra un roster conocido.

POR QUÉ NÚMERO Y NO CARA
------------------------
Reconocimiento facial no sirve en voleibol amateur: blur de movimiento,
jugadoras de espaldas la mitad del tiempo, caras de pocos píxeles en video de
baja resolución. El número de jersey es texto grande y de alto contraste
diseñado precisamente para leerse a distancia. Lo tratamos como un problema
de scene text recognition (igual que la literatura de SoccerNet jersey number).

EL TRUCO: VOTACIÓN POR TRACK, NO POR FRAME
------------------------------------------
El número solo es legible en una fracción de los frames (espalda de frente,
sin oclusión, sin blur). Un solo frame es poco confiable. Pero ByteTrack ya
mantiene el ID del track durante toda la jugada — así que acumulamos cada
lectura de OCR como un VOTO ponderado por confianza sobre ese track, y al
final el número con más peso gana. Una mala lectura aislada queda enterrada
por las buenas.

CONJUNTO CERRADO
----------------
Solo cuentan votos por números que están en el roster. Si el OCR lee "33" y
nadie en Las Chispas usa el 33, el voto se descarta. Esto filtra casi todos
los errores de OCR sin entrenar nada. Consecuencia útil: las jugadoras rival
(que no están en el roster) se quedan como tracks anónimos — exactamente lo
que quieres para scouting (identificas a las tuyas, las rivales se analizan
por zona).

EL MOTOR OCR: GLM-OCR (Hugging Face)
------------------------------------
Usamos `zai-org/GLM-OCR`, el modelo multimodal de OCR de Z.ai cargado vía
`transformers` (clase GlmOcrForConditionalGeneration). Es un VLM
encoder-decoder (CogViT + decoder GLM-0.5B) entrenado para reconocimiento de
texto de documentos; le pasamos el recorte del torso y le pedimos el texto.
Como es generativo no devuelve una "confianza" como easyocr — la derivamos de
la probabilidad media de los tokens generados (output_scores), de modo que la
votación ponderada por confianza por track sigue funcionando igual.

Corre 100% local (no necesita API key). Pesa más que easyocr y es más lento
por lectura, así que el llamador debe espaciar las observaciones (id_stride) y
este módulo además topa las observaciones por track (max_obs_per_track). Si
hay GPU (CUDA/MPS) la usa automáticamente.

LIMITACIONES CONOCIDAS
----------------------
- Si una rival usa un número que coincide con uno del roster, se etiqueta
  mal. Mitigación: el track trae `side` (A/B) — filtra por lado en el reporte.
- Kit Casa (hueso con números rosa palo): contraste bajo. GLM-OCR tolera mejor
  el bajo contraste que un OCR clásico, pero en partido de local espera más
  lecturas fallidas — la votación por track lo compensa parcialmente.
- OCR generativo es costoso. Sin GPU, sé generoso con id_stride.

Dependencia: transformers>=5.1.0 (GLM-OCR se añadió en 5.1.0), torch y Pillow.
torch ya lo instala ultralytics para YOLO; transformers ya es dependencia del
procesador ViT (--vit). Pillow viene con torchvision/transformers.
"""
import json
import os
import re
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

# Índices de keypoints COCO usados para recortar la zona del número.
L_SHOULDER, R_SHOULDER = 5, 6
L_HIP, R_HIP = 11, 12

# ID del modelo en Hugging Face Hub.
GLM_OCR_MODEL = "zai-org/GLM-OCR"
# Prompt nativo de reconocimiento de texto de GLM-OCR.
GLM_OCR_PROMPT = "Text Recognition:"


def _pick_device(prefer=None):
    """Device torch ('cuda' | 'mps' | 'xpu' | 'cpu') para GLM-OCR y YOLO.

    GLM-OCR es un modelo PyTorch, así que se reparte igual que el resto de la
    familia torch de CLARA (YOLO/ViT/SAM): la GPU —integrada o discreta: NVIDIA
    'cuda', Apple 'mps', Intel iGPU 'xpu'— corre la red y la CPU el resto del
    pipeline. Reusa `device_utils.pick_torch_device` (que respeta $CLARA_DEVICE)
    cuando está disponible; si no, autodetecta localmente. Cae a 'cpu' si no hay
    acelerador o el prefer pedido no existe.

    `prefer`: None/'auto'/'gpu' | 'cpu' | 'cuda' | 'mps' | 'xpu' | 'openvino' |
    'dml' (los dos últimos, propios de ONNX, se resuelven al mejor torch que
    haya).
    """
    try:
        from device_utils import pick_torch_device
        return pick_torch_device(prefer)
    except Exception:
        pass
    # Fallback sin device_utils (mismo orden de preferencia).
    try:
        import torch
    except ImportError:
        return "cpu"
    p = str(prefer or "auto").strip().lower()
    if p == "cpu":
        return "cpu"
    try:
        if torch.cuda.is_available() and p in ("auto", "gpu", "cuda"):
            return "cuda"
    except Exception:
        pass
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available() and p in ("auto", "gpu", "mps"):
        return "mps"
    xpu = getattr(torch, "xpu", None)
    if xpu is not None and xpu.is_available() and p in ("auto", "gpu", "xpu"):
        return "xpu"
    return "cpu"  # prefer explícito no disponible -> CPU


def load_roster(path):
    """Lee roster.json -> dict {int numero: str nombre}.

    Formato esperado:
        {"team": "...", "players": {"5": "Jess", "7": "...", ...}}
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"No encontré el roster: {path}. Copia roster.example.json "
            f"a roster.json y pon tus jugadoras."
        )
    data = json.loads(p.read_text())
    players = data.get("players", {})
    roster = {}
    for num, name in players.items():
        try:
            roster[int(num)] = str(name)
        except (ValueError, TypeError):
            continue
    if not roster:
        raise ValueError(f"El roster {path} no tiene jugadoras válidas.")
    return roster


def torso_crop(frame, bbox, pose=None, pad=0.18):
    """Recorta la región del número del jersey.

    Con pose disponible usa hombros (5,6) y caderas (11,12): el número va
    en ese rectángulo (pecho al frente, espalda alta atrás). Sin pose, cae
    a proporciones del bbox — el número se ubica en el torso medio-alto.

    Devuelve el recorte BGR, o None si la geometría es inválida.
    """
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    if bw < 4 or bh < 4:
        return None

    cx1 = cy1 = cx2 = cy2 = None
    if pose is not None:
        kp = pose.get("kp")
        sc = pose.get("sc")
        if kp is not None and sc is not None and len(kp) > R_HIP:
            idx = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
            if all(sc[i] >= 0.3 for i in idx):
                xs = [kp[i][0] for i in idx]
                ys = [kp[i][1] for i in idx]
                cx1, cx2 = min(xs), max(xs)
                cy1, cy2 = min(ys), max(ys)

    if cx1 is None:  # fallback por proporciones del bbox
        cx1 = x1 + 0.12 * bw
        cx2 = x2 - 0.12 * bw
        cy1 = y1 + 0.18 * bh
        cy2 = y1 + 0.55 * bh

    # padding y recorte seguro a los límites del frame
    px, py = pad * (cx2 - cx1), pad * (cy2 - cy1)
    ix1 = max(0, int(cx1 - px));  iy1 = max(0, int(cy1 - py))
    ix2 = min(W, int(cx2 + px));  iy2 = min(H, int(cy2 + py))
    if ix2 - ix1 < 6 or iy2 - iy1 < 6:
        return None
    return frame[iy1:iy2, ix1:ix2]


def preprocess_for_ocr(crop, min_side=128, max_side=448):
    """Prepara el recorte BGR para GLM-OCR: lo deja en color y ajusta su
    resolución. A diferencia de un OCR clásico, un VLM aprovecha la imagen
    natural en color — nada de gris/binarización.

    Dos topes:
    - `min_side`: sube resolución de recortes diminutos para no perder trazos.
    - `max_side`: BAJA recortes enormes. El costo del encoder de visión escala
      con el nº de tokens (≈ área en píxeles), así que recortar el lado mayor
      reduce mucho el cómputo en CPU sin perder el número (un dorsal se lee de
      sobra a ~448 px). Clave para que GLM-OCR sea usable sin GPU.
    """
    h, w = crop.shape[:2]
    short, long = min(h, w), max(h, w)
    if short < min_side:
        scale = min_side / short
        crop = cv2.resize(crop, (max(1, int(w * scale)), max(1, int(h * scale))),
                          interpolation=cv2.INTER_CUBIC)
        h, w = crop.shape[:2]
        long = max(h, w)
    if long > max_side:
        scale = max_side / long
        crop = cv2.resize(crop, (max(1, int(w * scale)), max(1, int(h * scale))),
                          interpolation=cv2.INTER_AREA)
    return crop


class JerseyIdentifier:
    """Lee números de jersey y resuelve identidades por votación por track.

    Uso:
        ident = JerseyIdentifier("roster.json")
        # en el loop, cada id_stride muestras:
        ident.observe(track_id, frame_img, bbox, pose=sample.get("pose"))
        # al final:
        identities = ident.resolve()   # {track_id: {...}}
    """

    def __init__(self, roster_path=None, min_crop_px=40,
                 vote_threshold=1.5, min_dominance=0.5,
                 max_obs_per_track=30, ocr_conf_min=0.3,
                 model_id=GLM_OCR_MODEL, max_new_tokens=32,
                 device=None, ocr_max_side=448, cpu_quantize=True,
                 num_threads=None):
        """
        roster_path       JSON {num: nombre}. Si es None -> modo ABIERTO: se
                          aceptan TODOS los números 1-99 que lea el OCR (sirve
                          para descubrir el roster). Con roster: conjunto cerrado
                          (solo cuentan números del roster) + nombres.
        min_crop_px       lado mínimo del recorte; más chico = OCR basura, se salta
        vote_threshold    peso acumulado mínimo (suma de confianzas) para nombrar
        min_dominance     fracción del peso total que debe llevarse el ganador
        max_obs_per_track tope de observaciones por track (acota costo de OCR)
        ocr_conf_min      confianza mínima (prob. media de tokens) para contar
        model_id          modelo GLM-OCR en Hugging Face Hub
        max_new_tokens    tope de tokens a generar (un número es cortísimo)
        device            'cuda'/'mps'/'cpu' o None (autodetecta)
        ocr_max_side      lado máx. del recorte que se manda al OCR (menos tokens
                          de visión = menos cómputo; clave en CPU)
        cpu_quantize      en CPU, cuantiza dinámicamente a INT8 las capas Linear
                          (acelera bastante el decoder en CPU). Degrada con
                          gracia si la cuantización falla.
        num_threads       hilos de torch en CPU (None = todos los cores)
        """
        if roster_path is not None:
            self.roster = load_roster(roster_path)
            self.valid_numbers = set(self.roster)   # conjunto cerrado
        else:
            self.roster = {}
            self.valid_numbers = None               # open-set (descubrir)
        self.min_crop_px = min_crop_px
        self.vote_threshold = vote_threshold
        self.min_dominance = min_dominance
        self.max_obs_per_track = max_obs_per_track
        self.ocr_conf_min = ocr_conf_min
        self.max_new_tokens = max_new_tokens
        self.ocr_max_side = ocr_max_side

        # votos[tid] = {numero: peso_acumulado};  obs[tid] = lecturas intentadas
        self._votes = defaultdict(lambda: defaultdict(float))
        self._obs = defaultdict(int)

        # Import perezoso: transformers/torch son pesados y GLM-OCR descarga
        # pesos la primera vez. Así clara.py puede capturar el ImportError con
        # gracia y seguir sin identificación.
        try:
            import torch
            from transformers import AutoProcessor, GlmOcrForConditionalGeneration
        except ImportError as e:
            raise ImportError(
                "GLM-OCR requiere transformers>=5.1.0 y torch. "
                "Instala con: pip install 'transformers>=5.1.0' torch pillow"
            ) from e

        self._torch = torch
        # Reparto vendor-agnóstico GPU integrada/discreta + CPU, con la misma
        # lógica que el resto de CLARA (device_utils). `device` es el "prefer":
        # auto|gpu|cpu|cuda|mps|xpu|openvino|dml; cae a CPU si no hay acelerador.
        #   - NVIDIA discreta/Jetson y AMD discreta (ROCm/Linux) -> 'cuda'
        #   - Apple Silicon -> 'mps'
        #   - Intel iGPU/dGPU (intel-extension-for-pytorch) -> 'xpu'
        self._device = _pick_device(device)

        # iGPU AMD (APU) o cualquier GPU DX12 en Windows -> DirectML. torch no la
        # expone como cuda/mps/xpu, hay que pedir su device aparte (torch-directml).
        # Solo si no encontramos otro acelerador y el prefer no es CPU explícito.
        self._dml = None
        pref = str(device or "auto").strip().lower()
        if self._device == "cpu" and pref in ("auto", "gpu", "dml", "directml"):
            try:
                import torch_directml
                if torch_directml.is_available():
                    self._dml = torch_directml.device()
                    self._device = self._dml  # objeto device, no string
                    print("[jersey_id] DirectML detectado (iGPU/GPU DX12).")
            except Exception:
                pass

        is_cpu = isinstance(self._device, str) and self._device == "cpu"
        # CPU y DirectML en float32 (estable); cuda/mps/xpu en float16.
        dtype = torch.float32 if (is_cpu or self._dml is not None) else torch.float16

        # En CPU, exprime todos los cores para los matmuls del transformer.
        if is_cpu:
            try:
                n = num_threads or os.cpu_count() or 1
                torch.set_num_threads(n)
            except Exception:
                pass

        print(f"[jersey_id] Cargando GLM-OCR ({model_id}) en {self._device} "
              f"(descarga pesos la 1a vez)...")
        self._processor = AutoProcessor.from_pretrained(model_id)
        self._model = GlmOcrForConditionalGeneration.from_pretrained(
            model_id, dtype=dtype, low_cpu_mem_usage=True)
        self._model.to(self._device)
        self._model.eval()

        # Cuantización dinámica INT8 (solo CPU): acelera las capas Linear del
        # decoder sin reentrenar. Si la arquitectura no la soporta, seguimos en
        # float32 sin tumbar la carga.
        #
        # Vía torchao: `quantize_` + Int8DynamicActivationInt8WeightConfig es el
        # reemplazo directo del viejo `torch.quantization.quantize_dynamic`,
        # deprecado en PyTorch. Es int8 dinámico en la activación + int8 en el
        # peso, así que conserva el speedup y da mejor precisión que weight-only.
        # Por defecto solo toca las capas Linear, igual que el {torch.nn.Linear}
        # de antes. Dos sutilezas: (1) `quantize_` MUTA el modelo in-place y
        # devuelve None — NO reasignar self._model (al revés que quantize_dynamic,
        # que devolvía una copia); (2) el kernel int8 de torchao rinde mejor con
        # torch.compile y en CPU puro el perfil de latencia puede diferir del
        # viejo path — conviene medir antes/después.
        if is_cpu and cpu_quantize:
            try:
                from torchao.quantization import (
                    quantize_, Int8DynamicActivationInt8WeightConfig)
                quantize_(self._model, Int8DynamicActivationInt8WeightConfig())
                print("[jersey_id] CPU: cuantización dinámica INT8 activa.")
            except Exception as e:
                print(f"[jersey_id] CPU: cuantización no disponible ({e}); "
                      f"sigo en float32.")

    @property
    def device(self):
        """Device torch resuelto ('cuda'|'mps'|'xpu'|'cpu'). Útil para que el
        detector de personas (YOLO) use el mismo acelerador."""
        return self._device

    def _read_number_text(self, pil_img):
        """Corre GLM-OCR sobre una imagen PIL. Devuelve (texto, confianza).

        La confianza es la probabilidad media de los tokens generados — proxy
        razonable de qué tan seguro está el modelo de la lectura.
        """
        torch = self._torch
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": GLM_OCR_PROMPT},
            ],
        }]
        inputs = self._processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt").to(self._device)

        with torch.inference_mode():
            gen = self._model.generate(
                **inputs, max_new_tokens=self.max_new_tokens,
                do_sample=False, output_scores=True,
                return_dict_in_generate=True)

        in_len = inputs["input_ids"].shape[1]
        new_tokens = gen.sequences[0][in_len:]
        text = self._processor.decode(new_tokens, skip_special_tokens=True)

        # Confianza = prob. media (softmax) de los tokens efectivamente generados.
        probs = []
        for step_logits, tok_id in zip(gen.scores, new_tokens):
            p = torch.softmax(step_logits[0].float(), dim=-1)[tok_id].item()
            probs.append(p)
        conf = float(np.mean(probs)) if probs else 0.0
        return text, conf

    def observe(self, tid, frame, bbox, pose=None):
        """Intenta leer el número de un track en un frame. Acumula votos.

        Es barato salir temprano: si el track ya tiene suficientes
        observaciones, no corremos OCR otra vez.
        """
        if self._obs[tid] >= self.max_obs_per_track:
            return
        crop = torso_crop(frame, bbox, pose=pose)
        if crop is None or min(crop.shape[:2]) < self.min_crop_px:
            return
        self._obs[tid] += 1

        proc = preprocess_for_ocr(crop, max_side=self.ocr_max_side)
        # GLM-OCR espera RGB; cv2 entrega BGR.
        try:
            from PIL import Image
            pil_img = Image.fromarray(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))
            text, conf = self._read_number_text(pil_img)
        except Exception:
            return

        if conf < self.ocr_conf_min:
            return
        # GLM puede devolver texto extra; extraemos cada grupo de 1-2 dígitos.
        for grp in re.findall(r"\d{1,2}", text):
            num = int(grp)
            if self.valid_numbers is not None:
                # conjunto cerrado: solo números del roster
                if num not in self.valid_numbers:
                    continue
            else:
                # open-set: cualquier dorsal plausible (1-99)
                if not (1 <= num <= 99):
                    continue
            self._votes[tid][num] += conf

    def resolve(self):
        """Cierra la votación. Devuelve {tid: identidad}.

        identidad = {number, name, confidence, votes, weight}
        number es None cuando no hay evidencia suficiente -> 'desconocida'.
        """
        out = {}
        for tid, obs in self._obs.items():
            votes = self._votes.get(tid, {})
            total = sum(votes.values())
            if not votes or total <= 0:
                out[tid] = {"number": None, "name": "desconocida",
                            "confidence": 0.0, "votes": obs, "weight": 0.0}
                continue
            best_num = max(votes, key=votes.get)
            best_w = votes[best_num]
            dominance = best_w / total
            named = (best_w >= self.vote_threshold and
                     dominance >= self.min_dominance)
            if named:
                # nombre del roster si existe; si no (open-set), usa "#N"
                name = self.roster.get(best_num, f"#{best_num}")
            else:
                name = "desconocida"
            out[tid] = {
                "number": best_num if named else None,
                "name": name,
                "confidence": round(dominance, 2),
                "votes": obs,
                "weight": round(best_w, 2),
            }
        return out


# ────────────────────────────────────────────────────────────────────────────
# CLI: corre el pipeline mínimo (detección de personas + GLM-OCR) sobre un video
# o imagen(es) y escupe el roster de números detectados (con nombres si hay).
# ────────────────────────────────────────────────────────────────────────────

_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _iter_video_frames(path, stride, max_frames):
    """Genera (frame_idx, frame_bgr) salteando `stride` frames."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"No pude abrir el video: {path}")
    idx = served = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % stride == 0:
                yield idx, frame
                served += 1
                if max_frames and served >= max_frames:
                    break
            idx += 1
    finally:
        cap.release()


def _list_images(path):
    """Devuelve lista de rutas de imagen para un archivo o carpeta."""
    p = Path(path)
    if p.is_dir():
        return sorted(q for q in p.iterdir()
                      if q.suffix.lower() in _IMAGE_EXTS)
    return [p]


def run_on_source(source, identifier, detector_model="yolo26m.pt",
                  stride=6, max_frames=0, conf=0.35, device=None):
    """Detecta personas en `source`, corre GLM-OCR y devuelve identidades.

    - Video: usa tracking (ByteTrack) para que los votos de un mismo jugador
      a lo largo de la jugada se acumulen en el mismo track.
    - Imagen(es): cada detección es su propio "track" (sin persistencia).
    """
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError(
            "Se necesita ultralytics para detectar personas. "
            "Instala con: pip install ultralytics"
        ) from e

    # Mismo acelerador que GLM-OCR (GPU integrada/discreta o CPU): la red de
    # detección corre en GPU y la CPU se ocupa del resto, igual que en clara.py.
    if device is None:
        device = getattr(identifier, "device", None)
    # ultralytics solo entiende strings ('cpu'/'cuda'/'mps'/'xpu'/índice). Si el
    # OCR quedó en DirectML (objeto device), detectamos en CPU y dejamos la iGPU
    # para el OCR (igual sigue siendo reparto GPU+CPU).
    if device is not None and not isinstance(device, str):
        device = "cpu"

    model = YOLO(detector_model)
    src = Path(source)
    ext = src.suffix.lower()

    if src.is_file() and ext in _VIDEO_EXTS:
        n = 0
        for fidx, frame in _iter_video_frames(src, stride, max_frames):
            res = model.track(frame, persist=True, classes=[0],
                              conf=conf, verbose=False, device=device)
            r = res[0]
            if r.boxes is None or r.boxes.id is None:
                continue
            ids = r.boxes.id.int().cpu().tolist()
            xyxy = r.boxes.xyxy.cpu().numpy()
            for tid, box in zip(ids, xyxy):
                bbox = [int(v) for v in box[:4]]
                identifier.observe(tid, frame, bbox)
            n += 1
            print(f"\r[jersey_id] frames procesados: {n}", end="", flush=True)
        print()
    else:
        # imagen única o carpeta de imágenes
        synthetic = 0
        for img_path in _list_images(src):
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            res = model.predict(frame, classes=[0], conf=conf,
                                verbose=False, device=device)
            r = res[0]
            if r.boxes is None:
                continue
            xyxy = r.boxes.xyxy.cpu().numpy()
            for box in xyxy:
                bbox = [int(v) for v in box[:4]]
                identifier.observe(synthetic, frame, bbox)
                synthetic += 1
            print(f"[jersey_id] {img_path.name}: {len(xyxy)} persona(s)")

    return identifier.resolve()


def build_roster(identities):
    """Colapsa identidades por-track en un roster por número.

    Devuelve lista ordenada de dicts: {number, name, tracks, weight, confidence}
    agregando todos los tracks que resolvieron al mismo número.
    """
    by_num = {}
    for ident in identities.values():
        num = ident.get("number")
        if num is None:
            continue
        slot = by_num.setdefault(num, {
            "number": num, "name": ident["name"],
            "tracks": 0, "weight": 0.0, "confidence": 0.0})
        slot["tracks"] += 1
        slot["weight"] += ident["weight"]
        slot["confidence"] = max(slot["confidence"], ident["confidence"])
    roster = sorted(by_num.values(), key=lambda d: d["number"])
    for slot in roster:
        slot["weight"] = round(slot["weight"], 2)
    return roster


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser(
        description="Detecta jugadoras y lee sus números de jersey con "
                    "GLM-OCR. Escupe el roster de números (y nombres si pasas "
                    "--roster).")
    ap.add_argument("source", help="video, imagen o carpeta de imágenes")
    ap.add_argument("--roster", default=None,
                    help="roster.json {num: nombre} para nombrar y filtrar "
                         "(conjunto cerrado). Sin esto: descubre todos los "
                         "números (open-set).")
    ap.add_argument("--detector", default="yolo26m.pt",
                    help="modelo YOLO de detección de personas")
    ap.add_argument("--stride", type=int, default=6,
                    help="corre OCR cada N frames (solo video)")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="tope de frames procesados (0 = sin tope)")
    ap.add_argument("--conf", type=float, default=0.35,
                    help="umbral de confianza del detector de personas")
    ap.add_argument("--device", default=None,
                    help="prefer de dispositivo: auto|gpu|cpu|cuda|mps|xpu|"
                         "dml. cuda cubre NVIDIA y AMD-ROCm; xpu = iGPU Intel; "
                         "dml = iGPU AMD/Intel en Windows (DirectML). Auto si "
                         "se omite (respeta $CLARA_DEVICE).")
    ap.add_argument("--ocr-max-side", type=int, default=448,
                    help="lado máx. del recorte que ve el OCR; bajarlo acelera "
                         "mucho en CPU (menos tokens de visión)")
    ap.add_argument("--no-quantize", action="store_true",
                    help="desactiva la cuantización INT8 dinámica en CPU")
    ap.add_argument("--threads", type=int, default=None,
                    help="hilos de torch en CPU (default: todos los cores)")
    ap.add_argument("--max-new-tokens", type=int, default=32,
                    help="tope de tokens generados por lectura (un dorsal es "
                         "cortísimo; bajarlo acelera en CPU)")
    ap.add_argument("--out", default=None,
                    help="escribe el roster como JSON en esta ruta")
    args = ap.parse_args(argv)

    # Banner de reparto de dispositivo (mismo que el resto de CLARA).
    try:
        from device_utils import describe
        print(describe(args.device))
    except Exception:
        pass

    identifier = JerseyIdentifier(
        roster_path=args.roster, device=args.device,
        ocr_max_side=args.ocr_max_side, cpu_quantize=not args.no_quantize,
        num_threads=args.threads, max_new_tokens=args.max_new_tokens)
    mode = "cerrado (roster)" if args.roster else "abierto (descubrir)"
    print(f"[jersey_id] modo {mode} · device GLM-OCR: {identifier.device}")

    # No pasamos el prefer crudo a YOLO: run_on_source toma el device YA
    # resuelto del identifier (str torch o device DirectML), así no rompe.
    identities = run_on_source(
        args.source, identifier, detector_model=args.detector,
        stride=args.stride, max_frames=args.max_frames,
        conf=args.conf)

    roster = build_roster(identities)

    print("\n══════════ ROSTER DETECTADO ══════════")
    if not roster:
        print("  (ningún número superó el umbral de votación)")
    else:
        for slot in roster:
            print(f"  #{slot['number']:<3} {slot['name']:<20} "
                  f"tracks={slot['tracks']}  conf={slot['confidence']}  "
                  f"peso={slot['weight']}")
    print("══════════════════════════════════════")

    if args.out:
        payload = {
            "roster": roster,
            "tracks": {str(tid): ident for tid, ident in identities.items()},
        }
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False,
                                             indent=2))
        print(f"[jersey_id] roster escrito en {args.out}")

    return roster


if __name__ == "__main__":
    main()
