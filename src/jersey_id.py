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

EL MOTOR OCR: CASCADE PARSeq-small → GLM-OCR
--------------------------------------------
Dos OCR complementarios trabajando JUNTOS, no uno u otro:

  1) PARSeq-small (PARSeq-S, `baudm/parseq` vía torch.hub) es un modelo de
     scene text recognition COMPACTO y RÁPIDO, hecho a la medida para leer
     texto en imágenes naturales. Es el LECTOR RÁPIDO: corre en CADA recorte
     de torso (cropeado por pose). Cuando lee un número del roster con alta
     confianza, vota y listo — cubre la mayoría de los frames nítidos casi
     gratis.

  2) GLM-OCR (`zai-org/GLM-OCR`, VLM multimodal de Z.ai vía `transformers`) es
     PESADO pero mucho más robusto a bajo contraste y blur. Es el ADJUDICADOR:
     sólo se invoca cuando PARSeq DUDA (recorte borroso, Kit Casa de bajo
     contraste, espalda a medias) — justo los frames difíciles donde un VLM
     grande gana. Su lectura también vota.

  3) Si ambos motores coinciden en el mismo número, ese número recibe un BONO
     de acuerdo: dos modelos independientes coincidiendo es evidencia fuerte.

Ambos motores votan en la MISMA urna por track (ponderada por confianza) y
ambos pasan por el mismo filtro de roster. El cascade reparte el costo: PARSeq
resuelve lo fácil rápido y reserva el VLM caro para lo difícil. Y DEGRADA CON
GRACIA: si PARSeq no carga (faltan timm/pytorch-lightning) el cascade corre
sólo con GLM-OCR; si GLM no carga, sólo con PARSeq. La confianza de cada motor
se normaliza a [0,1] (PARSeq: media de prob. por carácter; GLM: media de prob.
de los tokens generados), así la votación ponderada funciona igual para ambos.

Ambos corren 100% local (no necesitan API key) y siguen el reparto de
dispositivo de CLARA (GPU integrada/discreta + CPU; ver device_utils).

LIMITACIONES CONOCIDAS
----------------------
- Si una rival usa un número que coincide con uno del roster, se etiqueta
  mal. Mitigación: el track trae `side` (A/B) — filtra por lado en el reporte.
- Kit Casa (hueso con números rosa palo): contraste bajo. Aquí PARSeq suele
  dudar y el cascade escala a GLM-OCR, que tolera mejor el bajo contraste; la
  votación por track lo compensa cuando ambos fallan.
- El VLM (GLM) es costoso. Sin GPU, sé generoso con id_stride y deja que
  PARSeq haga el grueso del trabajo (es el camino barato del cascade).

Dependencias:
- GLM-OCR: transformers>=5.1.0 (GLM-OCR se añadió en 5.1.0), torch, Pillow.
- PARSeq-small: torch + torchvision y, vía torch.hub, timm + pytorch-lightning.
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
# Confianza mínima por keypoint de pose para fiarse del recorte por torso
# (antes era un 0.3 hardcodeado dentro de torso_crop — ahora es tuneable).
TORSO_POSE_CONF = 0.3

# ID del modelo en Hugging Face Hub.
GLM_OCR_MODEL = "zai-org/GLM-OCR"
# Prompt nativo de reconocimiento de texto de GLM-OCR.
GLM_OCR_PROMPT = "Text Recognition:"
# Entrypoint de torch.hub para PARSeq. 'parseq' = PARSeq-S (la variante "small"
# del paper, ≈23.8M); 'parseq_tiny' es PARSeq-Ti.
PARSEQ_DEFAULT = "parseq"


def _pick_device(prefer=None):
    """Device torch ('cuda' | 'mps' | 'xpu' | 'cpu') para los OCR y YOLO.

    Los OCR de CLARA son modelos PyTorch, así que se reparten igual que el
    resto de la familia torch (YOLO/ViT/SAM): la GPU —integrada o discreta:
    NVIDIA 'cuda', Apple 'mps', Intel iGPU 'xpu'— corre la red y la CPU el
    resto del pipeline. Reusa `device_utils.pick_torch_device`, que impone el
    reparto iGPU+CPU FIJO (ignora `prefer`); si device_utils no está, autodetecta
    localmente con el mismo orden de preferencia y cae a 'cpu' si no hay GPU.

    `prefer` se conserva solo para el fallback sin device_utils; con device_utils
    presente (el caso normal) se ignora — no hay elección de dispositivo.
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


def clean_jersey_text(text_raw):
    """Limpieza estricta de caracteres deportivos tras el OCR.

    El dominio de un dorsal de voleibol es CERRADO: solo dígitos (1-99).
    PARSeq-small es un transformer de texto general entrenado en texto
    natural; si ve una arruga en un crop diminuto del fondo de la cancha,
    puede leer una letra en vez de un dígito (ej. '1O' en vez de '10',
    'S2' en vez de '52', 'l8' en vez de '18').

    Esta función fuerza el dominio cerrado:
      1) Primero extrae solo dígitos (si hay, son lo que buscamos).
      2) Si no quedan dígitos, mapea las confusiones mas comunes de OCR
         genérico (O→0, I/l→1, S→5, Z→2, B→8, etc.) e intenta extraer
         dígitos del texto mapeado.

    Devuelve el texto limpio (solo dígitos) o cadena vacía si nada.
    """
    # Reemplazos comunes de confusion de OCR generico.
    # Se aplican ANTES de extraer dígitos para corregir '1O'→'10', 'S2'→'52', etc.
    # Los caracteres que YA son dígitos no están en el mapa y pasan intactos.
    replacements = {
        'O': '0', 'o': '0',
        'I': '1', 'i': '1', 'l': '1', 'L': '1',
        'S': '5', 's': '5',
        'Z': '2', 'z': '2',
        'B': '8', 'b': '6',
        'G': '6', 'g': '6',
        'T': '7', 't': '7',
        'A': '4', 'a': '4',
        'D': '0',  # 'D' se confunde con '0' partido
    }
    text_mapped = "".join([replacements.get(c, c) for c in text_raw])
    # Forzar dominio cerrado: eliminar todo lo que no sea dígito
    text_clean = "".join([char for char in text_mapped if char.isdigit()])
    return text_clean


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
        if (kp is not None and sc is not None
                and len(kp) > R_HIP and len(sc) > R_HIP):
            idx = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
            if all(sc[i] >= TORSO_POSE_CONF for i in idx):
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
    """Prepara el recorte BGR para el OCR: lo deja en color y ajusta su
    resolución. A diferencia de un OCR clásico, tanto un VLM (GLM) como un STR
    moderno (PARSeq) aprovechan la imagen natural en color — nada de
    gris/binarización.

    Dos topes:
    - `min_side`: sube resolución de recortes diminutos para no perder trazos.
    - `max_side`: BAJA recortes enormes. El costo del encoder de visión escala
      con el nº de tokens (≈ área en píxeles), así que recortar el lado mayor
      reduce mucho el cómputo en CPU sin perder el número (un dorsal se lee de
      sobra a ~448 px). Clave para que GLM-OCR sea usable sin GPU. (PARSeq
      reescala internamente a su tamaño, así que el tope sólo lo abarata.)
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


# ────────────────────────────────────────────────────────────────────────────
# MOTORES OCR — interfaz común read(pil_img) -> (texto, confianza in [0,1]).
# El cascade los combina; cada uno carga perezosamente y puede faltar sin
# tumbar al otro (degradación con gracia).
# ────────────────────────────────────────────────────────────────────────────
class GlmOcrEngine:
    """GLM-OCR (zai-org/GLM-OCR): VLM multimodal de OCR, robusto a bajo
    contraste y blur. Es el LECTOR FUERTE (lento) del cascade — se reserva para
    los recortes que PARSeq no logra leer con confianza.

    Como GLM es generativo y no entrega una "confianza" por lectura, la
    derivamos de la probabilidad media (softmax) de los tokens generados
    (output_scores), de modo que la votación ponderada por confianza funciona
    igual que con un OCR clásico.
    """
    name = "glm"

    def __init__(self, model_id=GLM_OCR_MODEL, max_new_tokens=32, device=None,
                 cpu_quantize=False, num_threads=None):
        try:
            import torch
            from transformers import (AutoProcessor,
                                      GlmOcrForConditionalGeneration)
        except ImportError as e:
            raise ImportError(
                "GLM-OCR requiere transformers>=5.1.0 y torch. "
                "Instala con: pip install 'transformers>=5.1.0' torch pillow"
            ) from e

        self._torch = torch
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        # Reparto vendor-agnóstico GPU integrada/discreta + CPU (device_utils).
        #   - NVIDIA discreta/Jetson y AMD discreta (ROCm: Linux y Windows RDNA4
        #     RX 9070, torch.cuda vía HIP) -> 'cuda'
        #   - Apple Silicon -> 'mps'
        #   - Intel iGPU/dGPU (intel-extension-for-pytorch) -> 'xpu'
        self._device = _pick_device(device)

        # iGPU AMD (Radeon 780M / Vega) en Windows -> DirectML: torch no la
        # expone como cuda/mps/xpu, hay que pedir su device aparte
        # (torch-directml). Solo si no encontramos otro acelerador y el prefer
        # no es CPU explícito.
        self._dml = None
        pref = str(device or "auto").strip().lower()
        if self._device == "cpu" and pref in ("auto", "gpu", "dml", "directml"):
            try:
                import torch_directml  # type: ignore[import]
                if torch_directml.is_available():
                    self._dml = torch_directml.device()
                    self._device = self._dml  # objeto device, no string
                    print("[jersey_id] DirectML detectado (iGPU/GPU DX12).")
            except Exception:
                pass

        is_cpu = isinstance(self._device, str) and self._device == "cpu"
        # CPU y DirectML en float32 (estable); cuda/mps/xpu en float16.
        dtype = (torch.float32 if (is_cpu or self._dml is not None)
                 else torch.float16)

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

        # Cuantización INT8 del DECODER de lenguaje (opt-in, solo CPU).
        #
        # CLAVE: NO se cuantiza el encoder de visión (model.visual, CogViT).
        # Cuantizar sus Linear CORROMPE la lectura del número — verificado sobre
        # recortes nítidos: '21'->'IH'/'1', '4'->'X'/'B'. El filter_fn restringe
        # quantize_ a las Linear bajo model.language_model (+ lm_head) y deja la
        # visión en float32.
        #
        # OFF por default (cpu_quantize=False) porque, además, cuantizar SOLO el
        # decoder salió MÁS LENTO que float32 en el CPU de prueba (overhead de
        # quant/dequant sin kernels INT8 optimizados): el "speedup" del path que
        # cuantizaba todo venía de la visión, justo lo que rompe el OCR. Se deja
        # como opt-in por si en otro CPU el perfil difiere. Vía torchao
        # `quantize_` (reemplazo del deprecado torch.quantization.quantize_dynamic);
        # MUTA in-place y devuelve None — NO reasignar self._model. Degrada con
        # gracia si torchao no está.
        if is_cpu and cpu_quantize:
            try:
                from torchao.quantization import (  # type: ignore[import]
                    quantize_, Int8DynamicActivationInt8WeightConfig)
                nn = torch.nn
                quantize_(
                    self._model, Int8DynamicActivationInt8WeightConfig(),
                    filter_fn=lambda mod, fqn: (
                        isinstance(mod, nn.Linear)
                        and ("language_model" in fqn or fqn == "lm_head")))
                print("[jersey_id] CPU: INT8 en el decoder (visión en fp32).")
            except Exception as e:
                print(f"[jersey_id] CPU: cuantización no disponible ({e}); "
                      f"sigo en float32.")

    @property
    def device(self):
        """Device torch resuelto ('cuda'|'mps'|'xpu'|'cpu' u objeto DirectML)."""
        return self._device

    def identidad(self):
        """Identidad ESTABLE del checkpoint (bloque `run`, 2026-07-12):
        model id de HF + revision (commit del snapshot). Si transformers no
        trae la revision, cae al sha de los pesos en memoria — lento (GB)
        pero determinado; jamás 'desconocido'."""
        rev = getattr(self._model.config, "_commit_hash", None)
        if rev:
            return {"modelo": self.model_id, "revision": rev}
        from run_provenance import sha256_state_dict
        return {"modelo": self.model_id,
                "ckpt_sha256": sha256_state_dict(self._model)}

    def read(self, pil_img):
        """Corre GLM-OCR sobre una imagen PIL. Devuelve (texto, confianza)."""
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


class ParseqEngine:
    """PARSeq-small (PARSeq-S, `baudm/parseq` vía torch.hub): scene text
    recognition compacto y rápido. Es el LECTOR RÁPIDO del cascade — corre en
    CADA observación y resuelve la mayoría de los recortes nítidos; sólo cuando
    duda se escala a GLM-OCR.

    La confianza es la media de la probabilidad por carácter (estable para
    dorsales de 1 y 2 dígitos), normalizada a [0,1] como la de GLM.
    """
    name = "parseq"

    def __init__(self, model_name=PARSEQ_DEFAULT, device=None):
        try:
            import torch
            from torchvision import transforms as T
            from torchvision.transforms import InterpolationMode
        except ImportError as e:
            raise ImportError(
                "PARSeq requiere torch y torchvision (y, vía torch.hub, "
                "timm + pytorch-lightning). Instala: pip install torch "
                "torchvision timm pytorch-lightning"
            ) from e

        self._torch = torch
        dev = _pick_device(device)
        # torch.hub/PARSeq no maneja el device-objeto de DirectML; en ese caso
        # PARSeq corre en CPU y GLM se queda con la iGPU vía DML.
        self._device = dev if isinstance(dev, str) else "cpu"

        print(f"[jersey_id] Cargando PARSeq-small ({model_name}) en "
              f"{self._device} (torch.hub baudm/parseq; descarga la 1a vez)...")
        # trust_repo=True evita el prompt interactivo de torch.hub.
        model = torch.hub.load("baudm/parseq", model_name, pretrained=True,
                               trust_repo=True)
        self.model_name = model_name
        self._model = model.eval().to(self._device)
        self._tokenizer = model.tokenizer
        img_size = tuple(getattr(model.hparams, "img_size", (32, 128)))

        # Preprocesado nativo de PARSeq: resize bicúbico + ToTensor +
        # Normalize(0.5, 0.5). Lo replicamos con torchvision para no depender de
        # strhub.data (más robusto a cambios del repo upstream).
        self._tf = T.Compose([
            T.Resize(img_size, interpolation=InterpolationMode.BICUBIC,
                     antialias=True),
            T.ToTensor(),
            T.Normalize(0.5, 0.5),
        ])

    @property
    def device(self):
        """Device torch resuelto ('cuda'|'mps'|'xpu'|'cpu')."""
        return self._device

    def identidad(self):
        """Identidad ESTABLE del checkpoint (bloque `run`, 2026-07-12):
        hub + entrypoint + sha de los PESOS en memoria (inmune a renombres
        del cache de torch.hub)."""
        from run_provenance import sha256_state_dict
        return {"hub": "baudm/parseq", "modelo": self.model_name,
                "ckpt_sha256": sha256_state_dict(self._model)}

    def read(self, pil_img):
        """Corre PARSeq sobre una imagen PIL. Devuelve (texto, confianza)."""
        torch = self._torch
        img = pil_img.convert("RGB")
        x = self._tf(img).unsqueeze(0).to(self._device)
        with torch.inference_mode():
            logits = self._model(x)
        pred = logits.softmax(-1)
        labels, confs = self._tokenizer.decode(pred)
        text = labels[0] if labels else ""
        conf = 0.0
        if confs and confs[0] is not None and len(confs[0]) > 0:
            # confianza por carácter -> media (estable para 1 y 2 dígitos)
            conf = float(confs[0].mean().item())
        return text, conf


class JerseyIdentifier:
    """Lee números de jersey y resuelve identidades por votación por track,
    con un CASCADE de dos OCR que trabajan JUNTOS (ver el docstring del módulo):

      1) PARSeq-small (rápido) lee CADA recorte de torso (cropeado por pose).
         Si lee un número del roster sobre `fast_accept_conf`, vota y termina
         (camino barato; cubre la mayoría de los frames nítidos).
      2) Si PARSeq duda, se ESCALA a GLM-OCR (lento pero robusto a bajo
         contraste/blur). Su lectura también vota.
      3) Si ambos coinciden en el mismo número, ese número recibe un BONO de
         acuerdo (dos modelos independientes coincidiendo = evidencia fuerte).

    Ambos motores votan en la MISMA urna por track (ponderada por confianza) y
    sólo cuentan números del roster (conjunto cerrado). Degrada con gracia: si
    un motor no carga, el cascade usa el otro.

    Uso:
        ident = JerseyIdentifier("roster.json")              # cascade
        # en el loop, cada id_stride muestras:
        ident.observe(track_id, frame_img, bbox, pose=sample.get("pose"))
        # al final (aliases = mapa de tracks cosidos, opcional):
        identities = ident.resolve(aliases=stitch_aliases)   # {track_id: {...}}
    """

    def __init__(self, roster_path=None, *, engine="cascade",
                 min_crop_px=40, min_crop_px_bypass=20,
                 vote_threshold=1.5, min_dominance=0.5,
                 max_obs_per_track=30, max_strong_per_track=12,
                 ocr_conf_min=0.3, fast_accept_conf=0.75,
                 fast_weight=1.0, strong_weight=1.0, agreement_bonus=0.5,
                 glm_solo_gate=False, glm_solo_min_conf=0.85,
                 device=None,
                 glm_model_id=GLM_OCR_MODEL, max_new_tokens=32,
                 ocr_max_side=448, cpu_quantize=False, num_threads=None,
                 parseq_model=PARSEQ_DEFAULT,
                 fast_engine=None, strong_engine=None):
        """
        roster_path       JSON {num: nombre}. Si es None -> modo ABIERTO: se
                          aceptan TODOS los números 1-99 que lea el OCR (sirve
                          para descubrir el roster). Con roster: conjunto
                          cerrado (solo cuentan números del roster) + nombres.
        engine            'cascade' (PARSeq-small rápido + GLM-OCR adjudicador,
                          default), 'parseq' (sólo PARSeq) o 'glm' (sólo GLM).
        min_crop_px       lado mínimo del recorte; más chico = OCR basura, se
                          salta.
        min_crop_px_bypass umbral reducido para el fondo de cancha: si el crop
                          mide entre min_crop_px_bypass y min_crop_px Y la pose
                          es clara (4 keypoints de torso con alta confianza),
                          se infla el parche y se manda a PARSeq en vez de
                          descartarlo. Default 20px.
        vote_threshold    peso acumulado mínimo (suma de confianzas) para nombrar
        min_dominance     fracción del peso total que debe llevarse el ganador
        max_obs_per_track tope de observaciones (lecturas PARSeq) por track
        max_strong_per_track tope de ESCALADAS a GLM por track (acota el VLM
                          caro en cascade; en modo sólo-GLM se usa
                          max_obs_per_track)
        ocr_conf_min      confianza mínima para que una lectura cuente
        fast_accept_conf  confianza de PARSeq por encima de la cual se confía
                          sin escalar a GLM (camino barato)
        fast_weight/strong_weight  peso relativo de cada motor en la urna
        agreement_bonus   bono al número cuando PARSeq y GLM coinciden
        glm_solo_gate     (opt-in, default OFF) si un voto es SOLO de GLM (sin
                          confirmación de PARSeq), exige conf alta para contarlo;
                          si no, no vota (evita que GLM nombre una alucinación
                          válida-en-roster). Solo relevante en 1080p/cercano.
        glm_solo_min_conf umbral de conf de GLM para aceptar un voto solo-GLM
                          cuando glm_solo_gate está activo (default 0.85)
        device            prefer de dispositivo (auto|gpu|cpu|cuda|mps|xpu|dml)
        glm_model_id      modelo GLM-OCR en Hugging Face Hub
        max_new_tokens    tope de tokens a generar por GLM (un dorsal es corto)
        ocr_max_side      lado máx. del recorte que se manda al OCR (menos
                          tokens de visión = menos cómputo; clave en CPU)
        cpu_quantize      en CPU, cuantiza SOLO el decoder de GLM a INT8 (nunca
                          el encoder de visión, lo corrompe). OFF por default:
                          en pruebas no aceleró vs float32. Opt-in.
        num_threads       hilos de torch en CPU (None = todos los cores)
        parseq_model      entrypoint de torch.hub para PARSeq ('parseq' = small)
        fast_engine/strong_engine  inyección de motores (tests); si se dan, no
                          se cargan los reales.
        """
        if roster_path is not None:
            self.roster = load_roster(roster_path)
            self.valid_numbers = set(self.roster)   # conjunto cerrado
        else:
            self.roster = {}
            self.valid_numbers = None               # open-set (descubrir)
        self.min_crop_px = min_crop_px
        self.min_crop_px_bypass = min_crop_px_bypass
        self.vote_threshold = vote_threshold
        self.min_dominance = min_dominance
        self.max_obs_per_track = max_obs_per_track
        self.max_strong_per_track = max_strong_per_track
        self.ocr_conf_min = ocr_conf_min
        self.fast_accept_conf = fast_accept_conf
        self.fast_weight = fast_weight
        self.strong_weight = strong_weight
        self.agreement_bonus = agreement_bonus
        self.glm_solo_gate = glm_solo_gate
        self.glm_solo_min_conf = glm_solo_min_conf
        self.ocr_max_side = ocr_max_side
        self.engine_mode = engine

        # votos[tid] = {numero: peso_acumulado};  obs[tid] = lecturas intentadas
        # strong_obs[tid] = escaladas a GLM (para acotar el VLM caro)
        self._votes = defaultdict(lambda: defaultdict(float))
        self._obs = defaultdict(int)
        self._strong_obs = defaultdict(int)
        # Peso RESPALDADO POR PARSEQ por número (bug del dígito doblado,
        # 2026-07-14): GLM duplica dígitos bajo blur ('4'→'44', tres
        # avistamientos documentados). En resolve(), un 'dd' que SOLO GLM vio
        # se pliega al 'd' respaldado por PARSeq; un 44/99 real conserva su
        # respaldo (PARSeq también lo lee) y NO se pliega.
        self._votes_parseq = defaultdict(lambda: defaultdict(float))

        want_fast = engine in ("cascade", "parseq")
        want_strong = engine in ("cascade", "glm")
        if not (want_fast or want_strong):
            raise ValueError(
                f"engine inválido: {engine!r} (usa cascade|parseq|glm)")

        # Motores: se pueden inyectar (tests) o se cargan perezosamente. Cada
        # carga falla con gracia salvo en modo de un solo motor (ahí re-lanza).
        self._fast = fast_engine
        self._strong = strong_engine

        if self._fast is None and want_fast:
            try:
                self._fast = ParseqEngine(model_name=parseq_model,
                                          device=device)
            except Exception as e:
                print(f"[jersey_id] PARSeq-small no disponible ({e}).")
                if engine == "parseq":
                    raise
                print("[jersey_id] cascade continúa sólo con GLM-OCR.")

        if self._strong is None and want_strong:
            try:
                self._strong = GlmOcrEngine(
                    model_id=glm_model_id, max_new_tokens=max_new_tokens,
                    device=device, cpu_quantize=cpu_quantize,
                    num_threads=num_threads)
            except Exception as e:
                print(f"[jersey_id] GLM-OCR no disponible ({e}).")
                if engine == "glm":
                    raise
                print("[jersey_id] cascade continúa sólo con PARSeq-small.")

        if self._fast is None and self._strong is None:
            raise ImportError(
                "Ningún motor OCR disponible. Instala PARSeq "
                "(torch+torchvision+timm+pytorch-lightning) y/o GLM-OCR "
                "(transformers>=5.1.0).")

        # Device resuelto (para que el detector YOLO reuse el mismo acelerador).
        # Prefiere el del motor fuerte (GLM) si está; si no, el de PARSeq.
        eng = self._strong or self._fast
        self._device = getattr(eng, "device", "cpu")

    @property
    def device(self):
        """Device torch resuelto ('cuda'|'mps'|'xpu'|'cpu'). Útil para que el
        detector de personas (YOLO) use el mismo acelerador."""
        return self._device

    @property
    def engines(self):
        """Nombres de los motores OCR activos (para logging)."""
        return [e.name for e in (self._fast, self._strong) if e is not None]

    def identidades(self):
        """Identidad estable de CADA motor activo (bloque `run`). Un motor
        sin identidad (p.ej. inyectado en tests sin .identidad()) LANZA —
        un checkpoint sin identidad estable no se acepta (regla dura)."""
        from run_provenance import RunProvenanceError
        out = {"engine_mode": self.engine_mode}
        for e in (self._fast, self._strong):
            if e is None:
                continue
            fn = getattr(e, "identidad", None)
            if fn is None:
                raise RunProvenanceError(
                    f"[run] motor OCR '{e.name}' sin identidad() — checkpoint "
                    "sin identidad estable, no se acepta")
            out[e.name] = fn()
        return out

    def _is_valid(self, num):
        """¿Es `num` un dorsal aceptable? Conjunto cerrado (roster) u open-set."""
        if self.valid_numbers is not None:
            return num in self.valid_numbers
        return 1 <= num <= 99

    def _best_number(self, text):
        """Mejor número de jersey en el texto OCR, filtrado por roster/open-set.
        Prefiere 2 dígitos (10-99) sobre 1. Devuelve int o None."""
        cands = re.findall(r"\d{1,2}", text or "")
        cands.sort(key=lambda g: -len(g))   # 2 díg. antes que 1 (sort estable)
        for grp in cands:
            num = int(grp)
            if self._is_valid(num):
                return num
        return None

    def observe(self, tid, frame, bbox, pose=None):
        """Intenta leer el número de un track en un frame (cascade
        PARSeq-small → GLM-OCR) y acumula votos. Sale temprano si el track ya
        tiene suficientes observaciones (acota el costo de OCR).

        v0.9: bypass de crops diminutos del fondo de cancha con pose clara,
        limpieza de dominio deportivo (clean_jersey_text) tras PARSeq, y
        voto ponderado por tamaño de crop (un frame del fondo vale menos).
        """
        if self._obs[tid] >= self.max_obs_per_track:
            return
        crop = torso_crop(frame, bbox, pose=pose)
        if crop is None:
            return

        # ── Bypass de fondo de cancha ──────────────────────────────────────
        # Si el crop es menor a min_crop_px (default 40px) pero mayor o igual
        # a min_crop_px_bypass (default 20px) Y la pose es clara (los 4
        # keypoints del torso pasaron TORSO_POSE_CONF en torso_crop), se
        # permite el crop inflándolo AGRESIVAMENTE antes del OCR. El voto de
        # estos crops se castiga proporcionalmente a su tamaño.
        # Si es menor a min_crop_px_bypass, se descarta como antes.
        crop_min_side = min(crop.shape[:2])
        is_bypass = False
        if crop_min_side < self.min_crop_px:
            if crop_min_side < self.min_crop_px_bypass:
                return  # demasiado chico incluso para bypass
            # Verificar que la pose es clara: los 4 keypoints del torso
            # pasaron TORSO_POSE_CONF en torso_crop (cx1 no es None).
            # Si no hay pose o no es clara, el bypass no aplica.
            pose_clear = False
            if pose is not None:
                kp = pose.get("kp")
                sc = pose.get("sc")
                if (kp is not None and sc is not None
                        and len(kp) > R_HIP and len(sc) > R_HIP):
                    idx = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]
                    pose_clear = all(sc[i] >= TORSO_POSE_CONF for i in idx)
            if not pose_clear:
                return  # crop chico sin pose clara → basura
            is_bypass = True

        self._obs[tid] += 1

        # ── Preprocesado con inflado extra para bypass ─────────────────────
        # Los crops de bypass (20-39 px) necesitan un upscale más agresivo
        # para que PARSeq distinga trazos. El default de preprocess_for_ocr
        # usa min_side=128; aquí se sube a 256 para el bypass.
        bypass_min_side = 256 if is_bypass else 128
        proc = preprocess_for_ocr(crop, min_side=bypass_min_side,
                                  max_side=self.ocr_max_side)
        if min(proc.shape[:2]) < 8:
            # Aspect ratio extremo: tras el tope de max_side el lado corto quedó
            # ilegible — ni PARSeq ni GLM leen nada útil de una tira de píxeles.
            return
        # Los OCR esperan RGB; cv2 entrega BGR.
        try:
            from PIL import Image
            pil_img = Image.fromarray(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))
        except Exception:
            return

        # ── Factor de peso por tamaño de crop ──────────────────────────────
        # Un crop del fondo de cancha (pocos píxeles) vale menos que uno
        # nítido de cerca. El factor escala linealmente desde
        #   min_crop_px_bypass / min_crop_px  (mínimo, p.ej. 20/40 = 0.5)
        # hasta 1.0 en min_crop_px. Crops ≥ min_crop_px valen 1.0.
        if crop_min_side >= self.min_crop_px:
            crop_weight = 1.0
        else:
            crop_weight = crop_min_side / self.min_crop_px
            # clamp al rango del bypass: nunca baja de bypass/min_crop_px
            crop_weight = max(crop_weight,
                              self.min_crop_px_bypass / self.min_crop_px)

        # ── Etapa 1: lector rápido (PARSeq-small) ──
        num_fast, conf_fast = None, 0.0
        if self._fast is not None:
            try:
                text_f, conf_fast = self._fast.read(pil_img)
                # Limpieza de dominio deportivo: fuerza solo dígitos
                text_f = clean_jersey_text(text_f)
                num_fast = self._best_number(text_f)
            except Exception:
                num_fast, conf_fast = None, 0.0
            if num_fast is not None and conf_fast >= self.fast_accept_conf:
                # camino barato: PARSeq seguro -> vota y listo (sin gastar GLM)
                # El peso se escala por crop_weight: un crop diminuto vota
                # proporcionalmente menos.
                w = conf_fast * self.fast_weight * crop_weight
                self._votes[tid][num_fast] += w
                self._votes_parseq[tid][num_fast] += w
                return

        # ── Etapa 2: escalar al adjudicador fuerte (GLM-OCR) ──
        # En modo sólo-GLM (o si PARSeq no cargó) GLM es el único lector y corre
        # hasta max_obs_per_track; en cascade se acota a max_strong_per_track.
        strong_cap = (self.max_strong_per_track if self._fast is not None
                      else self.max_obs_per_track)
        if self._strong is not None and self._strong_obs[tid] < strong_cap:
            try:
                text_s, conf_s = self._strong.read(pil_img)
                num_strong = self._best_number(text_s)
                # La cuota de GLM se consume solo si la lectura CORRIÓ: un fallo
                # transitorio (OOM/driver) no debe quemar el cupo del track.
                self._strong_obs[tid] += 1
            except Exception:
                num_strong, conf_s = None, 0.0
            if num_strong is not None and conf_s >= self.ocr_conf_min:
                # ¿PARSeq confirma a GLM? Solo cuenta si su lectura fue CREÍBLE
                # (>= ocr_conf_min): una lectura basura (conf ~0.05) que coincide
                # por azar no es confirmación, es ruido.
                agreement = (num_fast is not None and num_fast == num_strong
                             and conf_fast >= self.ocr_conf_min)
                # Gate anti-alucinación (opt-in, default OFF): un voto SOLO-GLM
                # (sin confirmación de PARSeq) puede nombrar una alucinación
                # válida-en-roster. Si está activo y la confianza de GLM no es muy
                # alta, NO votamos y caemos a la Etapa 3 (rescate del voto débil
                # de PARSeq) en vez de creerle a GLM a ciegas.
                gated = (self.glm_solo_gate and not agreement
                         and conf_s < self.glm_solo_min_conf)
                if not gated:
                    w = conf_s * self.strong_weight * crop_weight
                    if agreement:       # bono de acuerdo PARSeq + GLM
                        w += (conf_fast * self.fast_weight * self.agreement_bonus
                              * crop_weight)
                        # PARSeq confirmó ESTE número en ESTE crop
                        self._votes_parseq[tid][num_strong] += w
                    self._votes[tid][num_strong] += w
                    return

        # ── Etapa 3: sin GLM (no cargó o agotó su cupo): rescata la lectura
        # débil de PARSeq si al menos superó el mínimo. La votación por track la
        # entierra si estaba mal. ──
        if num_fast is not None and conf_fast >= self.ocr_conf_min:
            w = conf_fast * self.fast_weight * 0.5 * crop_weight
            self._votes[tid][num_fast] += w
            self._votes_parseq[tid][num_fast] += w

    @staticmethod
    def _plegar_dobles(tv, tv_parseq):
        """Bug del dígito doblado (2026-07-14, tercera vez cazado): GLM lee
        'dd' donde el jersey dice 'd' (blur/ghosting: '4'→'44', '26'→'266').
        REGLA basada en evidencia, no en prohibir números: si en la urna de un
        track conviven d y su doble dd (11,22,...,99) y el dd NO tiene ni un
        voto respaldado por PARSeq mientras el d SÍ, el peso del dd se pliega
        al d. Un 44/99 REAL queda protegido: PARSeq también lo lee y su doble
        conserva respaldo. Devuelve (urna_plegada, [dobles_plegados])."""
        plegados = []
        for d in range(1, 10):
            dd = d * 11
            if (dd in tv and d in tv
                    and tv_parseq.get(dd, 0.0) <= 0.0
                    and tv_parseq.get(d, 0.0) > 0.0):
                tv[d] += tv.pop(dd)
                plegados.append(dd)
        return tv, plegados

    def resolve(self, aliases=None):
        """Cierra la votación. Devuelve {tid: identidad}.

        `aliases` (opcional): mapa {tid_fusionado: tid_superviviente} del cosido
        de tracks (stitch_tracks). Una jugadora partida en varios IDs por
        ByteTrack y luego cosida conserva TODA su evidencia de OCR: los votos de
        los IDs fusionados se suman al superviviente antes de decidir.

        identidad = {number, name, confidence, votes, weight}
        number es None cuando no hay evidencia suficiente -> 'desconocida'.
        """
        aliases = aliases or {}

        # Pliega votos y observaciones de los tracks fusionados al superviviente.
        votes = defaultdict(lambda: defaultdict(float))
        votes_parseq = defaultdict(lambda: defaultdict(float))
        obs = defaultdict(int)
        for tid, vd in self._votes.items():
            s = aliases.get(tid, tid)
            for num, w in vd.items():
                votes[s][num] += w
        for tid, vd in self._votes_parseq.items():
            s = aliases.get(tid, tid)
            for num, w in vd.items():
                votes_parseq[s][num] += w
        for tid, n in self._obs.items():
            s = aliases.get(tid, tid)
            obs[s] += n

        out = {}
        for tid, n_obs in obs.items():
            tv = votes.get(tid, {})
            # dígito doblado: 'dd' solo-GLM se pliega al 'd' con respaldo PARSeq
            tv, dobles = self._plegar_dobles(dict(tv), votes_parseq.get(tid, {}))
            total = sum(tv.values())
            if not tv or total <= 0:
                out[tid] = {"number": None, "name": "desconocida",
                            "confidence": 0.0, "votes": n_obs, "weight": 0.0}
                continue
            best_num = max(tv, key=tv.get)
            best_w = tv[best_num]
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
                "votes": n_obs,
                "weight": round(best_w, 2),
            }
            if dobles:
                # auditable: qué dobles solo-GLM se plegaron en este track
                out[tid]["dobles_plegados"] = dobles
        return out


# ────────────────────────────────────────────────────────────────────────────
# CLI: corre el pipeline mínimo (detección de personas + cascade OCR) sobre un
# video o imagen(es) y escupe el roster de números detectados (con nombres si
# hay).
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
    """Detecta personas en `source`, corre el cascade OCR y devuelve identidades.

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

    # Mismo acelerador que el OCR (GPU integrada/discreta o CPU): la red de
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
        description="Detecta jugadoras y lee sus números de jersey con un "
                    "cascade PARSeq-small → GLM-OCR. Escupe el roster de "
                    "números (y nombres si pasas --roster).")
    ap.add_argument("source", help="video, imagen o carpeta de imágenes")
    ap.add_argument("--roster", default=None,
                    help="roster.json {num: nombre} para nombrar y filtrar "
                         "(conjunto cerrado). Sin esto: descubre todos los "
                         "números (open-set).")
    ap.add_argument("--engine", choices=["cascade", "parseq", "glm"],
                    default="cascade",
                    help="motor OCR: cascade (PARSeq-small rápido + GLM-OCR "
                         "adjudicador, default), parseq (sólo PARSeq) o glm "
                         "(sólo GLM-OCR).")
    ap.add_argument("--parseq-model", default=PARSEQ_DEFAULT,
                    help="entrypoint torch.hub de PARSeq ('parseq' = small, "
                         "'parseq_tiny' = tiny).")
    ap.add_argument("--detector", default="yolo26m.pt",
                    help="modelo YOLO de detección de personas")
    ap.add_argument("--stride", type=int, default=6,
                    help="corre OCR cada N frames (solo video)")
    ap.add_argument("--max-frames", type=int, default=0,
                    help="tope de frames procesados (0 = sin tope)")
    ap.add_argument("--conf", type=float, default=0.35,
                    help="umbral de confianza del detector de personas")
    ap.add_argument("--ocr-max-side", type=int, default=448,
                    help="lado máx. del recorte que ve el OCR; bajarlo acelera "
                         "mucho en CPU (menos tokens de visión)")
    ap.add_argument("--quantize", action="store_true",
                    help="(experimental) cuantiza el DECODER de GLM a INT8 en "
                         "CPU. OFF por default: en las pruebas NO aceleró vs "
                         "float32 y la visión NUNCA se cuantiza (la corrompe). "
                         "Requiere torchao")
    ap.add_argument("--threads", type=int, default=None,
                    help="hilos de torch en CPU (default: todos los cores)")
    ap.add_argument("--max-new-tokens", type=int, default=32,
                    help="tope de tokens generados por lectura de GLM (un "
                         "dorsal es cortísimo; bajarlo acelera en CPU)")
    ap.add_argument("--out", default=None,
                    help="escribe el roster como JSON en esta ruta")
    args = ap.parse_args(argv)

    # Banner de reparto de dispositivo (mismo que el resto de CLARA).
    # Reparto iGPU+CPU FIJO: no se elige el dispositivo.
    try:
        from device_utils import describe
        print(describe())
    except Exception:
        pass

    identifier = JerseyIdentifier(
        roster_path=args.roster, engine=args.engine,
        parseq_model=args.parseq_model, device=None,
        ocr_max_side=args.ocr_max_side, cpu_quantize=args.quantize,
        num_threads=args.threads, max_new_tokens=args.max_new_tokens)
    mode = "cerrado (roster)" if args.roster else "abierto (descubrir)"
    print(f"[jersey_id] modo {mode} · motores: "
          f"{'+'.join(identifier.engines)} · device: {identifier.device}")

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
            "engine": args.engine,
            "engines_active": identifier.engines,
            "roster": roster,
            "tracks": {str(tid): ident for tid, ident in identities.items()},
        }
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False,
                                             indent=2))
        print(f"[jersey_id] roster escrito en {args.out}")

    return roster


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    main()
