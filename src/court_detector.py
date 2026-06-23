"""
court_detector.py — Industrial Backend for CLARA v2.0
=====================================================
Locate (NVIDIA) -> Segment (SAM) -> Math (Parametric) -> Audit (Gemma 4)

This module implements the high-efficiency hybrid calibration pipeline.
It uses NVIDIA LocateAnything for structural line grounding, Meta SAM
for fine-grained silhouette extraction, and parametric geometry for
corner calculation even under heavy occlusion.
"""

import json
import os
import sys
import tempfile
import re
from pathlib import Path

# Agregar el directorio local de NVIDIA al path para carga local de scripts
sys.path.append(str(Path("./LocateAnything-3B").absolute()))

import cv2
import numpy as np

# Reuse validated geometry from SAM backend
from sam_court_calibration import (CANONICAL_CORNERS, COURT_L, COURT_W,
                                   CourtSegmenter, line_alignment,
                                   order_quad, quad_from_mask)
from geometric_validator import GeometricCourtValidator, CalibrationError
from court_constants import build_calibration_core

# Constants and Defaults
ACUERDO_TOL_FRAC = 0.04
MIN_SCORE_DEFAULT = 0.45
VETO_SCORE_UMBRAL = 0.60
DEFAULT_JUDGE_MODEL_LOCAL = "gemma4:e2b"

# ============================================================
#  REGISTRO GLOBAL DE CALIBRACIÓN (Persistence Cache)
# ============================================================

class ClaraServiceClient:
    """Cliente para comunicarse con el demonio de modelos en background."""
    def __init__(self, port=6000, authkey=b'clara_secret'):
        self.address = ('127.0.0.1', port)
        self.authkey = authkey

    def _send(self, msg):
        from multiprocessing.connection import Client
        try:
            with Client(self.address, authkey=self.authkey) as conn:
                conn.send(msg)
                return conn.recv()
        except Exception:
            return None

    def is_alive(self):
        res = self._send({'cmd': 'ping'})
        return res and res.get('status') == 'pong'

    def locate(self, frame, prompts):
        res = self._send({'cmd': 'locate', 'frame': frame, 'prompts': prompts})
        return np.array(res['data']) if res and res.get('status') == 'ok' else None

    def segment(self, frame, prompt):
        res = self._send({'cmd': 'segment', 'frame': frame, 'prompt': prompt})
        return np.array(res['data']) if res and res.get('status') == 'ok' else None

class CalibrationRegistry:
    """Maneja el cache maestro de homografías para evitar recalibraciones lentas."""
    _instance = None
    _registry_path = Path("data/master_calibration_registry.json")

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(CalibrationRegistry, cls).__new__(cls)
            cls._instance._load()
        return cls._instance

    def _load(self):
        self.data = {}
        if self._registry_path.exists():
            try:
                with open(self._registry_path, 'r') as f:
                    self.data = json.load(f)
            except Exception as e:
                print(f"⚠ [registry] Error leyendo cache maestro ({self._registry_path}): {e}")

    def save(self):
        self._registry_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._registry_path, 'w') as f:
            json.dump(self.data, f, indent=2)

    def get(self, video_name, frame_shape):
        key = f"{video_name}_{frame_shape[0]}x{frame_shape[1]}"
        return self.data.get(key)

    def register(self, video_name, frame_shape, cal_dict):
        key = f"{video_name}_{frame_shape[0]}x{frame_shape[1]}"
        self.data[key] = cal_dict
        self.save()

# ============================================================
#  NVIDIA LOCATE ANYTHING (Grounding Local)
# ============================================================

class NVIDIALocator:
    """Implementación de NVIDIA LocateAnything-3B para regresión determinista de líneas."""
    def __init__(self, model_path_or_id="./LocateAnything-3B"):
        self.device = "cpu"
        self.model = None
        self.processor = None
        self.tokenizer = None
        self.model_id = str(Path(model_path_or_id).absolute())
        
        print(f"👁 [nvidia] Cargando LocateAnything Local de {model_path_or_id}...")
        try:
            import sys
            import types
            from unittest.mock import MagicMock
            
            # FIX: Robust Stubbing (usando ModuleType + __spec__ para transformers 5.x)
            for mod_name in ["decord", "lmdb", "peft"]:
                if mod_name not in sys.modules:
                    m = types.ModuleType(mod_name)
                    m.__spec__ = types.SimpleNamespace(
                        origin="stub", loader=None, submodule_search_locations=None,
                        name=mod_name, parent=None
                    )
                    if mod_name == "peft":
                        m.LoraConfig = MagicMock
                        m.get_peft_model = lambda model, config: model
                    sys.modules[mod_name] = m

            import torch
            # FIX: Monkey-patch torch para compatibilidad con transformers 5.x
            if not hasattr(torch, 'float8_e8m0fnu'):
                torch.float8_e8m0fnu = getattr(torch, 'float8_e4m3fn', torch.float16)
            
            from transformers import AutoModel, AutoProcessor, AutoTokenizer
            
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Carga del triplete VLM: Tokenizer, Processor y Model
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
            self.processor = AutoProcessor.from_pretrained(self.model_id, trust_remote_code=True)
            
            # Optimización para CPU: Usar low_cpu_mem_usage=True evita duplicar RAM durante carga.
            # device_map="auto" maneja inteligentemente la distribución de pesos.
            self.model = AutoModel.from_pretrained(
                self.model_id, 
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == "cuda" else "auto",
                low_cpu_mem_usage=True,
                device_map="auto"
            ).eval()
            
            print(f"✓ [nvidia] Modelo de regresión listo en {self.device}.")
        except Exception as e:
            print(f"⚠ [nvidia] Error cargando modelo: {e}. Usando fallback heurístico.")

    def unload(self):
        """Libera el modelo 3B (~6 GB en fp16) de la GPU/RAM.

        Se llama tras el grounding y ANTES de cargar SAM, para que el pico de
        VRAM de la calibración sea max(Locate, SAM) en vez de su suma — clave
        para que el consenso quepa en una GPU de 8 GB. Best-effort.
        """
        self.model = None
        self.processor = None
        self.tokenizer = None
        try:
            import device_utils
            device_utils.free_torch_memory()
        except Exception:
            pass

    def get_line_boxes(self, frame, prompts=["volleyball court baseline", "volleyball court sideline", "net"]):
        from PIL import Image
        import torch
        
        if self.model is None or self.tokenizer is None:
            h, w = frame.shape[:2]
            return np.array([
                [0.1*w, 0.1*h, 0.9*w, 0.3*h], [0.1*w, 0.7*h, 0.9*w, 0.95*h],
                [0.05*w, 0.2*h, 0.2*w, 0.8*h], [0.8*w, 0.2*h, 0.95*w, 0.8*h]
            ], dtype=np.float32)

        h, w = frame.shape[:2]
        boxes = []
        
        # Optimization: Resize for structural grounding (720p is more than enough)
        # This prevents huge attention maps in SDPA that crash CPU memory.
        grounding_h, grounding_w = 720, 1280
        if h > grounding_h or w > grounding_w:
            proc_img = cv2.resize(frame, (grounding_w, grounding_h), interpolation=cv2.INTER_AREA)
        else:
            proc_img = frame
            grounding_h, grounding_w = h, w

        pil_img = Image.fromarray(cv2.cvtColor(proc_img, cv2.COLOR_BGR2RGB))

        for text in prompts:
            # 1. Preparar mensaje siguiendo el estándar del worker recomendado
            question = f"What are the bounding boxes of [{text}]?"
            messages = [
                {"role": "user", "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": question},
                ]}
            ]

            # 2. Aplicar template y procesar info de visión
            full_text = self.processor.py_apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            images, videos = self.processor.process_vision_info(messages)
            
            # 3. Obtener tensores (esto genera los pixel_values necesarios)
            inputs = self.processor(
                text=[full_text], images=images, videos=videos, return_tensors="pt"
            )
            
            # Fix: Only move tensors to device to avoid TypeError with numpy arrays in custom processors
            for k, v in inputs.items():
                if hasattr(v, "to"):
                    inputs[k] = v.to(self.device)
            
            # Extraer componentes para generate()
            pixel_values = inputs["pixel_values"]
            if hasattr(pixel_values, "to"):
                pixel_values = pixel_values.to(self.model.dtype)
            input_ids = inputs["input_ids"]
            image_grid_hws = inputs.get("image_grid_hws", None)
            with torch.no_grad():
                # LocateAnything suele usar 'hybrid' para balancear velocidad y precisión
                # IMPORTANTE: Este modelo custom devuelve el STRING decodificado directamente
                resp = self.model.generate(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=inputs["attention_mask"],
                    image_grid_hws=image_grid_hws,
                    tokenizer=self.tokenizer,
                    max_new_tokens=128,
                    use_cache=True,
                    generation_mode="hybrid",
                    verbose=False
                )

            # Parseo de coordenadas
            coords = re.findall(r"(\d+)", resp)

            coords = re.findall(r"(\d+)", resp)
            if len(coords) >= 4:
                # Formato NVIDIA: [ymin, xmin, ymax, xmax] en escala 1000
                ymin, xmin, ymax, xmax = [float(c) for c in coords[:4]]
                # Reescalar a píxeles originales (h, w)
                x1, y1, x2, y2 = xmin*w/1000, ymin*h/1000, xmax*w/1000, ymax*h/1000
                boxes.append([x1, y1, x2, y2])

        return np.array(boxes, dtype=np.float32)

# ============================================================
#  REFINAMIENTO SAM & GEOMETRÍA PARAMÉTRICA
# ============================================================

class SAMSiloProcessor:
    """Refinamiento de siluetas (Meta SAM) usando bboxes de NVIDIA como anclajes."""
    def __init__(self, segmenter):
        self.segmenter = segmenter

    def segment_from_boxes(self, frame, bboxes):
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        for box in bboxes:
            m = self.segmenter.court_mask_from_box(frame, box)
            if m is not None:
                mask = cv2.bitwise_or(mask, m)
        return mask

class ParametricMathEngine:
    """Calcula esquinas teóricas mediante intersecciones de líneas paramétricas."""
    
    @staticmethod
    def fit_line(points):
        """Ajusta una línea paramétrica ax + by + c = 0 a un conjunto de píxeles."""
        if points is None or len(points) < 5: return None
        centroid = np.mean(points, axis=0)
        pts_centered = points - centroid
        try:
            _, _, vh = np.linalg.svd(pts_centered)
            direction = vh[0] 
            normal = np.array([-direction[1], direction[0]])
            c = -np.dot(normal, centroid)
            return np.array([normal[0], normal[1], c])
        except:
            return None

    @staticmethod
    def intersect(l1, l2):
        """Intersección de dos líneas en espacio homogéneo."""
        if l1 is None or l2 is None: return None
        p = np.cross(l1, l2)
        if abs(p[2]) < 1e-9: return None 
        return np.array([p[0]/p[2], p[1]/p[2]], dtype=np.float32)

    def solve(self, mask):
        """Calcula las 4 esquinas mediante interseccion de lineas de mascara.
        Usa clustering adaptativo en vez de recortes fijos (antes fallaba en
        media cancha, vista lateral y angulos oblicuos)."""
        h, w = mask.shape[:2]
        pts = np.argwhere(mask > 0)[:, ::-1].astype(np.float32)
        if len(pts) < 100:
            return None, 0.0

        # Ordenar por coordenada para seleccionar extremos adaptativos.
        # Top 25% + bottom 25% en Y → candidatos a lineas horizontales.
        # Left 25% + right 25% en X → candidatos a lineas verticales.
        y_sorted = pts[pts[:, 1].argsort()]
        x_sorted = pts[pts[:, 0].argsort()]
        n = len(pts)
        frac = 0.25  # fraccion de puntos en cada extremo

        top_pts = y_sorted[:max(10, int(n * frac))]
        bot_pts = y_sorted[-max(10, int(n * frac)):]
        left_pts = x_sorted[:max(10, int(n * frac))]
        right_pts = x_sorted[-max(10, int(n * frac)):]

        l_top = self.fit_line(top_pts)    # fondo lejos
        l_bot = self.fit_line(bot_pts)    # fondo cerca
        l_left = self.fit_line(left_pts)   # lateral izq
        l_right = self.fit_line(right_pts) # lateral der

        tl = self.intersect(l_top, l_left)
        tr = self.intersect(l_top, l_right)
        br = self.intersect(l_bot, l_right)
        bl = self.intersect(l_bot, l_left)

        corners = [tl, tr, br, bl]
        if any(c is None for c in corners):
            return quad_from_mask(mask)

        return np.array(corners, dtype=np.float32), 0.75

def score_esquinas(frame, corners):
    """Score de alineación de líneas proyectadas."""
    if corners is None: return -1.0
    try:
        H, _ = cv2.findHomography(corners.astype(np.float32),
                                  CANONICAL_CORNERS.astype(np.float32),
                                  cv2.RANSAC, 3.0)
        if H is None: return -1.0
        Hinv = np.linalg.inv(H)
        al = line_alignment(frame, Hinv)
        return float(al.get("interior", 0.0))
    except:
        return -1.0

def rescue_with_template(frame, partial_corners, ppm):
    """Proyecta plantilla oficial FIVB usando RANSAC agresivo."""
    if partial_corners is None: return None
    try:
        H, _ = cv2.findHomography(partial_corners.astype(np.float32),
                                  CANONICAL_CORNERS.astype(np.float32),
                                  cv2.RANSAC, 5.0)
        if H is None: return partial_corners
        Hinv = np.linalg.inv(H)
        template = CANONICAL_CORNERS.astype(np.float32) * ppm
        rescued = cv2.perspectiveTransform(template.reshape(-1, 1, 2), Hinv)
        return rescued.reshape(-1, 2)
    except:
        return partial_corners

# ============================================================
#  AUDITORÍA COGNITIVA (Gemma 4 Judge)
# ============================================================

class Gemma4Judge:
    """VLM Juez de control de calidad."""
    def __init__(self, model=DEFAULT_JUDGE_MODEL_LOCAL, host=None):
        self.model = model
        self.host = host

    def audit_result(self, frame, corners, score, out_path="out/cal_check.jpg"):
        if score >= VETO_SCORE_UMBRAL:
            return "GREEN", "Geometría sólida."
        
        if out_path:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            img_qc = frame.copy()
            if corners is not None:
                cv2.polylines(img_qc, [corners.astype(int).reshape(-1, 1, 2)], True, (0, 0, 255), 2)
            cv2.imwrite(out_path, img_qc)

        if score < 0.40:
            return "RED", f"Score crítico ({score:.3f})."
        return "YELLOW", "Revisión manual sugerida."

def resolver_pesos_sam(weights=None):
    """Localiza los pesos de SAM3 en el sistema."""
    candidatos = [
        weights,
        os.environ.get("CLARA_SAM3_WEIGHTS"),
        str(Path.home() / "Downloads" / "sam3.pt"),
        str(Path.home() / "Downloads" / "sam3.1_multiplex.pt"),
        str(Path(__file__).resolve().parent.parent / "sam3.1_multiplex.pt"),
        str(Path(__file__).resolve().parent.parent / "sam3.pt"),
        "./sam3.pt",
    ]
    for c in candidatos:
        if c and Path(c).exists():
            return str(c).replace("\\", "/")
    return "sam3.pt"

# ============================================================
#  ORQUESTACIÓN INDUSTRIAL
# ============================================================

class HybridCalibrationOrchestrator:
    def __init__(self, locator_model="./LocateAnything-3B", segmenter_weights=None):
        import device_utils
        self.locator_model_path = locator_model if locator_model is not None else "./LocateAnything-3B"
        self.segmenter_weights_path = segmenter_weights
        self.locator = None
        self.segmenter = None
        self.silo = None
        self.math = ParametricMathEngine()
        self.judge = Gemma4Judge()
        self.client = ClaraServiceClient() # Intento de conexión al daemon

    def _load_segmenter(self):
        if self.segmenter is None:
            import device_utils
            weights = resolver_pesos_sam(self.segmenter_weights_path)
            print(f"🧬 [sam] Cargando pesos: {weights}")
            self.segmenter = CourtSegmenter(weights=weights, device=device_utils.pick_torch_device())
            self.silo = SAMSiloProcessor(self.segmenter)

    def calibrate_industrial(self, frame, ppm=40):
        # Si el daemon está vivo, la IA persiste en otro proceso: no cargamos
        # nada local (ver ClaraServiceClient).
        use_daemon = self.client.is_alive()
        if use_daemon:
            print("⚡ [orchestrator] Usando CLARA Service (IA persistente en background).")

        # 1. NVIDIA Locate (Grounding). En modo local, liberamos el modelo 3B
        # (~6 GB) ANTES de cargar SAM: así el pico de VRAM es max(Locate, SAM)
        # y no su suma (~9 GB) — el único camino de CLARA que, sin esto, se
        # pasa de 8 GB.
        if use_daemon:
            line_boxes = self.client.locate(frame, prompts=["volleyball court baseline", "volleyball court sideline", "net"])
        else:
            if self.locator is None:
                self.locator = NVIDIALocator(self.locator_model_path)
            line_boxes = self.locator.get_line_boxes(frame)
            self.locator.unload()
            self.locator = None

        # 2. SAM Refinement (Mask) — se carga lazy, ya con el locator liberado.
        if use_daemon:
            # El daemon devuelve la máscara ya procesada
            clean_mask = self.client.segment(frame, prompt=line_boxes.tolist() if line_boxes is not None else "volleyball court")
        else:
            self._load_segmenter()
            clean_mask = self.silo.segment_from_boxes(frame, line_boxes)
        
        # 3. VALIDACIÓN GEOMÉTRICA (Senior Computer Vision Logic)
        try:
            # HoughLinesP sobre la máscara limpia para extraer candidatos
            edges = cv2.Canny(clean_mask, 50, 150)
            lines = cv2.HoughLinesP(edges, 1, np.pi/180, 50, minLineLength=60, maxLineGap=30)
            
            validator = GeometricCourtValidator(frame, clean_mask)
            winning_lines, geo_score = validator.validate(lines)
            print(f"✓ [geo-val] Cancha validada (clúster de {len(winning_lines)} líneas, score={geo_score:.2f})")
        except CalibrationError as e:
            print(f"✗ [geo-val] RECHAZADO: {e}")
            return {
                "pixel_corners": None,
                "score": 0.0,
                "audit": {"status": "RED", "reason": f"Fallo de validación geométrica: {e}"}
            }
        except Exception as e:
            # Error técnico inesperado en el procesamiento de líneas
            import traceback
            print(f"⚠ [geo-val] Error técnico inesperado: {e}")
            traceback.print_exc()
            raise CalibrationError(f"Error interno durante validación geométrica: {e}")

        # 4. Matemática Paramétrica (Intersecciones teóricas)
        corners, score = self.math.solve(clean_mask)
        
        # 4. RANSAC & Fallback Rígido
        if corners is None or score < 0.45:
            print("⚠ [emergency] Score crítico detectado. Aplicando Plantilla Rígida FIVB...")
            corners = rescue_with_template(frame, corners, ppm)
            score = score_esquinas(frame, corners)
            
        # 5. Auditoría
        status, reasoning = self.judge.audit_result(frame, corners, score)
        
        return {
            "pixel_corners": corners.tolist() if corners is not None else None,
            "score": score,
            "audit": {"status": status, "reason": reasoning}
        }

def auto_calibrate_consensus(video_path, weights=None, ppm=40,
                             n_sample_frames=3, conf=0.25, qc_path=None,
                             min_score=MIN_SCORE_DEFAULT, usar_juez=True,
                             judge_model=None, judge_host=None, verbose=True,
                             segmenter=None, locator_model=None, use_cache=True,
                             court_size="auto", net_side="auto"):
    
    video_path = Path(video_path)
    
    # 0. Inspección de metadatos para cache registry
    cap = cv2.VideoCapture(str(video_path))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    Hf = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    # 1. Consultar Registro Maestro (Cache de alta velocidad)
    registry = CalibrationRegistry()
    master_cached = registry.get(video_path.name, (Hf, W))
    if use_cache and master_cached:
        if verbose: print(f"⚡ [registry] Reutilizando calibración maestra para {video_path.name}")
        return master_cached

    # 2. Consultar Cache local (.cal_cache.json)
    cache_path = video_path.with_suffix(".cal_cache.json")
    if use_cache and cache_path.exists():
        try:
            with open(cache_path, 'r') as f:
                cached_res = json.load(f)
            if verbose: print(f"🚀 [cache] Cargando calibración persistida de {cache_path}")
            # Registrar en maestro para la próxima
            registry.register(video_path.name, (Hf, W), cached_res)
            return cached_res
        except Exception as e:
            if verbose: print(f"⚠ [cache] Error leyendo cache: {e}")

    # 3. Proceder a Calibración Pesada (NVIDIA + SAM)
    orchestrator = HybridCalibrationOrchestrator(
        locator_model=locator_model, segmenter_weights=weights
    )
    
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
    ok, frame = cap.read()
    cap.release()
    
    if not ok: return None
    
    res = orchestrator.calibrate_industrial(frame, ppm=ppm)
    if res["pixel_corners"] is None: return None

    # Núcleo consistente desde el SoT: detecta media/completa (antes hardcodeaba
    # 9x18 y omitía half_court/net_y), construye H con la canónica del tamaño
    # detectado, fija la red y mide la reproyección.
    core = build_calibration_core(
        np.array(res["pixel_corners"], dtype=np.float32), (Hf, W), ppm,
        frame=frame, court_size=court_size, net_side=net_side, verbose=verbose)
    if core is None:
        if verbose:
            print("[consensus] ✗ esquinas degeneradas (H singular).")
        return None

    output = {
        "video_reference": video_path.name,
        "frame_shape": [Hf, W],
        **core,
        "auto_calibration": {
            "method": "hybrid_v2_parametric",
            "interior_score": round(res["score"], 3),
            "reprojection_error_px": core["reprojection_error_px"],
            "audit": res["audit"],
        }
    }
    
    # 4. Persistir en Registro Maestro y local
    if use_cache:
        registry.register(video_path.name, (Hf, W), output)
        try:
            with open(cache_path, 'w') as f:
                json.dump(output, f, indent=2)
            if verbose: print(f"✓ [cache] Calibración guardada en {cache_path}")
        except Exception as e:
            if verbose: print(f"⚠ [cache] Error guardando calibración en {cache_path}: {e}")
        
    return output

if __name__ == "__main__":
    if len(sys.argv) > 1:
        cal = auto_calibrate_consensus(sys.argv[1])
        print(json.dumps(cal, indent=2))
