import multiprocessing as mp
import multiprocessing.shared_memory as shm
import numpy as np
import time
import atexit
import cv2
import json
import queue
import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# ============================================================
#  INFRAESTRUCTURA DE MEMORIA (Zero-Copy)
# ============================================================

class SharedFrameManager:
    """Gestiona el anillo circular de memoria compartida para el pipeline."""
    def __init__(self, count=64, shape=(1080, 1920, 3), dtype=np.uint8):
        self.count = count
        self.shape = shape
        self.dtype = dtype
        # Forzar casting a int estándar para evitar errores en Windows API (CreateFileMapping)
        self.item_size = int(np.prod(shape) * np.dtype(dtype).itemsize)
        
        self.blocks = []
        self.names = []
        for i in range(count):
            name = f"clara_v2_slot_{i}_{int(time.time())}"
            mem = shm.SharedMemory(name=name, create=True, size=self.item_size)
            self.blocks.append(mem)
            self.names.append(name)
        # Garantizar cleanup incluso si el proceso muere abruptamente (Windows no
        # limpia SharedMemory automáticamente como Linux).
        atexit.register(self.cleanup)
            
    def get_config(self):
        return {
            'names': self.names,
            'shape': self.shape,
            'dtype': self.dtype,
            'count': self.count
        }

    def cleanup(self):
        for m in self.blocks:
            try:
                m.close()
                m.unlink()
            except Exception as e:
                print(f"⚠ [shm] Error liberando bloque compartido: {e}")

# ============================================================
#  PROCESO A: VIDEO INGESTOR (Productor)
# ============================================================

class VideoIngestor(mp.Process):
    """Proceso ultraligero dedicado exclusivamente a la decodificación de video."""
    def __init__(self, video_path, frame_q, shm_config, target_shape=(1080, 1920), start_frame=0, max_frames=None):
        super().__init__()
        self.video_path = video_path
        self.frame_q = frame_q
        self.shm_config = shm_config
        self.target_shape = target_shape # (H, W)
        self.start_frame = start_frame
        self.max_frames = max_frames
        self.stop_event = mp.Event()

    def run(self):
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            print(f"❌ [ingestor] No se pudo abrir el video: {self.video_path}")
            return
        
        if self.start_frame > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame)

        # Conectar a los bloques ya creados
        shm_blocks = [shm.SharedMemory(name=n) for n in self.shm_config['names']]
        f_idx = self.start_frame
        count = self.shm_config['count']
        processed = 0
        
        # Determinar si necesitamos redimensionar
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        needs_resize = (orig_h != self.target_shape[0] or orig_w != self.target_shape[1])
        
        print(f"🚀 [ingestor] Ingesta activa. Start: {self.start_frame} | Limit: {self.max_frames}")
        
        try:
            while not self.stop_event.is_set():
                if self.max_frames and processed >= self.max_frames:
                    break
                    
                ret, frame = cap.read()
                if not ret: break
                
                if needs_resize:
                    # Resize de alta velocidad para streaming
                    frame = cv2.resize(frame, (self.target_shape[1], self.target_shape[0]), 
                                       interpolation=cv2.INTER_LINEAR)
                
                # Escribir en el slot correspondiente sin copiar (vista array)
                slot_idx = f_idx % count
                target = np.ndarray(self.shm_config['shape'], 
                                    dtype=self.shm_config['dtype'], 
                                    buffer=shm_blocks[slot_idx].buf)
                np.copyto(target, frame)
                
                # Notificar al Cerebro
                try:
                    self.frame_q.put(f_idx, timeout=0.1)
                except queue.Full:
                    pass
                
                f_idx += 1
                processed += 1
        finally:
            self.frame_q.put("STOP")
            cap.release()
            for s in shm_blocks: s.close()
            print(f"✓ [ingestor] Finalizado en frame {f_idx} (procesados {processed}).")

# ... rest of the file stays same, but I need to update IndustrialEngine __init__ ...

# ============================================================
#  PROCESO B: INFERENCE BRAIN (Consumidor Pesado)
# ============================================================

class InferenceBrain(mp.Process):
    """Aislamiento total de IA. Solapa YOLO (CPU) y VballNet (iGPU)."""
    def __init__(self, frame_q, res_q, shm_config, ai_config):
        super().__init__()
        self.frame_q = frame_q
        self.res_q = res_q
        self.shm_config = shm_config
        self.ai_config = ai_config
        self.stop_event = mp.Event()

    def run(self):
        import device_utils
        from ultralytics import YOLO
        from ball_vballnet import VballNetPredictor
        
        device_utils.setup_runtime_env()
        yolo_device = "cpu" # Forzado para liberar iGPU para VballNet/Pose
        
        print(f"🧠 [brain] Desplegando IAs...")
        
        # 1. Carga de Modelos
        try:
            person_model = YOLO(self.ai_config.get('person_model', 'yolo26m.pt'))
            person_model.to(yolo_device)
            
            vballnet = None
            if self.ai_config.get('vballnet_model'):
                vballnet = VballNetPredictor(self.ai_config['vballnet_model'])
                
            pose_estimator = None
            if self.ai_config.get('pose_mode') == 'rtmlib':
                from pose_rtmlib import PoseEstimator
                p_dev, p_back = device_utils.rtmlib_device_backend()
                pose_estimator = PoseEstimator(mode="balanced", device=p_dev, backend=p_back)
        except Exception as e:
            print(f"❌ [brain] Fallo en inicialización de IA: {e}")
            return

        # 2. Mapeo de RAM Compartida
        shm_blocks = [shm.SharedMemory(name=n) for n in self.shm_config['names']]
        pool = [np.ndarray(self.shm_config['shape'], 
                           dtype=self.shm_config['dtype'], 
                           buffer=m.buf) for m in shm_blocks]
        count = self.shm_config['count']

        print(f"✓ [brain] Cerebro operativo. Memory Pool configurado.")

        # 3. Bucle de Inferencia con Hilos Internos
        last_yolo_res = None
        yolo_stride = self.ai_config.get('yolo_stride', 3) # Stride por defecto para CPU
        
        with ThreadPoolExecutor(max_workers=2) as executor:
            while not self.stop_event.is_set():
                try:
                    f_idx = self.frame_q.get(timeout=2.0)
                    if f_idx == "STOP": break
                    
                    frame = pool[f_idx % count]
                    
                    # --- GESTIÓN DE STRIDE PARA YOLO (CPU Optimization) ---
                    future_yolo = None
                    # Solo corremos YOLO cada N frames para mantener FPS
                    if f_idx % yolo_stride == 0 or last_yolo_res is None:
                        future_yolo = executor.submit(person_model.track, frame, persist=True, verbose=False)
                    
                    # VballNet (iGPU - corre siempre si es posible)
                    future_vball = None
                    if vballnet and f_idx % self.ai_config.get('stride', 1) == 0:
                        future_vball = executor.submit(vballnet.update, frame, f_idx)
                    
                    # Sincronizar YOLO solo si se lanzó en este frame
                    if future_yolo:
                        res = future_yolo.result()
                        if res: last_yolo_res = res[0]
                    
                    y_res = last_yolo_res
                    
                    # RTMPose sobre bboxes (si se requiere)
                    poses = None
                    if pose_estimator and y_res and y_res.boxes:
                        data = y_res.boxes.data.cpu().numpy()
                        person_boxes = data[data[:, 5] == 0][:, :4] 
                        if len(person_boxes) > 0:
                            poses = pose_estimator.estimate_batch(frame, person_boxes)
                    
                    # Sincronizar VballNet
                    ball = future_vball.result() if future_vball else None
                    
                    # Lanzar resultados
                    self.res_q.put({
                        'frame': f_idx,
                        'detections': y_res.boxes.data.cpu().numpy().tolist() if y_res and y_res.boxes else [],
                        'poses': poses,
                        'ball': ball,
                        'ts': time.time()
                    })
                    
                except queue.Empty: continue
                except Exception as e:
                    print(f"⚠ [brain] Error en frame {f_idx}: {e}")

        # 4. Cleanup de proceso
        for s in shm_blocks: s.close()

# ============================================================
#  PROCESO C: DATA RELAY (Escritor & Audit)
# ============================================================

class DataRelay(mp.Process):
    """Gestiona la persistencia y la auditoría cognitiva de Gemma 4."""
    def __init__(self, res_q, output_path, judge_config):
        super().__init__()
        self.res_q = res_q
        self.output_path = output_path
        self.judge_config = judge_config
        self.stop_event = mp.Event()

    def run(self):
        # El Juez vive aquí para no interferir con la VRAM del cerebro de inferencia
        judge = None
        if self.judge_config:
            from court_detector import Gemma4Judge
            judge = Gemma4Judge(**self.judge_config)

        scouting_log = []
        print(f"📡 [relay] Recibiendo analíticas. Destino: {self.output_path}")

        try:
            while not self.stop_event.is_set():
                try:
                    msg = self.res_q.get(timeout=1.0)
                    if msg == "STOP": break
                    
                    # Auditoría bajo demanda (Gemma 4)
                    # Aquí se podría inyectar lógica de frame_idx % 1000
                    
                    scouting_log.append(msg)
                    
                    # Guardado periódico (checkpoint)
                    if len(scouting_log) % 500 == 0:
                        self._persist(scouting_log)
                        
                except queue.Empty: continue
        finally:
            self._persist(scouting_log)
            print(f"✓ [relay] Scouting persistido exitosamente.")

    def _persist(self, data):
        with open(self.output_path, 'w') as f:
            json.dump(data, f)

# ============================================================
#  ORQUESTADOR CLARA v2.0
# ============================================================

class IndustrialEngine:
    """Motor de producción de CLARA."""
    _persistent_brain = None

    def __init__(self, video_path, ai_config, judge_config=None, output_path="industrial_scouting.json", 
                 start_frame=0, max_frames=None, persistent=False):
        self.video_path = video_path
        self.ai_config = ai_config
        self.judge_config = judge_config
        self.output_path = output_path
        self.start_frame = start_frame
        self.persistent = persistent
        
        # 1. Inspección inicial
        cap = cv2.VideoCapture(str(video_path))
        self.orig_W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.orig_H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        self.max_frames = max_frames if max_frames else total_vid
        
        # 2. Configuración de Target
        if self.orig_W > 1920:
            self.W, self.H = 1920, 1080
        else:
            self.W, self.H = self.orig_W, self.orig_H
        
        # 3. Infraestructura IPC
        self.shm_sys = SharedFrameManager(count=64, shape=(self.H, self.W, 3))
        self.frame_q = mp.Queue(maxsize=64)
        self.res_q = mp.Queue()
        
        # 4. Despliegue de Procesos
        self.ingestor = VideoIngestor(video_path, self.frame_q, self.shm_sys.get_config(), 
                                      target_shape=(self.H, self.W),
                                      start_frame=self.start_frame,
                                      max_frames=self.max_frames)
        
        # Brain Reutilizable
        if persistent and IndustrialEngine._persistent_brain:
            print("🧠 [engine] Reutilizando Cerebro IA persistente.")
            self.brain = IndustrialEngine._persistent_brain
            # Actualizar colas del cerebro existente
            self.brain.frame_q = self.frame_q
            self.brain.res_q = self.res_q
            self.brain.shm_config = self.shm_sys.get_config()
        else:
            self.brain = InferenceBrain(self.frame_q, self.res_q, self.shm_sys.get_config(), ai_config)
            if persistent:
                IndustrialEngine._persistent_brain = self.brain

        self.relay = DataRelay(self.res_q, self.output_path, judge_config)

    def run(self):
        print(f"\n|--- CLARA v2.0 INDUSTRIAL ENGINE ---|")
        print(f"| Original: {self.orig_W}x{self.orig_H} | Inference: {self.W}x{self.H} |")
        print(f"| Start: {self.start_frame} | Max Frames: {self.max_frames} |")
        print(f"| Persistent: {self.persistent} |")
        print(f"|-------------------------------------|\n")
        
        self.relay.start()
        if not self.brain.is_alive():
            self.brain.start()
        self.ingestor.start()
        
        try:
            self.ingestor.join()
            self.res_q.put("STOP") # Notificar al relay
            self.relay.join()
            
            # Si no es persistente, matamos al cerebro
            if not self.persistent:
                self.frame_q.put("STOP")
                self.brain.join()
        except KeyboardInterrupt:
            print("\n⚠ [clara-v2] Interrupción de usuario...")
            self.ingestor.stop_event.set()
            self.brain.stop_event.set()
            self.relay.stop_event.set()
        finally:
            # NO matamos el brain si es persistente
            self.shm_sys.cleanup()
            print("\n✓ [clara-v2] Recursos de hardware liberados (IA sigue en RAM si persistent=True).")

    @classmethod
    def shutdown_persistent_brain(cls):
        if cls._persistent_brain and cls._persistent_brain.is_alive():
            print("🧠 [engine] Apagando Cerebro persistente...")
            # Tendríamos que inyectar el STOP en su cola actual
            # Simplificamos matándolo
            cls._persistent_brain.terminate()
            cls._persistent_brain = None
