import multiprocessing as mp
import multiprocessing.shared_memory as shm
import numpy as np
import time
import cv2
import json
import queue
import threading
from pathlib import Path

# ============================================================
#  MEMORY POOLING (Cero Spikes)
# ============================================================
class MemoryPool:
    """Pre-asignación estática de buffers para evitar latencia de GC."""
    def __init__(self, shape=(1080, 1920, 3), max_detections=100):
        # Buffer de imagen para pre-procesamiento
        self.frame_buffer = np.zeros(shape, dtype=np.uint8)
        # Bbox buffers [N, 6] -> [x1, y1, x2, y2, conf, cls]
        self.yolo_results = np.zeros((max_detections, 6), dtype=np.float32)
        # Homografía
        self.H = np.eye(3, dtype=np.float32)

class SharedFrameBuffer:
    """Gestión de Shared Memory circular para evadir el GIL."""
    def __init__(self, count=32, shape=(1080, 1920, 3)):
        self.count = count
        self.shape = shape
        self.item_size = np.prod(shape) * np.dtype(np.uint8).itemsize
        self.blocks = []
        for i in range(count):
            name = f"clara_shm_{i}_{int(time.time())}"
            mem = shm.SharedMemory(name=name, create=True, size=self.item_size)
            self.blocks.append(mem)
            
    def close(self):
        for mem in self.blocks:
            try:
                mem.close()
                mem.unlink()
            except: pass

# ============================================================
#  PROCESO A: VIDEO INGESTOR (Escritor Ligero)
# ============================================================
class VideoIngestor(mp.Process):
    """Dedidado 100% a cv2.VideoCapture para máxima fluidez."""
    def __init__(self, video_path, frame_q, shm_names, shape):
        super().__init__()
        self.video_path = video_path
        self.frame_q = frame_q
        self.shm_names = shm_names
        self.shape = shape
        self.stop_event = mp.Event()

    def run(self):
        cap = cv2.VideoCapture(str(self.video_path))
        shm_blocks = [shm.SharedMemory(name=n) for n in self.shm_names]
        f_idx = 0
        try:
            while not self.stop_event.is_set():
                ret, frame = cap.read()
                if not ret: break
                
                # Zero-copy write
                target = np.ndarray(self.shape, dtype=np.uint8, 
                                    buffer=shm_blocks[f_idx % len(shm_blocks)].buf)
                np.copyto(target, frame)
                
                self.frame_q.put(f_idx)
                f_idx += 1
        finally:
            cap.release()
            for s in shm_blocks: s.close()
            self.frame_q.put("STOP")

# ============================================================
#  PROCESO B: CEREBRO DE INFERENCIA (Consumidor Pesado)
# ============================================================
class InferenceBrain(mp.Process):
    """Arquitectura Multi-hilo interna para YOLO (CPU) y VballNet (iGPU)."""
    def __init__(self, frame_q, res_q, shm_names, shape, ai_config):
        super().__init__()
        self.frame_q = frame_q
        self.res_q = res_q
        self.shm_names = shm_names
        self.shape = shape
        self.ai_config = ai_config
        self.stop_event = mp.Event()

    def run(self):
        import device_utils
        from ultralytics import YOLO
        device_utils.setup_runtime_env()
        
        # Memory Pooling local
        pool = MemoryPool(self.shape)
        
        # Modelos
        yolo = YOLO(self.ai_config['yolo_model'])
        yolo_device = device_utils.pick_torch_device()
        yolo.to(yolo_device)
        
        vballnet = None
        if self.ai_config.get('vballnet_model'):
            from ball_vballnet import VballNetPredictor
            vballnet = VballNetPredictor(self.ai_config['vballnet_model'])
            
        shm_blocks = [shm.SharedMemory(name=n) for n in self.shm_names]
        
        print(f"🧠 [brain] Cerebro activo en {yolo_device}. Multithreading habilitado.")
        
        # Executor para hilos internos
        executor = ThreadPoolExecutor(max_workers=2)
        
        while not self.stop_event.is_set():
            try:
                f_idx = self.frame_q.get(timeout=1.0)
                if f_idx == "STOP": break
                
                frame = np.ndarray(self.shape, dtype=np.uint8, 
                                   buffer=shm_blocks[f_idx % len(shm_blocks)].buf)
                
                # Lanzar inferencias en paralelo vía hilos
                # YOLO (H1)
                future_yolo = executor.submit(yolo.track, frame, persist=True, verbose=False)
                
                # VballNet (H2)
                future_vball = None
                if vballnet and f_idx % self.ai_config.get('stride', 1) == 0:
                    future_vball = executor.submit(vballnet.update, frame, f_idx)
                
                # Recolectar resultados (Wait)
                y_res = future_yolo.result()
                v_res = future_vball.result() if future_vball else None
                
                self.res_q.put({
                    'f': f_idx,
                    'y': y_res[0].boxes.data.cpu().numpy() if y_res[0].boxes else None,
                    'v': v_res
                })
            except queue.Empty: continue
            except Exception as e:
                print(f"⚠ [brain] Error frame {f_idx}: {e}")

        for s in shm_blocks: s.close()

# ============================================================
#  PROCESO C: ESCRITOR Y AUDITOR (I/O Ligero)
# ============================================================
class DataRelay(mp.Process):
    """Aisla la latencia de disco del procesamiento IA."""
    def __init__(self, res_q, output_path, judge_config):
        super().__init__()
        self.res_q = res_q
        self.output_path = output_path
        self.judge_config = judge_config
        self.stop_event = mp.Event()

    def run(self):
        log = []
        try:
            while not self.stop_event.is_set():
                try:
                    msg = self.res_q.get(timeout=1.0)
                    if msg == "STOP": break
                    log.append(msg)
                    if len(log) % 100 == 0: self._save(log)
                except queue.Empty: continue
        finally:
            self._save(log)

    def _save(self, data):
        def ser(obj):
            if isinstance(obj, np.ndarray): return obj.tolist()
            return obj
        with open(self.output_path, 'w') as f:
            json.dump(data, f, default=ser)

# ============================================================
#  ORQUESTADOR INDUSTRIAL
# ============================================================
class ClaraIndustrialEngine:
    def __init__(self, video_path, ai_config, judge_config=None):
        self.video_path = video_path
        self.ai_config = ai_config
        self.judge_config = judge_config
        
        cap = cv2.VideoCapture(str(video_path))
        self.W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        
        self.shm_sys = SharedFrameBuffer(count=64, shape=(self.H, self.W, 3))
        self.frame_q = mp.Queue(maxsize=64)
        self.res_q = mp.Queue()
        
        self.proc_a = VideoIngestor(video_path, self.frame_q, 
                                    [m.name for m in self.shm_sys.blocks], 
                                    (self.H, self.W, 3))
        self.proc_b = InferenceBrain(self.frame_q, self.res_q, 
                                      [m.name for m in self.shm_sys.blocks], 
                                      (self.H, self.W, 3), ai_config)
        self.proc_c = DataRelay(self.res_q, "industrial_v2_results.json", judge_config)

    def run(self):
        print(f"🚀 [clara-v2] Motor Industrial Iniciado ({self.W}x{self.H})")
        self.proc_a.start()
        self.proc_b.start()
        self.proc_c.start()
        
        try:
            self.proc_a.join()
            self.res_q.put("STOP")
            self.proc_b.join()
            self.proc_c.join()
        except KeyboardInterrupt:
            self.proc_a.stop_event.set()
            self.proc_b.stop_event.set()
            self.proc_c.stop_event.set()
        finally:
            self.shm_sys.close()
            print("✓ [clara-v2] Recursos liberados con éxito.")
