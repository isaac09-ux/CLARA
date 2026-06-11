import os
import sys
import time
import json
import torch
import numpy as np
from pathlib import Path
from multiprocessing.connection import Listener
from PIL import Image
import cv2

# ============================================================
#  TRITON STUB (Defensa Nuclear contra Windows Crashes)
# ============================================================
from triton_stub import install_triton_stub
install_triton_stub()

# Forzamos a Torch a no usar Triton/Inductor en Windows
os.environ["TORCH_COMPILE_DISABLE"] = "1"

# Agregar directorios necesarios al path para módulos locales
sys.path.append(str(Path("./LocateAnything-3B").absolute()))

import device_utils

class ClaraModelService:
    """
    Servicio en segundo plano que mantiene los modelos pesados en RAM
    y atiende peticiones locales para evitar tiempos de carga.
    """
    def __init__(self, port=6000, authkey=b'clara_secret'):
        self.port = port
        self.PORT = port  # exposed for external alignment checks
        self.authkey = authkey
        self.locator = None
        self.sam_processor = None
        self.yolo = None
        self.vit = None
        self.device = device_utils.pick_torch_device()
        
    def load_models(self):
        print(f"🔥 [service] Iniciando carga de modelos en {self.device}...")
        print(f"⚙ [config] TORCH_COMPILE_DISABLE={os.environ.get('TORCH_COMPILE_DISABLE')}")
        
        # 1. Cargar LocateAnything-3B
        try:
            from court_detector import NVIDIALocator
            print("👁 [service] Cargando LocateAnything...")
            self.locator = NVIDIALocator()
            print("✓ [service] LocateAnything cargado.")
        except Exception as e:
            print(f"❌ [service] Error cargando LocateAnything: {e}")

        # 2. Cargar SAM 3.1
        try:
            weights = "sam3.1_multiplex.pt"
            if not os.path.exists(weights):
                weights = "sam3.pt"
            
            print(f"🧬 [service] Cargando SAM ({weights})...")
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            
            model = build_sam3_image_model(
                checkpoint_path=weights,
                load_from_HF=False,
                device=self.device
            )
            model.to(self.device).eval()
            self.sam_processor = Sam3Processor(model, device=self.device)
            print("✓ [service] SAM cargado.")
        except Exception as e:
            print(f"❌ [service] Error crítico cargando SAM: {e}")

        # 3. Cargar YOLO
        try:
            from ultralytics import YOLO
            print("🎯 [service] Cargando YOLO...")
            self.yolo = YOLO("yolo26m.pt")
            if self.device != "cpu":
                self.yolo.to(self.device)
            print("✓ [service] YOLO cargado.")
        except Exception as e:
            print(f"❌ [service] Error cargando YOLO: {e}")

        # 4. Cargar ViT (SigLIP)
        try:
            print("🎨 [service] Cargando ViT (SigLIP)...")
            from team_classifier import SiglipEmbedder
            self.vit = SiglipEmbedder(model_name="google/siglip-base-patch16-224", device=self.device)
            print("✓ [service] ViT cargado.")
        except Exception as e:
            print(f"❌ [service] Error cargando ViT: {e}")

    def _segment_bboxes(self, frame, bboxes):
        """Segmenta usando bboxes como prompts espaciales (no texto).
        Usa el modelo SAM3 cargado. Si no soporta box-prompting nativo,
        cae a recorte+segmentacion por texto en cada bbox."""
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        state = self.sam_processor.set_image(pil_img)

        for box in bboxes:
            try:
                # Intentar box-prompting nativo de SAM3
                if hasattr(self.sam_processor, 'set_box_prompt'):
                    x1, y1, x2, y2 = [float(v) for v in box]
                    box_norm = np.array([[x1 / w, y1 / h, x2 / w, y2 / h]])
                    out = self.sam_processor.set_box_prompt(state, box_norm)
                    if out and 'masks' in out and len(out['masks']) > 0:
                        m = out['masks'][0].cpu().numpy().astype(np.uint8) * 255
                        mask = cv2.bitwise_or(mask, m)
                        continue
                # Fallback: recortar y segmentar con texto
                x1, y1, x2, y2 = [int(max(0, min(v, d))) for v, d in
                                   zip(box, [w, h, w, h])]
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = pil_img.crop((x1, y1, x2, y2))
                state_crop = self.sam_processor.set_image(crop)
                out = self.sam_processor.set_text_prompt(state_crop, "volleyball court floor")
                if out and 'masks' in out and len(out['masks']) > 0:
                    m = out['masks'][0].cpu().numpy().astype(np.uint8) * 255
                    m_full = np.zeros((h, w), dtype=np.uint8)
                    m_resized = cv2.resize(m, (x2 - x1, y2 - y1),
                                           interpolation=cv2.INTER_NEAREST)
                    m_full[y1:y2, x1:x2] = m_resized
                    mask = cv2.bitwise_or(mask, m_full)
            except Exception as e:
                print(f"  [service] bbox {box} fallo: {e}")
                continue
        return mask

    def run(self):
        self.load_models()
        
        address = ('127.0.0.1', self.port)
        try:
            listener = Listener(address, authkey=self.authkey)
        except Exception as e:
            print(f"❌ [service] No se pudo abrir el puerto {self.port}: {e}")
            return

        print(f"🚀 [service] CLARA Service escuchando en puerto {self.port}")
        
        SERVICE_RECV_TIMEOUT = 30  # segundos: si un cliente no envía nada en 30s, se cierra
        
        while True:
            conn = None
            try:
                conn = listener.accept()
                if not conn.poll(SERVICE_RECV_TIMEOUT):
                    print(f"⚠ [service] Timeout ({SERVICE_RECV_TIMEOUT}s) esperando mensaje — conexión cerrada.")
                    conn.close()
                    continue
                msg = conn.recv()
                cmd = msg.get('cmd')
                
                if cmd == 'locate':
                    frame = msg.get('frame')
                    prompts = msg.get('prompts')
                    res = self.locator.get_line_boxes(frame, prompts=prompts)
                    conn.send({'status': 'ok', 'data': res.tolist()})
                    
                elif cmd == 'segment':
                    frame = msg.get('frame')
                    prompt = msg.get('prompt')
                    bboxes = msg.get('bboxes', None)
                    # Si bboxes explicitos o prompt es lista → segmentacion espacial
                    if bboxes or isinstance(prompt, list):
                        boxes = bboxes if bboxes else prompt
                        mask = self._segment_bboxes(frame, boxes)
                    else:
                        # Segmentacion por texto
                        pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        state = self.sam_processor.set_image(pil_img)
                        text_prompt = prompt if isinstance(prompt, str) else "volleyball court"
                        out = self.sam_processor.set_text_prompt(state, text_prompt)
                        mask = out['masks'][0].cpu().numpy().astype(np.uint8) * 255
                    conn.send({'status': 'ok', 'data': mask})

                elif cmd == 'yolo_track':
                    # YOLO Stateful tracking endpoint
                    frame = msg.get('frame')
                    kwargs = msg.get('kwargs', {})
                    res = self.yolo.track(frame, **kwargs)[0]
                    # Serialize results
                    boxes = res.boxes
                    if boxes is not None:
                        data = {
                            'xyxy': boxes.xyxy.cpu().numpy().tolist(),
                            'conf': boxes.conf.cpu().tolist(),
                            'cls': boxes.cls.cpu().tolist(),
                            'id': boxes.id.cpu().tolist() if boxes.id is not None else None
                        }
                    else:
                        data = None
                    conn.send({'status': 'ok', 'data': data})

                elif cmd == 'vit_embed':
                    crops = msg.get('crops')
                    embs = self.vit.embed_batch(crops)
                    conn.send({'status': 'ok', 'data': [e.tolist() if e is not None else None for e in embs]})

                elif cmd == 'ping':
                    conn.send({'status': 'pong'})
                    
                elif cmd == 'stop':
                    conn.send({'status': 'stopping'})
                    conn.close()
                    break
                
                conn.close()
            except Exception as e:
                try: conn.send({'status': 'error', 'msg': str(e)}); conn.close()
                except Exception:
                    print(f"⚠ [service] No se pudo enviar error al cliente (conexión rota).")
        
        listener.close()
        print("🏁 [service] Apagado.")

if __name__ == "__main__":
    print(f"\n--- {time.ctime()}: Iniciando Servicio ---")
    try:
        service = ClaraModelService()
        service.run()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"FATAL: {e}")
