import types
import sys
import torch
import numpy as np

# 0. INLINE TRITON STUB (Defensa Extrema)
def install_triton_stub():
    if sys.platform == "win32":
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8')

    def reg(name):
        m = types.ModuleType(name)
        m.__path__ = []
        sys.modules[name] = m
        return m
    triton = reg("triton")
    tl = reg("triton.language")
    tc = reg("triton.compiler")
    tcc = reg("triton.compiler.compiler")
    tb = reg("triton.backends")
    tbc = reg("triton.backends.compiler")
    tld = reg("triton.language.dtype")
    triton.language, triton.compiler, triton.backends = tl, tc, tb
    tc.compiler, tb.compiler, tl.dtype = tcc, tbc, tld
    for attr in ["float32", "float16", "int32", "int64"]:
        setattr(tl, attr, getattr(torch, attr, None))
    class MockType:
        def __getitem__(self, *args): return self
        def __call__(self, *args, **kwargs): return self
    tl.constexpr = MockType()
    tl.program_id = lambda *args, **kwargs: 0
    tl.range, tl.arange = range, np.arange
    triton.jit = lambda *args, **kwargs: (args[0] if args and callable(args[0]) else lambda x: x)
    triton.autotune = triton.heuristics = lambda *args, **kwargs: lambda x: x
    print("[stub] Triton inyectado.")

install_triton_stub()

import cv2
import json
import os
from pathlib import Path

# 2. Imports after stub
sys.path.append(str(Path("./src").absolute()))
sys.path.append(str(Path("./LocateAnything-3B").absolute()))
sys.path.append(str(Path("./sam3").absolute()))

from court_detector import NVIDIALocator, ParametricMathEngine
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor
from PIL import Image

def standalone_audit(video_path):
    print(f"🚀 Iniciando Auditoría Standalone: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 500)
    ret, frame = cap.read()
    cap.release()
    if not ret: return

    # A. NVIDIA Locate
    print("👁 Cargando NVIDIA Locate...")
    locator = NVIDIALocator()
    boxes = locator.get_line_boxes(frame)
    print(f"✓ {len(boxes)} boxes encontrados.")

    # B. SAM 3.1
    print("🧬 Cargando SAM 3.1 Multiplex...")
    weights = "sam3.1_multiplex.pt"
    model = build_sam3_image_model(checkpoint_path=weights, load_from_HF=False, device="cpu")
    processor = Sam3Processor(model, device="cpu")
    
    print("⏳ Segmentando...")
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    state = processor.set_image(pil_img)
    out = processor.set_text_prompt(state, "volleyball court")
    mask = out['masks'][0].cpu().numpy().astype(np.uint8) * 255
    print("✓ Segmentación lista.")

    # C. Math
    print("📐 Resolviendo geometría...")
    math_engine = ParametricMathEngine()
    corners, score = math_engine.solve(mask)
    
    # D. QC
    vis = frame.copy()
    if corners is not None:
        cv2.polylines(vis, [corners.astype(int).reshape(-1, 1, 2)], True, (0, 0, 255), 4)
    cv2.putText(vis, f"Score: {score:.3f}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)
    cv2.imwrite("out/calibration_final.jpg", vis)
    print(f"🏁 Resultado guardado en out/calibration_final.jpg (Score: {score:.3f})")

if __name__ == "__main__":
    standalone_audit(sys.argv[1])
