"""Appearance descriptors for CLARA. Import the model only when --vit is active."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import sys

RADIO_MODEL = "nvidia/C-RADIOv4-SO400M"
# Fixed NVIDIA release, including its custom architecture and weights.
RADIO_REVISION = "c0457f5dc26ca145f954cd4fc5bb6114e5705ad8"
RADIO_HW = (256, 144)  # portrait, both dimensions are multiples of patch size 16
RADIO_DIM = 2304  # two 1152-channel summary tokens on this release
MAX_BATCH = 32


def _load_radio():
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_model

    path = Path(snapshot_download(repo_id=RADIO_MODEL, revision=RADIO_REVISION,
                                  allow_patterns=["*.py", "config.json", "model.safetensors"]))
    config = json.loads((path / "config.json").read_bytes())
    if config.get("version") != "c-radio_v4-so400m" or config.get("patch_size") != 16:
        raise ValueError("Configuración de C-RADIO incompatible")
    # Load the pinned HF package intact. The Transformers dynamic module copier
    # can omit indirect imports such as dual_hybrid_vit and utils (NVlabs/RADIO #177).
    name = "_clara_radio_" + RADIO_REVISION
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(
            name, path / "hf_model.py", submodule_search_locations=[str(path)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(name, None)
            raise
    model = module.RADIOModel(module.RADIOConfig(**config))
    load_model(model, str(path / "model.safetensors"), strict=True)
    if tuple(model.get_nearest_supported_resolution(*RADIO_HW)) != RADIO_HW:
        raise ValueError("Resolución de C-RADIO incompatible")
    return model


def prepare_crop(crop):
    """Validate and resize one BGR uint8 crop to RGB (H, W, 3) uint8, or return None."""
    import numpy as np
    from PIL import Image

    if crop is None or crop.ndim != 3 or crop.shape[2] != 3 or min(crop.shape[:2]) < 8:
        return None
    if crop.dtype != np.uint8:
        raise TypeError("Se esperaban recortes BGR uint8")
    rgb = Image.fromarray(crop[:, :, ::-1])
    return np.asarray(rgb.resize(RADIO_HW[::-1], Image.Resampling.BILINEAR), dtype=np.uint8)


def _prepare(crops, pool=None):
    """Keep the association with the original BGR crops when some boxes are empty."""
    if pool is not None and len(crops) >= 8:
        prepared = list(pool.map(prepare_crop, crops))
    else:
        prepared = [prepare_crop(crop) for crop in crops]
    images, indices = [], []
    for i, img in enumerate(prepared):
        if img is not None:
            images.append(img)
            indices.append(i)
    return indices, images


class RadioEmbedder:
    model_name = RADIO_MODEL
    dim = RADIO_DIM
    input_hw = RADIO_HW

    def __init__(self, device):
        import torch
        self.device = device
        self.bf16 = str(device).startswith("cuda") and torch.cuda.is_bf16_supported()
        self._prep_pool = ThreadPoolExecutor(
            max_workers=min(8, max(2, os.cpu_count() or 4)),
            thread_name_prefix="radio-pre",
        )
        self._pin_buf = None
        if str(device).startswith("cuda") and torch.cuda.is_available():
            self._pin_buf = torch.empty((MAX_BATCH, *RADIO_HW, 3), dtype=torch.uint8, pin_memory=True)
        print(f"[C-RADIO] {RADIO_MODEL}@{RADIO_REVISION[:12]} · {device} · {RADIO_HW}", flush=True)
        self.model = _load_radio().to(device).eval()
        # Resolve shape, precision and device errors before processing the video.
        import numpy as np
        self.embed_batch([np.full((*RADIO_HW, 3), 128, np.uint8)])

    def close(self):
        pool = getattr(self, "_prep_pool", None)
        self._prep_pool = None
        if pool is not None:
            pool.shutdown(wait=True)
        self._pin_buf = None
        self.model = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def identity(self):
        return dict(nombre=self.model_name, revision=RADIO_REVISION, input_hw=list(RADIO_HW),
                    precision="bf16" if self.bf16 else "fp32", descriptor="summary_l2", dim=self.dim)

    def _forward(self, images):
        from contextlib import nullcontext
        import numpy as np
        import torch

        n = len(images)
        with torch.inference_mode():
            # NVIDIA's input conditioner runs inside the model. Supply RGB in [0, 1].
            pin = getattr(self, "_pin_buf", None)
            if pin is not None and n <= pin.shape[0]:
                host = pin[:n]
                dst = host.numpy()
                if isinstance(images, np.ndarray) and images.ndim == 4:
                    np.copyto(dst, images)
                else:
                    for idx, img in enumerate(images):
                        dst[idx] = img
                x = host.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.)
            else:
                arr = images if (isinstance(images, np.ndarray) and images.ndim == 4) else np.stack(images)
                x = torch.from_numpy(arr).to(self.device).permute(0, 3, 1, 2).float().div_(255.)
            with torch.autocast("cuda", dtype=torch.bfloat16) if self.bf16 else nullcontext():
                summary, _ = self.model(x)
            return summary.float().cpu().numpy()

    def _run_prepared_chunks(self, images):
        import numpy as np

        if not len(images):
            return np.zeros((0, self.dim), dtype=np.float32)
        out = np.zeros((len(images), self.dim), dtype=np.float32)
        for start in range(0, len(images), MAX_BATCH):
            chunk = images[start:start+MAX_BATCH]
            vectors = self._forward(chunk)
            if vectors.shape != (len(chunk), self.dim):
                raise ValueError(f"Salida de C-RADIO inesperada: {vectors.shape}")
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            if not np.isfinite(norms).all() or (norms < 1e-6).any():
                raise ValueError("C-RADIO devolvió descriptores vacíos o no finitos")
            out[start:start+len(chunk)] = vectors / norms
        return out

    def embed_prepared(self, images):
        """Embed already-prepared RGB uint8 (H, W, 3) images (None entries yield zero rows)."""
        import numpy as np

        n = len(images)
        out = np.zeros((n, self.dim), dtype=np.float32)
        valid = []
        indices = []
        for i, img in enumerate(images):
            if img is None:
                continue
            valid.append(img)
            indices.append(i)
        if valid:
            out[indices] = self._run_prepared_chunks(valid)
        return out

    def embed_batch(self, crops):
        import numpy as np

        out = np.zeros((len(crops), self.dim), dtype=np.float32)
        indices, images = _prepare(crops, pool=getattr(self, "_prep_pool", None))
        if images:
            out[indices] = self._run_prepared_chunks(images)
        return out


def make_embedder(model_name, device):
    if model_name == RADIO_MODEL:
        return RadioEmbedder(device)
    if "siglip" in model_name.lower():
        from team_classifier import SiglipEmbedder
        return SiglipEmbedder(model_name=model_name, device=device)
    from vit_processor import ViTEmbedder
    return ViTEmbedder(model_name=model_name, device=device)
