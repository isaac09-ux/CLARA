"""Cloud Build. Verificar pesos y probar Deep OC-SORT con el encoder X antes de solicitar una L4."""

import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from player_tracking import DeepOCSortCheck, deepocsort_config  # noqa: E402

REVISION = "060fb0e39cab54eb45ed30cf69acec0332047025"
SHA256 = "ee88a0c71e9596cdfdbb71892725929cb4489b874d24fb581d20bffe79724386"


def download_model(dest):
    url = f"https://huggingface.co/Ultralytics/YOLO26/resolve/{REVISION}/yolo26x-cls.pt"
    with requests.Session() as session:
        session.mount("https://", requests.adapters.HTTPAdapter(max_retries=3))
        with session.get(url, timeout=(15, 120), stream=True) as r:
            r.raise_for_status()
            digest = hashlib.sha256()
            with dest.open("xb") as f:
                for block in r.iter_content(1 << 20):
                    digest.update(block)
                    f.write(block)
    if digest.hexdigest() != SHA256:
        raise RuntimeError("SHA-256 de YOLO26x-cls incorrecto. No se cargarán los pesos.")


def check_encoder(weights):
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.deep_oc_sort import DeepOCSORT

    with tempfile.TemporaryDirectory() as tmp:
        _, cfg = deepocsort_config(tmp, 60, weights)
        check = DeepOCSortCheck(cfg)
        tracker = DeepOCSORT(SimpleNamespace(**cfg, device="cpu"))
        predictor = SimpleNamespace(trackers=[tracker])
        image = np.random.default_rng(19).integers(0, 256, (160, 160, 3), dtype=np.uint8)
        data = np.array([[6, 20, 44, 142, .91, 0], [91, 18, 133, 144, .95, 0]], np.float32)
        for rows in (data, data[::-1].copy()):
            tracks = tracker.update(Boxes(rows, image.shape[:2]), image)
            check.observe(predictor, 1)
            if len(tracks) != 2 or not check.verified:
                raise RuntimeError("Deep OC-SORT no preservó las dos observaciones con ReID")


if __name__ == "__main__":
    target = ROOT / "yolo26x-cls.pt"
    download_model(target)
    check_encoder(target)
    print(f"Deep OC-SORT + {target.name} OK. SHA-256 {SHA256}")
