"""
vit_processor.py — Embeddings de apariencia por jugadora (HuggingFace ViT).

Base para FORTALECER CLARA: produce un embedding (token CLS, L2-normalizado)
por recorte de jugadora con un ViT de HuggingFace. Lo consumen:
  - re-ID / cosido por apariencia  (stitch_tracks, gate de coseno)
  - asignación de equipo           (clustering A/B de embeddings de track)
  - (scaffolding) acción y número de jersey (secuencia de embeddings)

Patrón espejo de pose_rtmlib.PoseEstimator: import perezoso de transformers,
device explícito, inferencia por lote, fallo con mensaje claro si falta el
paquete (como rtmlib/easyocr).

Default: facebook/dinov2-small — features auto-supervisadas, mejores para
APARIENCIA/re-ID que un ViT-ImageNet. Cambia con model_name / --vit-model.
"""
import numpy as np

try:
    import cv2
except ImportError as e:                     # cv2 es core de CLARA, pero por si acaso
    raise ImportError("opencv no instalado") from e

DEFAULT_MODEL = "facebook/dinov2-small"


# ============================================================
#  EMBEDDER
# ============================================================
class ViTEmbedder:
    """Envuelve un ViT de HuggingFace para sacar embeddings de recortes BGR."""

    def __init__(self, model_name=DEFAULT_MODEL, device="cpu", fp16=False):
        try:
            from transformers import AutoImageProcessor, AutoModel
            import torch
        except ImportError as e:
            raise ImportError(
                "transformers no instalado. Instala con: pip install transformers"
            ) from e
        print(f"[ViT] Cargando {model_name} (device={device})...")
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        self.device = device
        # FP16 (opt-in, --igpu-fp16) en GPU/iGPU: ~2x throughput con riesgo bajo
        # para embeddings de apariencia (el coseno tolera la pérdida de precisión).
        # En CPU se ignora (FP16 en CPU es lento/inestable). 'cpu' es el único
        # device-string que NO usa FP16; un device-objeto de DirectML sí.
        self.fp16 = bool(fp16) and not (isinstance(device, str) and device == "cpu")
        if self.fp16:
            try:
                self.model = self.model.half()
            except Exception:
                self.fp16 = False
        self.model_name = model_name
        self._torch = torch
        self.dim = int(getattr(self.model.config, "hidden_size", 768))

    def embed_batch(self, crops):
        """crops: lista de recortes BGR (np.uint8) o None.

        Devuelve np.ndarray [N, dim] con el token CLS L2-normalizado.
        Los recortes inválidos (None / vacíos / < 8 px) dan una fila de ceros,
        para preservar el alineamiento con la lista de entrada.
        """
        torch = self._torch
        valid, idx = [], []
        for i, c in enumerate(crops):
            if c is None or c.size == 0 or min(c.shape[:2]) < 8:
                continue
            valid.append(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))
            idx.append(i)
        out = np.zeros((len(crops), self.dim), dtype=np.float32)
        if not valid:
            return out
        inputs = self.processor(images=valid, return_tensors="pt").to(self.device)
        if self.fp16:
            inputs = {k: (v.half() if torch.is_floating_point(v) else v)
                      for k, v in inputs.items()}
        with torch.no_grad():
            feats = self.model(**inputs).last_hidden_state[:, 0, :]   # CLS token
        # Normaliza en FP32 (estable) → numpy float32, alineado con self.dim.
        feats = torch.nn.functional.normalize(feats.float(), dim=1).cpu().numpy()
        for j, i in enumerate(idx):
            out[i] = feats[j]
        return out


# ============================================================
#  AGREGACIÓN / SIMILITUD
# ============================================================
def aggregate_track_embeddings(raw_tracks, key="vit_emb"):
    """{tid: [samples]} -> {tid: emb medio L2-norm}, solo tracks con embeddings.

    Mediana sobre las muestras (robusta a frames borrosos/ocluidos), renormalizada.
    """
    out = {}
    for tid, samples in raw_tracks.items():
        embs = [np.asarray(s[key], dtype=np.float32)
                for s in samples if s.get(key) is not None
                and np.any(s[key])]
        if not embs:
            continue
        v = np.median(np.stack(embs), axis=0)
        n = np.linalg.norm(v)
        if n < 1e-6:
            continue
        out[tid] = (v / n).astype(np.float32)
    return out


def cosine(a, b):
    """Coseno entre dos vectores ya ~L2-norm (rápido; renormaliza por si acaso)."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ============================================================
#  EQUIPOS (clustering esférico de 2 grupos, sin sklearn)
# ============================================================
def assign_teams(track_emb):
    """{tid: emb} -> ({tid: 'A'|'B'}, separation).

    2-means esférico (coseno). `separation` ∈ [0,2]: distancia entre centroides
    (≈0 = un solo grupo / uniformes iguales → el llamador puede caer a geometría).
    """
    tids = list(track_emb.keys())
    if len(tids) < 2:
        return {t: "A" for t in tids}, 0.0
    X = np.stack([track_emb[t] for t in tids]).astype(np.float32)  # [N,d] L2-norm

    # Semillas: los dos tracks más DISÍMILES (menor coseno).
    sim = X @ X.T
    i, j = np.unravel_index(int(np.argmin(sim)), sim.shape)
    c = np.stack([X[i], X[j]])
    lab = np.zeros(len(tids), dtype=int)
    for _ in range(15):
        lab = (X @ c.T).argmax(1)            # asigna al centroide más cercano (coseno)
        newc = []
        for k in (0, 1):
            m = X[lab == k]
            if len(m) == 0:
                newc.append(c[k])
            else:
                v = m.mean(0)
                v = v / (np.linalg.norm(v) + 1e-9)
                newc.append(v)
        newc = np.stack(newc)
        if np.allclose(newc, c):
            break
        c = newc
    raw_sep = float(1.0 - np.dot(c[0], c[1]))      # 0 (iguales) .. 2 (opuestos)
    # Penaliza splits DEGENERADOS (un cluster se traga casi todo = no hay dos
    # equipos reales; p.ej. práctica con un solo color de kit). Así el llamador
    # (team_sep < umbral) cae a la geometría en vez de inventar un 20/1.
    n0 = int((lab == 0).sum())
    n1 = len(lab) - n0
    balance = min(n0, n1) / max(n0, n1, 1)
    separation = raw_sep * min(1.0, 2.0 * balance)
    labels = {tids[n]: ("A" if lab[n] == 0 else "B") for n in range(len(tids))}
    return labels, separation
