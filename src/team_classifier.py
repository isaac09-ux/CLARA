"""
Agrupación de equipos a partir de vectores de apariencia.

CLARA usa por defecto C-RADIOv4-SO400M en radio_embedder.py. Este módulo
agrupa los vectores en CPU con UMAP y KMeans o con dos medias esféricas
si faltan esas dependencias. CLARA evalúa la separación antes de usar los
equipos. SiglipEmbedder conserva la ruta anterior para pruebas explícitas.
"""
from collections import defaultdict

import numpy as np

try:
    import cv2
except ImportError as e:                     # cv2 es core de CLARA, pero por si acaso
    raise ImportError("opencv no instalado") from e

# Modelo de la receta roboflow/sports (sports/common/team.py).
DEFAULT_SIGLIP = "google/siglip-base-patch16-224"

# Mínimo de muestras (recortes) para fiarse de UMAP. Por debajo, UMAP es
# inestable (pocos vecinos) y caemos al 2-means esférico sobre las medianas.
MIN_UMAP_SAMPLES = 24


# ============================================================
#  EMBEDDER SigLIP repartido iGPU+CPU
# ============================================================
class SiglipEmbedder:
    """SigLIP (HuggingFace) para sacar features de recortes BGR, repartido iGPU+CPU.

    Mean-pooling del last_hidden_state (como roboflow/sports) + L2-norm (para el
    coseno del re-ID/cosido y para que la separación del gate sea comparable).

    Co-ejecución: si hay un acelerador real (device != 'cpu'), carga una 2ª copia
    del modelo en CPU y procesa los lotes con DOS workers en paralelo que jalan de
    una cola compartida (auto-balanceo). Si la 2ª copia no entra en RAM, degrada a
    iGPU-solo sin romper.
    """

    def __init__(self, model_name=DEFAULT_SIGLIP, device="cpu",
                 cpu_coexec=None, batch_size=16):
        try:
            from transformers import AutoProcessor, SiglipVisionModel
            import torch
        except ImportError as e:
            raise ImportError(
                "transformers/torch no instalados. Instala con: "
                "pip install transformers"
            ) from e
        self._torch = torch
        device = str(device)
        # La iGPU Intel ('xpu') necesita IPEX importado para registrar el device.
        if device.startswith("xpu"):
            try:
                import intel_extension_for_pytorch  # type: ignore[import]  # noqa: F401
            except Exception:
                pass
        print(f"[Team] Cargando SigLIP {model_name} (device={device})...")
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = (SiglipVisionModel.from_pretrained(model_name)
                      .to(device).eval())
        self.device = device
        self.model_name = model_name
        self.batch_size = max(int(batch_size), 1)
        self.dim = int(getattr(self.model.config, "hidden_size", 768))

        # 2ª copia en CPU para reparto iGPU+CPU. En GPU discreta CUDA se apaga
        # por default para no duplicar SigLIP en RAM ni competir por el GIL.
        self._coexec = False
        self.cpu_model = None
        self.cpu_processor = None
        use_coexec = (not device.startswith("cuda")) if cpu_coexec is None else bool(cpu_coexec)
        if use_coexec and device != "cpu":
            try:
                self.cpu_model = (SiglipVisionModel.from_pretrained(model_name)
                                  .to("cpu").eval())
                self.cpu_processor = AutoProcessor.from_pretrained(model_name)
                self._coexec = True
                print(f"[Team] Reparto iGPU+CPU ACTIVO: 2 workers en paralelo "
                      f"({device} + cpu, cola compartida).")
            except Exception as e:
                print(f"⚠ [Team] sin co-ejecución CPU ({e}); solo {device}.")

    # --- inferencia de un lote en un device dado -----------------------------
    def _embed_on(self, model, device, processor, pil_batch):
        """Lote de PIL -> features [n, dim] L2-norm (mean-pool del SigLIP)."""
        torch = self._torch
        inputs = processor(images=pil_batch, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        # roboflow/sports: media sobre los tokens del last_hidden_state.
        emb = torch.mean(outputs.last_hidden_state, dim=1)
        emb = torch.nn.functional.normalize(emb, dim=1)
        return emb.cpu().numpy().astype(np.float32)

    @staticmethod
    def _to_pil(bgr):
        from PIL import Image
        return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    def embed_batch(self, crops):
        """crops: lista de recortes BGR (np.uint8) o None.

        Devuelve np.ndarray [N, dim] L2-norm. Recortes inválidos (None/vacíos/
        < 8 px) dan una fila de ceros (preserva el alineamiento con la entrada).
        Misma firma que vit_processor.ViTEmbedder.embed_batch.
        """
        valid, idx = [], []
        for i, c in enumerate(crops):
            if c is None or c.size == 0 or min(c.shape[:2]) < 8:
                continue
            valid.append(self._to_pil(c))
            idx.append(i)
        out = np.zeros((len(crops), self.dim), dtype=np.float32)
        if not valid:
            return out

        # Lotes (posición_en_valid, lista_PIL).
        batches = [(s, valid[s:s + self.batch_size])
                   for s in range(0, len(valid), self.batch_size)]
        feats = np.zeros((len(valid), self.dim), dtype=np.float32)

        if self._coexec and self.cpu_model is not None:
            self._run_coexec(batches, feats)
        else:
            for start, pil in batches:
                f = self._embed_on(self.model, self.device,
                                   self.processor, pil)
                feats[start:start + len(pil)] = f

        out[np.asarray(idx, dtype=int)] = feats
        return out

    def _run_coexec(self, batches, feats):
        """Procesa los lotes con 2 workers (iGPU + CPU) jalando de una cola.

        El device más rápido jala más lotes (auto-balanceo). Si un worker falla
        en un lote, lo re-encola UNA vez para que el otro lo reintente (un
        hipo de la iGPU no pierde datos).
        """
        import queue
        import threading

        q = queue.Queue()
        for start, pil in batches:
            q.put((start, pil, 0))            # (posición, PIL, intentos)
        errors = []

        def worker(model, device, processor):
            while True:
                try:
                    start, pil, attempts = q.get_nowait()
                except queue.Empty:
                    return
                try:
                    f = self._embed_on(model, device, processor, pil)
                    feats[start:start + len(pil)] = f   # filas disjuntas: GIL-safe
                except Exception as e:                  # noqa: BLE001
                    if attempts == 0:
                        q.put((start, pil, 1))          # reintenta en el otro worker
                    else:
                        errors.append((start, pil, e))
                finally:
                    q.task_done()

        threads = [
            threading.Thread(target=worker,
                             args=(self.model, self.device, self.processor),
                             daemon=True),
            threading.Thread(target=worker,
                             args=(self.cpu_model, "cpu", self.cpu_processor),
                             daemon=True),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # Lotes que agotaron sus intentos: ÚLTIMO intento síncrono en la CPU
        # (el worker estable). Antes un fallo parcial dejaba esas filas en
        # CERO en silencio y el clustering de equipos se envenenaba sin aviso.
        still_failed = []
        for start, pil, e in errors:
            try:
                feats[start:start + len(pil)] = self._embed_on(
                    self.cpu_model, "cpu", self.cpu_processor, pil)
            except Exception:                           # noqa: BLE001
                still_failed.append((start, e))
        if still_failed:
            if not feats.any():
                # Nada salió (p.ej. modelo roto en ambos devices): fatal.
                raise still_failed[0][1]
            print(f"⚠ [Team] {len(still_failed)} lote(s) de embeddings "
                  "fallaron definitivamente (filas en cero) — la separación "
                  f"de equipos puede degradarse. Último error: "
                  f"{still_failed[0][1]}")


# ============================================================
#  ASIGNACIÓN DE EQUIPOS (UMAP + KMeans, con fallback esférico)
# ============================================================
def _cosine_separation(track_emb, labels):
    """Separación ∈ [0,2] entre los dos grupos etiquetados, en espacio coseno.

    Misma escala/semántica que vit_processor.assign_teams (centroides L2-norm,
    1 - coseno, penalizado por balance) → el umbral del gate (0.15) sigue
    valiendo. Un split degenerado (un grupo se traga casi todo) o de un solo
    color (centroides casi iguales) da ≈ 0 → el gate cae a `side`.
    """
    groups = {0: [], 1: []}
    for tid, lab in labels.items():
        v = track_emb.get(tid)
        if v is not None and np.any(v):
            groups[int(lab)].append(np.asarray(v, dtype=np.float32))
    if not groups[0] or not groups[1]:
        return 0.0
    cents = []
    for k in (0, 1):
        m = np.mean(np.stack(groups[k]), axis=0)
        cents.append(m / (np.linalg.norm(m) + 1e-9))
    raw_sep = float(1.0 - np.dot(cents[0], cents[1]))
    n0, n1 = len(groups[0]), len(groups[1])
    balance = min(n0, n1) / max(n0, n1, 1)
    return raw_sep * min(1.0, 2.0 * balance)


def _nearest_label(tid, track_emb, labeled):
    """Etiqueta del track YA etiquetado más parecido (coseno). Default 0."""
    v = track_emb.get(tid)
    if v is None:
        return 0
    best_sim, best_lab = -2.0, 0
    for t2, lab in labeled.items():
        if t2 == tid:
            continue
        w = track_emb.get(t2)
        if w is None:
            continue
        sim = float(np.dot(v, w))
        if sim > best_sim:
            best_sim, best_lab = sim, lab
    return best_lab


def cluster_teams(track_emb, samples_by_track, min_samples=MIN_UMAP_SAMPLES):
    """Asigna equipo A/B por apariencia. Receta roboflow (UMAP+KMeans) con fallback.

    track_emb:        {tid: emb mediano L2-norm}  — para separación y fallback.
    samples_by_track: {tid: [emb por muestra]}     — puntos (recortes) para UMAP.

    Devuelve ({tid: 'A'|'B'}, separation, method).

    UMAP(n_components=3) + KMeans(2) sobre TODAS las muestras en CPU (como
    roboflow/sports, que fitea sobre recortes de varios frames), luego voto por
    mayoría a equipo por track. La separación se mide en espacio coseno (ver
    _cosine_separation) para que el gate (team_sep ≥ 0.15) siga siendo válido.

    Fallbacks: si faltan umap/sklearn o hay pocas muestras, 2-means esférico de
    vit_processor sobre las medianas (comportamiento previo, sin regresión).
    """
    from vit_processor import assign_teams as _spherical

    tids = list(track_emb.keys())
    if len(tids) < 2:
        return ({t: "A" for t in tids}, 0.0, "trivial")

    # Reúne los puntos (un recorte = un punto) y su track dueño.
    pts, owner = [], []
    for tid in tids:
        for v in samples_by_track.get(tid, []):
            v = np.asarray(v, dtype=np.float32)
            if v.size and np.any(v):
                pts.append(v)
                owner.append(tid)

    labels = None
    method = "spherical-2means"
    if len(pts) >= min_samples:
        try:
            import umap  # type: ignore[import]
            from sklearn.cluster import KMeans
            X = np.stack(pts).astype(np.float32)
            X_umap = X
            if X.shape[1] > 128 and X.shape[0] > 4:
                # Reducción PCA rápida antes de UMAP kNN en 1 hilo sobre embeddings
                # de alta dimensión (ej. 2,304 canales de C-RADIOv4). El gate de
                # separación sigue evaluándose sobre los vectores originales.
                n_samples, n_dims = X.shape
                n_comp = int(min(64, n_samples - 1, n_dims))
                if n_comp >= 3:
                    Xc = X - X.mean(axis=0, keepdims=True)
                    if n_samples <= n_dims:
                        gram = Xc @ Xc.T
                        evals, evecs = np.linalg.eigh(gram)
                        top_vals = np.maximum(evals[-n_comp:][::-1], 0.0)
                        top_vecs = evecs[:, -n_comp:][:, ::-1]
                        X_umap = (top_vecs * np.sqrt(top_vals)).astype(np.float32, copy=False)
                    else:
                        try:
                            from sklearn.decomposition import PCA
                            X_umap = PCA(
                                n_components=n_comp, svd_solver="randomized", random_state=42
                            ).fit_transform(X).astype(np.float32, copy=False)
                        except ImportError:
                            cov = Xc.T @ Xc
                            _, evecs = np.linalg.eigh(cov)
                            X_umap = (Xc @ evecs[:, -n_comp:][:, ::-1]).astype(np.float32, copy=False)
            n_neighbors = int(min(15, max(2, len(pts) - 1)))
            proj = umap.UMAP(n_components=3, n_neighbors=n_neighbors,
                             random_state=42).fit_transform(X_umap)
            lab = KMeans(n_clusters=2, n_init=10,
                         random_state=0).fit_predict(proj)
            # Voto por mayoría: equipo del track = cluster más visto en sus recortes.
            votes = defaultdict(lambda: [0, 0])
            for o, l in zip(owner, lab):
                votes[o][int(l)] += 1
            labels = {t: (0 if v[0] >= v[1] else 1) for t, v in votes.items()}
            method = "umap+kmeans"
        except ImportError:
            labels = None                     # umap/sklearn no instalados
        except Exception as e:                # noqa: BLE001 — UMAP/KMeans inestables
            print(f"⚠ [Team] UMAP/KMeans falló ({e}); 2-means esférico.")
            labels = None

    if labels is None:
        labels_str, sep = _spherical(track_emb)
        return (labels_str, sep, "spherical-2means")

    # Completa tracks sin recortes válidos (UMAP no los cubrió) por vecino coseno.
    for t in tids:
        labels.setdefault(t, _nearest_label(t, track_emb, labels))

    sep = _cosine_separation(track_emb, labels)
    labels_str = {t: ("A" if labels[t] == 0 else "B") for t in tids}
    return (labels_str, sep, method)
