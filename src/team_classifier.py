"""
Agrupación de equipos a partir de vectores de apariencia.

CLARA usa por defecto C-RADIOv4-SO400M en radio_embedder.py. Este módulo
agrupa los vectores en CPU con PCA aleatorio + 2-means en NumPy puro (sin
compilación JIT de Numba/UMAP), conservando UMAP+KMeans solo por opt-in
(`method="umap"` o `CLARA_TEAM_CLUSTERER=umap`) y el fallback de dos medias
esféricas cuando hay pocas muestras. CLARA evalúa siempre la separación coseno
sobre los vectores originales antes de usar los equipos. SiglipEmbedder
conserva la ruta anterior para pruebas explícitas.
"""
from collections import defaultdict
import os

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

    def close(self):
        self._coexec = False
        self.model = None
        self.processor = None
        self.cpu_model = None
        self.cpu_processor = None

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


def _randomized_pca_project(X, n_components=3, n_iter=4, seed=42):
    """Proyección PCA determinista en tiempo lineal O(N*D) en NumPy puro.

    Evita tanto el costo O(N^3) de `eigh(Xc @ Xc.T)` en partidos largos como la
    compilación JIT en frío (~30+ s) de UMAP/Numba o el arranque de sklearn/loky.
    """
    n_samples, n_dims = X.shape
    n_comp = int(min(n_components, n_samples - 1, n_dims))
    if n_comp < 1:
        return np.zeros((n_samples, 1), dtype=np.float32)

    Xc = X - X.mean(axis=0, keepdims=True)
    if float(np.linalg.norm(Xc)) < 1e-7:
        return np.zeros((n_samples, n_comp), dtype=np.float32)

    if n_dims <= n_comp:
        proj = Xc[:, :n_comp].astype(np.float32, copy=False)
    else:
        rng = np.random.default_rng(seed)
        k = int(min(n_comp + 5, n_samples, n_dims))
        omega = rng.standard_normal((n_dims, k)).astype(np.float32)
        Y = Xc @ omega
        Q, _ = np.linalg.qr(Y, mode="reduced")
        for _ in range(int(n_iter)):
            Z = Xc.T @ Q
            Qr, _ = np.linalg.qr(Z, mode="reduced")
            Y = Xc @ Qr
            Q, _ = np.linalg.qr(Y, mode="reduced")
        B = Q.T @ Xc
        Ub, S, _ = np.linalg.svd(B, full_matrices=False)
        use = min(n_comp, Ub.shape[1], S.shape[0])
        proj = ((Q @ Ub[:, :use]) * S[:use]).astype(np.float32, copy=False)

    # Fija el signo de cada componente para determinismo entre plataformas LAPACK.
    for j in range(proj.shape[1]):
        idx = int(np.argmax(np.abs(proj[:, j])))
        if proj[idx, j] < 0.0:
            proj[:, j] = -proj[:, j]
    return proj


def _numpy_kmeans_2(proj, max_iter=25):
    """2-means euclídeo determinista en NumPy puro (inicialización farthest-pair)."""
    n = proj.shape[0]
    if n < 2:
        return np.zeros(n, dtype=int)
    center = proj.mean(axis=0, keepdims=True)
    d_mean = np.sum((proj - center) ** 2, axis=1)
    if float(d_mean.max()) < 1e-12:
        return np.zeros(n, dtype=int)
    i0 = int(np.argmax(d_mean))
    d0 = np.sum((proj - proj[i0]) ** 2, axis=1)
    i1 = int(np.argmax(d0))
    if i0 == i1 or float(d0[i1]) < 1e-12:
        return np.zeros(n, dtype=int)

    c = np.stack([proj[i0], proj[i1]]).astype(np.float32, copy=False)
    lab = np.zeros(n, dtype=int)
    for _ in range(int(max_iter)):
        dist0 = np.sum((proj - c[0]) ** 2, axis=1)
        dist1 = np.sum((proj - c[1]) ** 2, axis=1)
        lab = (dist1 < dist0).astype(int)
        new_c = np.empty_like(c)
        for k in (0, 1):
            mask = lab == k
            new_c[k] = proj[mask].mean(axis=0) if np.any(mask) else c[k]
        if np.allclose(new_c, c, atol=1e-6, rtol=1e-5):
            break
        c = new_c
    return lab


def cluster_teams(track_emb, samples_by_track, min_samples=MIN_UMAP_SAMPLES,
                  method=None):
    """Asigna equipo A/B por apariencia con separación evaluada en espacio coseno.

    track_emb:        {tid: emb mediano L2-norm}  — para separación y fallback.
    samples_by_track: {tid: [emb por muestra]}     — puntos (recortes) por track.
    method:           None/'auto'/'pca' (default rápido en NumPy puro: PCA(3) +
                      2-means, ~10 ms, sin JIT Numba/UMAP), 'umap' (opt-in
                      histórico UMAP+KMeans) o 'spherical' (2-means esférico).
                      También configurable con `CLARA_TEAM_CLUSTERER`.

    Devuelve ({tid: 'A'|'B'}, separation, method_used).

    La separación se mide siempre sobre los embeddings originales en espacio
    coseno (ver _cosine_separation) para que el gate (team_sep ≥ 0.15) siga
    siendo válido. Con pocas muestras (< min_samples) cae a 2-means esférico.
    """
    from vit_processor import assign_teams as _spherical

    tids = list(track_emb.keys())
    if len(tids) < 2:
        return ({t: "A" for t in tids}, 0.0, "trivial")

    chosen = (
        method if method is not None
        else os.environ.get("CLARA_TEAM_CLUSTERER", "pca")
    )
    chosen = str(chosen or "pca").strip().lower()
    if chosen in ("", "auto", "pca+2means", "pca+kmeans"):
        chosen = "pca"

    if chosen in ("spherical", "spherical-2means"):
        labels_str, sep = _spherical(track_emb)
        return (labels_str, sep, "spherical-2means")

    # Reúne los puntos (un recorte = un punto) y su track dueño.
    pts, owner = [], []
    for tid in tids:
        for v in samples_by_track.get(tid, []):
            v = np.asarray(v, dtype=np.float32)
            if v.size and np.any(v):
                pts.append(v)
                owner.append(tid)

    labels = None
    method_used = "spherical-2means"
    if len(pts) >= min_samples:
        X = np.stack(pts).astype(np.float32)
        if chosen == "umap":
            try:
                import umap  # type: ignore[import]
                from sklearn.cluster import KMeans
                X_umap = X
                if X.shape[1] > 128 and X.shape[0] > 4:
                    n_comp = int(min(64, X.shape[0] - 1, X.shape[1]))
                    if n_comp >= 3:
                        X_umap = _randomized_pca_project(X, n_components=n_comp)
                n_neighbors = int(min(15, max(2, len(pts) - 1)))
                proj = umap.UMAP(n_components=3, n_neighbors=n_neighbors,
                                 random_state=42).fit_transform(X_umap)
                lab = KMeans(n_clusters=2, n_init=10,
                             random_state=0).fit_predict(proj)
                votes = defaultdict(lambda: [0, 0])
                for o, l in zip(owner, lab):
                    votes[o][int(l)] += 1
                labels = {t: (0 if v[0] >= v[1] else 1) for t, v in votes.items()}
                method_used = "umap+kmeans"
            except ImportError:
                labels = None
            except Exception as e:            # noqa: BLE001 — UMAP/KMeans inestables
                print(f"⚠ [Team] UMAP/KMeans falló ({e}); 2-means esférico.")
                labels = None
        else:
            proj = _randomized_pca_project(X, n_components=3)
            lab = _numpy_kmeans_2(proj)
            votes = defaultdict(lambda: [0, 0])
            for o, l in zip(owner, lab):
                votes[o][int(l)] += 1
            labels = {t: (0 if v[0] >= v[1] else 1) for t, v in votes.items()}
            method_used = "pca+2means"

    if labels is None:
        labels_str, sep = _spherical(track_emb)
        return (labels_str, sep, "spherical-2means")

    # Completa tracks sin recortes válidos por vecino coseno.
    for t in tids:
        labels.setdefault(t, _nearest_label(t, track_emb, labels))

    sep = _cosine_separation(track_emb, labels)
    labels_str = {t: ("A" if labels[t] == 0 else "B") for t in tids}
    return (labels_str, sep, method_used)


def resolve_liberos_and_teams(
    track_emb: dict,
    teams: dict,
    sides_by_tid: dict,
    *,
    min_side_members: int = 3,
    min_libero_margin: float = 0.08,
    max_libero_self_cos: float = 0.90,
) -> tuple[dict, dict[int, bool]]:
    """Ancla cada equipo al lado de cancha y detecta líberos por contraste de uniforme.

    En voleibol oficial la líbero viste uniforme de color contrastante y juega en
    su mismo lado de la red. Un clustering binario `k=2` suele asignar a la líbero
    del equipo A la etiqueta `'B'`, rompiendo su continuidad en `player_registry`
    (`lado_o_equipo`, `bind_touch_players`, `_long_absence_suggestions`).

    Reglas:
      1. Por cada lado `S ∈ ('A', 'B')`, se calcula la etiqueta mayoritaria
         `maj_team[S]` entre los tracks con embedding válido en ese lado.
      2. Se construye el centroide L2 del uniforme regular de ese lado (`mu_S`,
         usando los tracks del equipo mayoritario del lado) cuando hay al menos
         `min_side_members` tracks en el lado.
      3. Cualquier track en el lado `S` cuyo cluster visual discrepe de `maj_team[S]`
         o cuya similitud coseno contra `mu_S` caiga por debajo de
         `min(median_side_cos - min_libero_margin, max_libero_self_cos)` se marca
         `is_libero=True` y se re-ancla a `maj_team[S]` (su equipo real).
    """
    resolved = dict(teams or {})
    libero_flags: dict[int, bool] = {}

    if not sides_by_tid:
        return resolved, libero_flags

    by_side: dict[str, list] = defaultdict(list)
    for tid, side in sides_by_tid.items():
        if side in ("A", "B"):
            by_side[side].append(tid)

    for side, side_tids in by_side.items():
        # Etiqueta de equipo mayoritaria observada en este lado de la red
        counts = defaultdict(int)
        for tid in side_tids:
            lbl = resolved.get(tid)
            if lbl in ("A", "B"):
                counts[lbl] += 1
        maj_team = (
            max(counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            if counts else side
        )

        # Centroide L2 del uniforme regular del equipo en este lado
        reg_vecs = []
        side_unit = {}
        for tid in side_tids:
            raw = track_emb.get(tid) if track_emb else None
            if raw is None:
                continue
            v = np.asarray(raw, dtype=np.float64)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-9 and np.isfinite(v).all():
                u = v / nrm
                side_unit[tid] = u
                if resolved.get(tid) == maj_team:
                    reg_vecs.append(u)

        centroid = None
        med_cos = None
        if len(reg_vecs) >= min_side_members:
            c = np.mean(np.stack(reg_vecs, axis=0), axis=0)
            cn = float(np.linalg.norm(c))
            if cn > 1e-9:
                centroid = c / cn
                reg_sims = [float(np.dot(u, centroid)) for u in reg_vecs]
                med_cos = float(np.median(reg_sims))

        for tid in side_tids:
            prev_lbl = resolved.get(tid)
            disagreed_cluster = (
                prev_lbl in ("A", "B")
                and prev_lbl != maj_team
                and len(side_tids) >= min_side_members
            )
            outlier_sim = False
            if centroid is not None and med_cos is not None and tid in side_unit:
                sim = float(np.dot(side_unit[tid], centroid))
                if sim < med_cos - min_libero_margin and sim < max_libero_self_cos:
                    outlier_sim = True

            is_lib = bool(disagreed_cluster or outlier_sim)
            libero_flags[tid] = is_lib
            # Anclar al equipo real del lado para mantener consistencia en player_registry
            if len(side_tids) >= min_side_members or prev_lbl not in ("A", "B"):
                resolved[tid] = maj_team

    return resolved, libero_flags
