"""Journal de inferencia para el perfil L4. Un objeto completo confirma un bloque.

Solo se persisten datos numéricos, predicciones y respuestas OCR. Al volver
a leer el MP4 se reconstruyen las muestras, los cruces, los recortes de
apariencia y los recortes nativos con el código normal de CLARA. El tracker
se restaura antes del primer update nuevo, tanto en el predictor Ultralytics
estándar como en `CudaBatchedYoloPoseAdapter` (TRT rect/batch + VballNet TRT
batch + ViT/C-RADIOv4).
"""
import base64
from concurrent.futures import Future, ThreadPoolExecutor
import copy
import hashlib
import json
import re
import sys
import time
import zlib

import numpy as np


class CheckpointError(RuntimeError):
    """Fallar explícitamente antes de mezclar ejecuciones o perder evidencia."""


def image_identity(env):
    commit = env.get("CLARA_GIT_SHA", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or commit != env.get("CLARA_CHECKPOINT_REVISION"):
        raise CheckpointError("El commit de la imagen no corresponde al lanzamiento en GCS")
    image_id = env.get("CLARA_CHECKPOINT_IMAGE_ID", "")
    if not re.fullmatch(r"sha256:[a-f0-9]{64}", image_id):
        raise CheckpointError("Falta el ID de la imagen Docker de seguimiento")
    return {"commit": commit, "image": image_id}


def _encode(value):
    if isinstance(value, (np.ndarray, np.generic)) and value.dtype.kind in "fiu":
        return {"_array": base64.b64encode(value.tobytes()).decode("ascii"),
                "shape": value.shape, "dtype": value.dtype.str}
    if isinstance(value, np.bool_):
        return bool(value)
    raise TypeError(type(value).__name__)


def _decode(obj):
    if "_array" not in obj:
        return obj
    if obj["dtype"] not in ("<f2", "<f4", "<f8", "<i4", "<i8", "|u1"):
        raise CheckpointError("Tipo numérico desconocido")
    data = base64.b64decode(obj["_array"], validate=True)
    x = np.frombuffer(data, dtype=obj["dtype"]).reshape(obj["shape"]).copy()
    return x if x.ndim else x[()]


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      allow_nan=False, default=_encode).encode()


def _pack(value):
    payload = zlib.compress(_json(value), level=1)
    return hashlib.sha256(payload).digest() + payload


def _unpack(data):
    if hashlib.sha256(data[32:]).digest() != data[:32]:
        raise CheckpointError("Checkpoint incompleto o dañado")
    return json.loads(zlib.decompress(data[32:]), object_hook=_decode)


class Bucket:
    """Objetos inmutables. Una respuesta HTTP perdida no duplica la escritura."""

    def __init__(self, uri):
        from google.cloud import storage
        if not uri.startswith("gs://"):
            raise ValueError("Se requiere gs://bucket/prefijo")
        bucket, _, prefix = uri[5:].strip("/").partition("/")
        if not bucket or not prefix:
            raise ValueError("Falta el prefijo de checkpoints")
        self.bucket = storage.Client().bucket(bucket)
        self.root = prefix + "/"

    def keys(self, prefix):
        return {obj.name[len(self.root):]
                for obj in self.bucket.list_blobs(prefix=self.root + prefix)}

    def read(self, name):
        return self.bucket.blob(self.root + name).download_as_bytes()

    def create(self, name, data):
        from google.api_core.exceptions import PreconditionFailed
        try:
            self.bucket.blob(self.root + name).upload_from_string(
                data, content_type="application/octet-stream", if_generation_match=0)
        except PreconditionFailed:
            if self.read(name) != data:
                raise CheckpointError(f"Checkpoint incompatible o escritor concurrente: {name}")


# Sin serializar modelos, métodos ni objetos ejecutables. Solo se conservan
# pistas vivas y perdidas. Los IDs retirados nunca se vuelven a emitir.
_FIELDS = set("""
    track_id is_activated state score start_frame frame_id _tlwh mean covariance
    tracklet_len cls idx angle last_observation observations velocity delta_t
    _saved_mean _saved_covariance curr_feat smooth_feat alpha_fixed_emb det_thresh
""".split())


def snapshot(tracker, stop, verified):
    if tracker.frame_id != stop or getattr(getattr(tracker, "gmc", None), "method", None) is not None:
        raise CheckpointError("Tracker fuera de secuencia o cámara móvil no admitida")

    def state(t):
        values = vars(t).copy()
        values.pop("kalman_filter", None)
        values.pop("next_id", None)
        if values.keys() - _FIELDS:
            raise CheckpointError(f"Estado de tracker desconocido: {values.keys() - _FIELDS}")
        return copy.deepcopy(values)

    if hasattr(tracker, "_ids"):
        next_id = int(next(copy.copy(tracker._ids)))
    else:
        from ultralytics.trackers.basetrack import BaseTrack
        next_id = int(BaseTrack._count) + 1

    return dict(frame=stop, tracker=tracker.args.tracker_type, verified=verified,
                next_id=next_id,
                live=[state(t) for t in tracker.tracked_stracks],
                lost=[state(t) for t in tracker.lost_stracks])


def restore(tracker, state):
    from ultralytics.trackers.basetrack import BaseTrack
    from ultralytics.trackers.byte_tracker import STrack
    from ultralytics.trackers.deep_oc_sort import DeepOCSortTrack
    if tracker.frame_id != 0 or tracker.args.tracker_type != state["tracker"]:
        raise CheckpointError("No se puede restaurar sobre otro tracker")
    cls = {"bytetrack": STrack, "deepocsort": DeepOCSortTrack}[state["tracker"]]
    uses_iter_ids = hasattr(tracker, "_ids")
    if uses_iter_ids:
        tracker._ids = iter(range(state["next_id"], sys.maxsize))
    else:
        BaseTrack._count = int(state["next_id"]) - 1
    tracker.frame_id = state["frame"]
    used = set()

    def recover(values):
        tid = values["track_id"]
        if values.keys() - _FIELDS or tid in used or not 0 < tid < state["next_id"]:
            raise CheckpointError("ID inválido en checkpoint")
        used.add(tid)
        item = cls.__new__(cls)
        vars(item).update(values)
        if "observations" in values:
            item.observations = {int(i): obs for i, obs in item.observations.items()}
        item.kalman_filter = tracker.kalman_filter
        if uses_iter_ids:
            item.next_id = tracker._ids.__next__
        return item

    tracker.tracked_stracks = [recover(t) for t in state["live"]]
    tracker.lost_stracks = [recover(t) for t in state["lost"]]


def _install(model, state):
    if hasattr(model, "restore_tracker_state"):
        model.restore_tracker_state(state, restore)
        return
    # on_predict_start crea el tracker. Restaurar justo antes del callback
    # de asociación sin consumir una imagen ficticia ni repetir el cuadro N.
    callbacks = model.callbacks["on_predict_postprocess_end"]

    def before_association(predictor):
        if pending:
            restore(predictor.trackers[0], pending.pop())

    pending = [state]
    callbacks.insert(0, before_association)


def _tensor(data):
    return None if data is None else data.data.detach().cpu().numpy().copy()


def _result(image, boxes, keypoints):
    import torch
    from ultralytics.engine.results import Results
    return Results(image, "checkpoint.jpg", {0: "person"},
                   boxes=torch.from_numpy(boxes) if boxes is not None else None,
                   keypoints=torch.from_numpy(keypoints) if keypoints is not None else None)


class Journal:
    def __init__(self, store, contract, frames, block=300):
        if frames < 1 or not 1 <= block <= 1800:
            raise CheckpointError("Tamaño de bloque o duración inválida")
        self.store = store
        self.frames, self.block = frames, block
        header = _json(dict(version=1, frames=frames, block=block, contract=contract))
        self.signature = hashlib.sha256(header).hexdigest()
        store.create("contract.json", header)
        keys = sorted(store.keys("blocks/"))
        if keys != [self._name(i * block) for i in range(len(keys))] or (len(keys) - 1) * block >= frames:
            raise CheckpointError("Faltan bloques intermedios o hay bloques de otra corrida")
        self.resume_at = min(frames, len(keys) * block)
        self.ocr_keys = store.keys("ocr/") if self.resume_at == frames else set()
        self.rows = []
        self.next_frame = self.resume_at
        self.writer = ThreadPoolExecutor(1, thread_name_prefix="spot-gcs")
        self.pending = None
        self.replay_s = 0.0
        self.previous_s = 0.0
        self.prior_timing = {}
        print(f"[checkpoint] {self.resume_at}/{frames} cuadros durables · bloque={block}", flush=True)

    @staticmethod
    def _name(start):
        return f"blocks/{start:012d}.bin"

    def _upload(self, entry):
        self.store.create(self._name(entry["start"]), _pack(entry))
        print(f"[checkpoint] GCS confirmado {entry['stop']}/{self.frames}", flush=True)

    def make_snapshot_hook(self, check=None):
        """Callback sin carreras para el hilo `assoc` en modo batched (`CudaBatchedYoloPoseAdapter`).

        Captura el estado exacto del tracker justo al terminar cada frontera de bloque
        (cuando `tracker.frame_id == frame_1based`), antes de que se procese el cuadro
        siguiente del mismo lote o del siguiente lote en vuelo.
        """
        def _hook(tracker, frame_1based):
            if frame_1based % self.block != 0 and frame_1based != self.frames:
                return None
            verified = bool(check and check.verified)
            if not verified and check is not None and getattr(tracker, "tracked_stracks", None):
                feats = [getattr(t, "curr_feat", None) for t in tracker.tracked_stracks]
                verified = any(
                    f is not None and np.isfinite(f).all() and float(np.linalg.norm(f)) > 0
                    for f in feats
                )
            return snapshot(tracker, frame_1based, verified)

        return _hook

    def record(self, index, result, balls, tracker, check, timing, *,
               precomputed_state=None, batched=False):
        if index != self.next_frame or index >= self.frames:
            raise CheckpointError("Desfase entre video, tracker y checkpoint")
        if not batched and tracker.frame_id != index + 1:
            raise CheckpointError("Desfase entre video, tracker y checkpoint")
        self.rows.append((index, _tensor(result.boxes), _tensor(result.keypoints), balls))
        self.next_frame += 1
        if self.next_frame % self.block and self.next_frame != self.frames:
            if precomputed_state is not None:
                raise CheckpointError("Estado de checkpoint inesperado fuera de frontera de bloque")
            return
        if self.pending is not None:
            self.pending.result()  # máximo un bloque en vuelo
        stop = self.next_frame
        if batched or precomputed_state is not None:
            if precomputed_state is None or precomputed_state.get("frame") != stop:
                raise CheckpointError("Estado precalculado de checkpoint ausente o fuera de secuencia")
            state = precomputed_state
        else:
            state = snapshot(tracker, stop, bool(check and check.verified))
        entry = dict(signature=self.signature, start=stop - len(self.rows), stop=stop,
                     rows=self.rows, timing=timing, state=state)
        self.pending = self.writer.submit(self._upload, entry)
        self.rows = []

    def close(self):
        self.writer.shutdown(wait=True)
        if self.pending is not None:
            self.pending.result()

    def replay(self, reader, model, ball, check):
        if not self.resume_at:
            return
        start = time.perf_counter()
        for first in range(0, self.resume_at, self.block):
            entry = _unpack(self.store.read(self._name(first)))
            stop = min(first + self.block, self.frames)
            state = entry["state"]
            if (entry["signature"] != self.signature or entry["start"] != first
                    or entry["stop"] != stop or len(entry["rows"]) != stop - first
                    or state["frame"] != stop):
                raise CheckpointError("Bloque incompatible o no consecutivo")
            self.prior_timing = entry["timing"]
            self.previous_s = self.prior_timing["elapsed"]
            for n, (index, boxes, keypoints, dets) in enumerate(entry["rows"], first):
                image = reader.get()
                if image is None or n != index:
                    raise CheckpointError(f"Video truncado o bloque desordenado en {n}")
                # Solo materializar píxeles BGR→gris+resize para los últimos 9 cuadros del anillo
                ball.replay_step1(
                    image, index, dets,
                    materialize_pixels=(index >= self.resume_at - 9),
                )
                result = _result(image, boxes, keypoints)
                future = Future()
                future.set_result((dets, 0.0))
                yield index, image, result, future, 0.0, 0.0, False
        if check is not None:
            check.frames = self.resume_at
            check.verified = state["verified"]
        if self.resume_at < self.frames:
            _install(model, state)
        self.replay_s = time.perf_counter() - start
        print(f"[checkpoint] {self.resume_at} cuadros recuperados en {self.replay_s:.2f}s", flush=True)

    def ocr_key(self, tid, model, crops, stage, budget):
        inputs = [(c.idx, c.frame, c.variant, hashlib.sha256(c.png_bytes).hexdigest()) for c in crops]
        key = hashlib.sha256(_json([self.signature, tid, model, stage, budget, inputs])).hexdigest()
        return f"ocr/{key}.bin"

    def cached(self, key):
        if key not in self.ocr_keys:
            return None
        try:
            data = _unpack(self.store.read(key))
            if data["key"] != key:
                raise CheckpointError("Respuesta OCR ajena")
            return data["response"]
        except Exception as exc:
            raise CheckpointError(f"Error leyendo {key}") from exc

    def save_response(self, key, response):
        try:
            self.store.create(key, _pack(dict(key=key, response=response)))
            self.ocr_keys.add(key)
        except Exception as exc:
            raise CheckpointError(f"Error guardando {key}") from exc
