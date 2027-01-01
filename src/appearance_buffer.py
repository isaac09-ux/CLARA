"""Deferred, memory-bounded appearance crop buffer for CLARA.

Captures temporally spaced person crops during the inference loop with zero GPU
contention (YOLO TRT + VballNet TRT keep exclusive GPU access), pre-resizes them
on a background CPU thread with bounded RAM + automatic single-file SSD spill,
and runs the appearance embedder in large contiguous batches right after
`crossings.partition()` so every surviving fragment gets full visual coverage.
"""
from collections import defaultdict
import os
from pathlib import Path
import queue
import shutil
import tempfile
import threading
import time
import weakref

import numpy as np

DEFAULT_MAX_RAM_BYTES = 256 * 1024 * 1024  # ~2,425 pre-resized 256x144 RGB crops
DEFAULT_QUEUE_SIZE = 256
DEFAULT_INITIAL_BURST = 3
DEFAULT_SAMPLE_INTERVAL_S = 0.25


def _default_spill_root() -> str:
    env_dir = (os.environ.get("CLARA_TMP_DIR") or "").strip()
    if env_dir:
        return env_dir
    return tempfile.gettempdir()


def _select_evenly(items: list, limit: int) -> list:
    n = len(items)
    if limit <= 0 or n == 0:
        return []
    if n <= limit:
        return list(items)
    if limit == 1:
        return [items[0]]
    return [items[int(round(i * (n - 1) / (limit - 1)))] for i in range(limit)]


class AppearanceBuffer:
    """Collect appearance crops asynchronously during tracking and embed post-loop."""

    def __init__(
        self,
        *,
        fps: float = 60.0,
        sample_interval_s: float = DEFAULT_SAMPLE_INTERVAL_S,
        initial_burst: int = DEFAULT_INITIAL_BURST,
        pre_resize_fn=None,
        max_ram_bytes: int = DEFAULT_MAX_RAM_BYTES,
        spill_root: str | Path | None = None,
        queue_size: int = DEFAULT_QUEUE_SIZE,
        max_crops_per_track: int | None = None,
    ):
        fps_val = float(fps) if (fps and np.isfinite(fps) and fps > 0) else 60.0
        self.fps = fps_val
        self.sample_gap_frames = max(1, int(round(fps_val * max(0.0, float(sample_interval_s)))))
        self.initial_burst = max(1, int(initial_burst))
        self.max_crops_per_track = (
            max(self.initial_burst, int(max_crops_per_track))
            if max_crops_per_track is not None else None
        )
        self._pre_resize_fn = pre_resize_fn
        self.max_ram_bytes = max(0, int(max_ram_bytes))
        self._spill_root = str(spill_root) if spill_root is not None else None

        # Main-thread gating state (accessed only by observe() before flush).
        self._seen_count: dict[int, int] = defaultdict(int)
        self._last_frame: dict[int, int] = {}

        # Worker-owned storage (read by main thread only after worker drains).
        # Values are either an np.ndarray or (offset_bytes, shape_tuple) in _spill_path.
        self._stored: dict[tuple[int, int], np.ndarray | tuple[int, tuple[int, ...]]] = {}
        self._ram_bytes: int = 0
        self._spill_dir: Path | None = None
        self._spill_path: Path | None = None
        self._spill_fh = None
        self._spill_offset: int = 0
        self._finalizer: weakref.finalize | None = None
        self._worker_error: BaseException | None = None
        self.spilled_crops: int = 0
        self.captured_crops: int = 0

        self._q: queue.Queue = queue.Queue(maxsize=max(16, int(queue_size)))
        self._closed = False
        self._drained = False
        self._worker = threading.Thread(
            target=self._run_worker, name="clara-vit-prep", daemon=True
        )
        self._worker.start()

    def _ensure_spill_fh(self):
        if self._spill_fh is None:
            root = self._spill_root or _default_spill_root()
            Path(root).mkdir(parents=True, exist_ok=True)
            self._spill_dir = Path(tempfile.mkdtemp(prefix="clara_vit_spill_", dir=root))
            self._spill_path = self._spill_dir / "crops.bin"
            self._spill_fh = open(self._spill_path, "wb")
            self._finalizer = weakref.finalize(
                self, shutil.rmtree, str(self._spill_dir), True
            )
        return self._spill_fh

    def _store_array(self, key: tuple[int, int], arr: np.ndarray) -> None:
        arr = np.ascontiguousarray(arr)
        nbytes = int(arr.nbytes)
        if self._ram_bytes + nbytes <= self.max_ram_bytes:
            self._stored[key] = arr
            self._ram_bytes += nbytes
        else:
            fh = self._ensure_spill_fh()
            offset = self._spill_offset
            fh.write(arr.tobytes())
            self._spill_offset = offset + nbytes
            self._stored[key] = (offset, tuple(arr.shape))
            self.spilled_crops += 1

    def _run_worker(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                key, crop = item
                if self._worker_error is not None:
                    continue
                try:
                    if self._pre_resize_fn is not None:
                        prepared = self._pre_resize_fn(crop)
                        if prepared is None:
                            continue
                        self._store_array(key, prepared)
                    else:
                        self._store_array(key, crop)
                    self.captured_crops += 1
                except BaseException as exc:  # noqa: BLE001 — surface deterministically on flush
                    self._worker_error = exc
        finally:
            if self._spill_fh is not None:
                try:
                    self._spill_fh.close()
                except OSError:
                    pass
                self._spill_fh = None

    def _drain_worker(self) -> None:
        if self._drained:
            return
        self._drained = True
        if self._worker.is_alive():
            self._q.put(None)
            self._worker.join()

    def observe(
        self,
        tid: int,
        frame_idx: int,
        frame_img: np.ndarray,
        bbox: list[float] | tuple[float, float, float, float],
    ) -> bool:
        """Gate and enqueue a lightweight person crop copy without touching GPU."""
        if self._closed or self._drained:
            return False
        tid_int = int(tid)
        fidx = int(frame_idx)
        seen = self._seen_count[tid_int]
        last = self._last_frame.get(tid_int)
        eff_gap = self.sample_gap_frames
        if self.max_crops_per_track is not None and seen >= self.max_crops_per_track:
            # Adelgazamiento progresivo por tramo: conserva cobertura de inicio a fin
            # en partidos de 90-120 min reduciendo ~10x el derrame en disco NVMe.
            tier = min(6, seen // self.max_crops_per_track)
            eff_gap = self.sample_gap_frames * (1 << tier)
        if seen >= self.initial_burst and last is not None and (fidx - last) < eff_gap:
            return False

        h_img, w_img = frame_img.shape[:2]
        x1 = max(0, min(w_img, int(bbox[0])))
        y1 = max(0, min(h_img, int(bbox[1])))
        x2 = max(0, min(w_img, int(bbox[2])))
        y2 = max(0, min(h_img, int(bbox[3])))
        if (y2 - y1) < 8 or (x2 - x1) < 8:
            return False

        # A full-width slice can already be contiguous and still share the decoder buffer.
        crop = frame_img[y1:y2, x1:x2].copy()
        self._seen_count[tid_int] = seen + 1
        self._last_frame[tid_int] = fidx
        self._q.put(((tid_int, fidx), crop))
        return True

    def _load_entries(self, entries: list[np.ndarray | tuple[int, tuple[int, ...]]]) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        fh = None
        try:
            for item in entries:
                if isinstance(item, np.ndarray):
                    out.append(item)
                else:
                    offset, shape = item
                    if fh is None:
                        if self._spill_path is None or not self._spill_path.exists():
                            raise RuntimeError("Archivo temporal de recortes de apariencia no encontrado")
                        fh = open(self._spill_path, "rb")
                    fh.seek(offset)
                    nbytes = int(np.prod(shape))
                    raw = fh.read(nbytes)
                    if len(raw) != nbytes:
                        raise RuntimeError("Lectura incompleta del spill temporal de apariencia")
                    out.append(np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy())
        finally:
            if fh is not None:
                fh.close()
        return out

    def flush(
        self,
        embedder,
        raw_tracks: dict[int, list[dict]],
        *,
        origins: dict[int, int] | None = None,
        max_obs_per_track: int = 20,
        chunk_size: int = 64,
        strict: bool = False,
    ) -> tuple[int, float]:
        """Run batched appearance inference on retained post-crossing fragments.

        Assigns `sample["vit_emb"]` in-place for up to `max_obs_per_track`
        temporally spread samples per fragment in `raw_tracks`.
        Returns `(valid_crops_assigned, embedding_wall_seconds)`.
        """
        t0 = time.perf_counter()
        self._drain_worker()
        if self._worker_error is not None:
            err = self._worker_error
            if strict:
                raise RuntimeError(f"Error preparando recortes de apariencia: {err}") from err
            return 0, time.perf_counter() - t0

        # Collect selected (sample_dict, stored_entry) pairs per surviving fragment.
        work_samples: list[dict] = []
        work_entries: list[np.ndarray | tuple[int, tuple[int, ...]]] = []
        for frag in sorted(raw_tracks):
            samples = raw_tracks[frag]
            if not samples:
                continue
            raw_tid = int(origins.get(frag, frag)) if origins is not None else int(frag)
            available = []
            for s in samples:
                key = (raw_tid, int(s["frame"]))
                entry = self._stored.get(key)
                if entry is not None:
                    available.append((s, entry))
            for s, entry in _select_evenly(available, int(max_obs_per_track)):
                work_samples.append(s)
                work_entries.append(entry)

        if not work_samples:
            return 0, time.perf_counter() - t0

        use_prepared = self._pre_resize_fn is not None and hasattr(embedder, "embed_prepared")
        valid_crops = 0
        step = max(1, int(chunk_size))
        for start in range(0, len(work_samples), step):
            batch_samples = work_samples[start:start + step]
            batch_imgs = self._load_entries(work_entries[start:start + step])
            try:
                if use_prepared:
                    embs = embedder.embed_prepared(batch_imgs)
                else:
                    embs = embedder.embed_batch(batch_imgs)
                if len(embs) != len(batch_samples):
                    raise ValueError("Cantidad de vectores distinta a la de recortes")
                for sample, emb in zip(batch_samples, embs):
                    if np.any(emb):
                        sample["vit_emb"] = emb
                        valid_crops += 1
            except Exception as exc:
                if strict:
                    first_f = batch_samples[0].get("frame")
                    raise RuntimeError(f"C-RADIO falló en el lote desde cuadro {first_f}: {exc}") from exc
                print(f"⚠ ViT error en lote post-bucle ({exc})")

        return valid_crops, time.perf_counter() - t0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._drain_worker()
        self._stored.clear()
        self._seen_count.clear()
        self._last_frame.clear()
        self._ram_bytes = 0
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()
        elif self._spill_dir is not None and self._spill_dir.exists():
            shutil.rmtree(self._spill_dir, ignore_errors=True)
        self._spill_dir = None
        self._spill_path = None
        self._finalizer = None
