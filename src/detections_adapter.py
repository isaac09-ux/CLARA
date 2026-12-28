"""
detections_adapter.py — bridge CLARA detections to supervision's sv.Detections.
Adopt the FORMAT and utilities (zones, smoothing, annotators). Do NOT rip out
the already-tuned ByteTrack; keep it and feed/consume sv.Detections around it.

API verificada contra la doc oficial de supervision >=0.29 (jun 2026). NOTAS para
cuando se cableen las utilidades (evitan TypeError con ejemplos viejos):
  - sv.PolygonZone YA NO acepta `frame_resolution_wh` (removido). Constrúyelo así:
      sv.PolygonZone(polygon=np.array(pts, np.int64),
                     triggering_anchors=(sv.Position.BOTTOM_CENTER,))
    Para zonas FIVB, detections_to_court() (abajo) es preferible: proyecta el pie a
    METROS (independiente del warp) en vez de zonas sobre píxeles.
  - sv.BoxAnnotator YA NO dibuja texto (>=0.22). Para etiquetas usa LabelAnnotator
    (labels=[...]) por separado; no pases labels= a BoxAnnotator.
  - VideoSink:  with sv.VideoSink(out, sv.VideoInfo.from_video_path(src)) as s:
                    s.write_frame(frame_bgr)
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
import supervision as sv


_NVENC_PROBE_CACHE: dict[str, bool] = {}
_LIBX264_PROBE_CACHE: dict[str, bool] = {}
# Límites hardware de H.264 NVENC (generaciones modernas soportan 146..4096 × 50..4096;
# yuv420p requiere dimensiones pares).
_NVENC_MIN_W, _NVENC_MAX_W = 146, 4096
_NVENC_MIN_H, _NVENC_MAX_H = 50, 4096


def _probe_nvenc_available(
    ffmpeg_bin: str | None = None,
    gpu_index: int | None = None,
) -> tuple[bool, str | None]:
    """Verifica con un micro-encode real (1 cuadro 256x256 rawvideo -> null) que
    `ffmpeg` está disponible y que `h264_nvenc` (libnvidia-encode) inicializa en el host.
    Cachea el resultado por ruta de binario (y GPU opcional) para no repetir el probe."""
    bin_path = ffmpeg_bin or shutil.which("ffmpeg")
    if not bin_path:
        return False, None
    eff_gpu = None if gpu_index is None else int(gpu_index)
    cache_key = bin_path if eff_gpu is None else f"{bin_path}#gpu{eff_gpu}"
    cached = _NVENC_PROBE_CACHE.get(cache_key)
    if cached is not None:
        return cached, (bin_path if cached else None)

    gpu_args = ["-gpu", str(eff_gpu)] if eff_gpu is not None else []
    cmd = [
        bin_path, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "256x256", "-r", "30", "-i", "-",
        "-frames:v", "1",
        "-c:v", "h264_nvenc", *gpu_args, "-preset", "p2", "-cq", "23", "-pix_fmt", "yuv420p",
        "-f", "null", "-",
    ]
    try:
        res = subprocess.run(
            cmd,
            input=bytes(256 * 256 * 3),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        ok = (res.returncode == 0)
    except Exception:
        ok = False
    _NVENC_PROBE_CACHE[cache_key] = ok
    return ok, (bin_path if ok else None)


def _nvenc_supports_resolution(width: int, height: int) -> bool:
    """True si las dimensiones son pares y caen dentro del rango H.264 NVENC."""
    return (
        _NVENC_MIN_W <= width <= _NVENC_MAX_W
        and _NVENC_MIN_H <= height <= _NVENC_MAX_H
        and (width % 2 == 0)
        and (height % 2 == 0)
    )


def _probe_libx264_available(ffmpeg_bin: str | None = None) -> tuple[bool, str | None]:
    """Verifica con un micro-encode de 1 cuadro que `ffmpeg` soporta `libx264`."""
    bin_path = ffmpeg_bin or shutil.which("ffmpeg")
    if not bin_path:
        return False, None
    cached = _LIBX264_PROBE_CACHE.get(bin_path)
    if cached is not None:
        return cached, (bin_path if cached else None)

    cmd = [
        bin_path, "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "64x64", "-r", "30", "-i", "-",
        "-frames:v", "1",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-f", "null", "-",
    ]
    try:
        res = subprocess.run(
            cmd,
            input=bytes(64 * 64 * 3),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=10,
        )
        ok = (res.returncode == 0)
    except Exception:
        ok = False
    _LIBX264_PROBE_CACHE[bin_path] = ok
    return ok, (bin_path if ok else None)


class _NvencVideoWriter:
    """Escritor de video por pipe a `ffmpeg` usando `h264_nvenc` (raw `bgr24`)."""

    def __init__(self, out_path: str | Path, width: int, height: int,
                 fps: float, ffmpeg_bin: str, *, gpu_index: int | None = None):
        self.out_path = str(out_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps) if (fps and fps > 0) else 30.0
        self.ffmpeg_bin = ffmpeg_bin
        self.gpu_index = None if gpu_index is None else int(gpu_index)
        self._proc: subprocess.Popen | None = None
        self._stderr_file = None

    def _build_cmd(self) -> list[str]:
        gpu_args = ["-gpu", str(self.gpu_index)] if self.gpu_index is not None else []
        return [
            self.ffmpeg_bin, "-y", "-hide_banner", "-nostats", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", f"{self.fps:.6f}",
            "-i", "-",
            "-an",
            "-c:v", "h264_nvenc",
            *gpu_args,
            "-preset", "p2",
            "-cq", "23",
            "-pix_fmt", "yuv420p",
            self.out_path,
        ]

    def __enter__(self):
        Path(self.out_path).parent.mkdir(parents=True, exist_ok=True)
        cmd = self._build_cmd()
        stderr_file = tempfile.TemporaryFile(mode="w+b")
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
            )
        except Exception:
            stderr_file.close()
            raise
        self._stderr_file = stderr_file
        return self

    def write_frame(self, frame: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("h264_nvenc pipe no inicializado")
        buf = np.ascontiguousarray(frame, dtype=np.uint8)
        self._proc.stdin.write(memoryview(buf).cast("B"))

    def __exit__(self, exc_type, exc_val, exc_tb):
        proc = self._proc
        stderr_file = self._stderr_file
        self._proc = None
        self._stderr_file = None
        if proc is None:
            if stderr_file is not None:
                try:
                    stderr_file.close()
                except Exception:
                    pass
            return False

        stderr_txt = ""
        timed_out = False
        try:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                proc.stdin = None

            if exc_type is not None:
                try:
                    proc.kill()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=5)
                except Exception:
                    pass
            else:
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    proc.kill()
                    proc.wait()
        finally:
            if stderr_file is not None:
                try:
                    stderr_file.flush()
                    stderr_file.seek(0)
                    err_bytes = stderr_file.read(65536)
                    if err_bytes:
                        stderr_txt = err_bytes.decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
                finally:
                    try:
                        stderr_file.close()
                    except Exception:
                        pass
            if not stderr_txt and getattr(proc, "stderr", None) is not None:
                try:
                    err_bytes = proc.stderr.read()
                    if err_bytes:
                        stderr_txt = err_bytes.decode("utf-8", errors="replace").strip()
                except Exception:
                    pass
                finally:
                    try:
                        proc.stderr.close()
                    except Exception:
                        pass

        if exc_type is None:
            if timed_out:
                raise RuntimeError(
                    "ffmpeg h264_nvenc excedió el timeout al cerrar"
                    + (f": {stderr_txt}" if stderr_txt else "")
                )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ffmpeg h264_nvenc salió con código {proc.returncode}"
                    + (f": {stderr_txt}" if stderr_txt else "")
                )
        return False


class _Libx264VideoWriter(_NvencVideoWriter):
    """Escritor de video multi-hilo por pipe a `ffmpeg` usando `libx264 -preset veryfast` (TPU/CPU)."""

    def _build_cmd(self) -> list[str]:
        vf_args: list[str] = []
        if (self.width % 2 != 0) or (self.height % 2 != 0):
            vf_args = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]
        return [
            self.ffmpeg_bin, "-y", "-hide_banner", "-nostats", "-loglevel", "error",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", f"{self.fps:.6f}",
            "-i", "-",
            "-an",
            *vf_args,
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "23",
            "-threads", "0",
            "-pix_fmt", "yuv420p",
            self.out_path,
        ]


def players_to_sv(boxes_xyxy, confidences=None, class_ids=None):
    """YOLO26m player boxes -> sv.Detections."""
    xyxy = np.asarray(boxes_xyxy, float).reshape(-1, 4)
    n = len(xyxy)
    conf = np.asarray(confidences, float) if confidences is not None else np.ones(n)
    cls = np.asarray(class_ids, int) if class_ids is not None else np.zeros(n, int)
    return sv.Detections(xyxy=xyxy, confidence=conf, class_id=cls)


def ball_to_sv(center_xy, radius_px=6.0, confidence=1.0):
    """VballNet ball point -> tiny sv.Detections box (composes with zones/annotators)."""
    if center_xy is None or not np.all(np.isfinite(center_xy)):
        return sv.Detections.empty()
    x, y = float(center_xy[0]), float(center_xy[1])
    r = float(radius_px)
    return sv.Detections(xyxy=np.array([[x - r, y - r, x + r, y + r]], float),
                         confidence=np.array([float(confidence)]),
                         class_id=np.array([1]))


def player_label(tid, dorsals=None, estimated=False):
    # ASCII for OpenCV's built-in fonts. Never write a tracker ID as a jersey.
    if estimated:
        return f"~T{tid}"
    if dorsals is None:
        return f"T{tid}"
    number = dorsals.get(tid)
    return f"#{number} | T{tid}" if number is not None else f"#? | T{tid}"


def draw_ball(cv2, frame, point):
    """Red square = observed. Amber ring = estimated. Gray = pause."""
    xy = (round(point["img_x"]), round(point["img_y"]))
    pause = point.get("play_state") == "pause"
    if point.get("is_interpolated"):
        cv2.circle(frame, xy, 10, (0, 190, 255), 2)
    elif pause:
        cv2.circle(frame, xy, 10, (190, 190, 190), 2)
        cv2.putText(frame, "PAUSA", (xy[0]+12, xy[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, .45, (210, 210, 210), 1, cv2.LINE_AA)
    else:
        x, y = xy
        cv2.rectangle(frame, (x-8, y-8), (x+8, y+8), (0, 0, 255), 2)


def annotate_video(video_path, tracks_by_id, ball_track, out_path, *,
                   dorsals=None, previews=None, video_encoder=None, nvenc_gpu=None):
    """Escribe un video anotado con supervision a partir de las detecciones que
    CLARA YA calculó (jugadoras con tracker_id + balón). CONECTA supervision al
    pipeline: usa sv.Detections + BoxAnnotator/LabelAnnotator + VideoSink (API
    verificada contra la doc de supervision >=0.29). Pura visualización — NO toca
    el scouting_data.json. Devuelve la ruta o None si supervision/IO fallan.

    tracks_by_id: {tid: [samples con 'frame' y 'bbox']}
    ball_track:   [{'frame','img_x','img_y'}, ...]
    nvenc_gpu:    índice opcional de GPU CUDA para `h264_nvenc -gpu <N>` (p.ej. 1 en g2-standard-24).
    """
    try:
        import cv2
        import supervision as sv
        from collections import defaultdict
    except Exception as e:
        print(f"⚠ anotación supervision omitida (import: {e})")
        return None
    try:
        from tracking_continuity import visual_gaps
        info = sv.VideoInfo.from_video_path(str(video_path))
        width, height = int(info.width), int(info.height)
        fps = float(info.fps) if getattr(info, "fps", None) else 30.0
        players = defaultdict(list)
        for tid, samples in (tracks_by_id or {}).items():
            for s in samples:
                bb = s.get("bbox")
                if bb and s.get("frame") is not None:
                    players[int(s["frame"])].append((bb, int(tid), False))
            for f, bb in visual_gaps(samples, fps):
                players[f].append((bb, int(tid), True))
        ball = {int(b["frame"]): b for b in (ball_track or [])
                if b.get("img_x") is not None and b.get("img_y") is not None
                and np.isfinite([b["img_x"], b["img_y"]]).all()}

        def _render_into_sink(sink_obj) -> int:
            # Paleta oficial de supervision convertida a BGR y caché de etiquetas para
            # dibujar directo con OpenCV sin instanciar sv.Detections/Annotators por frame.
            palette_bgr = [
                (int(c.b), int(c.g), int(c.r))
                for c in sv.ColorPalette.DEFAULT.colors
            ] or [(0, 200, 255)]
            n_colors = len(palette_bgr)
            font = cv2.FONT_HERSHEY_SIMPLEX
            label_cache: dict[tuple[int, bool], tuple[str, int, int, int]] = {}

            cap = cv2.VideoCapture(str(video_path))
            from concurrent.futures import ThreadPoolExecutor
            import queue
            import threading
            use_async = isinstance(sink_obj, _NvencVideoWriter)
            writer = ThreadPoolExecutor(max_workers=1) if use_async else None
            pending = None
            count = 0
            # Prefetch de decodificación acotado (4 cuadros) para solapar decode + dibujo + NVENC
            # sin alterar un solo píxel ni el orden de los cuadros.
            frame_q = queue.Queue(maxsize=4) if use_async else None
            stop_ev = threading.Event() if use_async else None
            read_err: list[BaseException] = []
            reader_t = None

            if use_async:
                def _decode_loop():
                    try:
                        while not stop_ev.is_set():
                            ok, frm = cap.read()
                            if not ok:
                                break
                            while not stop_ev.is_set():
                                try:
                                    frame_q.put(frm, timeout=0.2)
                                    break
                                except queue.Full:
                                    continue
                    except BaseException as exc:
                        read_err.append(exc)
                    finally:
                        while True:
                            try:
                                frame_q.put(None, timeout=0.2)
                                break
                            except queue.Full:
                                if stop_ev.is_set():
                                    try:
                                        frame_q.get_nowait()
                                    except queue.Empty:
                                        pass

                reader_t = threading.Thread(target=_decode_loop, daemon=True)
                reader_t.start()

            try:
                idx = 0
                while True:
                    if use_async:
                        frame = frame_q.get()
                        if frame is None:
                            if read_err:
                                raise read_err[0]
                            break
                    else:
                        ok, frame = cap.read()
                        if not ok:
                            break
                    if previews is not None and idx in previews.at:
                        previews.capture(idx, frame, cv2)
                    items = players.get(idx)
                    if items:
                        fh, fw = frame.shape[:2]
                        for bb, tid, est in items:
                            x1 = max(0, min(fw - 1, int(round(bb[0]))))
                            y1 = max(0, min(fh - 1, int(round(bb[1]))))
                            x2 = max(0, min(fw - 1, int(round(bb[2]))))
                            y2 = max(0, min(fh - 1, int(round(bb[3]))))
                            color = palette_bgr[tid % n_colors]
                            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                            lkey = (tid, est)
                            cached = label_cache.get(lkey)
                            if cached is None:
                                txt = player_label(tid, dorsals, est)
                                (tw, th), base = cv2.getTextSize(txt, font, 0.45, 1)
                                cached = (txt, tw, th, base)
                                label_cache[lkey] = cached
                            txt, tw, th, base = cached
                            ly2 = max(th + 6, y1)
                            ly1 = max(0, ly2 - th - 6)
                            lx2 = min(fw - 1, x1 + tw + 8)
                            cv2.rectangle(frame, (x1, ly1), (lx2, ly2), color, -1)
                            cv2.putText(
                                frame, txt, (x1 + 4, ly2 - 3),
                                font, 0.45, (0, 0, 0), 1, cv2.LINE_AA,
                            )
                    if idx in ball:
                        draw_ball(cv2, frame, ball[idx])
                    if writer is None:
                        sink_obj.write_frame(frame)
                    else:
                        # VideoCapture.read returns a fresh array per frame. Bound
                        # the pipe to one previous frame and propagate write errors.
                        if pending is not None:
                            pending.result()
                        pending = writer.submit(sink_obj.write_frame, frame)
                    idx += 1
                    count += 1
                if pending is not None:
                    pending.result()
            finally:
                if stop_ev is not None:
                    stop_ev.set()
                if reader_t is not None:
                    # Drain queue so reader exits promptly on exception
                    while not frame_q.empty():
                        try:
                            frame_q.get_nowait()
                        except queue.Empty:
                            break
                    reader_t.join(timeout=5.0)
                if writer is not None:
                    writer.shutdown(wait=True)
                cap.release()
            return count

        want_libx264 = (str(video_encoder or "").strip().lower() == "libx264")
        if want_libx264:
            x264_ok, ffmpeg_bin = _probe_libx264_available()
            if x264_ok and ffmpeg_bin is not None:
                try:
                    with _Libx264VideoWriter(out_path, width, height, fps, ffmpeg_bin) as sink:
                        n = _render_into_sink(sink)
                    print(f"[supervision] video anotado (libx264): {out_path} ({n} frames)")
                    return str(out_path)
                except Exception as x264_err:
                    print(f"⚠ anotación libx264 falló ({x264_err}); cayendo a sv.VideoSink")
                    try:
                        if os.path.exists(out_path):
                            os.remove(out_path)
                    except OSError:
                        pass
        else:
            eff_nvenc_gpu = None if nvenc_gpu is None else int(nvenc_gpu)
            if _nvenc_supports_resolution(width, height):
                if eff_nvenc_gpu is not None:
                    nvenc_ok, ffmpeg_bin = _probe_nvenc_available(gpu_index=eff_nvenc_gpu)
                else:
                    nvenc_ok, ffmpeg_bin = _probe_nvenc_available()
            else:
                nvenc_ok, ffmpeg_bin = (False, None)
            if nvenc_ok and ffmpeg_bin is not None:
                try:
                    with _NvencVideoWriter(
                        out_path, width, height, fps, ffmpeg_bin, gpu_index=eff_nvenc_gpu
                    ) as sink:
                        n = _render_into_sink(sink)
                    gpu_tag = f", gpu={eff_nvenc_gpu}" if eff_nvenc_gpu is not None else ""
                    print(f"[supervision] video anotado (h264_nvenc{gpu_tag}): {out_path} ({n} frames)")
                    return str(out_path)
                except Exception as nv_err:
                    print(f"⚠ anotación h264_nvenc falló ({nv_err}); cayendo a sv.VideoSink")
                    try:
                        if os.path.exists(out_path):
                            os.remove(out_path)
                    except OSError:
                        pass

        with sv.VideoSink(str(out_path), info) as sink:
            n = _render_into_sink(sink)
        print(f"[supervision] video anotado (sv.VideoSink): {out_path} ({n} frames)")
        return str(out_path)
    except Exception as e:
        print(f"⚠ anotación supervision falló ({e}); el análisis no se ve afectado")
        return None


def detections_to_court(det, H, ppm):
    """Foot-point (bottom-center of each box) -> métric court coords via homography.

    H mapea PÍXELES de imagen -> topdown px (metros·ppm), la MISMA convención de
    clara.py/court_constants. Devuelve (N,2) en METROS. Recomendado para asignar
    zonas FIVB en espacio métrico (robusto e independiente del warp), como dice
    el prompt de Fase 1.
    """
    import cv2
    if det is None or len(det) == 0:
        return np.empty((0, 2), float)
    xyxy = np.asarray(det.xyxy, float)
    feet = np.stack([(xyxy[:, 0] + xyxy[:, 2]) / 2.0, xyxy[:, 3]], axis=1)
    pts = feet.reshape(-1, 1, 2).astype(np.float32)
    topdown = cv2.perspectiveTransform(pts, np.asarray(H, np.float64)).reshape(-1, 2)
    return topdown / float(ppm)


if __name__ == "__main__":
    # Self-test: round-trip players/ball a sv.Detections + proyección métrica.
    boxes = [[100, 100, 140, 200], [300, 120, 350, 240]]
    det = players_to_sv(boxes, confidences=[0.9, 0.8])
    assert len(det) == 2 and det.confidence.shape == (2,), "players_to_sv mal"
    assert det.class_id.tolist() == [0, 0], "class_id jugador != 0"

    ball = ball_to_sv((640.0, 360.0), radius_px=6.0, confidence=0.7)
    assert len(ball) == 1 and ball.class_id.tolist() == [1], "ball_to_sv mal"
    empty = ball_to_sv(None)
    assert len(empty) == 0, "ball None debe dar Detections vacío"
    empty2 = ball_to_sv((np.nan, 360.0))
    assert len(empty2) == 0, "ball NaN debe dar Detections vacío"

    # Proyección métrica: H identidad escalada por ppm -> pie en (120,200)px / 40
    ppm = 40.0
    H = np.eye(3, dtype=np.float64)
    court = detections_to_court(det, H, ppm)
    assert court.shape == (2, 2), "detections_to_court forma mal"
    # box0 pie = (120, 200) px -> (3.0, 5.0) m con H=I/ppm
    assert abs(court[0, 0] - 3.0) < 1e-6 and abs(court[0, 1] - 5.0) < 1e-6, court[0]
    print("OK")
