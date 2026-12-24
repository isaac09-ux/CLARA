"""Selección explícita del seguimiento de jugadoras y control del ReID en vivo."""

from pathlib import Path

import numpy as np
import yaml


def add_tracker_args(parser):
    parser.add_argument("--player-tracker", choices=("bytetrack", "deepocsort"),
                        default="bytetrack", help="Seguimiento de jugadoras. Deep OC-SORT requiere --pose yolo.")
    parser.add_argument("--reid-model", help="Pesos locales .pt de apariencia para Deep OC-SORT (yolo26x-cls.pt).")


def validate_tracker(name, pose_mode, reid_model):
    if name not in ("bytetrack", "deepocsort"):
        raise ValueError(f"Tracker de jugadoras desconocido: {name!r}")
    if name == "deepocsort" and pose_mode != "yolo":
        raise ValueError("--player-tracker deepocsort requiere --pose yolo")
    if name == "bytetrack" and reid_model is not None:
        raise ValueError("--reid-model requiere --player-tracker deepocsort")


def deepocsort_config(out, fps, reid_model=None):
    """Ultralytics ve todos los cuadros, incluso si el stride de analítica es mayor que uno."""
    cfg = yaml.safe_load(Path(__file__).with_name("deepocsort_clara.yaml").read_text(encoding="utf-8"))
    if cfg["tracker_type"] != "deepocsort" or cfg["with_reid"] is not True or cfg["use_byte"]:
        raise ValueError("El perfil Deep OC-SORT exige ReID activo y use_byte desactivado")
    model = Path(cfg["model"] if reid_model is None else reid_model).expanduser().resolve()
    if model.suffix != ".pt" or not model.is_file() or not model.stat().st_size:
        raise FileNotFoundError(f"Falta el modelo .pt de apariencia para Deep OC-SORT: {model}")
    cfg.update(model=str(model), track_buffer=max(1, round(0.50 * fps)), delta_t=max(1, round(0.05 * fps)))
    config = Path(out) / "deepocsort_runtime.yaml"
    config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return str(config), cfg


class DeepOCSortCheck:
    """Verificar el tracker real tras track(), incluyendo los cuadros sin jugadoras."""

    def __init__(self, cfg):
        try:
            from ultralytics.trackers.deep_oc_sort import DeepOCSORT
            from ultralytics.trackers.track import TRACKER_MAP
        except ImportError as exc:
            raise RuntimeError("Deep OC-SORT no disponible. Usa la imagen de seguimiento con ultralytics 8.4.254.") from exc
        if TRACKER_MAP.get("deepocsort") is not DeepOCSORT:
            raise RuntimeError("Ultralytics no tiene registrado Deep OC-SORT")
        self.expected = DeepOCSORT
        self.cfg = cfg
        self.frames = 0
        self.verified = False

    def observe(self, predictor, count):
        trackers = getattr(predictor, "trackers", ())
        if len(trackers) != 1 or not isinstance(trackers[0], self.expected):
            raise RuntimeError("Se solicitó Deep OC-SORT y el tracker activo no coincide")
        tracker = trackers[0]
        self.frames += count
        if tracker.frame_id != self.frames:
            raise RuntimeError("Deep OC-SORT perdió la continuidad de cuadros")
        if tracker.encoder is None or tracker.args.model != self.cfg["model"]:
            raise RuntimeError("Deep OC-SORT sin el modelo ReID solicitado")
        if self.verified or not tracker.tracked_stracks:
            return
        features = [t.curr_feat for t in tracker.tracked_stracks]
        if not any(f is not None and np.isfinite(f).all() and np.linalg.norm(f) > 0 for f in features):
            raise RuntimeError("Deep OC-SORT no generó descriptores visuales válidos")
        self.verified = True
        print(f"[Deep OC-SORT] ReID verificado · modelo={Path(tracker.args.model).name} "
              f"· device={tracker.encoder.device} · frame={tracker.frame_id}", flush=True)
