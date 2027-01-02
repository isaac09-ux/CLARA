"""clara_clef_referee.py — Árbitro multimodal unificado Cloudflare Clef (`clef-flash` y `clef-2`).

Compatible con ambos bundles de Fase 1 (y futuros Fase 2 con `lora_adapter/`):
  - `clef-flash` (`Cloudflare/clef-flash`, bundle `clara_clef_v1_pilot_bundle`) en L4 (24 GB).
  - `clef-2` (`Cloudflare/clef-2`, bundle `clara_clef2_v1_bundle`) en G4 (96 GB) / A100 (80 GB)
    con `offload_ngram_to_cpu=True` detectado automáticamente vía firma de `load_release_model`.

Principios de diseño:
  - Nunca carga `clef-flash` y `clef-2` simultáneamente en el mismo proceso/GPU.
  - Backbone congelado en BF16 (en GPU) + cabeza `joint_head.safetensors` en FP32.
  - Forward siempre dentro de `torch.no_grad()` (nunca `torch.inference_mode()`).
  - Conserva la distribución completa de probabilidades calibradas (`Temperature Scaling`)
    por pregunta (`lectura`, `obstaculo`, `relacion`).
  - Compuertas conservadoras independientes del umbral `0.85` del OCR actual; la decisión
    final permanece siempre en CLARA (`sugerencia_clara`).
"""
from __future__ import annotations

from dataclasses import dataclass
import gc
import importlib.util
import inspect
import json
import logging
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any, Callable, Sequence

from clara_clef_data import (
    ClefValidationError,
    OBSTACULO_OPTIONS,
    RELACION_OPTIONS,
    is_concrete_dorsal_option,
    parse_dorsal_option,
    strip_record_for_model,
    validate_record,
)

logger = logging.getLogger("clara.clef.referee")

# Guard global de proceso: impide cargar clef-flash y clef-2 simultáneamente.
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_MODEL_IDS: set[str] = set()

DEFAULT_DORSAL_CONFIRM_THRESHOLD = 0.90
DEFAULT_DORSAL_OTHER_CONFLICT_THRESHOLD = 0.70
DEFAULT_UNION_CONFIRM_THRESHOLD = 0.92
DEFAULT_UNION_MAX_CONFLICT_RISK = 0.02
DEFAULT_MEZCLA_THRESHOLD = 0.70
DEFAULT_DISTINTA_THRESHOLD = 0.70


@dataclass(frozen=True)
class ClefManifest:
    """Metadatos cargados desde `<bundle_dir>/clara_clef_manifest.json`."""
    bundle_dir: Path
    base_model_id: str
    model_alias: str
    schema_version: str
    temperatures: dict[str, float]
    head_weights_file: str = "joint_head.safetensors"
    lora_adapter_dir: str = "lora_adapter"
    processor_dir: str = "processor"
    raw: dict[str, Any] = None  # type: ignore[assignment]


def _canonical_model_alias(base_model_id: str, manifest_name: str | None = None) -> str:
    low = (base_model_id or "").lower()
    if "clef-flash" in low or "flash" in low:
        return "clef-flash"
    if "clef-2" in low or "clef2" in low:
        return "clef-2"
    if manifest_name:
        return str(manifest_name)
    return base_model_id or "clef"


def load_clef_manifest(bundle_dir: str | Path) -> ClefManifest:
    """Lee y valida `clara_clef_manifest.json` dentro de `bundle_dir`."""
    bdir = Path(bundle_dir)
    manifest_path = bdir / "clara_clef_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"No se encontró clara_clef_manifest.json en el bundle: {bdir}"
        )
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Manifiesto inválido (no es objeto JSON): {manifest_path}")

    base_model_id = str(
        raw.get("base_model_id")
        or raw.get("backbone_id")
        or raw.get("model_id")
        or ""
    ).strip()
    if not base_model_id:
        raise ValueError(f"Falta 'base_model_id' en {manifest_path}")

    raw_temps = raw.get("temperatures")
    if raw_temps is None and isinstance(raw.get("calibration"), dict):
        raw_temps = raw["calibration"].get("temperatures")
    if not isinstance(raw_temps, dict):
        raw_temps = {}

    temperatures: dict[str, float] = {}
    for q_name in ("lectura", "obstaculo", "relacion"):
        val = raw_temps.get(q_name, 1.0)
        try:
            t_f = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Temperatura inválida para '{q_name}': {val!r}") from exc
        if not math.isfinite(t_f) or t_f <= 0.0:
            raise ValueError(f"Temperatura no positiva para '{q_name}': {val!r}")
        temperatures[q_name] = max(t_f, 1e-4)

    for k, v in raw_temps.items():
        if k not in temperatures:
            t_f = float(v)
            if math.isfinite(t_f) and t_f > 0.0:
                temperatures[str(k)] = max(t_f, 1e-4)

    return ClefManifest(
        bundle_dir=bdir,
        base_model_id=base_model_id,
        model_alias=_canonical_model_alias(base_model_id, raw.get("model_name")),
        schema_version=str(raw.get("schema_version") or "clara_clef_v1"),
        temperatures=temperatures,
        head_weights_file=str(raw.get("head_weights") or "joint_head.safetensors"),
        lora_adapter_dir=str(raw.get("lora_adapter_dir") or "lora_adapter"),
        processor_dir=str(raw.get("processor_dir") or "processor"),
        raw=raw,
    )


def apply_temperature_scaling(
    raw_logits: dict[str, float] | Sequence[float] | Any,
    options: Sequence[str],
    temperature: float,
) -> dict[str, float]:
    """Aplica `softmax(logits / temperature)` preservando toda la distribución de opciones."""
    temp = max(float(temperature), 1e-4)
    opts = [str(o) for o in options]
    if not opts:
        raise ValueError("options no puede estar vacío en apply_temperature_scaling.")

    if isinstance(raw_logits, dict):
        vals = [float(raw_logits[o]) for o in opts]
    else:
        if hasattr(raw_logits, "detach"):
            vals = [float(x) for x in raw_logits.detach().cpu().reshape(-1).tolist()]
        else:
            vals = [float(x) for x in raw_logits]
        if len(vals) != len(opts):
            raise ValueError(
                f"Longitud de logits ({len(vals)}) != número de opciones ({len(opts)})."
            )

    scaled = [v / temp for v in vals]
    max_s = max(scaled)
    exps = [math.exp(max(min(s - max_s, 0.0), -80.0)) for s in scaled]
    denom = sum(exps)
    if denom <= 0.0 or not math.isfinite(denom):
        uniform = 1.0 / len(opts)
        return {o: uniform for o in opts}
    return {o: e / denom for o, e in zip(opts, exps)}


def _import_jsm_module(backbone_dir: Path) -> Any:
    """Importa dinámicamente `joint_schema_model.py` desde el snapshot oficial de Clef."""
    jsm_path = backbone_dir / "joint_schema_model.py"
    if not jsm_path.is_file():
        raise FileNotFoundError(
            f"No se encontró joint_schema_model.py en {backbone_dir}."
        )
    if str(backbone_dir) not in sys.path:
        sys.path.insert(0, str(backbone_dir))
    mod_name = f"_clara_clef_jsm_{abs(hash(str(backbone_dir.resolve())))}"
    spec = importlib.util.spec_from_file_location(mod_name, str(jsm_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"No se pudo cargar spec para {jsm_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve_joint_head_module(model: Any) -> Any:
    for attr in ("joint_head", "schema_head", "head"):
        sub = getattr(model, attr, None)
        if sub is not None and hasattr(sub, "load_state_dict"):
            return sub
    if hasattr(model, "load_state_dict"):
        return model
    raise AttributeError(
        "El modelo Clef no expone un atributo joint_head/schema_head/head compatible."
    )


def _load_images_for_record(
    record: dict[str, Any],
    *,
    images: Sequence[Any] | None = None,
    image_root: str | Path | None = None,
) -> list[Any]:
    if images is not None:
        img_list = list(images)
        if len(img_list) != len(record["image_refs"]):
            raise ClefValidationError(
                f"len(images)={len(img_list)} != len(image_refs)={len(record['image_refs'])}."
            )
        return img_list

    from PIL import Image

    root = Path(image_root) if image_root is not None else None
    loaded: list[Any] = []
    for ref in record["image_refs"]:
        p = Path(ref)
        if not p.is_file() and root is not None:
            p = root / ref
        if not p.is_file():
            raise FileNotFoundError(f"Imagen referenciada no encontrada: {ref}")
        with Image.open(p) as im:
            loaded.append(im.convert("RGB"))
    return loaded


def _question_options(record: dict[str, Any], q_name: str) -> list[str]:
    q = record["questions"][q_name]
    opts = q.get("options") if q.get("options") is not None else q.get("criteria")
    return [str(o) for o in opts]


def _extract_raw_logits_map(
    raw_output: Any,
    record: dict[str, Any],
) -> dict[str, Any]:
    """Normaliza la salida de `model` / `jsm` a `{question_name: logits}`."""
    if isinstance(raw_output, dict):
        if "question_logits" in raw_output and isinstance(raw_output["question_logits"], dict):
            raw_output = raw_output["question_logits"]
        elif "logits" in raw_output and isinstance(raw_output["logits"], dict):
            raw_output = raw_output["logits"]

        out: dict[str, Any] = {}
        for q_name in record["questions"]:
            if q_name not in raw_output:
                raise KeyError(f"Salida de Clef no contiene logits para pregunta '{q_name}'.")
            entry = raw_output[q_name]
            if isinstance(entry, dict) and "logits" in entry:
                out[q_name] = entry["logits"]
            else:
                out[q_name] = entry
        return out

    # Soporte para dataclass/SimpleNamespace con `.question_logits` o `.logits`
    for attr in ("question_logits", "logits"):
        val = getattr(raw_output, attr, None)
        if isinstance(val, dict):
            return _extract_raw_logits_map(val, record)

    raise TypeError(f"Formato de salida de Clef no reconocido: {type(raw_output)!r}")


def _rank_distribution(probs: dict[str, float]) -> list[tuple[str, float]]:
    return sorted(probs.items(), key=lambda kv: (-float(kv[1]), kv[0]))


def compute_dorsal_suggestion(
    lectura_probs: dict[str, float],
    obstaculo_probs: dict[str, float],
    *,
    confirm_threshold: float = DEFAULT_DORSAL_CONFIRM_THRESHOLD,
    other_conflict_threshold: float = DEFAULT_DORSAL_OTHER_CONFLICT_THRESHOLD,
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Compuerta conservadora para `dorsal` (independiente del 0.85 del OCR actual)."""
    ranked_l = _rank_distribution(lectura_probs)
    top1_opt, top1_p = ranked_l[0]
    top2_opt, top2_p = ranked_l[1] if len(ranked_l) > 1 else (None, 0.0)
    margin = float(top1_p - top2_p)

    ranked_o = _rank_distribution(obstaculo_probs)
    obs_choice, obs_p = ranked_o[0]

    dorsal_num = parse_dorsal_option(top1_opt)
    if is_concrete_dorsal_option(top1_opt) and top1_p >= confirm_threshold:
        sugerencia = "confirmar_observacion"
    elif top1_opt == "otro" and top1_p >= other_conflict_threshold:
        sugerencia = "conflicto_otro_buscar_vista"
    else:
        sugerencia = f"buscar_evidencia_por_{obs_choice}"

    lectura_info = {
        "choice": top1_opt,
        "confidence": round(float(top1_p), 6),
        "top2_choice": top2_opt,
        "top2_prob": round(float(top2_p), 6),
        "margin": round(margin, 6),
        "dorsal_number": dorsal_num,
    }
    obstaculo_info = {
        "choice": obs_choice,
        "confidence": round(float(obs_p), 6),
    }
    return sugerencia, lectura_info, obstaculo_info


def compute_continuity_suggestion(
    relacion_probs: dict[str, float],
    *,
    union_confirm_threshold: float = DEFAULT_UNION_CONFIRM_THRESHOLD,
    union_max_conflict_risk: float = DEFAULT_UNION_MAX_CONFLICT_RISK,
    mezcla_threshold: float = DEFAULT_MEZCLA_THRESHOLD,
    distinta_threshold: float = DEFAULT_DISTINTA_THRESHOLD,
) -> tuple[str, dict[str, Any]]:
    """Compuerta conservadora para `continuidad` con control de riesgo de mezcla/conflicto."""
    p_misma = float(relacion_probs.get("misma", 0.0))
    p_distinta = float(relacion_probs.get("distinta", 0.0))
    p_mezcla = float(relacion_probs.get("mezcla_interna", 0.0))
    p_incierta = float(relacion_probs.get("incierta", 0.0))
    conflict_risk = p_distinta + p_mezcla

    ranked = _rank_distribution(relacion_probs)
    top_choice, top_p = ranked[0]

    if p_misma >= union_confirm_threshold and conflict_risk <= union_max_conflict_risk:
        sugerencia = "proponer_asociacion"
    elif p_mezcla >= mezcla_threshold:
        sugerencia = "aislar_y_resegmentar"
    elif p_distinta >= distinta_threshold:
        sugerencia = "bloquear_union_o_revisar_frontera"
    else:
        sugerencia = "revision_pendiente"

    rel_info = {
        "choice": top_choice,
        "confidence": round(float(top_p), 6),
        "p_misma": round(p_misma, 6),
        "p_distinta": round(p_distinta, 6),
        "p_mezcla_interna": round(p_mezcla, 6),
        "p_incierta": round(p_incierta, 6),
        "conflict_risk": round(conflict_risk, 6),
    }
    return sugerencia, rel_info


class ClaraClefReferee:
    """Árbitro multimodal Cloudflare Clef (`clef-flash` o `clef-2`) para CLARA.

    Carga un único modelo por proceso/GPU y mantiene la cabeza `JointSchemaHead`
    en FP32 sobre el backbone congelado en BF16, calibrado mediante Temperature Scaling.
    """

    def __init__(
        self,
        bundle_dir: str | Path,
        *,
        device: str = "cuda",
        backbone_dir: str | Path | None = None,
        dorsal_confirm_threshold: float = DEFAULT_DORSAL_CONFIRM_THRESHOLD,
        dorsal_other_conflict_threshold: float = DEFAULT_DORSAL_OTHER_CONFLICT_THRESHOLD,
        union_confirm_threshold: float = DEFAULT_UNION_CONFIRM_THRESHOLD,
        union_max_conflict_risk: float = DEFAULT_UNION_MAX_CONFLICT_RISK,
        hf_token: str | bool | None = None,
        runtime_loader: Callable[[ClefManifest, str], tuple[Any, Any, Any]] | None = None,
        infer_fn: Callable[[dict[str, Any], list[Any]], Any] | None = None,
        enforce_single_model_guard: bool = True,
    ):
        self.manifest = load_clef_manifest(bundle_dir)
        self.bundle_dir = self.manifest.bundle_dir
        self.device = str(device)
        self.dorsal_confirm_threshold = float(dorsal_confirm_threshold)
        self.dorsal_other_conflict_threshold = float(dorsal_other_conflict_threshold)
        self.union_confirm_threshold = float(union_confirm_threshold)
        self.union_max_conflict_risk = float(union_max_conflict_risk)
        self._enforce_guard = bool(enforce_single_model_guard)
        self._closed = False
        self._guard_acquired = False

        self.model: Any = None
        self.processor: Any = None
        self.jsm: Any = None
        self.offload_ngram_used: bool = False
        self.lora_loaded: bool = False
        self.local_processor_loaded: bool = False
        self.head_loaded: bool = False
        self._infer_fn = infer_fn
        if runtime_loader is not None or infer_fn is None:
            head_path = self.bundle_dir / self.manifest.head_weights_file
            if not head_path.is_file() or not head_path.stat().st_size:
                raise FileNotFoundError(f"Faltan los pesos de la cabeza Clef o están vacíos en {head_path}")

        if self._enforce_guard:
            self._acquire_single_model_guard()

        try:
            if runtime_loader is not None:
                self.model, self.processor, self.jsm = runtime_loader(self.manifest, self.device)
                self._apply_bundle_overlays()
            elif infer_fn is None:
                self._load_official_bundle(backbone_dir=backbone_dir, hf_token=hf_token)
            if (runtime_loader is not None or infer_fn is None) and not self.head_loaded:
                raise RuntimeError(f"Clef no pudo cargar la cabeza de {self.bundle_dir}")
        except Exception:
            self.close()
            raise

    @property
    def model_name(self) -> str:
        return self.manifest.model_alias

    @property
    def base_model_id(self) -> str:
        return self.manifest.base_model_id

    @property
    def temperatures(self) -> dict[str, float]:
        return dict(self.manifest.temperatures)

    def _acquire_single_model_guard(self) -> None:
        with _ACTIVE_LOCK:
            others = _ACTIVE_MODEL_IDS - {self.manifest.model_alias}
            if others:
                raise RuntimeError(
                    f"Prohibido cargar '{self.manifest.model_alias}' mientras {sorted(others)} "
                    "permanece activo en el mismo proceso/GPU. Llama a referee.close() primero "
                    "o ejecuta cada etapa en su propia GPU/proceso."
                )
            _ACTIVE_MODEL_IDS.add(self.manifest.model_alias)
            self._guard_acquired = True

    def close(self) -> None:
        """Libera memoria del modelo/GPU y desbloquea el guard de proceso."""
        if self._closed:
            return
        self._closed = True
        self.model = None
        self.processor = None
        self.jsm = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()
        if self._guard_acquired:
            with _ACTIVE_LOCK:
                _ACTIVE_MODEL_IDS.discard(self.manifest.model_alias)
            self._guard_acquired = False

    def __enter__(self) -> "ClaraClefReferee":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _load_official_bundle(
        self,
        *,
        backbone_dir: str | Path | None = None,
        hf_token: str | bool | None = None,
    ) -> None:
        import torch

        if backbone_dir is not None:
            resolved_backbone = Path(backbone_dir)
        else:
            from huggingface_hub import snapshot_download

            resolved_backbone = Path(
                snapshot_download(self.manifest.base_model_id, token=hf_token)
            )

        self.jsm = _import_jsm_module(resolved_backbone)
        load_fn = getattr(self.jsm, "load_release_model")
        sig = inspect.signature(load_fn)

        kwargs: dict[str, Any] = {}
        if "device" in sig.parameters:
            kwargs["device"] = self.device
        # Activar offload_ngram_to_cpu=True automáticamente cuando el release lo soporta (clef-2)
        if "offload_ngram_to_cpu" in sig.parameters:
            kwargs["offload_ngram_to_cpu"] = True
            self.offload_ngram_used = True
        target_dtype = torch.bfloat16 if str(self.device).startswith("cuda") else torch.float32
        if "torch_dtype" in sig.parameters:
            kwargs["torch_dtype"] = target_dtype
        elif "dtype" in sig.parameters:
            kwargs["dtype"] = target_dtype

        logger.info(
            "[clef] Cargando backbone %s (device=%s, offload_ngram_to_cpu=%s)",
            self.manifest.base_model_id,
            self.device,
            self.offload_ngram_used,
        )
        loaded = load_fn(str(resolved_backbone), **kwargs)
        if isinstance(loaded, tuple) and len(loaded) >= 2:
            self.model, self.processor = loaded[0], loaded[1]
        else:
            self.model = loaded
            self.processor = None

        self._apply_bundle_overlays()

    def _apply_bundle_overlays(self) -> None:
        """Aplica processor local, LoRA opcional y `joint_head.safetensors` en FP32."""
        import torch

        # 1. Processor local del bundle (soporta processing_qwen4.py / encoding_qwen4.py)
        proc_dir = self.bundle_dir / self.manifest.processor_dir
        if proc_dir.is_dir() and any(
            (proc_dir / fname).is_file()
            for fname in ("preprocessor_config.json", "processor_config.json", "tokenizer_config.json")
        ):
            if str(proc_dir) not in sys.path:
                sys.path.insert(0, str(proc_dir))
            try:
                from transformers import AutoProcessor

                self.processor = AutoProcessor.from_pretrained(
                    str(proc_dir), trust_remote_code=True
                )
                self.local_processor_loaded = True
            except Exception as exc:  # noqa: BLE001 — fallback al processor del backbone
                logger.warning("[clef] No se pudo cargar processor local (%s): %s", proc_dir, exc)

        if self.model is None:
            return

        # 2. Congelar backbone (en BF16 cuando corre en CUDA)
        if hasattr(self.model, "parameters"):
            for param in self.model.parameters():
                param.requires_grad_(False)

        # 3. Adaptador LoRA opcional para bundles Fase 2+
        lora_dir = self.bundle_dir / self.manifest.lora_adapter_dir
        if lora_dir.is_dir() and (lora_dir / "adapter_config.json").is_file():
            from peft import PeftModel

            backbone = getattr(self.model, "backbone", None) or getattr(self.model, "base_model", None)
            if backbone is not None:
                peft_backbone = PeftModel.from_pretrained(backbone, str(lora_dir))
                if hasattr(self.model, "backbone"):
                    self.model.backbone = peft_backbone
                else:
                    self.model.base_model = peft_backbone
            else:
                self.model = PeftModel.from_pretrained(self.model, str(lora_dir))
            self.lora_loaded = True

        # 4. Cargar pesos `joint_head.safetensors` estrictamente en FP32
        head_path = self.bundle_dir / self.manifest.head_weights_file
        if head_path.is_file():
            from safetensors.torch import load_file

            head_mod = _resolve_joint_head_module(self.model)
            state_fp32 = {
                k: v.to(device=self.device, dtype=torch.float32)
                for k, v in load_file(str(head_path), device="cpu").items()
            }
            head_mod.to(device=self.device, dtype=torch.float32)
            head_mod.load_state_dict(state_fp32, strict=True)
            for p in head_mod.parameters():
                p.requires_grad_(False)
            self.head_loaded = True

        if hasattr(self.model, "eval"):
            self.model.eval()

    def _run_forward_raw(
        self,
        clean_record: dict[str, Any],
        images: list[Any],
    ) -> dict[str, Any]:
        """Ejecuta una sola pasada forward dentro de `torch.no_grad()` (nunca `inference_mode`)."""
        import torch

        with torch.no_grad():
            if self._infer_fn is not None:
                raw_out = self._infer_fn(clean_record, images)
                return _extract_raw_logits_map(raw_out, clean_record)

            if self.jsm is not None and hasattr(self.jsm, "encode_record") and hasattr(self.jsm, "collate_records"):
                enc_sig = inspect.signature(self.jsm.encode_record)
                enc_kwargs: dict[str, Any] = {}
                if "images" in enc_sig.parameters:
                    enc_kwargs["images"] = images
                if "processor" in enc_sig.parameters:
                    enc_kwargs["processor"] = self.processor
                encoded = self.jsm.encode_record(clean_record, **enc_kwargs)
                batch = self.jsm.collate_records([encoded])
                if isinstance(batch, dict):
                    batch = {
                        k: (v.to(self.device) if hasattr(v, "to") else v)
                        for k, v in batch.items()
                    }
                    raw_out = self.model(**batch)
                else:
                    raw_out = self.model(batch)
                return _extract_raw_logits_map(raw_out, clean_record)

            if callable(self.model):
                raw_out = self.model(clean_record, images=images)
                return _extract_raw_logits_map(raw_out, clean_record)

            raise RuntimeError("ClaraClefReferee no tiene modelo ni infer_fn cargado.")

    def verify_dorsal(
        self,
        record: dict[str, Any],
        *,
        images: Sequence[Any] | None = None,
        image_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Evalúa un caso `clara_clef_v1` de tarea `dorsal` con Temperature Scaling."""
        validate_record(record)
        if record["state"]["tarea"] != "dorsal":
            raise ClefValidationError(
                f"verify_dorsal requiere state.tarea='dorsal' (recibido: {record['state']['tarea']!r})."
            )
        clean_rec = strip_record_for_model(record)
        loaded_imgs = _load_images_for_record(record, images=images, image_root=image_root)

        t0 = time.perf_counter()
        raw_logits = self._run_forward_raw(clean_rec, loaded_imgs)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        lect_opts = _question_options(record, "lectura")
        obs_opts = _question_options(record, "obstaculo")
        t_lect = self.manifest.temperatures.get("lectura", 1.0)
        t_obs = self.manifest.temperatures.get("obstaculo", 1.0)

        lect_probs = apply_temperature_scaling(raw_logits["lectura"], lect_opts, t_lect)
        obs_probs = apply_temperature_scaling(raw_logits["obstaculo"], obs_opts, t_obs)

        sugerencia, lectura_info, obstaculo_info = compute_dorsal_suggestion(
            lect_probs,
            obs_probs,
            confirm_threshold=self.dorsal_confirm_threshold,
            other_conflict_threshold=self.dorsal_other_conflict_threshold,
        )

        return {
            "caso": record["meta"]["caso"],
            "partido": record["meta"]["partido"],
            "tarea": "dorsal",
            "model": self.model_name,
            "base_model_id": self.base_model_id,
            "head_loaded": self.head_loaded,
            "head_weights": self.manifest.head_weights_file if self.head_loaded else None,
            "latency_ms": latency_ms,
            "temperatures_used": {
                "lectura": t_lect,
                "obstaculo": t_obs,
            },
            "probabilities": {
                "lectura": {k: round(float(v), 6) for k, v in lect_probs.items()},
                "obstaculo": {k: round(float(v), 6) for k, v in obs_probs.items()},
            },
            "lectura": lectura_info,
            "obstaculo": obstaculo_info,
            "sugerencia_clara": sugerencia,
        }

    def evaluate_continuity(
        self,
        record: dict[str, Any],
        *,
        images: Sequence[Any] | None = None,
        image_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Evalúa un caso `clara_clef_v1` de tarea `continuidad` con Temperature Scaling."""
        validate_record(record)
        if record["state"]["tarea"] != "continuidad":
            raise ClefValidationError(
                f"evaluate_continuity requiere state.tarea='continuidad' "
                f"(recibido: {record['state']['tarea']!r})."
            )
        clean_rec = strip_record_for_model(record)
        loaded_imgs = _load_images_for_record(record, images=images, image_root=image_root)

        t0 = time.perf_counter()
        raw_logits = self._run_forward_raw(clean_rec, loaded_imgs)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        rel_opts = _question_options(record, "relacion")
        t_rel = self.manifest.temperatures.get("relacion", 1.0)
        rel_probs = apply_temperature_scaling(raw_logits["relacion"], rel_opts, t_rel)

        sugerencia, rel_info = compute_continuity_suggestion(
            rel_probs,
            union_confirm_threshold=self.union_confirm_threshold,
            union_max_conflict_risk=self.union_max_conflict_risk,
        )

        return {
            "caso": record["meta"]["caso"],
            "partido": record["meta"]["partido"],
            "tarea": "continuidad",
            "modo": record["state"]["modo"],
            "model": self.model_name,
            "base_model_id": self.base_model_id,
            "head_loaded": self.head_loaded,
            "head_weights": self.manifest.head_weights_file if self.head_loaded else None,
            "latency_ms": latency_ms,
            "temperatures_used": {
                "relacion": t_rel,
            },
            "probabilities": {
                "relacion": {k: round(float(v), 6) for k, v in rel_probs.items()},
            },
            "relacion": rel_info,
            "sugerencia_clara": sugerencia,
        }

    def evaluate(
        self,
        record: dict[str, Any],
        *,
        images: Sequence[Any] | None = None,
        image_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Despacha automáticamente `verify_dorsal` o `evaluate_continuity` según `state.tarea`."""
        validate_record(record)
        tarea = record["state"]["tarea"]
        if tarea == "dorsal":
            return self.verify_dorsal(record, images=images, image_root=image_root)
        return self.evaluate_continuity(record, images=images, image_root=image_root)


__all__ = [
    "ClefManifest",
    "ClaraClefReferee",
    "DEFAULT_DISTINTA_THRESHOLD",
    "DEFAULT_DORSAL_CONFIRM_THRESHOLD",
    "DEFAULT_DORSAL_OTHER_CONFLICT_THRESHOLD",
    "DEFAULT_MEZCLA_THRESHOLD",
    "DEFAULT_UNION_CONFIRM_THRESHOLD",
    "DEFAULT_UNION_MAX_CONFLICT_RISK",
    "OBSTACULO_OPTIONS",
    "RELACION_OPTIONS",
    "apply_temperature_scaling",
    "compute_continuity_suggestion",
    "compute_dorsal_suggestion",
    "load_clef_manifest",
]
