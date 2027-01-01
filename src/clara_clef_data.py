"""clara_clef_data.py — Esquema `clara_clef_v1` y validador estricto anti-fugas.

Garantiza que ningún registro que entra a los árbitros Cloudflare Clef (`clef-flash`
o `clef-2`) contenga señales internas de CLARA (fugas de etiquetas, salidas previas
de Gemini, IDs de track o metadatos de auditoría) y valida integridad estructural
para las tareas `dorsal` y `continuidad`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence

SCHEMA_VERSION = "clara_clef_v1"

# Claves estrictamente prohibidas en CUALQUIER nivel dentro de `record["state"]`.
FORBIDDEN_STATE_KEYS: frozenset[str] = frozenset({
    "player_status",
    "review_reason",
    "net_ocr_before_veto",
    "gemini_text",
    "gemini_conf",
    "gemini_reasoning",
    "track_id",
    "raw_track_id",
    "player_id",
    "player_name",
    "audit",
    "targets",
    "image_refs",
    "meta",
})

SUPPORTED_TASKS: frozenset[str] = frozenset({"dorsal", "continuidad"})

# Opciones obligatorias del esquema `clara_clef_v1`
DORSAL_SPECIAL_OPTIONS: tuple[str, ...] = (
    "otro",
    "parcial",
    "ilegible",
    "objetivo_incierto",
)
OBSTACULO_OPTIONS: tuple[str, ...] = (
    "ninguno",
    "red",
    "ocultacion",
    "encuadre",
    "calidad",
    "indeterminado",
)
RELACION_OPTIONS: tuple[str, ...] = (
    "misma",
    "distinta",
    "mezcla_interna",
    "incierta",
)
CONTINUIDAD_MODOS: frozenset[str] = frozenset({
    "entre_tramos",
    "frontera_interna",
})

DORSAL_CANDIDATE_RE = re.compile(r"^n_([1-9][0-9]?)$")


class ClefValidationError(ValueError):
    """Error de validación estructural o de fuga de información en `clara_clef_v1`."""


def is_concrete_dorsal_option(option: str) -> bool:
    """True si `option` corresponde a un dorsal concreto `n_<1..99>` (nunca `otro`)."""
    return isinstance(option, str) and DORSAL_CANDIDATE_RE.match(option) is not None


def parse_dorsal_option(option: str) -> int | None:
    """Extrae el entero `1..99` desde `n_<X>`, o `None` para opciones especiales."""
    if not isinstance(option, str):
        return None
    m = DORSAL_CANDIDATE_RE.match(option)
    return int(m.group(1)) if m else None


def find_forbidden_state_keys(obj: Any, *, prefix: str = "state") -> list[str]:
    """Busca recursivamente cualquier clave prohibida dentro de `record['state']`."""
    hits: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            key_str = str(k)
            path = f"{prefix}.{key_str}"
            if key_str in FORBIDDEN_STATE_KEYS:
                hits.append(path)
            hits.extend(find_forbidden_state_keys(v, prefix=path))
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            hits.extend(find_forbidden_state_keys(item, prefix=f"{prefix}[{idx}]"))
    return hits


def _extract_question_options(q_spec: dict[str, Any], q_name: str) -> list[str]:
    if not isinstance(q_spec, dict):
        raise ClefValidationError(f"Pregunta '{q_name}' debe ser un objeto JSON.")
    q_type = q_spec.get("type", "choice")
    if q_type != "choice":
        raise ClefValidationError(
            f"Pregunta '{q_name}' debe tener type='choice' (recibido: {q_type!r})."
        )
    raw_opts = q_spec.get("options")
    if raw_opts is None:
        raw_opts = q_spec.get("criteria")
    if not isinstance(raw_opts, list) or not raw_opts:
        raise ClefValidationError(f"Pregunta '{q_name}' requiere una lista no vacía 'options'/'criteria'.")
    opts: list[str] = []
    seen: set[str] = set()
    for item in raw_opts:
        if not isinstance(item, str) or not item.strip():
            raise ClefValidationError(f"Opción inválida en '{q_name}': {item!r}.")
        if item in seen:
            raise ClefValidationError(f"Opción duplicada '{item}' en pregunta '{q_name}'.")
        seen.add(item)
        opts.append(item)
    return opts


def _extract_view_index(vista: dict[str, Any], pos: int) -> int:
    for key in ("indice", "idx", "vista_idx", "index"):
        if key in vista:
            val = vista[key]
            if type(val) is not int:
                raise ClefValidationError(
                    f"state.vistas[{pos}].{key} debe ser entero (recibido: {val!r})."
                )
            return val
    raise ClefValidationError(
        f"state.vistas[{pos}] debe declarar su índice entero ('indice')."
    )


def validate_record(record: Any, *, seen_casos: set[str] | None = None) -> dict[str, Any]:
    """Valida un registro individual `clara_clef_v1`. Lanza `ClefValidationError` si falla."""
    if not isinstance(record, dict):
        raise ClefValidationError("El registro debe ser un objeto JSON (dict).")

    # 1. Bloquear registros de solo plantilla en cualquier ubicación estándar
    meta = record.get("meta")
    if not isinstance(meta, dict):
        raise ClefValidationError("Falta el bloque obligatorio 'meta' (dict).")
    if (
        record.get("solo_plantilla") is True
        or meta.get("solo_plantilla") is True
        or (isinstance(record.get("state"), dict) and record["state"].get("solo_plantilla") is True)
    ):
        raise ClefValidationError("Registro marcado como 'solo_plantilla' prohibido en clara_clef_v1.")

    schema_v = record.get("schema_version") or meta.get("schema_version")
    if schema_v is not None and schema_v != SCHEMA_VERSION:
        raise ClefValidationError(
            f"schema_version incompatible: esperado {SCHEMA_VERSION!r}, recibido {schema_v!r}."
        )

    # 2. Validar meta.caso (único) y meta.partido (presente)
    caso = meta.get("caso")
    if not isinstance(caso, str) or not caso.strip():
        raise ClefValidationError("meta.caso es obligatorio y debe ser un string no vacío.")
    if seen_casos is not None:
        if caso in seen_casos:
            raise ClefValidationError(f"meta.caso duplicado: {caso!r}.")
        seen_casos.add(caso)

    partido = meta.get("partido")
    if not isinstance(partido, str) or not partido.strip():
        raise ClefValidationError(f"[{caso}] meta.partido es obligatorio y debe ser un string no vacío.")

    # 3. Validar state y barrido recursivo anti-fugas
    state = record.get("state")
    if not isinstance(state, dict):
        raise ClefValidationError(f"[{caso}] Falta el bloque obligatorio 'state' (dict).")

    leaks = find_forbidden_state_keys(state)
    if leaks:
        raise ClefValidationError(
            f"[{caso}] Fuga prohibida detectada dentro de record.state: {', '.join(leaks)}"
        )

    # 4. Validar image_refs y vistas (longitud igual + índices consecutivos 0..N-1)
    image_refs = record.get("image_refs")
    if not isinstance(image_refs, list) or not image_refs:
        raise ClefValidationError(f"[{caso}] 'image_refs' debe ser una lista no vacía.")
    for i, ref in enumerate(image_refs):
        if not isinstance(ref, str) or not ref.strip():
            raise ClefValidationError(f"[{caso}] image_refs[{i}] debe ser un string no vacío.")

    vistas = state.get("vistas")
    if not isinstance(vistas, list) or not vistas:
        raise ClefValidationError(f"[{caso}] state.vistas debe ser una lista no vacía.")
    if len(vistas) != len(image_refs):
        raise ClefValidationError(
            f"[{caso}] len(state.vistas)={len(vistas)} != len(image_refs)={len(image_refs)}."
        )
    indices: list[int] = []
    for pos, vista in enumerate(vistas):
        if not isinstance(vista, dict):
            raise ClefValidationError(f"[{caso}] state.vistas[{pos}] debe ser un dict.")
        indices.append(_extract_view_index(vista, pos))
    expected_indices = list(range(len(vistas)))
    if indices != expected_indices:
        raise ClefValidationError(
            f"[{caso}] Índices de state.vistas no son consecutivos 0..{len(vistas)-1}: {indices}."
        )

    # 5. Validar tarea y preguntas específicas
    tarea = state.get("tarea")
    if tarea not in SUPPORTED_TASKS:
        raise ClefValidationError(
            f"[{caso}] state.tarea inválida: {tarea!r} (permitidas: {sorted(SUPPORTED_TASKS)})."
        )
    if meta.get("tarea") is not None and meta.get("tarea") != tarea:
        raise ClefValidationError(
            f"[{caso}] Contradicción entre meta.tarea={meta.get('tarea')!r} y state.tarea={tarea!r}."
        )

    questions = record.get("questions")
    if not isinstance(questions, dict) or not questions:
        raise ClefValidationError(f"[{caso}] Falta el bloque obligatorio 'questions' (dict).")

    parsed_options: dict[str, list[str]] = {}
    if tarea == "dorsal":
        for req_q in ("lectura", "obstaculo"):
            if req_q not in questions:
                raise ClefValidationError(f"[{caso}] Tarea 'dorsal' requiere la pregunta '{req_q}'.")
        lect_opts = _extract_question_options(questions["lectura"], "lectura")
        missing_special = [s for s in DORSAL_SPECIAL_OPTIONS if s not in lect_opts]
        if missing_special:
            raise ClefValidationError(
                f"[{caso}] Pregunta 'lectura' omite opciones obligatorias: {missing_special}."
            )
        special_set = set(DORSAL_SPECIAL_OPTIONS)
        cand_opts = [o for o in lect_opts if o not in special_set]
        if not cand_opts:
            raise ClefValidationError(
                f"[{caso}] Pregunta 'lectura' requiere al menos un candidato concreto 'n_<X>'."
            )
        for cand in cand_opts:
            if not is_concrete_dorsal_option(cand):
                raise ClefValidationError(
                    f"[{caso}] Opción inválida en 'lectura': {cand!r} "
                    f"(esperado 'n_<1..99>' o {list(DORSAL_SPECIAL_OPTIONS)})."
                )
        parsed_options["lectura"] = lect_opts

        obs_opts = _extract_question_options(questions["obstaculo"], "obstaculo")
        if set(obs_opts) != set(OBSTACULO_OPTIONS):
            raise ClefValidationError(
                f"[{caso}] Pregunta 'obstaculo' debe contener exactamente {list(OBSTACULO_OPTIONS)} "
                f"(recibido: {obs_opts})."
            )
        parsed_options["obstaculo"] = obs_opts

    elif tarea == "continuidad":
        if "relacion" not in questions:
            raise ClefValidationError(f"[{caso}] Tarea 'continuidad' requiere la pregunta 'relacion'.")
        rel_opts = _extract_question_options(questions["relacion"], "relacion")
        if set(rel_opts) != set(RELACION_OPTIONS):
            raise ClefValidationError(
                f"[{caso}] Pregunta 'relacion' debe contener exactamente {list(RELACION_OPTIONS)} "
                f"(recibido: {rel_opts})."
            )
        parsed_options["relacion"] = rel_opts

        modo = state.get("modo")
        if modo not in CONTINUIDAD_MODOS:
            raise ClefValidationError(
                f"[{caso}] state.modo inválido para continuidad: {modo!r} "
                f"(permitidos: {sorted(CONTINUIDAD_MODOS)})."
            )
        fps = state.get("fps")
        if isinstance(fps, bool) or not isinstance(fps, (int, float)) or not math.isfinite(float(fps)) or float(fps) <= 0:
            raise ClefValidationError(f"[{caso}] state.fps debe ser un número positivo finito (recibido: {fps!r}).")
        delta = state.get("delta_cuadros")
        if type(delta) is not int or delta < 0:
            raise ClefValidationError(
                f"[{caso}] state.delta_cuadros debe ser un entero >= 0 (recibido: {delta!r})."
            )
        ambito = state.get("ambito")
        if not isinstance(ambito, str) or not ambito.strip():
            raise ClefValidationError(f"[{caso}] state.ambito es obligatorio para continuidad.")
        cos = state.get("coseno_radio")
        if cos is not None:
            if isinstance(cos, bool) or not isinstance(cos, (int, float)) or not math.isfinite(float(cos)):
                raise ClefValidationError(f"[{caso}] state.coseno_radio debe ser numérico finito o null.")
            if not (-1.0001 <= float(cos) <= 1.0001):
                raise ClefValidationError(f"[{caso}] state.coseno_radio fuera de [-1, 1]: {cos!r}.")

    # 6. Validar targets si vienen etiquetados (None permitido para inferencia / etiquetado pendiente)
    targets = record.get("targets")
    if targets is not None:
        if not isinstance(targets, dict):
            raise ClefValidationError(f"[{caso}] 'targets' debe ser dict o null.")
        for q_name, target_val in targets.items():
            if q_name not in parsed_options:
                raise ClefValidationError(f"[{caso}] target para pregunta desconocida '{q_name}'.")
            if target_val is not None and target_val not in parsed_options[q_name]:
                raise ClefValidationError(
                    f"[{caso}] target '{target_val}' inválido para '{q_name}' "
                    f"(válidos: {parsed_options[q_name]})."
                )

    return record


def validate_jsonl_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Valida una secuencia completa de registros `clara_clef_v1`, asegurando `meta.caso` único."""
    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        try:
            validated.append(validate_record(rec, seen_casos=seen))
        except ClefValidationError as exc:
            raise ClefValidationError(f"Registro #{idx}: {exc}") from exc
    return validated


def load_jsonl(path: str | Path, *, validate: bool = True) -> list[dict[str, Any]]:
    """Lee un archivo JSONL `clara_clef_v1` y opcionalmente lo valida de forma estricta."""
    p = Path(path)
    records: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ClefValidationError(f"{p}:{line_no}: JSON inválido: {exc}") from exc
        records.append(obj)
    return validate_jsonl_records(records) if validate else records


def save_jsonl(path: str | Path, records: Sequence[dict[str, Any]], *, validate: bool = False) -> Path:
    """Escribe una secuencia de registros en formato JSONL UTF-8."""
    if validate:
        validate_jsonl_records(records)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return dest


def strip_record_for_model(record: dict[str, Any]) -> dict[str, Any]:
    """Devuelve únicamente `{state, questions}` tras validar cero fugas."""
    validate_record(record)
    return {
        "state": record["state"],
        "questions": record["questions"],
    }


def build_dorsal_record(
    *,
    caso: str,
    partido: str,
    vistas: Sequence[dict[str, Any]],
    image_refs: Sequence[str],
    candidate_numbers: Sequence[int],
    ambito: str | None = None,
    contexto_extra: dict[str, Any] | None = None,
    targets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construye y valida un registro canónico `clara_clef_v1` para tarea `dorsal`."""
    cands_sorted = sorted({int(n) for n in candidate_numbers if 1 <= int(n) <= 99})
    if not cands_sorted:
        raise ClefValidationError("candidate_numbers debe incluir al menos un dorsal válido (1..99).")

    lectura_opts = [f"n_{n}" for n in cands_sorted] + list(DORSAL_SPECIAL_OPTIONS)
    clean_vistas = []
    for i, v in enumerate(vistas):
        row = dict(v)
        row["indice"] = i
        clean_vistas.append(row)

    state: dict[str, Any] = {
        "tarea": "dorsal",
        "vistas": clean_vistas,
    }
    if ambito:
        state["ambito"] = str(ambito)
    if contexto_extra:
        state.update(contexto_extra)

    rec: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "caso": str(caso),
            "partido": str(partido),
            "tarea": "dorsal",
        },
        "state": state,
        "image_refs": [str(r) for r in image_refs],
        "questions": {
            "lectura": {
                "type": "choice",
                "instructions": (
                    "Identifica el número de dorsal visible de la jugadora objetivo entre "
                    "los candidatos n_<X>, o indica 'otro', 'parcial', 'ilegible' u 'objetivo_incierto'."
                ),
                "options": lectura_opts,
                "criteria": lectura_opts,
            },
            "obstaculo": {
                "type": "choice",
                "instructions": (
                    "Clasifica el principal obstáculo visual que dificulta leer el dorsal."
                ),
                "options": list(OBSTACULO_OPTIONS),
                "criteria": list(OBSTACULO_OPTIONS),
            },
        },
        "targets": targets,
    }
    return validate_record(rec)


def build_continuity_record(
    *,
    caso: str,
    partido: str,
    modo: str,
    fps: float,
    delta_cuadros: int,
    ambito: str,
    vistas: Sequence[dict[str, Any]],
    image_refs: Sequence[str],
    coseno_radio: float | None = None,
    contexto_extra: dict[str, Any] | None = None,
    targets: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construye y valida un registro canónico `clara_clef_v1` para tarea `continuidad`."""
    clean_vistas = []
    for i, v in enumerate(vistas):
        row = dict(v)
        row["indice"] = i
        clean_vistas.append(row)

    state: dict[str, Any] = {
        "tarea": "continuidad",
        "modo": str(modo),
        "fps": round(float(fps), 3),
        "delta_cuadros": int(delta_cuadros),
        "ambito": str(ambito),
        "vistas": clean_vistas,
    }
    if coseno_radio is not None:
        state["coseno_radio"] = round(max(-1.0, min(1.0, float(coseno_radio))), 6)
    if contexto_extra:
        state.update(contexto_extra)

    rec: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "meta": {
            "caso": str(caso),
            "partido": str(partido),
            "tarea": "continuidad",
        },
        "state": state,
        "image_refs": [str(r) for r in image_refs],
        "questions": {
            "relacion": {
                "type": "choice",
                "instructions": (
                    "Determina si las vistas antes y después corresponden a la misma jugadora "
                    "('misma'), a jugadoras distintas ('distinta'), a una mezcla interna "
                    "('mezcla_interna') o si la evidencia es insuficiente ('incierta')."
                ),
                "options": list(RELACION_OPTIONS),
                "criteria": list(RELACION_OPTIONS),
            },
        },
        "targets": targets,
    }
    return validate_record(rec)
