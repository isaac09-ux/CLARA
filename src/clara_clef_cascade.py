"""clara_clef_cascade.py — Orquestador asíncrono en cascada (`clef-flash` L4 → `clef-2` G4/A100).

Opera completamente desacoplado del bucle de 24 FPS con 5 modos claros y aislamiento
estricto de un solo modelo por proceso/GPU:
  - `cascade_stage1` (L4 con `clef-flash`): cierra dorsales limpios y escala el resto
    (y el 100 % de `continuidad`) a `escalados_clef2.jsonl` con motivos explícitos.
  - `cascade_stage2` (G4/A100 con `clef-2`): evalúa únicamente `escalados_clef2.jsonl`
    y escribe `veredictos_clef2.jsonl`.
  - `merge`: combina Stage 1 + Stage 2 en `clef_verdicts_final.jsonl` preservando toda
    la trazabilidad (`resolved_by`, `escalation_reasons`, probabilidades calibradas).
  - `flash_only` / `clef2_only`: ejecutan toda la cola con un único modelo según GPU.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable, Sequence

_SRC_DIR = Path(__file__).resolve().parent
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from clara_clef_data import (  # noqa: E402
    is_concrete_dorsal_option,
    load_jsonl,
    parse_dorsal_option,
    save_jsonl,
    validate_jsonl_records,
)
from clara_clef_referee import ClaraClefReferee  # noqa: E402

# Pares de dorsales históricamente confusos en voleibol (top-2 escala a clef-2)
CONFUSABLE_DORSAL_PAIRS: frozenset[frozenset[int]] = frozenset({
    frozenset({18, 19}),
    frozenset({16, 19}),
    frozenset({2, 8}),
    frozenset({3, 23}),
    frozenset({1, 11}),
})

DEFAULT_STAGE1_CONFIRM_THRESHOLD = 0.90
DEFAULT_STAGE1_MIN_MARGIN = 0.15
DEFAULT_CONFUSABLE_MIN_MARGIN = 0.35

CASCADE_MODES: tuple[str, ...] = (
    "cascade_stage1",
    "cascade_stage2",
    "merge",
    "flash_only",
    "clef2_only",
)


def is_confusable_pair(num_a: int | None, num_b: int | None) -> bool:
    """True si `{num_a, num_b}` pertenece a los pares confusos (`18/19`, `16/19`, `2/8`, `3/23`, `1/11`)."""
    if num_a is None or num_b is None or num_a == num_b:
        return False
    return frozenset({int(num_a), int(num_b)}) in CONFUSABLE_DORSAL_PAIRS


def evaluate_stage1_escalation(
    verdict: dict[str, Any],
    *,
    external_track_context: dict[str, Any] | None = None,
    confirm_threshold: float = DEFAULT_STAGE1_CONFIRM_THRESHOLD,
    min_margin: float = DEFAULT_STAGE1_MIN_MARGIN,
    force_escalate_confusable: bool = True,
    confusable_min_margin: float = DEFAULT_CONFUSABLE_MIN_MARGIN,
) -> list[str]:
    """Determina los motivos de escalamiento de Stage 1 (`clef-flash`) hacia `clef-2`.

    Retorna lista vacía si el caso de `dorsal` puede cerrarse directamente en L4.
    """
    if verdict.get("tarea") == "continuidad":
        return ["continuidad_always_clef2"]

    reasons: list[str] = []
    lect = verdict.get("lectura") or {}
    obs = verdict.get("obstaculo") or {}
    choice = str(lect.get("choice") or "")
    conf = float(lect.get("confidence") or 0.0)
    margin = float(lect.get("margin") or 0.0)
    top2_choice = lect.get("top2_choice")
    obs_choice = str(obs.get("choice") or "indeterminado")

    if choice == "otro":
        reasons.append("conflicto_otro")
    elif not is_concrete_dorsal_option(choice) or conf < confirm_threshold:
        reasons.append("low_conf")

    if obs_choice != "ninguno":
        reasons.append("obstaculo")

    if margin < min_margin:
        reasons.append("narrow_margin")

    n1 = parse_dorsal_option(choice)
    n2 = parse_dorsal_option(top2_choice) if isinstance(top2_choice, str) else None
    if is_confusable_pair(n1, n2):
        if force_escalate_confusable or margin < confusable_min_margin:
            reasons.append("confusable_pair")

    # Contradicción con evidencia externa del track (siempre fuera de record.state)
    if isinstance(external_track_context, dict):
        if external_track_context.get("track_conflict") is True:
            reasons.append("track_conflict")
        else:
            prev_nums: set[int] = set()
            if external_track_context.get("prev_dorsal") is not None:
                prev_nums.add(int(external_track_context["prev_dorsal"]))
            for p_val in external_track_context.get("prev_dorsals") or ():
                if p_val is not None:
                    prev_nums.add(int(p_val))
            if n1 is not None and prev_nums and n1 not in prev_nums:
                reasons.append("track_conflict")

    # Deduplicar preservando orden determinista
    seen: set[str] = set()
    return [r for r in reasons if not (r in seen or seen.add(r))]


def load_external_context(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Carga contexto externo por `caso` (JSON dict o JSONL) mantenido fuera de `record.state`."""
    if path is None:
        return {}
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Archivo de contexto externo no encontrado: {p}")
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        return {}
    if text.startswith("{"):
        obj = json.loads(text)
        return {str(k): dict(v) for k, v in obj.items() if isinstance(v, dict)}
    out: dict[str, dict[str, Any]] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        caso = item.get("caso")
        if caso:
            out[str(caso)] = item
    return out


def run_cascade_stage1(
    records: Sequence[dict[str, Any]],
    referee: ClaraClefReferee,
    *,
    out_dir: str | Path,
    external_context: dict[str, dict[str, Any]] | None = None,
    images_by_caso: dict[str, Sequence[Any]] | None = None,
    image_root: str | Path | None = None,
    confirm_threshold: float = DEFAULT_STAGE1_CONFIRM_THRESHOLD,
    min_margin: float = DEFAULT_STAGE1_MIN_MARGIN,
    force_escalate_confusable: bool = True,
    confusable_min_margin: float = DEFAULT_CONFUSABLE_MIN_MARGIN,
) -> dict[str, Any]:
    """Ejecuta Stage 1 (L4 con `clef-flash`): cierra dorsales limpios y escala el resto."""
    validated = validate_jsonl_records(records)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    ctx_map = external_context or {}
    img_map = images_by_caso or {}

    stage1_rows: list[dict[str, Any]] = []
    escalated_rows: list[dict[str, Any]] = []

    for rec in validated:
        caso = rec["meta"]["caso"]
        partido = rec["meta"]["partido"]
        tarea = rec["state"]["tarea"]

        if tarea == "continuidad":
            reasons = ["continuidad_always_clef2"]
            stage1_rows.append({
                "caso": caso,
                "partido": partido,
                "tarea": tarea,
                "resolved_by": None,
                "escalated": True,
                "escalation_reasons": reasons,
                "stage1_verdict": None,
            })
            # El registro conserva state 100% puro; los motivos van fuera de record.state
            escalated_rows.append({
                **rec,
                "escalation_reasons": reasons,
                "stage1_verdict": None,
            })
            continue

        verdict = referee.verify_dorsal(
            rec,
            images=img_map.get(caso),
            image_root=image_root,
        )
        reasons = evaluate_stage1_escalation(
            verdict,
            external_track_context=ctx_map.get(caso),
            confirm_threshold=confirm_threshold,
            min_margin=min_margin,
            force_escalate_confusable=force_escalate_confusable,
            confusable_min_margin=confusable_min_margin,
        )

        if not reasons:
            stage1_rows.append({
                "caso": caso,
                "partido": partido,
                "tarea": tarea,
                "resolved_by": referee.model_name,
                "escalated": False,
                "escalation_reasons": [],
                "stage1_verdict": verdict,
            })
        else:
            stage1_rows.append({
                "caso": caso,
                "partido": partido,
                "tarea": tarea,
                "resolved_by": None,
                "escalated": True,
                "escalation_reasons": reasons,
                "stage1_verdict": verdict,
            })
            escalated_rows.append({
                **rec,
                "escalation_reasons": reasons,
                "stage1_verdict": verdict,
            })

    stage1_path = save_jsonl(dest / "veredictos_stage1.jsonl", stage1_rows, validate=False)
    escalated_path = save_jsonl(dest / "escalados_clef2.jsonl", escalated_rows, validate=True)

    return {
        "mode": "cascade_stage1",
        "model": referee.model_name,
        "total": len(validated),
        "closed_stage1": sum(1 for r in stage1_rows if not r["escalated"]),
        "escalated": len(escalated_rows),
        "stage1_verdicts_path": str(stage1_path),
        "escalated_path": str(escalated_path),
    }


def run_cascade_stage2(
    escalated_records: Sequence[dict[str, Any]],
    referee: ClaraClefReferee,
    *,
    out_dir: str | Path,
    images_by_caso: dict[str, Sequence[Any]] | None = None,
    image_root: str | Path | None = None,
) -> dict[str, Any]:
    """Ejecuta Stage 2 (G4/A100 con `clef-2`) únicamente sobre `escalados_clef2.jsonl`."""
    validated = validate_jsonl_records(escalated_records)
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    img_map = images_by_caso or {}

    stage2_rows: list[dict[str, Any]] = []
    for rec in validated:
        caso = rec["meta"]["caso"]
        verdict = referee.evaluate(
            rec,
            images=img_map.get(caso),
            image_root=image_root,
        )
        stage2_rows.append({
            "caso": caso,
            "partido": rec["meta"]["partido"],
            "tarea": rec["state"]["tarea"],
            "resolved_by": referee.model_name,
            "escalation_reasons": list(rec.get("escalation_reasons") or []),
            "stage1_verdict": rec.get("stage1_verdict"),
            "stage2_verdict": verdict,
        })

    out_path = save_jsonl(dest / "veredictos_clef2.jsonl", stage2_rows, validate=False)
    return {
        "mode": "cascade_stage2",
        "model": referee.model_name,
        "processed": len(stage2_rows),
        "stage2_verdicts_path": str(out_path),
    }


def merge_cascade_verdicts(
    stage1_rows: Sequence[dict[str, Any]],
    stage2_rows: Sequence[dict[str, Any]],
    *,
    out_path: str | Path,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Combina Stage 1 y Stage 2 en `clef_verdicts_final.jsonl` con trazabilidad completa."""
    s2_by_caso: dict[str, dict[str, Any]] = {}
    for row in stage2_rows:
        caso = str(row["caso"])
        if caso in s2_by_caso:
            raise ValueError(f"Caso duplicado en Stage 2: {caso!r}")
        s2_by_caso[caso] = row

    final_rows: list[dict[str, Any]] = []
    seen_casos: set[str] = set()
    missing_escalated: list[str] = []

    for s1 in stage1_rows:
        caso = str(s1["caso"])
        seen_casos.add(caso)
        s1_verdict = s1.get("stage1_verdict")
        reasons = list(s1.get("escalation_reasons") or [])

        if not s1.get("escalated"):
            assert isinstance(s1_verdict, dict)
            final_rows.append({
                "caso": caso,
                "partido": s1["partido"],
                "tarea": s1["tarea"],
                "resolved_by": s1.get("resolved_by") or s1_verdict.get("model") or "clef-flash",
                "escalation_reasons": [],
                "sugerencia_clara": s1_verdict["sugerencia_clara"],
                "probabilities": s1_verdict["probabilities"],
                "final_verdict": s1_verdict,
                "stage1_probabilities": s1_verdict["probabilities"],
                "stage1_verdict": s1_verdict,
                "stage2_probabilities": None,
                "stage2_verdict": None,
            })
            continue

        s2 = s2_by_caso.get(caso)
        if s2 is None:
            missing_escalated.append(caso)
            if allow_partial:
                final_rows.append({
                    "caso": caso,
                    "partido": s1["partido"],
                    "tarea": s1["tarea"],
                    "resolved_by": None,
                    "escalation_reasons": reasons,
                    "sugerencia_clara": "pendiente_stage2",
                    "probabilities": s1_verdict["probabilities"] if isinstance(s1_verdict, dict) else None,
                    "final_verdict": None,
                    "stage1_probabilities": s1_verdict["probabilities"] if isinstance(s1_verdict, dict) else None,
                    "stage1_verdict": s1_verdict,
                    "stage2_probabilities": None,
                    "stage2_verdict": None,
                })
            continue

        s2_verdict = s2["stage2_verdict"]
        s1_v = s1_verdict if isinstance(s1_verdict, dict) else s2.get("stage1_verdict")
        merged_reasons = reasons or list(s2.get("escalation_reasons") or [])
        final_rows.append({
            "caso": caso,
            "partido": s1["partido"],
            "tarea": s1["tarea"],
            "resolved_by": s2.get("resolved_by") or s2_verdict.get("model") or "clef-2",
            "escalation_reasons": merged_reasons,
            "sugerencia_clara": s2_verdict["sugerencia_clara"],
            "probabilities": s2_verdict["probabilities"],
            "final_verdict": s2_verdict,
            "stage1_probabilities": s1_v["probabilities"] if isinstance(s1_v, dict) else None,
            "stage1_verdict": s1_v,
            "stage2_probabilities": s2_verdict["probabilities"],
            "stage2_verdict": s2_verdict,
        })

    if missing_escalated and not allow_partial:
        raise ValueError(
            f"Faltan {len(missing_escalated)} casos escalados en Stage 2: {missing_escalated[:5]}"
        )

    # Incluir cualquier caso presente solo en Stage 2 (si se invocó merge sobre subconjuntos)
    for caso, s2 in s2_by_caso.items():
        if caso in seen_casos:
            continue
        s2_verdict = s2["stage2_verdict"]
        s1_v = s2.get("stage1_verdict")
        final_rows.append({
            "caso": caso,
            "partido": s2["partido"],
            "tarea": s2["tarea"],
            "resolved_by": s2.get("resolved_by") or s2_verdict.get("model") or "clef-2",
            "escalation_reasons": list(s2.get("escalation_reasons") or []),
            "sugerencia_clara": s2_verdict["sugerencia_clara"],
            "probabilities": s2_verdict["probabilities"],
            "final_verdict": s2_verdict,
            "stage1_probabilities": s1_v["probabilities"] if isinstance(s1_v, dict) else None,
            "stage1_verdict": s1_v,
            "stage2_probabilities": s2_verdict["probabilities"],
            "stage2_verdict": s2_verdict,
        })

    dest = save_jsonl(out_path, final_rows, validate=False)
    by_model: dict[str, int] = {}
    for row in final_rows:
        m = str(row.get("resolved_by") or "pending")
        by_model[m] = by_model.get(m, 0) + 1

    return {
        "mode": "merge",
        "total": len(final_rows),
        "resolved_by_counts": by_model,
        "missing_escalated": missing_escalated,
        "final_verdicts_path": str(dest),
    }


def run_single_model_queue(
    records: Sequence[dict[str, Any]],
    referee: ClaraClefReferee,
    *,
    out_path: str | Path,
    mode_label: str,
    images_by_caso: dict[str, Sequence[Any]] | None = None,
    image_root: str | Path | None = None,
) -> dict[str, Any]:
    """Ejecuta toda la cola con un único modelo (`flash_only` o `clef2_only`)."""
    validated = validate_jsonl_records(records)
    img_map = images_by_caso or {}

    final_rows: list[dict[str, Any]] = []
    for rec in validated:
        caso = rec["meta"]["caso"]
        verdict = referee.evaluate(
            rec,
            images=img_map.get(caso),
            image_root=image_root,
        )
        is_flash = referee.model_name == "clef-flash"
        final_rows.append({
            "caso": caso,
            "partido": rec["meta"]["partido"],
            "tarea": rec["state"]["tarea"],
            "resolved_by": referee.model_name,
            "escalation_reasons": [],
            "sugerencia_clara": verdict["sugerencia_clara"],
            "probabilities": verdict["probabilities"],
            "final_verdict": verdict,
            "stage1_probabilities": verdict["probabilities"] if is_flash else None,
            "stage1_verdict": verdict if is_flash else None,
            "stage2_probabilities": None if is_flash else verdict["probabilities"],
            "stage2_verdict": None if is_flash else verdict,
        })

    dest = save_jsonl(out_path, final_rows, validate=False)
    return {
        "mode": mode_label,
        "model": referee.model_name,
        "total": len(final_rows),
        "final_verdicts_path": str(dest),
    }


def _build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Orquestador en cascada asíncrona Cloudflare Clef (clef-flash L4 -> clef-2 G4/A100)"
    )
    ap.add_argument(
        "--mode",
        required=True,
        choices=CASCADE_MODES,
        help="Modo de ejecución (nunca carga clef-flash y clef-2 simultáneamente).",
    )
    ap.add_argument("--input", help="JSONL de entrada (casos clara_clef_v1 o escalados_clef2.jsonl)")
    ap.add_argument("--bundle-dir", help="Directorio del bundle Clef (requerido salvo en --mode merge)")
    ap.add_argument("--backbone-dir", default=None, help="Directorio local opcional del backbone HF")
    ap.add_argument("--out-dir", required=True, help="Directorio de salida")
    ap.add_argument("--image-root", default=None, help="Directorio raíz opcional para resolver image_refs relativos")
    ap.add_argument("--external-context", default=None, help="JSON/JSONL opcional con evidencia previa de track (fuera de state)")
    ap.add_argument("--stage1-verdicts", default=None, help="Ruta a veredictos_stage1.jsonl (para --mode merge)")
    ap.add_argument("--stage2-verdicts", default=None, help="Ruta a veredictos_clef2.jsonl (para --mode merge)")
    ap.add_argument("--allow-partial", action="store_true", help="Permite merge parcial si faltan casos de Stage 2")
    ap.add_argument("--device", default="cuda", help="Dispositivo PyTorch (default: cuda)")
    ap.add_argument("--confirm-threshold", type=float, default=DEFAULT_STAGE1_CONFIRM_THRESHOLD)
    ap.add_argument("--min-margin", type=float, default=DEFAULT_STAGE1_MIN_MARGIN)
    ap.add_argument(
        "--no-force-confusable",
        action="store_true",
        help="En vez de escalar siempre pares confusos, exige margen >= --confusable-min-margin",
    )
    ap.add_argument("--confusable-min-margin", type=float, default=DEFAULT_CONFUSABLE_MIN_MARGIN)
    return ap


def main(
    argv: list[str] | None = None,
    *,
    referee_factory: Callable[..., ClaraClefReferee] = ClaraClefReferee,
) -> int:
    args = _build_argparser().parse_args(argv)
    out_dir = Path(args.out_dir)

    if args.mode == "merge":
        s1_path = Path(args.stage1_verdicts or (out_dir / "veredictos_stage1.jsonl"))
        s2_path = Path(args.stage2_verdicts or (out_dir / "veredictos_clef2.jsonl"))
        s1_rows = load_jsonl(s1_path, validate=False)
        s2_rows = load_jsonl(s2_path, validate=False)
        summary = merge_cascade_verdicts(
            s1_rows,
            s2_rows,
            out_path=out_dir / "clef_verdicts_final.jsonl",
            allow_partial=args.allow_partial,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if not args.input or not args.bundle_dir:
        raise SystemExit(f"ERROR: --mode {args.mode} requiere --input y --bundle-dir.")

    records = load_jsonl(args.input, validate=True)
    with referee_factory(
        args.bundle_dir,
        device=args.device,
        backbone_dir=args.backbone_dir,
    ) as referee:
        if args.mode == "cascade_stage1":
            ext_ctx = load_external_context(args.external_context)
            summary = run_cascade_stage1(
                records,
                referee,
                out_dir=out_dir,
                external_context=ext_ctx,
                image_root=args.image_root,
                confirm_threshold=args.confirm_threshold,
                min_margin=args.min_margin,
                force_escalate_confusable=not args.no_force_confusable,
                confusable_min_margin=args.confusable_min_margin,
            )
        elif args.mode == "cascade_stage2":
            summary = run_cascade_stage2(
                records,
                referee,
                out_dir=out_dir,
                image_root=args.image_root,
            )
        elif args.mode in ("flash_only", "clef2_only"):
            summary = run_single_model_queue(
                records,
                referee,
                out_path=out_dir / "clef_verdicts_final.jsonl",
                mode_label=args.mode,
                image_root=args.image_root,
            )
        else:  # pragma: no cover
            raise SystemExit(f"Modo desconocido: {args.mode}")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
