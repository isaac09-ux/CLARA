"""vlm_gate.py — Compuerta de escalamiento al juez VLM por margen entre beams y entropía local.

Sustituye cualquier regla fija de llamado al VLM por un criterio probabilístico global:
  - Calcula `beam_margin = log_p(beam_1) - log_p(beam_2)` y la entropía local de Shannon
    en los changepoints donde `beam_1` y `beam_2` difieren.
  - Si `beam_margin >= threshold`: acepta `beam_1` directamente (`escalate_to_vlm=False`)
    sin invocar al VLM.
  - Si `beam_margin < threshold`: aísla la ventana temporal mínima de discrepancia (p. ej.
    posible roce de bloqueo en la red o doble toque), construye el paquete compatible con
    el contrato existente de `video_judge.py` (`validar_dictamen`), despacha opcionalmente
    a través de un `judge_fn` inyectable y re-ancla el decodificador global con el dictamen.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .config import VlmGateConfig
from .interaction_scorer import ChangepointScores
from .rally_decoder import AnchorConstraint, DecodedRally, RallyDecoder, RallyStep


@dataclass(frozen=True)
class DiscrepancyWindow:
    """Ventana temporal mínima de desacuerdo entre `beam_1` y `beam_2` para el juez VLM."""
    rally_id: int
    window_id: str
    center_frame: int
    start_frame: int
    end_frame: int
    clip_start_s: float
    clip_end_s: float
    discrepancy_cp_indices: tuple[int, ...]
    primary_cp_index: int
    beam_margin: float
    local_entropy: float
    beam_1_hypotheses: tuple[str, ...]
    beam_2_hypotheses: tuple[str, ...]
    video_judge_payload: dict[str, Any]


@dataclass(frozen=True)
class VlmGateDecision:
    """Decisión completa de la compuerta VLM por entropía para un rally."""
    rally_id: int
    beam_margin: float
    max_discrepancy_entropy: float
    escalate_to_vlm: bool
    discrepancy_window: DiscrepancyWindow | None
    decoded_rally: DecodedRally
    vlm_verdict: dict[str, Any] | None = None
    vlm_validation_error: str | None = None
    reanchored: bool = False
    disagreeing_cp_indices: tuple[int, ...] = field(default_factory=tuple)


def _format_step(step: RallyStep) -> str:
    return f"f{step.frame_idx}:{step.entity_id}:{step.action}"


def _build_discrepancy_window(
    decoded: DecodedRally,
    rally_scores: list[ChangepointScores],
    disagree_indices: list[int],
    fps: float,
    cfg: VlmGateConfig,
) -> DiscrepancyWindow:
    assert decoded.best_beam is not None and decoded.second_beam is not None
    b1 = decoded.best_beam
    b2 = decoded.second_beam

    # Elegir el changepoint de mayor entropía local entre los que discrepan
    primary_idx = max(
        disagree_indices,
        key=lambda i: rally_scores[i].entropy if i < len(rally_scores) else 0.0,
    )
    frames = [b1.steps[i].frame_idx for i in disagree_indices]
    pad_f = max(1, int(round(cfg.clip_pad_s * fps)))
    start_f = max(0, min(frames) - pad_f)
    end_f = max(frames) + pad_f
    center_f = b1.steps[primary_idx].frame_idx
    clip_start_s = round(start_f / float(fps), 3)
    clip_end_s = round(end_f / float(fps), 3)
    local_ent = (
        rally_scores[primary_idx].entropy
        if primary_idx < len(rally_scores) else 0.0
    )

    h1 = tuple(_format_step(b1.steps[i]) for i in disagree_indices)
    h2 = tuple(_format_step(b2.steps[i]) for i in disagree_indices)
    wid = f"sonda_r{decoded.rally_id}_f{center_f}"

    # Contrato compatible con `video_judge.py` (ventana tipo sonda + candidatos 3D)
    primary_scores = rally_scores[primary_idx]
    cp = primary_scores.changepoint
    cand_rows = [
        {
            "track_id": c.track_id,
            "player_id": c.player_id,
            "action": c.action.lower(),
            "prob": round(c.prob, 4),
            "dist_3d_m": c.dist_3d_m,
        }
        for c in primary_scores.candidates[:5]
        if c.track_id is not None
    ]
    payload: dict[str, Any] = {
        "window_id": wid,
        "tipo": "sonda",
        "frame": center_f,
        "start_frame": start_f,
        "end_frame": end_f,
        "clip_window_s": [clip_start_s, clip_end_s],
        "ball_pos_3d": list(cp.pos_3d),
        "ball_court_x": round(cp.pos_3d[0], 3),
        "ball_court_y": round(cp.pos_3d[1], 3),
        "ball_z_m": round(cp.pos_3d[2], 3),
        "beam_margin": decoded.beam_margin,
        "local_entropy": round(local_ent, 4),
        "beam_1_hypotheses": list(h1),
        "beam_2_hypotheses": list(h2),
        "candidates": cand_rows,
    }

    return DiscrepancyWindow(
        rally_id=decoded.rally_id,
        window_id=wid,
        center_frame=center_f,
        start_frame=start_f,
        end_frame=end_f,
        clip_start_s=clip_start_s,
        clip_end_s=clip_end_s,
        discrepancy_cp_indices=tuple(disagree_indices),
        primary_cp_index=primary_idx,
        beam_margin=decoded.beam_margin,
        local_entropy=round(local_ent, 4),
        beam_1_hypotheses=h1,
        beam_2_hypotheses=h2,
        video_judge_payload=payload,
    )


def _validate_vlm_verdict(verdict: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Valida el dictamen usando el contrato estricto de `video_judge.validar_dictamen`."""
    try:
        from video_judge import validar_dictamen
    except ImportError:
        try:
            from src.video_judge import validar_dictamen  # type: ignore[no-redef]
        except ImportError:
            # Respaldo de contrato idéntico si el paquete se importa aislado
            if not isinstance(verdict, dict) or type(verdict.get("contact")) is not bool:
                return None, "dictamen_invalido"
            return verdict, None
    return validar_dictamen(verdict)


def _verdict_to_anchor(
    verdict: dict[str, Any],
    discrepancy: DiscrepancyWindow,
    decoded: DecodedRally,
    cfg: VlmGateConfig,
) -> AnchorConstraint:
    """Convierte el dictamen validado del VLM en una restricción de re-anclaje."""
    contact = bool(verdict["contact"])
    raw_action = str(verdict.get("action") or "none").upper()
    action = None if (not contact or raw_action == "NONE") else raw_action

    # Si el VLM coincide en acción con uno de los dos beams rivales, heredar equipo/entidad
    team: str | None = None
    entity_id: str | None = None
    if contact and action is not None and decoded.best_beam and decoded.second_beam:
        idx = discrepancy.primary_cp_index
        s1 = decoded.best_beam.steps[idx]
        s2 = decoded.second_beam.steps[idx]
        if s1.action == action and s2.action != action:
            team = s1.team
            entity_id = s1.entity_id if not s1.is_occluded else None
        elif s2.action == action and s1.action != action:
            team = s2.team
            entity_id = s2.entity_id if not s2.is_occluded else None

    return AnchorConstraint(
        contact=contact,
        action=action,
        team=team,
        entity_id=entity_id,
        log_boost=cfg.vlm_anchor_log_boost,
    )


class VlmEntropyGate:
    """Compuerta probabilística que decide cuándo escalar un rally ambiguo al juez VLM."""

    def __init__(self, config: VlmGateConfig | None = None):
        self.config = config or VlmGateConfig()

    def evaluate(
        self,
        decoded: DecodedRally,
        rally_scores: list[ChangepointScores],
        *,
        fps: float = 60.0,
        net_y: float = 9.0,
        decoder: RallyDecoder | None = None,
        judge_fn: Callable[[DiscrepancyWindow], dict[str, Any]] | None = None,
    ) -> VlmGateDecision:
        """Evalúa `beam_margin` y entropía local; escala y re-ancla si hay ambigüedad."""
        cfg = self.config
        if decoded.best_beam is None:
            return VlmGateDecision(
                rally_id=decoded.rally_id,
                beam_margin=decoded.beam_margin,
                max_discrepancy_entropy=0.0,
                escalate_to_vlm=False,
                discrepancy_window=None,
                decoded_rally=decoded,
            )

        b1 = decoded.best_beam
        b2 = decoded.second_beam
        disagree: list[int] = []
        if b2 is not None and len(b1.steps) == len(b2.steps):
            for i, (s1, s2) in enumerate(zip(b1.steps, b2.steps)):
                if s1.entity_id != s2.entity_id or s1.action != s2.action:
                    disagree.append(i)

        disagree_entropies = [
            rally_scores[i].entropy for i in disagree if i < len(rally_scores)
        ]
        max_ent = max(disagree_entropies) if disagree_entropies else (
            max((s.entropy for s in rally_scores), default=0.0)
        )

        # Regla principal de la compuerta:
        #   - beam_margin >= threshold → acepta beam_1 directamente sin invocar al VLM
        #   - beam_margin < threshold  → escala aislando la ventana exacta de discrepancia
        escalate = decoded.beam_margin < cfg.beam_margin_threshold
        if not escalate:
            return VlmGateDecision(
                rally_id=decoded.rally_id,
                beam_margin=decoded.beam_margin,
                max_discrepancy_entropy=round(max_ent, 4),
                escalate_to_vlm=False,
                discrepancy_window=None,
                decoded_rally=decoded,
                disagreeing_cp_indices=tuple(disagree),
            )

        if not disagree and b1.steps:
            # Si ambos beams coinciden en índices pero el margen sigue bajo, enfocar max entropía
            disagree = [max(range(len(b1.steps)), key=lambda i: rally_scores[i].entropy)]

        window = _build_discrepancy_window(decoded, rally_scores, disagree, fps, cfg)

        # Despacho al juez VLM (inyectado en tests o remoto explícito) + re-anclaje global
        if judge_fn is None:
            return VlmGateDecision(
                rally_id=decoded.rally_id,
                beam_margin=decoded.beam_margin,
                max_discrepancy_entropy=round(max_ent, 4),
                escalate_to_vlm=True,
                discrepancy_window=window,
                decoded_rally=decoded,
                disagreeing_cp_indices=tuple(disagree),
            )

        raw_verdict = judge_fn(window)
        validated, err = _validate_vlm_verdict(raw_verdict)
        if validated is None:
            return VlmGateDecision(
                rally_id=decoded.rally_id,
                beam_margin=decoded.beam_margin,
                max_discrepancy_entropy=round(max_ent, 4),
                escalate_to_vlm=True,
                discrepancy_window=window,
                decoded_rally=decoded,
                vlm_verdict=None,
                vlm_validation_error=err,
                reanchored=False,
                disagreeing_cp_indices=tuple(disagree),
            )

        active_decoder = decoder or RallyDecoder()
        anchor = _verdict_to_anchor(validated, window, decoded, cfg)
        redecoded = active_decoder.decode_rally(
            rally_scores,
            rally_id=decoded.rally_id,
            fps=fps,
            net_y=net_y,
            anchors={window.primary_cp_index: anchor},
        )
        return VlmGateDecision(
            rally_id=decoded.rally_id,
            beam_margin=redecoded.beam_margin,
            max_discrepancy_entropy=round(max_ent, 4),
            escalate_to_vlm=True,
            discrepancy_window=window,
            decoded_rally=redecoded,
            vlm_verdict=validated,
            vlm_validation_error=None,
            reanchored=True,
            disagreeing_cp_indices=tuple(disagree),
        )
