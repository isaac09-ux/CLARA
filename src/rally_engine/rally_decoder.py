"""rally_decoder.py — Decodificador global Viterbi / Top-K Beam Search con gramática FIVB.

Sustituye cualquier FSM determinista y greedy toque-por-toque por una decodificación
secuencial global sobre todo el rally que retorna los Top-K beams (`K >= 2`) con sus
log-probabilidades acumuladas y desglose por changepoint.

Reglas FIVB codificadas en el espacio de estados y transiciones:
  - Estado: `(team_in_possession, touch_count_0_to_3, last_action, last_player_id,
             ball_side, rally_over, fault_reason, libero_front_set_team)`
  - Máximo 3 toques por equipo (4.º toque → falta `four_hits` / fin de rally).
  - El bloqueo (`BLOCK`) NO consume el toque 1 (`touch_count = 0`) y permite que la
    misma jugadora realice el toque 1 siguiente sin penalización de doble toque.
  - El cruce de red reinicia el contador de toques para el equipo receptor.
  - Doble contacto consecutivo por la misma jugadora penalizado/prohibido (salvo tras
    bloqueo o en primer contacto defensivo simultáneo dentro de la ventana de gracia).
  - Restricciones del líbero:
      1) Ataque del líbero por encima del borde superior de la red (`z > net_height_m`).
      2) Colocada de dedos del líbero desde la zona delantera (≤ 3.0 m de la red) seguida
         de ataque de compañera por encima del borde superior de la red.
  - Recuperación retroactiva de oclusiones (`OCCLUDED_TOUCH`): permite insertar/atribuir
    un toque oculto penalizado moderadamente cuando el contexto previo y posterior del
    rally hace que ese toque intermedio tenga mayor probabilidad global que una falta falsa.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

from .config import RallyDecoderConfig
from .interaction_scorer import (
    ACTION_FLOOR_BOUNCE,
    ACTION_NET_TOUCH,
    ChangepointScores,
    ENTITY_NONE_FLOOR,
    ENTITY_NONE_NET,
    InteractionCandidate,
)

ENTITY_OCCLUDED_PREFIX = "OCCLUDED_"
ACTION_OCCLUDED = "OCCLUDED_TOUCH"


@dataclass(frozen=True)
class FivbState:
    """Estado mínimo FIVB del rally tras un changepoint."""
    team_in_possession: str | None = None    # "A", "B" o None
    touch_count: int = 0                     # 0..3 (4 = falta de 4 toques)
    last_action: str | None = None
    last_player_id: str | None = None
    ball_side: str | None = None             # "A" (y < net_y) o "B" (y >= net_y)
    rally_over: bool = False
    fault_reason: str | None = None
    libero_front_set_team: str | None = None
    last_frame: int | None = None

    def pruning_key(self) -> tuple:
        return (
            self.team_in_possession,
            self.touch_count,
            self.last_action,
            self.last_player_id,
            self.rally_over,
            self.fault_reason,
            self.libero_front_set_team,
        )


@dataclass(frozen=True)
class AnchorConstraint:
    """Ancla externa (p. ej. veredicto del juez VLM) para re-decodificar un changepoint."""
    contact: bool
    action: str | None = None          # p. ej. "BLOCK", "ATTACK", "SET", None
    team: str | None = None            # "A", "B" o None
    entity_id: str | None = None       # entidad específica si se conoce
    log_boost: float = 4.5


@dataclass(frozen=True)
class RallyStep:
    """Asignación decodificada en un changepoint dentro de un beam completo."""
    cp_index: int
    frame_idx: int
    entity_id: str                     # "T<id>", "OCCLUDED_<team>", "NONE_NET", "NONE_FLOOR"
    track_id: int | None
    player_id: str | None
    team: str | None                   # "A", "B" o None
    action: str
    is_occluded: bool
    is_libero: bool
    emission_log_prob: float
    transition_log_prob: float
    contact_prob: float
    state_after: FivbState
    dist_3d_m: float | None = None


@dataclass(frozen=True)
class RallyBeam:
    """Secuencia completa decodificada para todo un rally."""
    steps: tuple[RallyStep, ...]
    total_log_prob: float
    final_state: FivbState
    has_fault: bool = False
    fault_reason: str | None = None

    def signature(self) -> tuple[tuple[str, str], ...]:
        return tuple((s.entity_id, s.action) for s in self.steps)


@dataclass(frozen=True)
class DecodedRally:
    """Resultado global del decodificador Top-K para un rally."""
    rally_id: int
    beams: list[RallyBeam]
    beam_margin: float                 # log_p(beam_1) - log_p(beam_2)
    changepoint_entropies: list[float] = field(default_factory=list)
    reanchored: bool = False

    @property
    def best_beam(self) -> RallyBeam | None:
        return self.beams[0] if self.beams else None

    @property
    def second_beam(self) -> RallyBeam | None:
        return self.beams[1] if len(self.beams) > 1 else None


# ─── Gramática FIVB y funciones de transición ──────────────────────────────

def _ball_side_at(y_m: float, net_y: float) -> str:
    return "A" if float(y_m) < float(net_y) else "B"


def _expand_candidates(
    scores: ChangepointScores,
    prev_state: FivbState,
    net_y: float,
    cfg: RallyDecoderConfig,
    max_player_cands: int = 10,
) -> list[tuple[InteractionCandidate, bool]]:
    """Genera el conjunto de candidatos `(cand, is_occluded)` para expandir un beam."""
    expanded: list[tuple[InteractionCandidate, bool]] = []
    seen: set[tuple[str, str]] = set()

    # 1. Top candidatos observados (jugadoras + siempre NONE_NET y NONE_FLOOR)
    player_added = 0
    for c in scores.candidates:
        key = (c.entity_id, c.action)
        if key in seen:
            continue
        if c.entity_id in (ENTITY_NONE_NET, ENTITY_NONE_FLOOR):
            expanded.append((c, False))
            seen.add(key)
        elif player_added < max_player_cands:
            expanded.append((c, False))
            seen.add(key)
            player_added += 1

    # Garantizar presencia de NONE_NET y NONE_FLOOR
    for ent, act, pr in (
        (ENTITY_NONE_NET, ACTION_NET_TOUCH, scores.none_net_prob),
        (ENTITY_NONE_FLOOR, ACTION_FLOOR_BOUNCE, scores.none_floor_prob),
    ):
        if (ent, act) not in seen:
            lp = math.log(max(pr, 1e-9))
            expanded.append((InteractionCandidate(
                entity_id=ent, track_id=None, player_id=None, side=None,
                is_libero=False, action=act, prob=pr, log_prob=lp,
            ), False))
            seen.add((ent, act))

    # 2. Candidatos de recuperación retroactiva de oclusiones (`OCCLUDED_TOUCH`)
    #    Bayesiano respecto a la masa visual no explicada `(1 - top_player_prob)`:
    #      - Con visibilidad baja (`top_player_prob < 0.35`), la penalización es moderada
    #        y el contexto global recupera el toque oculto sin falta falsa.
    #      - Con una jugadora claramente visible (`top_player_prob ~ 0.99`), `log(1 - p)`
    #        impide inventar un fantasma oculto para encubrir una falta FIVB visible.
    low_vis_factor = max(0.0, 1.0 - (scores.top_player_prob / 0.50))
    unexplained_mass = max(1.0 - float(scores.top_player_prob), 1e-6)
    occ_logp = (
        cfg.occluded_touch_log_penalty
        + cfg.occluded_low_vis_bonus * low_vis_factor
        + math.log(unexplained_mass)
    )
    occ_prob = min(0.45, max(1e-6, math.exp(min(0.0, occ_logp))))

    cp_side = _ball_side_at(scores.changepoint.pos_3d[1], net_y)
    occ_teams = {cp_side}
    if prev_state.team_in_possession in ("A", "B"):
        occ_teams.add(prev_state.team_in_possession)

    for team in sorted(occ_teams):
        # Elegir acciones naturales para un toque ocluido (especialmente SET intermedio o DIG/RECEPTION)
        occ_actions = ("SET", "RECEPTION", "DIG", "ATTACK", "FREEBALL")
        for act in occ_actions:
            # Ligeramente mejor prior para SET cuando es el 2.º toque intermedio oculto
            act_adj = 0.15 if act == "SET" else -0.10
            ent_id = f"{ENTITY_OCCLUDED_PREFIX}{team}"
            cand = InteractionCandidate(
                entity_id=ent_id,
                track_id=None,
                player_id=None,
                side=team,
                is_libero=False,
                action=act,
                prob=occ_prob,
                log_prob=occ_logp + act_adj,
                dist_3d_m=None,
                alignment_score=0.0,
            )
            expanded.append((cand, True))

    return expanded


def _anchor_bonus(
    cand: InteractionCandidate,
    is_occluded: bool,
    anchor: AnchorConstraint | None,
) -> float:
    """Ajusta el log-score cuando existe un dictamen verificado del juez VLM en este paso."""
    if anchor is None:
        return 0.0
    is_player_contact = cand.entity_id not in (ENTITY_NONE_NET, ENTITY_NONE_FLOOR)
    if not anchor.contact:
        # El VLM confirmó que NO hubo contacto de jugadora (ej. balón tocó solo red o piso)
        return anchor.log_boost if not is_player_contact else -anchor.log_boost

    # El VLM confirmó contacto de jugadora
    if not is_player_contact:
        return -anchor.log_boost
    bonus = 0.5 * anchor.log_boost
    if anchor.entity_id is not None:
        bonus += anchor.log_boost if cand.entity_id == anchor.entity_id else -0.5 * anchor.log_boost
    if anchor.team is not None and cand.side is not None:
        bonus += 0.5 * anchor.log_boost if cand.side == anchor.team else -0.5 * anchor.log_boost
    if anchor.action is not None:
        target_act = anchor.action.upper()
        if cand.action == target_act:
            bonus += anchor.log_boost
        elif target_act != "NONE":
            bonus -= 0.6 * anchor.log_boost
    if is_occluded and anchor.entity_id is not None:
        bonus -= 0.5
    return bonus


def _transition(
    prev: FivbState,
    cand: InteractionCandidate,
    is_occluded: bool,
    scores: ChangepointScores,
    *,
    fps: float,
    net_y: float,
    cfg: RallyDecoderConfig,
) -> tuple[FivbState, float]:
    """Evalúa la transición FIVB `prev -> next_state` y su log-probabilidad de gramática."""
    cp = scores.changepoint
    ball_y = float(cp.pos_3d[1])
    ball_z = float(cp.pos_3d[2])
    cur_ball_side = _ball_side_at(ball_y, net_y)
    dist_net = abs(ball_y - float(net_y))
    dt_s = (
        (cp.frame_idx - prev.last_frame) / float(fps)
        if prev.last_frame is not None and fps > 0 else None
    )

    # Si el rally ya terminó (bote en piso o falta terminal)
    if prev.rally_over:
        if cand.entity_id == ENTITY_NONE_FLOOR:
            return FivbState(
                team_in_possession=prev.team_in_possession,
                touch_count=prev.touch_count,
                last_action=ACTION_FLOOR_BOUNCE,
                last_player_id=prev.last_player_id,
                ball_side=cur_ball_side,
                rally_over=True,
                fault_reason=prev.fault_reason,
                libero_front_set_team=None,
                last_frame=cp.frame_idx,
            ), -0.15
        return FivbState(
            team_in_possession=prev.team_in_possession,
            touch_count=prev.touch_count,
            last_action=cand.action,
            last_player_id=prev.last_player_id,
            ball_side=cur_ball_side,
            rally_over=True,
            fault_reason=prev.fault_reason,
            libero_front_set_team=None,
            last_frame=cp.frame_idx,
        ), -3.2

    # 1. Bote en el suelo -> fin limpio de rally
    if cand.entity_id == ENTITY_NONE_FLOOR:
        bonus = 0.25 if ball_z <= 0.45 else -1.5
        return FivbState(
            team_in_possession=prev.team_in_possession,
            touch_count=prev.touch_count,
            last_action=ACTION_FLOOR_BOUNCE,
            last_player_id=prev.last_player_id,
            ball_side=cur_ball_side,
            rally_over=True,
            fault_reason=None,
            libero_front_set_team=None,
            last_frame=cp.frame_idx,
        ), bonus

    # 2. Contacto con la red (`NONE_NET`) -> NO cambia posesión ni cuenta como toque
    if cand.entity_id == ENTITY_NONE_NET:
        net_pen = 0.15 if dist_net <= 1.25 else -1.8
        return FivbState(
            team_in_possession=prev.team_in_possession,
            touch_count=prev.touch_count,
            last_action=prev.last_action,
            last_player_id=prev.last_player_id,
            ball_side=cur_ball_side,
            rally_over=False,
            fault_reason=None,
            libero_front_set_team=prev.libero_front_set_team,
            last_frame=cp.frame_idx,
        ), net_pen

    # 3. Contacto de jugadora (visible u ocluida)
    team = cand.side if cand.side in ("A", "B") else cur_ball_side
    action = cand.action
    player_key = (
        cand.player_id or cand.entity_id
        if not is_occluded
        else f"{ENTITY_OCCLUDED_PREFIX}{team}_{cp.frame_idx}"
    )
    gw = float(cfg.action_grammar_weight)
    log_t = 0.0
    fault: str | None = None
    rally_over = False
    next_libero_front_set: str | None = None

    # 3a. Primer contacto del rally
    if prev.team_in_possession is None:
        if action == "SERVE":
            log_t += 0.85 * gw
        elif action in ("RECEPTION", "FREEBALL", "DIG"):
            log_t += 0.05 * gw
        elif action == "ATTACK":
            log_t -= 0.15 * gw
        elif action == "SET":
            log_t -= 0.55 * gw
        elif action == "BLOCK":
            log_t -= 0.90 * gw
        new_count = 0 if action == "BLOCK" else 1
        if cand.is_libero and action == "ATTACK" and ball_z > cfg.net_height_m:
            log_t += cfg.libero_illegal_attack_log_penalty
            fault = "libero_attack_above_net"
            rally_over = True
        return FivbState(
            team_in_possession=team,
            touch_count=new_count,
            last_action=action,
            last_player_id=player_key,
            ball_side=cur_ball_side,
            rally_over=rally_over,
            fault_reason=fault,
            libero_front_set_team=next_libero_front_set,
            last_frame=cp.frame_idx,
        ), log_t

    # 3b. Cambio de equipo (cruce de red) -> reinicia el contador de toques
    if team != prev.team_in_possession:
        if action == "SERVE":
            log_t -= 2.6 * gw

        # Verificación suave de cruce físico de red (excepto bloqueos pegados a la red)
        if action != "BLOCK" and prev.ball_side == cur_ball_side and dist_net > 1.5:
            log_t += cfg.net_cross_mismatch_penalty

        if action == "BLOCK":
            # Regla FIVB 14.4.1: el bloqueo NO cuenta como golpe del equipo (`touch_count = 0`)
            new_count = 0
            if prev.last_action in ("ATTACK", "FREEBALL", "SET"):
                log_t += (0.85 + cfg.same_side_block_bonus) * gw
            elif prev.last_action == "SERVE":
                # FIVB prohíbe bloquear el saque
                log_t -= 2.8 * gw
            else:
                log_t += 0.1 * gw
        else:
            new_count = 1
            if prev.last_action == "SERVE":
                if action == "RECEPTION":
                    log_t += 1.05 * gw
                elif action in ("DIG", "FREEBALL"):
                    log_t += 0.25 * gw
                elif action == "SET":
                    log_t -= 0.45 * gw
            elif prev.last_action == "ATTACK":
                if action in ("DIG", "RECEPTION"):
                    log_t += 0.90 * gw
                elif action == "FREEBALL":
                    log_t += 0.20 * gw
                elif action == "SET":
                    log_t -= 0.35 * gw
            elif prev.last_action == "BLOCK":
                if action in ("DIG", "RECEPTION", "ATTACK", "FREEBALL"):
                    log_t += 0.65 * gw
            elif prev.last_action in ("FREEBALL", "SET", "RECEPTION", "DIG"):
                if action in ("RECEPTION", "DIG", "FREEBALL"):
                    log_t += 0.65 * gw
                elif action == "ATTACK":
                    log_t += 0.25 * gw

        # Restricción de ataque del líbero por encima de la red (incluso en 1.er toque)
        if cand.is_libero and action == "ATTACK" and ball_z > cfg.net_height_m:
            log_t += cfg.libero_illegal_attack_log_penalty
            fault = "libero_attack_above_net"
            rally_over = True

        return FivbState(
            team_in_possession=team,
            touch_count=new_count,
            last_action=action,
            last_player_id=player_key,
            ball_side=cur_ball_side,
            rally_over=rally_over,
            fault_reason=fault,
            libero_front_set_team=None,
            last_frame=cp.frame_idx,
        ), log_t

    # 3c. Mismo equipo mantiene posesión
    if action == "SERVE":
        log_t -= 2.8 * gw
    elif action == "BLOCK":
        # No se bloquea el pase de la propia compañera
        log_t -= 2.4 * gw

    post_block_touch = (prev.last_action == "BLOCK" and prev.touch_count == 0)

    if post_block_touch:
        # Regla FIVB 14.4.2: tras bloqueo, el equipo aún tiene sus 3 toques completos
        # y la MISMA bloqueadora puede hacer el 1.er toque sin falta de doble contacto.
        new_count = 1
        if action in ("DIG", "RECEPTION", "SET", "FREEBALL", "ATTACK"):
            log_t += 0.75 * gw
    else:
        same_player = (
            not is_occluded
            and prev.last_player_id is not None
            and player_key == prev.last_player_id
        )
        # Regla FIVB 9.2.3.2: gracia de doble contacto consecutivo en 1.er golpe defensivo
        if (same_player and prev.touch_count == 1
                and prev.last_action in ("RECEPTION", "DIG")
                and dt_s is not None and dt_s <= cfg.defensive_first_double_grace_s):
            new_count = 1
            log_t -= 0.75
        else:
            new_count = prev.touch_count + 1
            if same_player:
                log_t += cfg.double_contact_log_penalty
                fault = "double_contact"
                rally_over = True

        # Regla FIVB 9.1: máximo 3 toques por equipo (4.º toque = falta)
        if new_count > 3:
            log_t += cfg.four_hits_log_penalty
            fault = "four_hits"
            rally_over = True

        # Gramática interna del equipo (toques 1 -> 2 -> 3)
        if not rally_over:
            if new_count == 2:
                if action == "SET":
                    log_t += 0.95 * gw
                elif action == "ATTACK":
                    log_t += 0.30 * gw  # ataque de 2.ª bola / finta de acomodadora
                elif action == "FREEBALL":
                    log_t += 0.15 * gw
                elif action in ("RECEPTION", "DIG"):
                    log_t -= 0.35 * gw
            elif new_count == 3:
                if action == "ATTACK":
                    log_t += 1.05 * gw
                elif action == "FREEBALL":
                    log_t += 0.50 * gw
                elif action == "SET":
                    log_t -= 0.55 * gw
                elif action in ("RECEPTION", "DIG"):
                    log_t -= 0.65 * gw

    # Reglas del líbero (FIVB 19.3.1.2 y 19.3.1.4)
    if cand.is_libero and action == "ATTACK" and ball_z > cfg.net_height_m:
        log_t += cfg.libero_illegal_attack_log_penalty
        fault = "libero_attack_above_net"
        rally_over = True
    elif cand.is_libero and action == "SET" and dist_net <= cfg.front_zone_m:
        # La colocada de dedos del líbero en zona de 3 m se marca en el estado:
        # solo es falta si el siguiente golpe es un ataque por encima de la red.
        next_libero_front_set = team
        log_t -= 0.30
    elif (prev.libero_front_set_team == team
          and action == "ATTACK" and ball_z > cfg.net_height_m):
        log_t += cfg.libero_front_set_log_penalty
        fault = "libero_front_zone_set"
        rally_over = True

    return FivbState(
        team_in_possession=team,
        touch_count=new_count,
        last_action=action,
        last_player_id=player_key,
        ball_side=cur_ball_side,
        rally_over=rally_over,
        fault_reason=fault,
        libero_front_set_team=next_libero_front_set,
        last_frame=cp.frame_idx,
    ), log_t


class RallyDecoder:
    """Decodificador global Top-K Beam Search / Viterbi sobre un rally completo."""

    def __init__(self, config: RallyDecoderConfig | None = None):
        self.config = config or RallyDecoderConfig()

    def decode_rally(
        self,
        rally_scores: list[ChangepointScores],
        *,
        rally_id: int = 0,
        fps: float = 60.0,
        net_y: float = 9.0,
        anchors: dict[int, AnchorConstraint] | None = None,
    ) -> DecodedRally:
        """Ejecuta Beam Search global y devuelve los Top-K beams (`K >= 2`)."""
        cfg = self.config
        if not rally_scores:
            return DecodedRally(
                rally_id=rally_id,
                beams=[],
                beam_margin=float("inf"),
                changepoint_entropies=[],
                reanchored=bool(anchors),
            )

        anchor_map = anchors or {}
        beam_width = max(int(cfg.beam_width), int(cfg.top_k), 4)
        top_k = max(2, int(cfg.top_k))

        # Cada entrada del beam: (total_log_prob, state, steps_list)
        beams: list[tuple[float, FivbState, list[RallyStep]]] = [
            (0.0, FivbState(), [])
        ]

        for cp_idx, scores in enumerate(rally_scores):
            next_beams: list[tuple[float, FivbState, list[RallyStep]]] = []
            anchor = anchor_map.get(cp_idx)
            for acc_lp, state, steps in beams:
                cands = _expand_candidates(scores, state, net_y, cfg)
                for cand, is_occ in cands:
                    next_state, trans_lp = _transition(
                        state, cand, is_occ, scores,
                        fps=fps, net_y=net_y, cfg=cfg,
                    )
                    anch_lp = _anchor_bonus(cand, is_occ, anchor)
                    emit_lp = float(cand.log_prob) + anch_lp
                    new_total = acc_lp + emit_lp + trans_lp
                    step = RallyStep(
                        cp_index=cp_idx,
                        frame_idx=scores.changepoint.frame_idx,
                        entity_id=cand.entity_id,
                        track_id=cand.track_id,
                        player_id=cand.player_id,
                        team=next_state.team_in_possession if cand.entity_id not in (ENTITY_NONE_NET, ENTITY_NONE_FLOOR) else None,
                        action=cand.action,
                        is_occluded=is_occ,
                        is_libero=cand.is_libero,
                        emission_log_prob=round(emit_lp, 4),
                        transition_log_prob=round(trans_lp, 4),
                        contact_prob=round(float(cand.prob), 4),
                        state_after=next_state,
                        dist_3d_m=cand.dist_3d_m,
                    )
                    next_beams.append((new_total, next_state, [*steps, step]))

            # Poda Top-K preservando al menos 2 historias por estado para no colapsar beam_2
            next_beams.sort(key=lambda item: -item[0])
            pruned: list[tuple[float, FivbState, list[RallyStep]]] = []
            state_counts: dict[tuple, int] = {}
            seen_sigs: set[tuple] = set()
            for item in next_beams:
                sig = tuple((s.entity_id, s.action) for s in item[2])
                if sig in seen_sigs:
                    continue
                skey = item[1].pruning_key()
                cnt = state_counts.get(skey, 0)
                if cnt >= 2:
                    continue
                seen_sigs.add(sig)
                state_counts[skey] = cnt + 1
                pruned.append(item)
                if len(pruned) >= beam_width:
                    break
            beams = pruned

        final_beams: list[RallyBeam] = [
            RallyBeam(
                steps=tuple(steps),
                total_log_prob=round(float(total_lp), 4),
                final_state=state,
                has_fault=state.fault_reason is not None,
                fault_reason=state.fault_reason,
            )
            for total_lp, state, steps in beams[:top_k]
        ]

        if len(final_beams) >= 2:
            beam_margin = round(final_beams[0].total_log_prob - final_beams[1].total_log_prob, 4)
        else:
            beam_margin = float("inf")

        return DecodedRally(
            rally_id=rally_id,
            beams=final_beams,
            beam_margin=beam_margin,
            changepoint_entropies=[s.entropy for s in rally_scores],
            reanchored=bool(anchors),
        )
