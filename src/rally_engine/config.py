"""Configuración tipada en unidades físicas (metros, segundos, log-probabilidades)
para el Motor Balístico-Probabilístico de Rally (`rally_engine`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

GRAVITY_MPS2: float = 9.81
WINDOW_FRAMES: int = 31          # T = 31 frames centrados en el changepoint (±15)
MAX_PLAYERS: int = 12            # N_max = 12 jugadoras (static shapes XLA/L4)
NUM_KEYPOINTS: int = 17          # COCO-17 (yolo26x-pose)


@dataclass(frozen=True)
class BallisticsConfig:
    """Parámetros físicos del ajuste parabólico por tramos 3D."""
    gravity_mps2: float = GRAVITY_MPS2
    net_height_m: float = 2.24             # Femenil FIVB (2.43 m varonil)
    default_player_height_m: float = 1.78  # Ancla de escala vertical sin intrínsecos
    default_hfov_deg: float = 65.0
    max_segment_gap_s: float = 1.2         # Hueco máximo dentro de un arco continuo
    half_window_s: float = 0.30            # Ventana a cada lado del candidato (~18f @ 60fps)
    min_half_window_obs: int = 5           # Mínimo de observaciones a cada lado
    min_contact_spacing_s: float = 0.18    # Separación mínima física entre rupturas
    min_impulse_mps: float = 1.20          # Impulso 3D mínimo (captura toques suaves/fintas)
    min_bic_gain: float = 18.0             # Mejora BIC mínima del modelo 2-arcos vs 1-arco
    min_f_ratio: float = 2.2               # Reducción relativa SSE0/SSE1 en píxeles
    sensor_noise_px: float = 1.2           # Ruido de medición VballNet (desv. estándar px)
    floor_bounce_max_z_m: float = 0.38
    net_band_m: float = 1.15
    soft_contact_max_impulse_mps: float = 4.5
    max_ball_z_m: float = 14.0
    irls_iters: int = 2


@dataclass(frozen=True)
class ModelConfig:
    """Hiperparámetros exactos de `InteractionScorerNet` (contrato train_interaction_scorer.py)."""
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 384
    n_spatial_layers: int = 2
    n_temporal_layers: int = 2
    dropout: float = 0.0
    window_frames: int = WINDOW_FRAMES
    max_players: int = MAX_PLAYERS
    ball_dim: int = 10
    player_dim: int = 78
    audio_dim: int = 4
    event_dim: int = 10
    num_who_classes: int = 15       # 0..11 jugadoras, 12=NONE_NET, 13=NONE_FLOOR, 14=FALSE_CP
    num_action_classes: int = 8     # 0..6 acciones de jugadora, 7=NONE


@dataclass(frozen=True)
class InteractionScorerConfig:
    """Parámetros del puntuador espacio-temporal Balón-Esqueleto (static shapes)."""
    backend: Literal[
        "biomechanical",
        "biomechanical_prior",
        "shadow",
        "neural",
        "cross_attention",
    ] = "biomechanical"
    window_frames: int = WINDOW_FRAMES
    max_players: int = MAX_PLAYERS
    num_keypoints: int = NUM_KEYPOINTS
    contact_subwindow_frames: int = 2      # ±2 cuadros alrededor del centro t=15
    kp_conf_min: float = 0.25
    sigma_hand_3d_m: float = 0.55          # Escala espacial 3D mano/antebrazo → balón
    sigma_body_3d_m: float = 0.85          # Escala respaldo torso/hombros → balón
    max_vertical_reach_margin_m: float = 0.65
    audio_onset_tol_s: float = 0.08
    audio_boost_logp: float = 0.65
    softmax_temperature: float = 1.0
    net_height_m: float = 2.24
    net_band_m: float = 1.15
    serve_baseline_m: float = 2.60
    none_net_prior_logp: float = -2.0
    none_floor_prior_logp: float = -2.2
    cross_attention_dim: int = 64
    cross_attention_heads: int = 4
    cross_attention_checkpoint: str | None = None
    scorer_weights: str | None = None
    neural_model: ModelConfig = field(default_factory=ModelConfig)


@dataclass(frozen=True)
class RallyDecoderConfig:
    """Parámetros del decodificador global Viterbi / Top-K Beam Search con reglas FIVB."""
    beam_width: int = 16
    top_k: int = 5
    rally_gap_s: float = 3.5
    net_height_m: float = 2.24
    front_zone_m: float = 3.0
    four_hits_log_penalty: float = -6.5
    double_contact_log_penalty: float = -5.5
    defensive_first_double_grace_s: float = 0.16
    libero_illegal_attack_log_penalty: float = -5.5
    libero_front_set_log_penalty: float = -4.5
    occluded_touch_log_penalty: float = -2.1
    occluded_low_vis_bonus: float = 1.1    # Se aplica cuando max_player_prob < 0.35
    same_side_block_bonus: float = 0.65
    net_cross_mismatch_penalty: float = -1.6
    action_grammar_weight: float = 1.0


@dataclass(frozen=True)
class VlmGateConfig:
    """Compuerta de escalamiento al juez VLM por margen entre beams y entropía local."""
    beam_margin_threshold: float = 1.5     # log_p(beam_1) - log_p(beam_2) mínimo
    local_entropy_threshold: float = 1.35  # Entropía de Shannon máxima aceptada sin VLM
    clip_pad_s: float = 1.25               # Margen a cada lado de la discrepancia
    vlm_anchor_log_boost: float = 4.5      # Fuerza de re-anclaje del dictamen VLM verificado
    enable_remote_dispatch: bool = False   # False por defecto: evita cobros no solicitados


@dataclass(frozen=True)
class RallyEngineConfig:
    """Configuración unificada del Motor Balístico-Probabilístico de Rally."""
    ballistics: BallisticsConfig = field(default_factory=BallisticsConfig)
    scorer: InteractionScorerConfig = field(default_factory=InteractionScorerConfig)
    decoder: RallyDecoderConfig = field(default_factory=RallyDecoderConfig)
    vlm_gate: VlmGateConfig = field(default_factory=VlmGateConfig)
    real_contact_prob_threshold: float = 0.55

    def to_dict(self) -> dict:
        return asdict(self)
