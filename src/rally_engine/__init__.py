"""rally_engine — Motor Balístico-Probabilístico 3D de Rally para CLARA.

Reemplaza a los módulos legados `touch_machine` y `touch_gate` con una arquitectura
desacoplada de cuatro etapas:
  1. `ballistics_3d`      — Ajuste parabólico por tramos 3D con gravedad g = 9.81 m/s².
  2. `interaction_scorer` — Atribución espacio-temporal Balón-Esqueleto (formas estáticas XLA).
  3. `rally_decoder`      — Decodificador global Viterbi / Top-K Beam Search con gramática FIVB.
  4. `vlm_gate`           — Compuerta de escalamiento al juez VLM por margen y entropía local.
"""
from .ballistics_3d import (
    BallisticsResult,
    Changepoint3D,
    MonocularCameraModel,
    detect_ballistic_changepoints,
    fit_coupled_two_arcs_3d,
    fit_single_arc_3d,
)
from .config import (
    BallisticsConfig,
    GRAVITY_MPS2,
    InteractionScorerConfig,
    MAX_PLAYERS,
    NUM_KEYPOINTS,
    RallyDecoderConfig,
    RallyEngineConfig,
    VlmGateConfig,
    WINDOW_FRAMES,
)
from .engine import RallyEngine, VERSION, run_rally_engine
from .interaction_scorer import (
    ACTION_FLOOR_BOUNCE,
    ACTION_NET_TOUCH,
    ChangepointScores,
    ENTITY_NONE_FLOOR,
    ENTITY_NONE_NET,
    InteractionCandidate,
    InteractionScorer,
    InteractionWindow,
    PLAYER_ACTIONS,
    build_interaction_window,
)
from .poses import canonical_poses, load_raw_tracks, load_raw_tracks_for_frames
from .rally_decoder import (
    ACTION_OCCLUDED,
    AnchorConstraint,
    DecodedRally,
    ENTITY_OCCLUDED_PREFIX,
    FivbState,
    RallyBeam,
    RallyDecoder,
    RallyStep,
)
from .vlm_gate import DiscrepancyWindow, VlmEntropyGate, VlmGateDecision

__all__ = [
    "ACTION_FLOOR_BOUNCE",
    "ACTION_NET_TOUCH",
    "ACTION_OCCLUDED",
    "AnchorConstraint",
    "BallisticsConfig",
    "BallisticsResult",
    "Changepoint3D",
    "ChangepointScores",
    "DecodedRally",
    "DiscrepancyWindow",
    "ENTITY_NONE_FLOOR",
    "ENTITY_NONE_NET",
    "ENTITY_OCCLUDED_PREFIX",
    "FivbState",
    "GRAVITY_MPS2",
    "InteractionCandidate",
    "InteractionScorer",
    "InteractionScorerConfig",
    "InteractionWindow",
    "MAX_PLAYERS",
    "MonocularCameraModel",
    "NUM_KEYPOINTS",
    "PLAYER_ACTIONS",
    "RallyBeam",
    "RallyDecoder",
    "RallyDecoderConfig",
    "RallyEngine",
    "RallyEngineConfig",
    "RallyStep",
    "VERSION",
    "VlmEntropyGate",
    "VlmGateConfig",
    "VlmGateDecision",
    "WINDOW_FRAMES",
    "build_interaction_window",
    "canonical_poses",
    "detect_ballistic_changepoints",
    "fit_coupled_two_arcs_3d",
    "fit_single_arc_3d",
    "load_raw_tracks",
    "load_raw_tracks_for_frames",
    "run_rally_engine",
]
