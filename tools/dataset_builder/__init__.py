"""tools/dataset_builder — Auto-etiquetado Set-of-Mark (SoM), fusión HITL y empaquetado de shards.

Componentes:
  - `build_som_labels.py` : micro-clips 2.0 s con audio + badges `[1]..[4]` Set-of-Mark,
                            juez VLM JSON cerrado, filtro FIVB, re-centrado y fusión HITL.
  - `pack_shards.py`      : split estricto por `match_id`, shards `.safetensors` (<=2048),
                            `manifest.parquet` (o `.jsonl`) y `vocab.json`.
"""
from .build_som_labels import (
    SOM_ALLOWED_ACTIONS,
    SOM_ALLOWED_MARKS,
    apply_hitl_overrides,
    build_som_labels,
    recenter_window_tensors,
    render_som_clip,
    validate_som_response,
)
from .pack_shards import (
    SHARD_TENSOR_KEYS,
    build_vocab_payload,
    pack_shards,
    split_matches_strict,
)

__all__ = [
    "SHARD_TENSOR_KEYS",
    "SOM_ALLOWED_ACTIONS",
    "SOM_ALLOWED_MARKS",
    "apply_hitl_overrides",
    "build_som_labels",
    "build_vocab_payload",
    "pack_shards",
    "recenter_window_tensors",
    "render_som_clip",
    "split_matches_strict",
    "validate_som_response",
]
