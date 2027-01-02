#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# launch_match_g2_24.sh — Lanza una VM Spot NVIDIA dual-L4 (g2-standard-24:
# 2x NVIDIA L4 48 GB VRAM + 24 vCPUs + 96 GB RAM + 2x Local SSD NVMe)
# para correr CLARA completo dentro de la misma máquina (cero sync entre regiones).
#
# Distribución automática dentro del contenedor (--gpus all):
#   - GPU 0 (cuda:0): YOLO26x-Pose TensorRT FP16 rectangular (736x1280 en 1080p)
#                     con batch estático en GPU (B=4 por defecto, 0 frames saltados).
#   - GPU 1 (cuda:1): VBallNetV4c (ORT CUDA device_id=1), Deep OC-SORT ReID / aux,
#                     ViT y renderizado h264_nvenc (-gpu 1).
#   - CPU (24 vCPUs): Decode asíncrono, ByteTrack/Deep OC-SORT desacoplado y
#                     analítica frame a frame (equipo propio y rival).
#
# Uso:
#   BUCKET=clara-scouting-gen-lang-client-0253000117 \
#     ./scripts/gcp/launch_match_g2_24.sh <MATCH_ID> [DRIVE_PATH] [START_S] [END_S] [EXTRA_ARGS]
#
# Ejemplo con checkpoint preproc existente (DRIVE_PATH opcional):
#   BUCKET=clara-scouting-gen-lang-client-0253000117 ZONE=us-central1-a \
#     ./scripts/gcp/launch_match_g2_24.sh smoke_20261010
#
# Ejemplo con A/B de paridad y FPS en la misma g2-standard-24:
#   BUCKET=clara-scouting-gen-lang-client-0253000117 BENCHMARK_L4=1 \
#     ./scripts/gcp/launch_match_g2_24.sh smoke_20261010
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-24}"
export CLARA_VBALLNET_COMPACT="${CLARA_VBALLNET_COMPACT:-1}"
export DEFAULT_EXTRA_ARGS="${DEFAULT_EXTRA_ARGS:---mode scouting --imgsz 1280 --pose yolo --yolo-half --yolo-trt --yolo-trt-rect --yolo-trt-batch 4 --ball-detector vballnet --vballnet-model /mnt/scratch/modelos/balon/VballNetV4c_seq9_grayscale_20260908_213829.onnx --vballnet-pred-step 1 --vballnet-trt --vballnet-batch 4 --stride 1 --id-max-workers 16}"

if [[ $# -eq 1 ]]; then
  exec "${SCRIPT_DIR}/launch_match.sh" "$1" ""
fi
exec "${SCRIPT_DIR}/launch_match.sh" "$@"
