#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# launch_match_l4_max.sh — Exprime al máximo UNA SOLA NVIDIA L4 (g2-standard-8
# o g2-standard-16) sin pérdida de precisión ni atribución de jugadoras:
#   - YOLO26x-Pose TensorRT FP16 rectangular (736x1280 en 1080p: -42.5% FLOPs,
#     misma escala 2/3 por jugadora) + batch estático 4 directo (0 syncs Ultralytics)
#   - VBallNetV4c TensorRT nativo estrictamente FP32 (sin FP16/TF32) + batch 4
#     de ventanas deslizantes (pred_step=1 exacto, CUDA Stream dedicado Hyper-Q)
#   - ByteTrack / Deep OC-SORT en hilo CPU desacoplado (orden estricto 0..N-1)
#   - Video anotado con OpenCV directo + prefetch + h264_nvenc por hardware
#
# Uso:
#   BUCKET=clara-scouting-gen-lang-client-0253000117 \
#     ./scripts/gcp/launch_match_l4_max.sh <MATCH_ID> [DRIVE_PATH] [START_S] [END_S] [EXTRA_ARGS]
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-8}"
export CLARA_VBALLNET_COMPACT="${CLARA_VBALLNET_COMPACT:-1}"
export DEFAULT_EXTRA_ARGS="${DEFAULT_EXTRA_ARGS:---mode scouting --imgsz 1280 --min-track-samples 60 --pose yolo --person-model yolo26x-pose.pt --yolo-half --yolo-trt --yolo-trt-rect --yolo-trt-batch 4 --ball-detector vballnet --vballnet-model /mnt/scratch/modelos/balon/VballNetV4c_seq9_grayscale_20260908_213829.onnx --vballnet-pred-step 1 --vballnet-trt --vballnet-batch 4 --stride 1 --id-max-workers 12}"

if [[ $# -eq 1 ]]; then
  exec "${SCRIPT_DIR}/launch_match.sh" "$1" ""
fi
exec "${SCRIPT_DIR}/launch_match.sh" "$@"
