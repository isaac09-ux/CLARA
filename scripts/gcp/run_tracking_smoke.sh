#!/usr/bin/env bash
# Una sola corrida por invocación. Comparación opcional con el mismo código y video.
#   bash scripts/gcp/run_tracking_smoke.sh [deepocsort|bytetrack]
set -euo pipefail
tracker="${1:-deepocsort}"
if [[ $# -gt 1 || ! "$tracker" =~ ^(deepocsort|bytetrack)$ ]]; then
  echo "Uso: bash scripts/gcp/run_tracking_smoke.sh [deepocsort|bytetrack]" >&2
  exit 2
fi
cd "$(dirname "$0")/../.."
export PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project)}"
[[ -n "$PROJECT_ID" && "$PROJECT_ID" != "(unset)" ]] || { echo "Falta PROJECT_ID" >&2; exit 2; }
export BUCKET="${BUCKET:-clara-scouting-$PROJECT_ID}"
export REGION="${REGION:-us-central1}" REPO="${REPO:-clara-repo}" ZONE="${ZONE:-us-west1-a}"
export BENCHMARK_L4=0
match=smoke_20261010
model=balon/VballNetV4c_seq9_grayscale_20260908_213829.onnx
cal=${match}_cal.json
sha="$(git rev-parse HEAD)"
export IMAGE_TAG="tracking-${sha:0:12}"
export OUTPUT_SUFFIX="${tracker}_${sha:0:8}_$(date -u +%Y%m%dT%H%M%SZ)"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
# Usar exactamente el commit indicado, también para el script de arranque.
git archive "$sha" -- src scripts lucia_pipeline.py video_preprocessor.py match_report.py cloudbuild.yaml .dockerignore |
  tar -x -C "$work"
cd "$work"
for item in "preproc/${match}_clara.mp4" "modelos/$model" "modelos/$cal"; do
  gcloud storage ls "gs://$BUCKET/$item" >/dev/null
done
echo "CLARA $sha · $tracker · salida gs://$BUCKET/out/${match}_${OUTPUT_SUFFIX}/"
gcloud builds submit . --project="$PROJECT_ID" --config=cloudbuild.yaml --timeout=20m \
  --substitutions="_REGION=$REGION,_REPO=$REPO,_TAG=$IMAGE_TAG,_DOCKERFILE=scripts/gcp/Dockerfile.deepocsort,_BASE_TAG=base-cu13,_GIT_SHA=$sha"
args=(
  --mode scouting --stride 1 --imgsz 1280 --min-track-samples 60
  --pose yolo --person-model yolo26x-pose.pt --yolo-half --yolo-trt --player-tracker "$tracker"
  --ball-detector vballnet --vballnet-model "/mnt/scratch/modelos/$model"
  --vballnet-stride 1 --vballnet-pred-step 1 --vballnet-threshold 0.5 --no-vballnet-cache
  --calibration "/mnt/scratch/modelos/$cal" --identify --id-model gemini-helium
  --save-ocr-crops --gcp-project "$PROJECT_ID" --id-max-workers 12
)
if [[ "$tracker" == deepocsort ]]; then
  args+=(--reid-model /app/yolo26x-cls.pt)
fi
bash scripts/gcp/launch_match.sh "$match" "" "" "" "${args[*]}"
