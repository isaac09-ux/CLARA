#!/usr/bin/env bash
# Guardado continuo en GCS. El reintento con otra L4 es opcional y acotado.
set -euo pipefail
tracker="${1:-bytetrack}"
mode="${2:-fresh}"
if [[ ! "$tracker" =~ ^(deepocsort|bytetrack)$ ]] ||
   ! { [[ $# -le 1 ]] || [[ $# == 2 && "$mode" == --retry-once ]] ||
       [[ $# == 3 && "$mode" == --resume ]]; }; then
  echo "Uso: bash scripts/gcp/run_tracking_smoke.sh [deepocsort|bytetrack] [--retry-once | --resume SUFIJO]" >&2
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
export SPOT_CHECKPOINT=1
prefix="${tracker}_${sha:0:8}_"
export OUTPUT_SUFFIX="${3:-${prefix}$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$OUTPUT_SUFFIX" =~ ^${prefix}[0-9]{8}T[0-9]{6}Z$ ]] || {
  echo "El sufijo debe corresponder al tracker y al commit actuales ($prefix)." >&2
  exit 2
}
export IMAGE_TAG="tracking-${sha:0:12}-${OUTPUT_SUFFIX: -16}"
job="${match}_${OUTPUT_SUFFIX}"
checkpoints="gs://$BUCKET/checkpoints/$job"
output="gs://$BUCKET/out/$job"
vm="clara-${OUTPUT_SUFFIX//_/-}"
vm="${vm,,}"
launch="$sha $ZONE $REGION $REPO $PROJECT_ID $IMAGE_TAG"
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
echo "Para recuperar: bash scripts/gcp/run_tracking_smoke.sh $tracker --resume $OUTPUT_SUFFIX"
can_resume() {
  local objects active
  [[ "$(gcloud storage cat "$checkpoints/launch.txt")" == "$launch" ]] || {
    echo "Lanzamiento inexistente o incompatible" >&2
    return 1
  }
  objects="$(gcloud storage ls "$output/")" || return 1
  if grep -Fxq "$output/_SUCCESS" <<< "$objects"; then
    echo "Ya terminó. Resultados en $output/"
    exit 0
  fi
  active="$(gcloud compute instances list --project="$PROJECT_ID" --filter="name=$vm" --format='value(name)')" || return 1
  [[ -z "$active" ]] || { echo "La VM $vm todavía existe" >&2; return 1; }
}
if [[ "$mode" == --resume ]]; then
  can_resume
else
  gcloud builds submit . --project="$PROJECT_ID" --config=cloudbuild.yaml --timeout=20m \
    --substitutions="_REGION=$REGION,_REPO=$REPO,_TAG=$IMAGE_TAG,_DOCKERFILE=scripts/gcp/Dockerfile.deepocsort,_BASE_TAG=base-cu13,_GIT_SHA=$sha"
  printf '%s\n' "$launch" > launch.txt
  gcloud storage cp --if-generation-match=0 launch.txt "$checkpoints/launch.txt"
fi
args=(
  --mode scouting --stride 1 --imgsz 1280 --min-track-samples 60
  --pose yolo --person-model yolo26x-pose.pt --yolo-half --yolo-trt --player-tracker "$tracker"
  --ball-detector vballnet --vballnet-model "/mnt/scratch/modelos/$model"
  --vballnet-stride 1 --vballnet-pred-step 1 --vballnet-threshold 0.5 --no-vballnet-cache
  --calibration "/mnt/scratch/modelos/$cal" --identify --human-review --id-model gemini-helium
  --save-ocr-crops --gcp-project "$PROJECT_ID" --id-max-workers 12
)
if [[ "$tracker" == deepocsort ]]; then
  args+=(--reid-model /app/yolo26x-cls.pt)
fi
launch_spot() {
  bash scripts/gcp/launch_match.sh "$match" "" "" "" "${args[*]}"
}
launch_spot
if [[ "$mode" == --retry-once ]]; then
  # Vigilar la instancia por ID, nunca inferir una interrupción por el estado de SSH.
  instance_id="$(gcloud compute instances describe "$vm" --project="$PROJECT_ID" --zone="$ZONE" --format='value(id)')"
  [[ "$instance_id" =~ ^[0-9]+$ ]] || exit 1
  echo "Vigilando $vm mientras esta terminal siga activa. Máximo un reemplazo."
  while :; do
    sleep 30
    active="$(gcloud compute instances list --project="$PROJECT_ID" --filter="name=$vm" --format='value(id)')"
    [[ "$active" == "$instance_id" ]] || break
  done
  for attempt in 1 2 3 4; do
    can_resume
    events="$(gcloud compute operations list --project="$PROJECT_ID" --zones="$ZONE" \
      --filter="operationType=compute.instances.preempted AND targetLink:instances/$vm AND status=DONE" \
      --format='value(targetId)')"
    if grep -Fxq "$instance_id" <<< "$events"; then
      echo "Preempción confirmada. Reutilizando $checkpoints y la misma imagen."
      launch_spot
      exit 0
    fi
    sleep 15
  done
  echo "No hay preempción confirmada. Ver $output/logs/run.log" >&2
  exit 1
fi
