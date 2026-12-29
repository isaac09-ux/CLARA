#!/usr/bin/env bash
# A1 B1 B2 A2 sobre el mismo clip. Sólo --ejecutar construye y reserva una L4.
# A usa las transferencias actuales. B compacta las ventanas y mapas de V4c.
# Los tiempos de YOLO (entrada, red y retorno), asociación (NMS + ByteTrack)
# y VBallNet se solapan. Para decidir, usar loop_wall_s y los FPS de bucle.
set -euo pipefail
if [[ $# != 1 || ! "$1" =~ ^--(comprobar|ejecutar)$ ]]; then
  echo "Uso: bash scripts/gcp/run_etapa1_l4.sh --comprobar | --ejecutar" >&2
  exit 2
fi
cd "$(dirname "$0")/../.."
PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project)}"
[[ -n "$PROJECT_ID" && "$PROJECT_ID" != "(unset)" ]] || { echo 'Falta PROJECT_ID' >&2; exit 2; }
export PROJECT_ID BUCKET="${BUCKET:-clara-scouting-$PROJECT_ID}"
export REGION="${REGION:-us-central1}" REPO="${REPO:-clara-repo}" ZONE="${ZONE:-us-west1-a}"
export MACHINE_TYPE=g2-standard-8 MAX_RUN_DURATION=45m BENCHMARK_L4=1 SPOT_CHECKPOINT=0 OUTPUT_SUFFIX=""
match=smoke_20261010
model=balon/VballNetV4c_seq9_grayscale_20260908_213829.onnx
cal=${match}_cal.json
sha="$(git rev-parse HEAD)"
export IMAGE_TAG="etapa1-${sha:0:12}"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
git archive "$sha" -- src scripts lucia_pipeline.py video_preprocessor.py match_report.py \
  Dockerfile.gcp cloudbuild.yaml .dockerignore | tar -x -C "$work"
cd "$work"
for item in "preproc/${match}_clara.mp4" "modelos/$model" "modelos/$cal"; do
  gcloud storage ls "gs://$BUCKET/$item" >/dev/null
done
zones="preferencia $ZONE, respaldo multizona"
if [[ -z "${FALLBACK_ZONES-default}" ]]; then
  zones="solo $ZONE, respaldo desactivado"
fi
echo "Etapa 1 · $PROJECT_ID · $sha · 1 L4 Spot ($zones) · 4 pasadas de 1800 cuadros"
if [[ "$1" == --comprobar ]]; then
  echo "Entradas disponibles. Sin build ni reserva de GPU."
  exit 0
fi
image_uri="$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/clara:$IMAGE_TAG"
existing_digest="$(gcloud artifacts docker images describe "$image_uri" --project="$PROJECT_ID" --format='value(image_summary.digest)' 2>/dev/null || true)"
if [[ "${FORCE_BUILD:-0}" == 1 || ! "$existing_digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  gcloud builds submit . --project="$PROJECT_ID" --config=cloudbuild.yaml --timeout=20m \
    --substitutions="_REGION=$REGION,_REPO=$REPO,_TAG=$IMAGE_TAG,_DOCKERFILE=Dockerfile.gcp,_BASE_TAG=base-cu13,_GIT_SHA=$sha"
else
  echo "Reutilizando imagen ya compilada $image_uri ($existing_digest)."
fi
args=(
  --bench-etapa1 --mode scouting --no-annotate --imgsz 1280 --min-track-samples 60
  --pose yolo --person-model yolo26x-pose.pt --player-tracker bytetrack
  --yolo-half --yolo-trt --yolo-trt-rect --yolo-trt-batch 4
  --ball-detector vballnet --vballnet-model "/mnt/scratch/modelos/$model"
  --vballnet-trt --vballnet-batch 4 --vballnet-pred-step 1
  --calibration "/mnt/scratch/modelos/$cal"
)
bash scripts/gcp/launch_match.sh "$match" "" "" "" "${args[*]}"
echo 'Consulta benchmark.json en la carpeta de salida indicada arriba.'
