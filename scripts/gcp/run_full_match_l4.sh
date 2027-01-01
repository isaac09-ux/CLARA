#!/usr/bin/env bash
# =============================================================================
# run_full_match_l4.sh — Procesa un partido completo en 1x NVIDIA L4 Spot
# con la pila acelerada (YOLO TRT rect B=4 + VballNet V4c TRT compact B=4 +
# C-RADIOv4 + Gemini Helium 16 workers) y recuperación durable en GCS ante
# preempción Spot (sin tope de 45 min; default 4h).
# =============================================================================
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Uso:
  bash scripts/gcp/run_full_match_l4.sh <MATCH_ID> [DRIVE_PATH] [opciones]

Opciones:
  --cal <archivo>          Nombre del JSON de calibración en gs://$BUCKET/modelos/
                           (default: <MATCH_ID>_cal.json)
  --start <seg>            Segundo de inicio opcional para recorte NVENC
  --end <seg>              Segundo de fin opcional para recorte NVENC
  --vcpus <8|16|24|32>     vCPUs visibles en la VM g2-standard (default: 32; aplica en l4/l4-vws)
  --gpu <perfil>           Perfil GPU GCP: l4 (default), l4-vws, t4, t4-vws, g4-vgpu, g4, a100, h100
  --driver-mode <modo>     Driver NVIDIA: auto, datacenter, grid-vws, grid-g4-vgpu
  --grid-driver-uri <uri>  URI explícita (gs:// o https://) del instalador .run GRID/vGPU
  --grid-driver-version <v> Filtro de versión GRID/vGPU en GCS (ej. 570.148 o vGPU18)
  --max-duration <dur>     Límite máximo de la VM Spot (default: 6h)
  --checkpoint-frames <N>  Cuadros por bloque durable en GCS (default: 600)
  --max-retries <N>        Reemplazos automáticos ante preempción Spot (default: 2; 0=sin espera)
  --resume <SUFIJO>        Reanuda una corrida previa sin recompilar imagen
  --annotate               Genera video anotado (por defecto usa --no-annotate)
  --human-review           Genera revision.html y miniaturas para revisión humana
  --rally-engine           Ejecuta el Motor Balístico-Probabilístico 3D tras el tracking
  --scorer-backend <modo>  Backend del InteractionScorer: biomechanical (default), shadow, neural
  --scorer-weights <ruta>  Ruta al checkpoint .safetensors (en VM o /mnt/scratch/modelos/...)
  --dump-windows <dir>     Exporta ventanas de entrenamiento (<match_id>_windows.npz + _meta.jsonl)
  --comprobar              Verifica entradas y configuración sin lanzar VM ni build
EOF
  exit 2
}

[[ $# -ge 1 ]] || usage
MATCH_ID="$1"
shift
DRIVE_PATH=""
if [[ $# -ge 1 && "${1:-}" != --* ]]; then
  DRIVE_PATH="$1"
  shift
fi

CAL_FILE="${MATCH_ID}_cal.json"
START_S=""
END_S=""
VCPUS="${VCPUS:-32}"
GPU_PROFILE="${GPU_PROFILE:-l4}"
GPU_DRIVER_MODE="${GPU_DRIVER_MODE:-}"
GRID_DRIVER_URI="${GRID_DRIVER_URI:-}"
GRID_DRIVER_VERSION="${GRID_DRIVER_VERSION:-}"
MAX_RUN_DURATION="${MAX_RUN_DURATION:-6h}"
CHECKPOINT_FRAMES="${CLARA_CHECKPOINT_FRAMES:-600}"
MAX_RETRIES="${MAX_RETRIES:-2}"
RESUME_SUFFIX=""
ANNOTATE="${ANNOTATE:-0}"
HUMAN_REVIEW="${HUMAN_REVIEW:-0}"
RALLY_ENGINE="${RALLY_ENGINE:-0}"
SCORER_BACKEND="${SCORER_BACKEND:-biomechanical}"
SCORER_WEIGHTS="${SCORER_WEIGHTS:-}"
DUMP_WINDOWS="${DUMP_WINDOWS:-}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cal)
      [[ $# -ge 2 ]] || usage
      CAL_FILE="$2"
      shift 2
      ;;
    --start)
      [[ $# -ge 2 ]] || usage
      START_S="$2"
      shift 2
      ;;
    --end)
      [[ $# -ge 2 ]] || usage
      END_S="$2"
      shift 2
      ;;
    --vcpus)
      [[ $# -ge 2 ]] || usage
      VCPUS="$2"
      shift 2
      ;;
    --gpu)
      [[ $# -ge 2 ]] || usage
      GPU_PROFILE="$2"
      shift 2
      ;;
    --driver-mode)
      [[ $# -ge 2 ]] || usage
      GPU_DRIVER_MODE="$2"
      shift 2
      ;;
    --grid-driver-uri)
      [[ $# -ge 2 ]] || usage
      GRID_DRIVER_URI="$2"
      shift 2
      ;;
    --grid-driver-version)
      [[ $# -ge 2 ]] || usage
      GRID_DRIVER_VERSION="$2"
      shift 2
      ;;
    --max-duration)
      [[ $# -ge 2 ]] || usage
      MAX_RUN_DURATION="$2"
      shift 2
      ;;
    --checkpoint-frames)
      [[ $# -ge 2 ]] || usage
      CHECKPOINT_FRAMES="$2"
      shift 2
      ;;
    --max-retries)
      [[ $# -ge 2 ]] || usage
      MAX_RETRIES="$2"
      shift 2
      ;;
    --resume)
      [[ $# -ge 2 ]] || usage
      RESUME_SUFFIX="$2"
      shift 2
      ;;
    --annotate)
      ANNOTATE=1
      shift
      ;;
    --human-review)
      HUMAN_REVIEW=1
      shift
      ;;
    --rally-engine)
      RALLY_ENGINE=1
      shift
      ;;
    --scorer-backend)
      [[ $# -ge 2 ]] || usage
      SCORER_BACKEND="$2"
      shift 2
      ;;
    --scorer-weights)
      [[ $# -ge 2 ]] || usage
      SCORER_WEIGHTS="$2"
      shift 2
      ;;
    --dump-windows)
      [[ $# -ge 2 ]] || usage
      DUMP_WINDOWS="$2"
      shift 2
      ;;
    --comprobar)
      DRY_RUN=1
      shift
      ;;
    *)
      usage
      ;;
  esac
done

[[ "$VCPUS" =~ ^(8|16|24|32)$ ]] || { echo "Usa --vcpus 8, 16, 24 o 32" >&2; exit 2; }
[[ "$GPU_PROFILE" =~ ^(l4|l4-vws|t4|t4-vws|g4-vgpu|g4|a100|h100)$ ]] || {
  echo "Usa --gpu l4, l4-vws, t4, t4-vws, g4-vgpu, g4, a100 o h100" >&2
  exit 2
}
if [[ -n "$GPU_DRIVER_MODE" && ! "$GPU_DRIVER_MODE" =~ ^(auto|datacenter|grid-vws|grid-g4-vgpu)$ ]]; then
  echo "Usa --driver-mode auto, datacenter, grid-vws o grid-g4-vgpu" >&2
  exit 2
fi
[[ "$SCORER_BACKEND" =~ ^(biomechanical|shadow|neural|biomechanical_prior|cross_attention)$ ]] || {
  echo "Usa --scorer-backend biomechanical, shadow o neural" >&2
  exit 2
}
if [[ "$SCORER_BACKEND" == "neural" && -z "$SCORER_WEIGHTS" ]]; then
  echo "ERROR: --scorer-backend neural requiere --scorer-weights <ruta.safetensors>" >&2
  exit 2
fi
[[ "$CHECKPOINT_FRAMES" =~ ^[0-9]+$ && "$CHECKPOINT_FRAMES" -ge 1 && "$CHECKPOINT_FRAMES" -le 1800 ]] || {
  echo "Usa --checkpoint-frames entre 1 y 1800" >&2
  exit 2
}
[[ "$MAX_RETRIES" =~ ^[0-9]+$ && "$MAX_RETRIES" -le 10 ]] || {
  echo "Usa --max-retries entre 0 y 10" >&2
  exit 2
}

cd "$(dirname "$0")/../.."
export PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project)}"
[[ -n "$PROJECT_ID" && "$PROJECT_ID" != "(unset)" ]] || { echo "Falta PROJECT_ID" >&2; exit 2; }
export BUCKET="${BUCKET:-clara-scouting-$PROJECT_ID}"
export REGION="${REGION:-us-central1}" REPO="${REPO:-clara-repo}" ZONE="${ZONE:-us-west1-b}"
export GPU_PROFILE
if [[ -n "$GPU_DRIVER_MODE" ]]; then
  export GPU_DRIVER_MODE
fi
if [[ -n "$GRID_DRIVER_URI" ]]; then
  export GRID_DRIVER_URI
fi
if [[ -n "$GRID_DRIVER_VERSION" ]]; then
  export GRID_DRIVER_VERSION
fi
export CLARA_VISIBLE_CORES=""
if [[ "$GPU_PROFILE" == "l4" || "$GPU_PROFILE" == "l4-vws" ]]; then
  export MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-$VCPUS}"
  if [[ "$VCPUS" == 24 && "$MACHINE_TYPE" == "g2-standard-24" ]]; then
    MACHINE_TYPE=g2-standard-32
    CLARA_VISIBLE_CORES=12
  fi
fi
export MAX_RUN_DURATION
export BENCHMARK_L4=0
export SPOT_CHECKPOINT=1
export CLARA_CHECKPOINT_FRAMES="$CHECKPOINT_FRAMES"
export CLARA_VBALLNET_COMPACT=1
export CLARA_OCR_QUOTA_MAX_WAIT_S="${CLARA_OCR_QUOTA_MAX_WAIT_S:-65}"
export CLARA_OCR_QUOTA_MAX_ATTEMPTS="${CLARA_OCR_QUOTA_MAX_ATTEMPTS:-4}"

MODEL_REL="balon/VballNetV4c_seq9_grayscale_20260908_213829.onnx"
ID_WORKERS="${ID_MAX_WORKERS:-16}"
[[ "$ID_WORKERS" =~ ^([4-9]|1[0-6])$ ]] || { echo "Usa ID_MAX_WORKERS entre 4 y 16" >&2; exit 2; }

SHA="$(git rev-parse HEAD)"
PREFIX="fullmatch_${SHA:0:8}_"
export OUTPUT_SUFFIX="${RESUME_SUFFIX:-${PREFIX}$(date -u +%Y%m%dT%H%M%SZ)}"
[[ "$OUTPUT_SUFFIX" =~ ^${PREFIX}[0-9]{8}T[0-9]{6}Z$ ]] || {
  echo "El sufijo debe corresponder al commit actual (${PREFIX}YYYYMMDDTHHMMSSZ)." >&2
  exit 2
}
export IMAGE_TAG="fullmatch-${SHA:0:12}"

JOB="${MATCH_ID}_${OUTPUT_SUFFIX}"
CHECKPOINTS="gs://${BUCKET}/checkpoints/${JOB}"
OUTPUT="gs://${BUCKET}/out/${JOB}"
VM="clara-${OUTPUT_SUFFIX//_/-}"
VM="${VM,,}"
LAUNCH_META="${SHA} ${ZONE} ${REGION} ${REPO} ${PROJECT_ID} ${IMAGE_TAG}"

WORK="$(mktemp -d)"
trap 'rm -rf -- "$WORK"' EXIT
git archive "$SHA" -- src scripts lucia_pipeline.py video_preprocessor.py match_report.py \
  Dockerfile.gcp cloudbuild.yaml .dockerignore | tar -x -C "$WORK"
cd "$WORK"

for req in scripts/gcp/Dockerfile.etapa3 scripts/gcp/install_nvidia_driver.sh src/spot_checkpoint.py src/player_registry.py src/radio_embedder.py; do
  test -s "$req" || { echo "Falta $req en el commit $SHA" >&2; exit 2; }
done

gcloud storage ls "gs://${BUCKET}/modelos/${MODEL_REL}" >/dev/null
gcloud storage ls "gs://${BUCKET}/modelos/${CAL_FILE}" >/dev/null
if [[ -z "$DRIVE_PATH" ]]; then
  gcloud storage ls "gs://${BUCKET}/preproc/${MATCH_ID}_clara.mp4" >/dev/null
fi

ARGS=(
  --mode scouting --stride 1 --pose-stride 1 --imgsz 1280 --min-track-samples 60
  --pose yolo --person-model yolo26x-pose.pt --player-tracker bytetrack
  --yolo-half --yolo-trt --yolo-trt-rect --yolo-trt-batch 4
  --ball-detector vballnet --vballnet-model "/mnt/scratch/modelos/${MODEL_REL}"
  --vballnet-trt --vballnet-batch 4 --vballnet-stride 1 --vballnet-pred-step 1
  --vballnet-threshold 0.5 --no-vballnet-cache
  --calibration "/mnt/scratch/modelos/${CAL_FILE}"
  --vit --vit-model nvidia/C-RADIOv4-SO400M
  --identify --id-model gemini-helium --id-max-workers "$ID_WORKERS"
  --gcp-project "$PROJECT_ID" --gcp-location global
)
if [[ "$ANNOTATE" != 1 ]]; then
  ARGS+=(--no-annotate)
fi
if [[ "$HUMAN_REVIEW" == 1 ]]; then
  ARGS+=(--human-review)
fi
if [[ "$RALLY_ENGINE" == 1 || -n "$DUMP_WINDOWS" || "$SCORER_BACKEND" != "biomechanical" ]]; then
  ARGS+=(--rally-engine --scorer-backend "$SCORER_BACKEND")
  if [[ -n "$SCORER_WEIGHTS" ]]; then
    ARGS+=(--scorer-weights "$SCORER_WEIGHTS")
  fi
  if [[ -n "$DUMP_WINDOWS" ]]; then
    ARGS+=(--dump-windows "$DUMP_WINDOWS")
  fi
fi

echo "Partido completo · $MATCH_ID · $SHA · gpu=$GPU_PROFILE (${MACHINE_TYPE:-auto}, driver=${GPU_DRIVER_MODE:-auto}) en $ZONE"
echo "Límite VM: $MAX_RUN_DURATION · Checkpoint: cada $CHECKPOINT_FRAMES cuadros ($CHECKPOINTS)"
echo "Salida: $OUTPUT/"
echo "Reanudar: bash scripts/gcp/run_full_match_l4.sh $MATCH_ID --cal $CAL_FILE --resume $OUTPUT_SUFFIX"

if [[ "$DRY_RUN" == 1 ]]; then
  echo "Opciones CLARA: ${ARGS[*]}"
  echo "Entradas disponibles. Sin build ni reserva de GPU."
  exit 0
fi

can_resume() {
  local objects active
  [[ "$(gcloud storage cat "$CHECKPOINTS/launch.txt")" == "$LAUNCH_META" ]] || {
    echo "Lanzamiento inexistente o incompatible en $CHECKPOINTS/launch.txt" >&2
    return 1
  }
  objects="$(gcloud storage ls "$OUTPUT/" 2>/dev/null || true)"
  if grep -Fxq "$OUTPUT/_SUCCESS" <<< "$objects"; then
    echo "Corrida ya finalizada con éxito. Resultados en $OUTPUT/"
    exit 0
  fi
  active="$(gcloud compute instances list --project="$PROJECT_ID" --filter="name=$VM" --format='value(name)')" || return 1
  [[ -z "$active" ]] || { echo "La VM $VM todavía existe" >&2; return 1; }
}

if [[ -n "$RESUME_SUFFIX" ]]; then
  can_resume
else
  IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/clara:${IMAGE_TAG}"
  EXISTING_DIGEST="$(gcloud artifacts docker images describe "$IMAGE_URI" --project="$PROJECT_ID" --format='value(image_summary.digest)' 2>/dev/null || true)"
  if [[ "${FORCE_BUILD:-0}" == 1 || ! "$EXISTING_DIGEST" =~ ^sha256:[0-9a-f]{64}$ ]]; then
    gcloud builds submit . --project="$PROJECT_ID" --config=cloudbuild.yaml --timeout=20m \
      --substitutions="_REGION=$REGION,_REPO=$REPO,_TAG=$IMAGE_TAG,_DOCKERFILE=scripts/gcp/Dockerfile.etapa3,_BASE_TAG=base-cu13,_GIT_SHA=$SHA"
  else
    echo "Reutilizando imagen ya compilada $IMAGE_URI ($EXISTING_DIGEST)."
  fi
  printf '%s\n' "$LAUNCH_META" > launch.txt
  gcloud storage cp --if-generation-match=0 launch.txt "$CHECKPOINTS/launch.txt"
fi

launch_spot() {
  bash scripts/gcp/launch_match.sh "$MATCH_ID" "$DRIVE_PATH" "$START_S" "$END_S" "${ARGS[*]}"
}

launch_spot

if (( MAX_RETRIES == 0 )); then
  exit 0
fi

retries_used=0
while :; do
  instance_id="$(gcloud compute instances describe "$VM" --project="$PROJECT_ID" --zone="$ZONE" --format='value(id)')"
  [[ "$instance_id" =~ ^[0-9]+$ ]] || exit 1
  echo "Vigilando $VM (intento $((retries_used + 1))/$((MAX_RETRIES + 1))). Reemplazo automático solo por preempción Spot."
  while :; do
    sleep 30
    active="$(gcloud compute instances list --project="$PROJECT_ID" --filter="name=$VM" --format='value(id)')"
    [[ "$active" == "$instance_id" ]] || break
  done
  preempted=0
  for _attempt in 1 2 3 4; do
    can_resume
    events="$(gcloud compute operations list --project="$PROJECT_ID" --zones="$ZONE" \
      --filter="operationType=compute.instances.preempted AND targetLink:instances/$VM AND status=DONE" \
      --format='value(targetId)')"
    if grep -Fxq "$instance_id" <<< "$events"; then
      preempted=1
      break
    fi
    sleep 15
  done
  if [[ "$preempted" == 1 ]]; then
    if (( retries_used >= MAX_RETRIES )); then
      echo "Preempción Spot confirmada tras agotar los $MAX_RETRIES reemplazos automáticos." >&2
      echo "Reanuda manualmente con: bash scripts/gcp/run_full_match_l4.sh $MATCH_ID --cal $CAL_FILE --resume $OUTPUT_SUFFIX" >&2
      exit 1
    fi
    retries_used=$((retries_used + 1))
    echo "Preempción Spot confirmada. Reanudando desde $CHECKPOINTS (reemplazo $retries_used/$MAX_RETRIES)..."
    launch_spot
  else
    echo "La VM $VM terminó sin _SUCCESS ni preempción confirmada. Revisa $OUTPUT/logs/run.log" >&2
    exit 1
  fi
done
