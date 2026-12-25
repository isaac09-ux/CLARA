#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# launch_match_hybrid.sh — Orquestación paralela Cloud TPU + NVIDIA L4 (Spot)
# sobre EL MISMO PARTIDO vía GCS (sin modo auto, sin bajar pesos ni resolución).
# =============================================================================
# Reparto simultáneo en una misma corrida:
#   1. NVIDIA L4 Spot (g2-standard-8, imagen CUDA `clara:${NVIDIA_IMAGE_TAG}`):
#      • Preprocesa HDR->SDR / >4K->4K con NVDEC/NVENC si falta preproc/<MATCH_ID>_clara.mp4.
#      • Corre VBallNetV4c FP32 al 100% en CUDAExecutionProvider EN PARALELO con la TPU y
#        publica vballnet_cache.json verificado por SHA-256 en gs://$BUCKET/$OUTPUT_PREFIX/.hybrid/.
#      • Al recibir render_manifest.json de la TPU, codifica annotated.mp4 por hardware
#        en h264_nvenc (-preset p2) y se autodestruye.
#   2. Cloud TPU Spot (v6e-1 o v5litepod-1, imagen TPU `clara:${TPU_IMAGE_TAG}`):
#      • Corre yolo26x-pose.pt en lotes estáticos bfloat16 [B, 3, H, W] con LetterBox +
#        reescalado dentro del grafo XLA (0 inferencias de balón y 0 video encode en CPU).
#      • Fusiona el vballnet_cache.json de la L4 al cerrar el bucle, ejecuta física/Kalman,
#        BYTETracker / Deep OC-SORT y Vertex AI OCR, publica scouting_data.json +
#        render_manifest.json, sincroniza xla_cache y se autodestruye.

if [[ $# -lt 2 ]]; then
  cat >&2 <<'EOF'
Uso:
  BUCKET=<bucket> ./scripts/gcp/launch_match_hybrid.sh <MATCH_ID> <DRIVE_OR_GCS_PATH> [START_S] [END_S] [EXTRA_ARGS]

Variables configurables:
  BUCKET               (obligatoria) Bucket GCS con raw/, preproc/, modelos/ y out/
  PROJECT_ID           Proyecto GCP (default: gcloud config get-value project)
  REGION               Región Artifact Registry (default: us-central1)
  REPO                 Repositorio Artifact Registry (default: clara-repo)
  NVIDIA_ZONE          Zona de la VM NVIDIA L4 Spot (default: us-central1-a)
  NVIDIA_MACHINE_TYPE  Tipo de máquina L4 (default: g2-standard-8)
  NVIDIA_IMAGE_TAG     Tag Docker NVIDIA CUDA (default: latest)
  TPU_TYPE             Acelerador Cloud TPU (default: v6e-1; también v5litepod-1)
  TPU_ZONE             Zona Cloud TPU (default: us-east1-d para v6e*, us-central1-a para v5*)
  TPU_IMAGE_TAG        Tag Docker Cloud TPU (default: tpu-latest)
  TPU_BATCH_SIZE       Lote estático [B, 3, H, W] en TPU (default: 8)
  VBALLNET_MODEL_NAME  Archivo ONNX en gs://$BUCKET/modelos/ (default: VballNetV4c_seq9_grayscale_20260908_213829.onnx)
  OUTPUT_SUFFIX        Sufijo opcional en out/<MATCH_ID>_<OUTPUT_SUFFIX>/
  SERVICE_ACCOUNT      Service Account opcional para ambas VMs
EOF
  exit 1
fi

MATCH_ID="$1"
DRIVE_PATH="$2"
START_S="${3:-}"
END_S="${4:-}"

BUCKET="${BUCKET:?Define la variable de entorno BUCKET (ej. BUCKET=clara-scouting)}"
PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null)}"
if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: define PROJECT_ID o ejecuta 'gcloud config set project <ID>'." >&2
  exit 2
fi

REGION="${REGION:-us-central1}"
REPO="${REPO:-clara-repo}"
NVIDIA_ZONE="${NVIDIA_ZONE:-us-central1-a}"
NVIDIA_MACHINE_TYPE="${NVIDIA_MACHINE_TYPE:-g2-standard-8}"
NVIDIA_IMAGE_TAG="${NVIDIA_IMAGE_TAG:-latest}"
NVIDIA_OS_FAMILY="${NVIDIA_OS_FAMILY:-ubuntu-accelerator-2404-amd64-with-nvidia-580}"
NVIDIA_OS_PROJECT="${NVIDIA_OS_PROJECT:-ubuntu-os-accelerator-images}"
MAX_RUN_DURATION="${MAX_RUN_DURATION:-3h}"

TPU_TYPE="${TPU_TYPE:-v6e-1}"
TPU_BATCH_SIZE="${TPU_BATCH_SIZE:-8}"
TPU_IMAGE_TAG="${TPU_IMAGE_TAG:-tpu-latest}"
if [[ -z "${TPU_ZONE:-}" ]]; then
  if [[ "${TPU_TYPE}" == v6e* ]]; then
    TPU_ZONE="us-east1-d"
  else
    TPU_ZONE="us-central1-a"
  fi
fi
if [[ -z "${TPU_RUNTIME_VERSION:-}" ]]; then
  if [[ "${TPU_TYPE}" == v6e* ]]; then
    TPU_RUNTIME_VERSION="v2-alpha-tpuv6e"
  elif [[ "${TPU_TYPE}" == v5litepod* ]]; then
    TPU_RUNTIME_VERSION="v2-alpha-tpuv5-lite"
  elif [[ "${TPU_TYPE}" == v5p* ]]; then
    TPU_RUNTIME_VERSION="v2-alpha-tpuv5"
  else
    TPU_RUNTIME_VERSION="tpu-ubuntu2204-base"
  fi
fi

VBALLNET_MODEL_NAME="${VBALLNET_MODEL_NAME:-VballNetV4c_seq9_grayscale_20260908_213829.onnx}"
VBALLNET_THRESHOLD="${VBALLNET_THRESHOLD:-0.5}"
VBALLNET_STRIDE="${VBALLNET_STRIDE:-1}"
VBALLNET_PRED_STEP="${VBALLNET_PRED_STEP:-1}"

DEFAULT_EXTRA_ARGS="--mode scouting --pose yolo --ball-detector vballnet --vballnet-model /mnt/scratch/modelos/${VBALLNET_MODEL_NAME} --vballnet-threshold ${VBALLNET_THRESHOLD} --vballnet-stride ${VBALLNET_STRIDE} --vballnet-pred-step ${VBALLNET_PRED_STEP}"
EXTRA_ARGS="${5:-${DEFAULT_EXTRA_ARGS}}"
SKIP_NVENC_RENDER=0
if [[ " ${EXTRA_ARGS} " == *" --no-annotate "* ]]; then
  SKIP_NVENC_RENDER=1
fi

NVIDIA_IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/clara:${NVIDIA_IMAGE_TAG}"
TPU_IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/clara:${TPU_IMAGE_TAG}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-}"

STAMP="$(date -u +'%m%d%H%M')"
SAFE_ID="$(printf '%s' "${MATCH_ID}" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-' | cut -c1-32)"
NV_VM_NAME="clara-hyb-nv-${SAFE_ID}-${STAMP}"
TPU_VM_NAME="clara-hyb-tpu-${SAFE_ID}-${STAMP}"

OUTPUT_PREFIX="out/${MATCH_ID}"
if [[ -n "${OUTPUT_SUFFIX:-}" ]]; then
  if [[ ! "${OUTPUT_SUFFIX}" =~ ^[a-zA-Z0-9_-]{1,100}$ ]]; then
    echo "ERROR: OUTPUT_SUFFIX inválido: ${OUTPUT_SUFFIX}" >&2
    exit 2
  fi
  OUTPUT_PREFIX="out/${MATCH_ID}_${OUTPUT_SUFFIX}"
fi
HYBRID_SYNC_URI="gs://${BUCKET}/${OUTPUT_PREFIX}/.hybrid_${STAMP}"

TMP_NV_STARTUP="$(mktemp)"
TMP_TPU_STARTUP="$(mktemp)"
trap 'rm -f "${TMP_NV_STARTUP}" "${TMP_TPU_STARTUP}"' EXIT

# ─────────────────────────────────────────────────────────────────────────────
# 1. Startup script para WORKER NVIDIA L4 (NVENC preproc + VBallNet CUDA + NVENC render)
# ─────────────────────────────────────────────────────────────────────────────
cat > "${TMP_NV_STARTUP}" <<'NV_EOF'
#!/usr/bin/env bash
set -euo pipefail

LOG_FILE="/var/log/clara_hybrid_nvidia.log"
SECRETS_DIR="/dev/shm/clara_secrets"
SCRATCH="/mnt/scratch"
META_BASE="http://metadata.google.internal/computeMetadata/v1"
exec > >(tee -a "${LOG_FILE}") 2>&1

log() { printf '[%s] [hybrid-nvidia] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"; }
meta() { curl -fsS -H "Metadata-Flavor: Google" "${META_BASE}/$1" 2>/dev/null || true; }
meta_attr() { meta "instance/attributes/$1"; }

BUCKET="$(meta_attr BUCKET)"
IMAGE_URI="$(meta_attr IMAGE_URI)"
MATCH_ID="$(meta_attr MATCH_ID)"
DRIVE_PATH="$(meta_attr DRIVE_PATH)"
START_S="$(meta_attr START_S)"
END_S="$(meta_attr END_S)"
OUTPUT_PREFIX="$(meta_attr OUTPUT_PREFIX)"
HYBRID_SYNC_URI="$(meta_attr HYBRID_SYNC_URI)"
VBALLNET_MODEL_NAME="$(meta_attr VBALLNET_MODEL_NAME)"
VBALLNET_THRESHOLD="$(meta_attr VBALLNET_THRESHOLD)"
VBALLNET_STRIDE="$(meta_attr VBALLNET_STRIDE)"
VBALLNET_PRED_STEP="$(meta_attr VBALLNET_PRED_STEP)"
SKIP_NVENC_RENDER="$(meta_attr SKIP_NVENC_RENDER)"
VM_NAME="$(meta instance/name)"
VM_ZONE_FULL="$(meta instance/zone)"
VM_ZONE="${VM_ZONE_FULL##*/}"

cleanup() {
  local rc=$?
  set +e
  rm -rf "${SECRETS_DIR}"
  if [[ -n "${BUCKET}" && -n "${OUTPUT_PREFIX}" && -f "${LOG_FILE}" ]]; then
    gcloud storage cp "${LOG_FILE}" "gs://${BUCKET}/${OUTPUT_PREFIX}/logs/hybrid_nvidia.log" --quiet || true
  fi
  if [[ -n "${VM_NAME}" && -n "${VM_ZONE}" ]]; then
    log "Autodestruyendo VM NVIDIA L4 ${VM_NAME} (${VM_ZONE})..."
    gcloud compute instances delete "${VM_NAME}" --zone="${VM_ZONE}" --quiet || true
  fi
  exit "${rc}"
}
trap cleanup EXIT

NVME_DEV="/dev/disk/by-id/google-local-nvme-ssd-0"
mkdir -p "${SCRATCH}"
if [[ -b "${NVME_DEV}" ]] && ! mountpoint -q "${SCRATCH}"; then
  blkid "${NVME_DEV}" >/dev/null 2>&1 || mkfs.ext4 -F "${NVME_DEV}"
  mount -o discard,defaults "${NVME_DEV}" "${SCRATCH}"
fi
chmod 0777 "${SCRATCH}"
mkdir -p "${SCRATCH}/raw" "${SCRATCH}/preproc" "${SCRATCH}/modelos" "${SCRATCH}/out_nv"

systemctl is-active --quiet docker || systemctl start docker
AR_HOST="${IMAGE_URI%%/*}"
gcloud auth configure-docker "${AR_HOST}" --quiet
docker pull "${IMAGE_URI}"

gcloud storage cp "gs://${BUCKET}/modelos/${VBALLNET_MODEL_NAME}" "${SCRATCH}/modelos/${VBALLNET_MODEL_NAME}" --quiet

PREPROC_LOCAL="${SCRATCH}/preproc/${MATCH_ID}_clara.mp4"
PREPROC_GCS="gs://${BUCKET}/preproc/${MATCH_ID}_clara.mp4"
if gcloud storage ls "${PREPROC_GCS}" >/dev/null 2>&1; then
  log "Descargando preproc existente ${PREPROC_GCS}..."
  gcloud storage cp "${PREPROC_GCS}" "${PREPROC_LOCAL}" --quiet
elif [[ "${DRIVE_PATH}" == gs://* ]]; then
  gcloud storage cp "${DRIVE_PATH}" "${PREPROC_LOCAL}" --quiet
  gcloud storage cp "${PREPROC_LOCAL}" "${PREPROC_GCS}" --quiet
else
  mkdir -p "${SECRETS_DIR}" && chmod 0700 "${SECRETS_DIR}"
  gcloud secrets versions access latest --secret="clara-rclone-conf" > "${SECRETS_DIR}/rclone.conf"
  chmod 0600 "${SECRETS_DIR}/rclone.conf"
  command -v rclone >/dev/null 2>&1 || { apt-get update -qq && apt-get install -y -qq rclone; }
  RAW_LOCAL="${SCRATCH}/raw/${MATCH_ID}_raw.mp4"
  rclone copyto --config "${SECRETS_DIR}/rclone.conf" "${DRIVE_PATH}" "${RAW_LOCAL}"
  PREP_ARGS=("${RAW_LOCAL}" --encoder nvenc --output-dir "${SCRATCH}/preproc" --output-name "${MATCH_ID}_clara.mp4")
  [[ -n "${START_S}" ]] && PREP_ARGS+=(--start-s "${START_S}")
  [[ -n "${END_S}" ]] && PREP_ARGS+=(--end-s "${END_S}")
  docker run --rm --gpus all -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
    -v "${SCRATCH}:${SCRATCH}" --entrypoint python "${IMAGE_URI}" \
    /app/video_preprocessor.py "${PREP_ARGS[@]}"
  gcloud storage cp "${PREPROC_LOCAL}" "${PREPROC_GCS}" --quiet
  rm -f "${RAW_LOCAL}"
fi

NV_WORKER_ARGS=(
  /app/src/hybrid_coordinator.py nvidia-worker "${PREPROC_LOCAL}"
  --vballnet-model "${SCRATCH}/modelos/${VBALLNET_MODEL_NAME}"
  --sync-uri "${HYBRID_SYNC_URI}"
  --out "${SCRATCH}/out_nv"
  --vballnet-threshold "${VBALLNET_THRESHOLD}"
  --vballnet-stride "${VBALLNET_STRIDE}"
  --vballnet-pred-step "${VBALLNET_PRED_STEP}"
)
if [[ "${SKIP_NVENC_RENDER}" == "1" ]]; then
  NV_WORKER_ARGS+=(--skip-nvenc-render)
fi

log "Iniciando worker híbrido NVIDIA L4 (VBallNet CUDA + NVENC)..."
docker run --rm --gpus all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video \
  -e CLARA_ACCELERATOR=nvidia \
  -v "${SCRATCH}:${SCRATCH}" \
  -v "${HOME}/.config/gcloud:/root/.config/gcloud:ro" \
  --net=host \
  --entrypoint python "${IMAGE_URI}" "${NV_WORKER_ARGS[@]}"

if [[ -f "${SCRATCH}/out_nv/annotated.mp4" ]]; then
  log "Subiendo annotated.mp4 codificado por h264_nvenc -> gs://${BUCKET}/${OUTPUT_PREFIX}/annotated.mp4..."
  gcloud storage cp "${SCRATCH}/out_nv/annotated.mp4" "gs://${BUCKET}/${OUTPUT_PREFIX}/annotated.mp4" --quiet
fi
log "Worker NVIDIA L4 finalizado."
NV_EOF

# ─────────────────────────────────────────────────────────────────────────────
# 2. Startup script para WORKER CLOUD TPU (yolo26x-pose bf16 estático + analítica/OCR)
# ─────────────────────────────────────────────────────────────────────────────
cat > "${TMP_TPU_STARTUP}" <<'TPU_EOF'
#!/usr/bin/env bash
set -euo pipefail

LOG_FILE="/var/log/clara_hybrid_tpu.log"
SCRATCH="/mnt/scratch"
META_BASE="http://metadata.google.internal/computeMetadata/v1"
exec > >(tee -a "${LOG_FILE}") 2>&1

log() { printf '[%s] [hybrid-tpu] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"; }
meta() { curl -fsS -H "Metadata-Flavor: Google" "${META_BASE}/$1" 2>/dev/null || true; }
meta_attr() { meta "instance/attributes/$1"; }

BUCKET="$(meta_attr BUCKET)"
IMAGE_URI="$(meta_attr IMAGE_URI)"
MATCH_ID="$(meta_attr MATCH_ID)"
EXTRA_ARGS="$(meta_attr EXTRA_ARGS)"
OUTPUT_PREFIX="$(meta_attr OUTPUT_PREFIX)"
HYBRID_SYNC_URI="$(meta_attr HYBRID_SYNC_URI)"
TPU_TYPE="$(meta_attr TPU_TYPE)"
TPU_BATCH_SIZE="$(meta_attr TPU_BATCH_SIZE)"
TPU_NAME_META="$(meta_attr TPU_NAME)"
VM_ZONE_FULL="$(meta instance/zone)"
TPU_ZONE="${VM_ZONE_FULL##*/}"
XLA_CACHE_LOCAL="${SCRATCH}/modelos/xla_cache"

sync_xla_cache() {
  if [[ -n "${BUCKET}" && -d "${XLA_CACHE_LOCAL}" ]] && [[ -n "$(ls -A "${XLA_CACHE_LOCAL}" 2>/dev/null || true)" ]]; then
    gcloud storage rsync "${XLA_CACHE_LOCAL}" "gs://${BUCKET}/modelos/xla_cache" --recursive --quiet || true
  fi
}

cleanup() {
  local rc=$?
  set +e
  sync_xla_cache || true
  if [[ -n "${BUCKET}" && -n "${OUTPUT_PREFIX}" && -f "${LOG_FILE}" ]]; then
    gcloud storage cp "${LOG_FILE}" "gs://${BUCKET}/${OUTPUT_PREFIX}/logs/hybrid_tpu.log" --quiet || true
  fi
  if [[ -n "${TPU_NAME_META}" && -n "${TPU_ZONE}" ]]; then
    log "Autodestruyendo Cloud TPU VM ${TPU_NAME_META} (${TPU_ZONE})..."
    gcloud compute tpus tpu-vm delete "${TPU_NAME_META}" --zone="${TPU_ZONE}" --quiet || true
  fi
  exit "${rc}"
}
trap cleanup EXIT

mkdir -p "${SCRATCH}/preproc" "${SCRATCH}/out/${MATCH_ID}" "${SCRATCH}/modelos" "${XLA_CACHE_LOCAL}"
chmod 0777 "${SCRATCH}"

if ! command -v docker >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq && apt-get install -y -qq --no-install-recommends docker.io ca-certificates curl
  systemctl enable --now docker
else
  systemctl is-active --quiet docker || systemctl start docker
fi

AR_HOST="${IMAGE_URI%%/*}"
gcloud auth configure-docker "${AR_HOST}" --quiet
docker pull "${IMAGE_URI}"
gcloud storage rsync "gs://${BUCKET}/modelos" "${SCRATCH}/modelos" --recursive --quiet || true

PREPROC_LOCAL="${SCRATCH}/preproc/${MATCH_ID}_clara.mp4"
PREPROC_GCS="gs://${BUCKET}/preproc/${MATCH_ID}_clara.mp4"
log "Esperando preproc listo en ${PREPROC_GCS} (producido o ya disponible)..."
for _ in $(seq 1 360); do
  if gcloud storage ls "${PREPROC_GCS}" >/dev/null 2>&1; then
    break
  fi
  sleep 5
done
gcloud storage cp "${PREPROC_GCS}" "${PREPROC_LOCAL}" --quiet

DOCKER_TPU_ARGS=(
  --rm
  --privileged
  --net=host
  -e PJRT_DEVICE=TPU
  -e CLARA_ACCELERATOR=tpu
  -e TPU_ACCELERATOR_TYPE="${TPU_TYPE}"
  -e CLARA_XLA_CACHE_DIR="${XLA_CACHE_LOCAL}"
  -e YOLO_CONFIG_DIR=/tmp/ultralytics_cfg
  -v "${SCRATCH}:${SCRATCH}"
)

docker run "${DOCKER_TPU_ARGS[@]}" --entrypoint python "${IMAGE_URI}" \
  /app/scripts/gcp/check_tpu_stack.py

log "Ejecutando yolo26x-pose bf16 en Cloud TPU en paralelo con VBallNet CUDA en NVIDIA L4..."
# shellcheck disable=SC2086
docker run "${DOCKER_TPU_ARGS[@]}" --entrypoint python "${IMAGE_URI}" \
  /app/lucia_pipeline.py "${PREPROC_LOCAL}" \
  --skip-preprocess \
  --accelerator tpu \
  --tpu-batch-size "${TPU_BATCH_SIZE}" \
  --hybrid-sync-uri "${HYBRID_SYNC_URI}" \
  --out "${SCRATCH}/out/${MATCH_ID}" \
  ${EXTRA_ARGS}

sync_xla_cache || true
gcloud storage rsync "${SCRATCH}/out/${MATCH_ID}" "gs://${BUCKET}/${OUTPUT_PREFIX}" --recursive --quiet
log "Worker Cloud TPU finalizado."
TPU_EOF

NV_STARTUP_GCS="${HYBRID_SYNC_URI}/startup_hybrid_nvidia.sh"
TPU_STARTUP_GCS="${HYBRID_SYNC_URI}/startup_hybrid_tpu.sh"
gcloud storage cp "${TMP_NV_STARTUP}" "${NV_STARTUP_GCS}" --quiet
gcloud storage cp "${TMP_TPU_STARTUP}" "${TPU_STARTUP_GCS}" --quiet

NV_ARGS=(
  compute instances create "${NV_VM_NAME}"
  --project="${PROJECT_ID}"
  --zone="${NVIDIA_ZONE}"
  --machine-type="${NVIDIA_MACHINE_TYPE}"
  --provisioning-model=SPOT
  --instance-termination-action=DELETE
  --max-run-duration="${MAX_RUN_DURATION}"
  --maintenance-policy=TERMINATE
  --local-ssd=interface=NVME
  --image-family="${NVIDIA_OS_FAMILY}"
  --image-project="${NVIDIA_OS_PROJECT}"
  --boot-disk-size=100GB
  --boot-disk-type=pd-balanced
  --scopes=https://www.googleapis.com/auth/cloud-platform
  --metadata="^|^startup-script-url=${NV_STARTUP_GCS}|install-nvidia-driver=True|BUCKET=${BUCKET}|IMAGE_URI=${NVIDIA_IMAGE_URI}|MATCH_ID=${MATCH_ID}|DRIVE_PATH=${DRIVE_PATH}|START_S=${START_S}|END_S=${END_S}|OUTPUT_PREFIX=${OUTPUT_PREFIX}|HYBRID_SYNC_URI=${HYBRID_SYNC_URI}|VBALLNET_MODEL_NAME=${VBALLNET_MODEL_NAME}|VBALLNET_THRESHOLD=${VBALLNET_THRESHOLD}|VBALLNET_STRIDE=${VBALLNET_STRIDE}|VBALLNET_PRED_STEP=${VBALLNET_PRED_STEP}|SKIP_NVENC_RENDER=${SKIP_NVENC_RENDER}"
)

TPU_ARGS=(
  compute tpus tpu-vm create "${TPU_VM_NAME}"
  --project="${PROJECT_ID}"
  --zone="${TPU_ZONE}"
  --accelerator-type="${TPU_TYPE}"
  --version="${TPU_RUNTIME_VERSION}"
  --spot
  --scopes=https://www.googleapis.com/auth/cloud-platform
  --metadata="^|^startup-script-url=${TPU_STARTUP_GCS}|BUCKET=${BUCKET}|IMAGE_URI=${TPU_IMAGE_URI}|MATCH_ID=${MATCH_ID}|EXTRA_ARGS=${EXTRA_ARGS}|OUTPUT_PREFIX=${OUTPUT_PREFIX}|HYBRID_SYNC_URI=${HYBRID_SYNC_URI}|TPU_TYPE=${TPU_TYPE}|TPU_BATCH_SIZE=${TPU_BATCH_SIZE}|TPU_NAME=${TPU_VM_NAME}"
)

if [[ -n "${SERVICE_ACCOUNT}" ]]; then
  NV_ARGS+=(--service-account="${SERVICE_ACCOUNT}")
  TPU_ARGS+=(--service-account="${SERVICE_ACCOUNT}")
fi

echo "[hybrid] Lanzando en paralelo NVIDIA L4 (${NV_VM_NAME}) + Cloud TPU (${TPU_VM_NAME})..."
gcloud "${NV_ARGS[@]}" &
PID_NV=$!
gcloud "${TPU_ARGS[@]}" &
PID_TPU=$!
wait "${PID_NV}"
wait "${PID_TPU}"

echo "[hybrid] Ambas VMs lanzadas en paralelo para ${MATCH_ID}."
echo "  Sync GCS:   ${HYBRID_SYNC_URI}/"
echo "  Log NVIDIA: gs://${BUCKET}/${OUTPUT_PREFIX}/logs/hybrid_nvidia.log"
echo "  Log TPU:    gs://${BUCKET}/${OUTPUT_PREFIX}/logs/hybrid_tpu.log"
echo "  Salida:     gs://${BUCKET}/${OUTPUT_PREFIX}/"
