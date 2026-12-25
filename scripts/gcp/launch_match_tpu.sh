#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# launch_match_tpu.sh — Lanza una Cloud TPU VM Spot (v6e-1 o v5litepod-1)
# para procesar un partido en CLARA con lotes estáticos bf16 y autodestruirse.
# =============================================================================
# Uso:
#   BUCKET=mi-bucket-clara ./scripts/gcp/launch_match_tpu.sh \
#     <MATCH_ID> <DRIVE_OR_GCS_PATH> [START_S] [END_S] [EXTRA_ARGS]
#
# Variables de entorno principales:
#   BUCKET               (obligatoria) Mismo layout GCS: raw/, preproc/, modelos/, out/
#   TPU_TYPE             Tipo de acelerador TPU (default: v6e-1; también v5litepod-1, v5p-8)
#   TPU_ZONE             Zona Cloud TPU (default: us-central1-a para v5litepod-1 / us-east1-d v6e)
#   TPU_RUNTIME_VERSION  Versión de imagen TPU VM (auto-detectada según TPU_TYPE si se omite)
#   TPU_BATCH_SIZE       Lote estático [B, 3, H, W] para yolo26x-pose (default: 8)
#   SPOT                 1 = Spot/preemptible (--spot, default), 0 = on-demand
#   IMAGE_TAG            Tag Docker en Artifact Registry (default: tpu-latest)

if [[ $# -lt 2 ]]; then
  cat >&2 <<'EOF'
Uso:
  BUCKET=<bucket> ./scripts/gcp/launch_match_tpu.sh <MATCH_ID> <DRIVE_PATH> [START_S] [END_S] [EXTRA_ARGS]

Variables configurables:
  BUCKET               (obligatoria) Bucket GCS con preproc/, modelos/, out/ y scripts/
  TPU_TYPE             Acelerador Cloud TPU (default: v6e-1; ej. v5litepod-1)
  TPU_ZONE             Zona GCP (default: us-east1-d para v6e*, us-central1-a para v5*)
  TPU_RUNTIME_VERSION  Imagen de sistema TPU VM (default automático por generación TPU)
  TPU_BATCH_SIZE       Tamaño de lote estático [B, 3, H, W] (default: 8)
  PROJECT_ID           Proyecto GCP (default: gcloud config get-value project)
  REGION               Región Artifact Registry (default: us-central1)
  REPO                 Repositorio Artifact Registry (default: clara-repo)
  IMAGE_TAG            Tag de imagen TPU (default: tpu-latest)
  SPOT                 1 para Spot TPU VM (--spot, default), 0 para bajo demanda
  OUTPUT_SUFFIX        Sufijo opcional en out/<MATCH_ID>_<OUTPUT_SUFFIX>/
  SERVICE_ACCOUNT      Service Account opcional para la TPU VM
EOF
  exit 1
fi

TPU_TYPE="${TPU_TYPE:-v6e-1}"
TPU_BATCH_SIZE="${TPU_BATCH_SIZE:-8}"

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

DEFAULT_EXTRA_ARGS="${DEFAULT_EXTRA_ARGS:---mode scouting --pose yolo --ball-detector vballnet --vballnet-model /mnt/scratch/modelos/VballNetV4c_seq9_grayscale_20260908_213829.onnx}"

MATCH_ID="$1"
DRIVE_PATH="$2"
START_S="${3:-}"
END_S="${4:-}"
EXTRA_ARGS="${5:-${DEFAULT_EXTRA_ARGS}}"

BUCKET="${BUCKET:?Define la variable de entorno BUCKET (ej. BUCKET=clara-scouting)}"
PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null)}"
if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: define PROJECT_ID o ejecuta 'gcloud config set project <ID>'." >&2
  exit 2
fi

REGION="${REGION:-us-central1}"
REPO="${REPO:-clara-repo}"
IMAGE_TAG="${IMAGE_TAG:-tpu-latest}"
SPOT="${SPOT:-1}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-}"

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/clara:${IMAGE_TAG}"
SAFE_ID="$(printf '%s' "${MATCH_ID}" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-' | cut -c1-36)"
TPU_NAME="clara-tpu-${SAFE_ID}-$(date -u +'%m%d%H%M')"

OUTPUT_PREFIX="out/${MATCH_ID}"
if [[ -n "${OUTPUT_SUFFIX:-}" ]]; then
  if [[ ! "${OUTPUT_SUFFIX}" =~ ^[a-zA-Z0-9_-]{1,100}$ ]]; then
    echo "ERROR: OUTPUT_SUFFIX inválido: ${OUTPUT_SUFFIX}" >&2
    exit 2
  fi
  OUTPUT_PREFIX="out/${MATCH_ID}_${OUTPUT_SUFFIX}"
fi

TMP_STARTUP="$(mktemp)"
trap 'rm -f "${TMP_STARTUP}"' EXIT

cat > "${TMP_STARTUP}" <<'STARTUP_EOF'
#!/usr/bin/env bash
set -euo pipefail

LOG_FILE="/var/log/clara_tpu_run.log"
SECRETS_DIR="/dev/shm/clara_secrets"
SCRATCH="/mnt/scratch"
META_BASE="http://metadata.google.internal/computeMetadata/v1"

exec > >(tee -a "${LOG_FILE}") 2>&1

log() {
  printf '[%s] [clara-tpu] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

meta() {
  curl -fsS -H "Metadata-Flavor: Google" "${META_BASE}/$1" 2>/dev/null || true
}

meta_attr() {
  meta "instance/attributes/$1"
}

BUCKET="$(meta_attr BUCKET)"
IMAGE_URI="$(meta_attr IMAGE_URI)"
MATCH_ID="$(meta_attr MATCH_ID)"
DRIVE_PATH="$(meta_attr DRIVE_PATH)"
START_S="$(meta_attr START_S)"
END_S="$(meta_attr END_S)"
EXTRA_ARGS="$(meta_attr EXTRA_ARGS)"
OUTPUT_PREFIX="$(meta_attr OUTPUT_PREFIX)"
TPU_TYPE="$(meta_attr TPU_TYPE)"
TPU_BATCH_SIZE="$(meta_attr TPU_BATCH_SIZE)"
TPU_NAME_META="$(meta_attr TPU_NAME)"
VM_ZONE_FULL="$(meta instance/zone)"
TPU_ZONE="${VM_ZONE_FULL##*/}"
XLA_CACHE_LOCAL="${SCRATCH}/modelos/xla_cache"
XLA_CACHE_SYNCED=0

sync_xla_cache_to_gcs() {
  if [[ "${XLA_CACHE_SYNCED}" == "1" ]]; then
    return 0
  fi
  if [[ -n "${BUCKET}" && -d "${XLA_CACHE_LOCAL}" ]] && [[ -n "$(ls -A "${XLA_CACHE_LOCAL}" 2>/dev/null || true)" ]]; then
    log "Sincronizando caché de compilación XLA ${XLA_CACHE_LOCAL} -> gs://${BUCKET}/modelos/xla_cache/..."
    if gcloud storage rsync "${XLA_CACHE_LOCAL}" "gs://${BUCKET}/modelos/xla_cache" --recursive --quiet; then
      XLA_CACHE_SYNCED=1
    else
      log "AVISO: no se pudo sincronizar xla_cache a GCS."
    fi
  fi
}

cleanup() {
  local rc=$?
  set +e
  log "Finalizando corrida TPU (exit=${rc}). Limpiando secretos, sincronizando caché XLA y subiendo log..."
  rm -rf "${SECRETS_DIR}"
  sync_xla_cache_to_gcs || true
  if [[ -n "${BUCKET}" && -n "${OUTPUT_PREFIX}" && -f "${LOG_FILE}" ]]; then
    gcloud storage cp "${LOG_FILE}" "gs://${BUCKET}/${OUTPUT_PREFIX}/logs/run.log" --quiet || true
  fi
  if [[ -n "${TPU_NAME_META}" && -n "${TPU_ZONE}" ]]; then
    log "Autodestruyendo Cloud TPU VM ${TPU_NAME_META} (${TPU_ZONE})..."
    gcloud compute tpus tpu-vm delete "${TPU_NAME_META}" --zone="${TPU_ZONE}" --quiet || true
  fi
  exit "${rc}"
}
trap cleanup EXIT

mkdir -p "${SCRATCH}/raw" "${SCRATCH}/preproc" "${SCRATCH}/out/${MATCH_ID}" "${SCRATCH}/modelos" "${XLA_CACHE_LOCAL}" "${SCRATCH}/tmp"
chmod 0777 "${SCRATCH}"

if ! command -v docker >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends docker.io ca-certificates curl
  systemctl enable --now docker
else
  systemctl is-active --quiet docker || systemctl start docker
fi

AR_HOST="${IMAGE_URI%%/*}"
gcloud auth configure-docker "${AR_HOST}" --quiet
docker pull "${IMAGE_URI}"

log "Sincronizando modelos gs://${BUCKET}/modelos/ -> ${SCRATCH}/modelos/..."
gcloud storage rsync "gs://${BUCKET}/modelos" "${SCRATCH}/modelos" --recursive --quiet || true

PREPROC_LOCAL="${SCRATCH}/preproc/${MATCH_ID}_clara.mp4"
PREPROC_GCS="gs://${BUCKET}/preproc/${MATCH_ID}_clara.mp4"
if gcloud storage ls "${PREPROC_GCS}" >/dev/null 2>&1; then
  log "Descargando checkpoint preprocesado ${PREPROC_GCS}..."
  gcloud storage cp "${PREPROC_GCS}" "${PREPROC_LOCAL}" --quiet
elif [[ "${DRIVE_PATH}" == gs://* ]]; then
  log "Descargando video desde GCS ${DRIVE_PATH}..."
  gcloud storage cp "${DRIVE_PATH}" "${PREPROC_LOCAL}" --quiet
else
  mkdir -p "${SECRETS_DIR}" && chmod 0700 "${SECRETS_DIR}"
  RCLONE_CONF="${SECRETS_DIR}/rclone.conf"
  gcloud secrets versions access latest --secret="clara-rclone-conf" > "${RCLONE_CONF}"
  chmod 0600 "${RCLONE_CONF}"
  if ! command -v rclone >/dev/null 2>&1; then
    apt-get update -qq && apt-get install -y -qq rclone
  fi
  RAW_LOCAL="${SCRATCH}/raw/${MATCH_ID}_raw.mp4"
  rclone copyto --config "${RCLONE_CONF}" "${DRIVE_PATH}" "${RAW_LOCAL}"
  PREP_ARGS=("${RAW_LOCAL}" --output-dir "${SCRATCH}/preproc" --output-name "${MATCH_ID}_clara.mp4")
  [[ -n "${START_S}" ]] && PREP_ARGS+=(--start-s "${START_S}")
  [[ -n "${END_S}" ]] && PREP_ARGS+=(--end-s "${END_S}")
  docker run --rm -v "${SCRATCH}:${SCRATCH}" --entrypoint python "${IMAGE_URI}" \
    /app/video_preprocessor.py "${PREP_ARGS[@]}"
  gcloud storage cp "${PREPROC_LOCAL}" "${PREPROC_GCS}" --quiet
  rm -f "${RAW_LOCAL}"
fi

DOCKER_TPU_ARGS=(
  --rm
  --privileged
  --net=host
  -e PJRT_DEVICE=TPU
  -e TPU_ACCELERATOR_TYPE="${TPU_TYPE}"
  -e CLARA_XLA_CACHE_DIR="${XLA_CACHE_LOCAL}"
  -e YOLO_CONFIG_DIR=/tmp/ultralytics_cfg
  -v "${SCRATCH}:${SCRATCH}"
)

log "Verificando stack Cloud TPU dentro del contenedor..."
docker run "${DOCKER_TPU_ARGS[@]}" --entrypoint python "${IMAGE_URI}" \
  /app/scripts/gcp/check_tpu_stack.py

log "Ejecutando LUCIA/CLARA en Cloud TPU (--accelerator auto --tpu-batch-size ${TPU_BATCH_SIZE})..."
# shellcheck disable=SC2086
docker run "${DOCKER_TPU_ARGS[@]}" --entrypoint python "${IMAGE_URI}" \
  /app/lucia_pipeline.py "${PREPROC_LOCAL}" \
  --skip-preprocess \
  --accelerator auto \
  --tpu-batch-size "${TPU_BATCH_SIZE}" \
  --out "${SCRATCH}/out/${MATCH_ID}" \
  ${EXTRA_ARGS}

log "Subiendo resultados a gs://${BUCKET}/${OUTPUT_PREFIX}/..."
sync_xla_cache_to_gcs || true
gcloud storage rsync "${SCRATCH}/out/${MATCH_ID}" "gs://${BUCKET}/${OUTPUT_PREFIX}" --recursive --quiet
log "Corrida Cloud TPU completada con éxito."
STARTUP_EOF

STARTUP_GCS="gs://${BUCKET}/${OUTPUT_PREFIX}/startup_clara_tpu.sh"
echo "[launch-tpu] Subiendo startup script -> ${STARTUP_GCS}..."
gcloud storage cp "${TMP_STARTUP}" "${STARTUP_GCS}" --quiet

GCLOUD_ARGS=(
  compute tpus tpu-vm create "${TPU_NAME}"
  --project="${PROJECT_ID}"
  --zone="${TPU_ZONE}"
  --accelerator-type="${TPU_TYPE}"
  --version="${TPU_RUNTIME_VERSION}"
  --scopes=https://www.googleapis.com/auth/cloud-platform
  --metadata="^|^startup-script-url=${STARTUP_GCS}|BUCKET=${BUCKET}|IMAGE_URI=${IMAGE_URI}|MATCH_ID=${MATCH_ID}|DRIVE_PATH=${DRIVE_PATH}|START_S=${START_S}|END_S=${END_S}|EXTRA_ARGS=${EXTRA_ARGS}|OUTPUT_PREFIX=${OUTPUT_PREFIX}|TPU_TYPE=${TPU_TYPE}|TPU_BATCH_SIZE=${TPU_BATCH_SIZE}|TPU_NAME=${TPU_NAME}"
)

if [[ "${SPOT}" == "1" ]]; then
  GCLOUD_ARGS+=(--spot)
fi
if [[ -n "${SERVICE_ACCOUNT}" ]]; then
  GCLOUD_ARGS+=(--service-account="${SERVICE_ACCOUNT}")
fi

echo "[launch-tpu] Creando Cloud TPU VM ${TPU_NAME} (type=${TPU_TYPE}, zone=${TPU_ZONE}, runtime=${TPU_RUNTIME_VERSION}, spot=${SPOT})..."
gcloud "${GCLOUD_ARGS[@]}"

echo "[launch-tpu] Cloud TPU VM lanzada."
echo "  Log en vivo: gcloud compute tpus tpu-vm ssh ${TPU_NAME} --zone=${TPU_ZONE} --command='tail -f /var/log/clara_tpu_run.log'"
echo "  Log final:   gs://${BUCKET}/${OUTPUT_PREFIX}/logs/run.log"
echo "  Salida:      gs://${BUCKET}/${OUTPUT_PREFIX}/"
