#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# launch_match.sh — Lanza una VM Spot NVIDIA L4 (g2-standard-8 + Local SSD NVMe)
# para procesar un partido en CLARA y autodestruirse al terminar.
# =============================================================================
# Uso:
#   BUCKET=mi-bucket-clara ./scripts/gcp/launch_match.sh \
#     <MATCH_ID> <DRIVE_PATH> [START_S] [END_S] [EXTRA_ARGS]
#
# Si se omite EXTRA_ARGS, usa por defecto el perfil de producción L4 scouting:
#   --mode scouting --pose yolo --yolo-half --ball-detector vballnet \
#   --vballnet-model /mnt/scratch/modelos/VballNetV1_seq9_grayscale_148_h288_w512.onnx
#
# Ejemplos:
#   # Scouting GPU default (single-pass yolo26x-pose FP16 + VballNet):
#   BUCKET=clara-scouting-prod ./scripts/gcp/launch_match.sh \
#     copa_20261010 "gdrive:Volley/20261010_174417.mp4" 300 2100
#
#   # Override explícito (ej. calibrado con --pose yolo --yolo-half):
#   BUCKET=clara-scouting-prod ./scripts/gcp/launch_match.sh \
#     copa_20261010 "gdrive:Volley/20261010_174417.mp4" 300 2100 \
#     "--mode scouting --pose yolo --yolo-half --ball-detector vballnet --vballnet-model /mnt/scratch/modelos/VballNetV1_seq9_grayscale_148_h288_w512.onnx"

if [[ $# -lt 2 ]]; then
  cat >&2 <<'EOF'
Uso:
  BUCKET=<bucket> ./scripts/gcp/launch_match.sh <MATCH_ID> <DRIVE_PATH> [START_S] [END_S] [EXTRA_ARGS]

Variables de entorno configurables:
  BUCKET          (obligatoria) Bucket GCS para raw/, preproc/, modelos/, out/ y scripts/
  PROJECT_ID      Proyecto GCP (default: gcloud config get-value project)
  REGION          Region Artifact Registry (default: us-central1)
  ZONE            Zona preferida de la VM Spot (default: us-central1-a)
  FALLBACK_ZONES  Zonas L4 Spot de respaldo ante stockout (espacios/comas; vacío desactiva)
  REPO            Repositorio Artifact Registry (default: clara-repo)
  IMAGE_TAG       Tag de imagen Docker (default: latest)
  IMAGE_FAMILY    Familia de imagen CUDA (default: ubuntu-accelerator-2404-amd64-with-nvidia-580)
  IMAGE_PROJECT   Proyecto de la imagen CUDA (default: ubuntu-os-accelerator-images)
  MACHINE_TYPE    Tipo de maquina G2 con L4 integrada (default: g2-standard-8)
  MAX_RUN_DURATION Duracion maxima de seguridad (default: 3h)
  OUTPUT_SUFFIX   Sufijo opcional para separar resultados sin duplicar preproc/
  BENCHMARK_L4    Con 1 compara YOLO secuencial y agrupado sobre el mismo preproc, sin escribir en out/
  DEFAULT_EXTRA_ARGS Flags por defecto si se omite EXTRA_ARGS (default: scouting + --pose yolo --yolo-half + vballnet)
  SERVICE_ACCOUNT Email de Service Account de la VM (opcional; usa default si se omite)
EOF
  exit 1
fi

DEFAULT_EXTRA_ARGS="${DEFAULT_EXTRA_ARGS:---mode scouting --pose yolo --yolo-half --ball-detector vballnet --vballnet-model /mnt/scratch/modelos/VballNetV1_seq9_grayscale_148_h288_w512.onnx}"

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
ZONE="${ZONE:-us-central1-a}"
REPO="${REPO:-clara-repo}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
IMAGE_FAMILY="${IMAGE_FAMILY:-ubuntu-accelerator-2404-amd64-with-nvidia-580}"
IMAGE_PROJECT="${IMAGE_PROJECT:-ubuntu-os-accelerator-images}"
MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-8}"
MAX_RUN_DURATION="${MAX_RUN_DURATION:-3h}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-}"

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/clara:${IMAGE_TAG}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARTUP_LOCAL="${SCRIPT_DIR}/startup_clara.sh"
STARTUP_GCS="gs://${BUCKET}/scripts/startup_clara.sh"

# Nombre de instancia valido en GCE (minusculas, digitos y guiones, max 63 chars)
SAFE_ID="$(printf '%s' "${MATCH_ID}" | tr '[:upper:]_' '[:lower:]-' | tr -cd 'a-z0-9-' | cut -c1-40)"
VM_NAME="clara-${SAFE_ID}-$(date -u +'%m%d%H%M')"
OUTPUT_PREFIX="out/${MATCH_ID}"
if [[ -n "${OUTPUT_SUFFIX:-}" ]]; then
  [[ "$OUTPUT_SUFFIX" =~ ^[a-zA-Z0-9_-]{1,100}$ && "${BENCHMARK_L4:-0}" != 1 ]] || {
    echo "OUTPUT_SUFFIX inválido o incompatible con BENCHMARK_L4" >&2
    exit 2
  }
  OUTPUT_PREFIX="out/${MATCH_ID}_${OUTPUT_SUFFIX}"
  STARTUP_GCS="gs://${BUCKET}/${OUTPUT_PREFIX}/startup_clara.sh"
fi
if [[ "${SPOT_CHECKPOINT:-0}" == 1 ]]; then
  [[ "${OUTPUT_SUFFIX:-}" =~ ^(bytetrack|deepocsort|fullmatch)_[0-9a-f]{8}_[0-9]{8}T[0-9]{6}Z$ ]] || exit 2
  # Mismo nombre para un mismo trabajo. Compute rechaza un segundo creador simultáneo.
  VM_NAME="clara-${OUTPUT_SUFFIX//_/-}"
  VM_NAME="${VM_NAME,,}"
fi
if [[ "${BENCHMARK_L4:-0}" == 1 ]]; then
  if [[ -n "${CLARA_BENCHMARK_NAME:-}" ]]; then
    [[ "$CLARA_BENCHMARK_NAME" =~ ^clara-ids-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$ ]] || exit 2
    VM_NAME="$CLARA_BENCHMARK_NAME"
  fi
  OUTPUT_PREFIX="benchmarks/${VM_NAME}"
  STARTUP_GCS="gs://${BUCKET}/${OUTPUT_PREFIX}/startup_clara.sh"
  gcloud storage ls "gs://${BUCKET}/preproc/${MATCH_ID}_clara.mp4" >/dev/null
fi

echo "[launch] Subiendo ${STARTUP_LOCAL} -> ${STARTUP_GCS}..."
gcloud storage cp "${STARTUP_LOCAL}" "${STARTUP_GCS}" --quiet

# Nota GCP: g2-standard-8 incluye 1x NVIDIA L4 (1 Local SSD); g2-standard-24 incluye
# 2x NVIDIA L4 (exige exactamente 2 Local SSDs); g2-standard-48 exige 4; g2-standard-96 exige 8.
LOCAL_SSD_COUNT=1
case "${MACHINE_TYPE}" in
  g2-standard-24) LOCAL_SSD_COUNT=2 ;;
  g2-standard-48) LOCAL_SSD_COUNT=4 ;;
  g2-standard-96) LOCAL_SSD_COUNT=8 ;;
esac

# Zonas L4 Spot de respaldo en EE. UU. (priorizando primero ZONE y su misma región).
# Con SPOT_CHECKPOINT=1 sin FALLBACK_ZONES explícito, se conserva solo ZONE para
# no desalinear el monitoreo de preempción de run_tracking_smoke.sh.
if [[ -z "${FALLBACK_ZONES+x}" ]]; then
  if [[ "${SPOT_CHECKPOINT:-0}" == 1 ]]; then
    FALLBACK_ZONES=""
  else
    FALLBACK_ZONES="us-west1-a us-west1-b us-central1-a us-central1-b us-central1-c us-central1-f us-east1-b us-east1-c us-east4-a us-east4-c"
  fi
fi

_has_zone() {
  local needle="$1"
  shift
  local item
  for item in "$@"; do
    if [[ "${item}" == "${needle}" ]]; then
      return 0
    fi
  done
  return 1
}

ZONE_REGION="${ZONE%-*}"
CANDIDATE_ZONES=()
_append_unique_zone() {
  local z="${1:-}"
  [[ -n "${z}" ]] || return 0
  if (( ${#CANDIDATE_ZONES[@]} > 0 )) && _has_zone "${z}" "${CANDIDATE_ZONES[@]}"; then
    return 0
  fi
  CANDIDATE_ZONES+=("${z}")
}

_append_unique_zone "${ZONE}"
read -r -a _RAW_FALLBACK <<< "${FALLBACK_ZONES//,/ }"
for _z in "${_RAW_FALLBACK[@]}"; do
  if [[ "${_z%-*}" == "${ZONE_REGION}" ]]; then
    _append_unique_zone "${_z}"
  fi
done
for _z in "${_RAW_FALLBACK[@]}"; do
  _append_unique_zone "${_z}"
done

VM_SCOPES="${VM_SCOPES:-https://www.googleapis.com/auth/cloud-platform}"
COMMON_GCLOUD_TAIL=(
  --machine-type="${MACHINE_TYPE}"
  --provisioning-model=SPOT
  --instance-termination-action=DELETE
  --max-run-duration="${MAX_RUN_DURATION}"
  --maintenance-policy=TERMINATE
  --image-family="${IMAGE_FAMILY}"
  --image-project="${IMAGE_PROJECT}"
  --boot-disk-size=100GB
  --boot-disk-type=pd-balanced
  --scopes="${VM_SCOPES}"
  --metadata="^|^startup-script-url=${STARTUP_GCS}|install-nvidia-driver=True|BUCKET=${BUCKET}|IMAGE_URI=${IMAGE_URI}|MATCH_ID=${MATCH_ID}|DRIVE_PATH=${DRIVE_PATH}|START_S=${START_S}|END_S=${END_S}|EXTRA_ARGS=${EXTRA_ARGS}|BENCHMARK_L4=${BENCHMARK_L4:-0}|OUTPUT_SUFFIX=${OUTPUT_SUFFIX:-}|SPOT_CHECKPOINT=${SPOT_CHECKPOINT:-0}|CLARA_CHECKPOINT_FRAMES=${CLARA_CHECKPOINT_FRAMES:-}|CLARA_VBALLNET_COMPACT=${CLARA_VBALLNET_COMPACT:-}|CLARA_OCR_QUOTA_MAX_WAIT_S=${CLARA_OCR_QUOTA_MAX_WAIT_S:-}|CLARA_OCR_QUOTA_MAX_ATTEMPTS=${CLARA_OCR_QUOTA_MAX_ATTEMPTS:-}"
)

if [[ "$MACHINE_TYPE" == g2-standard-32 && -n "${CLARA_VISIBLE_CORES:-}" ]]; then
  COMMON_GCLOUD_TAIL+=(--visible-core-count="$CLARA_VISIBLE_CORES")
fi

for ((_ssd_i = 0; _ssd_i < LOCAL_SSD_COUNT; _ssd_i++)); do
  COMMON_GCLOUD_TAIL+=(--local-ssd=interface=NVME)
done

if [[ -n "${SERVICE_ACCOUNT}" ]]; then
  COMMON_GCLOUD_TAIL+=(--service-account="${SERVICE_ACCOUNT}")
fi

TRIED_ZONES=()
CHOSEN_ZONE=""
ERR_TMP="$(mktemp)"
trap 'rm -f -- "${ERR_TMP}"' EXIT

# Consumir cada zona como máximo una vez. Una respuesta ambigua no autoriza otra VM.
while (( ${#CANDIDATE_ZONES[@]} )); do
  try_zone="${CANDIDATE_ZONES[0]}"
  CANDIDATE_ZONES=("${CANDIDATE_ZONES[@]:1}")
  TRIED_ZONES+=("${try_zone}")

  echo "[launch] Creando VM Spot ${VM_NAME} (${MACHINE_TYPE}, ${try_zone}, imagen=${IMAGE_FAMILY})..."
  set +e
  gcloud compute instances create "${VM_NAME}" \
    --project="${PROJECT_ID}" \
    --zone="${try_zone}" \
    "${COMMON_GCLOUD_TAIL[@]}" 2>"${ERR_TMP}"
  rc=$?
  set -e
  if [[ -s "${ERR_TMP}" ]]; then
    cat "${ERR_TMP}" >&2
  fi

  if [[ "${rc}" -eq 0 ]]; then
    CHOSEN_ZONE="${try_zone}"
    break
  fi

  if ! grep -Eqi 'ZONE_RESOURCE_POOL_EXHAUSTED|REGION_RESOURCE_POOL_EXHAUSTED|POOL_CAPACITY_INSUFFICIENT|STOCKOUT|resource_availability|does not have enough resources' "${ERR_TMP}"; then
    exit "${rc}"
  fi
  if [[ -z "${FALLBACK_ZONES}" ]]; then
    echo "[launch] Sin capacidad en ${try_zone}. Respaldo desactivado (FALLBACK_ZONES vacío)." >&2
    exit "${rc}"
  fi
  (( ${#CANDIDATE_ZONES[@]} )) || break

  # zonesAvailable solo cambia la prioridad dentro de las zonas pendientes.
  hints="$(sed -nE 's/^[[:space:]]*zonesAvailable:[[:space:]]*//p' "${ERR_TMP}" | tr -cs '[:alnum:]-' ' ')"
  if [[ -n "${hints}" ]]; then
    preferred=()
    remaining=()
    for z in "${CANDIDATE_ZONES[@]}"; do
      if [[ " ${hints} " == *" ${z} "* ]]; then
        preferred+=("${z}")
      else
        remaining+=("${z}")
      fi
    done
    CANDIDATE_ZONES=("${preferred[@]}" "${remaining[@]}")
  fi
  echo "[launch] Sin capacidad L4 Spot en ${try_zone}. Probando ${CANDIDATE_ZONES[0]}..." >&2
done

if [[ -z "${CHOSEN_ZONE}" ]]; then
  echo "[launch] ERROR: sin stock L4 Spot en ninguna zona intentada: ${TRIED_ZONES[*]}" >&2
  exit 1
fi

echo "[launch] VM lanzada."
echo "  Log en vivo: gcloud compute ssh ${VM_NAME} --zone=${CHOSEN_ZONE} --command='tail -f /var/log/clara_run.log'"
echo "  Log final:   gs://${BUCKET}/${OUTPUT_PREFIX}/logs/run.log"
echo "  Salida:      gs://${BUCKET}/${OUTPUT_PREFIX}/"
