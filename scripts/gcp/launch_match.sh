#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# launch_match.sh — Lanza una VM Spot NVIDIA en GCP (L4, T4, G4/vGPU, A100, H100,
# perfiles estándar CUDA o GRID / RTX Virtual Workstation vWS) para procesar un
# partido en CLARA y autodestruirse al terminar.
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
  IMAGE_FAMILY    Familia de imagen OS/CUDA (default por GPU_PROFILE; L4 usa ubuntu-accelerator-2404-amd64-with-nvidia-580)
  IMAGE_PROJECT   Proyecto de imagen OS/CUDA (default por GPU_PROFILE)
  GPU_PROFILE     Perfil GPU preconfigurado: l4 (default), l4-vws, t4, t4-vws, g4-vgpu, g4, a100, h100
  MACHINE_TYPE    Tipo de máquina GCE (sobrescribe el default de GPU_PROFILE)
  ACCELERATOR     Acelerador explícito para --accelerator (ej. type=nvidia-tesla-t4,count=1 o nvidia-l4-vws)
  LOCAL_SSD_COUNT Número de Local SSD NVMe a adjuntar (default auto según máquina; 0 para g4-vgpu)
  GPU_DRIVER_MODE Perfil de driver NVIDIA: auto (default), datacenter, grid-vws, grid-g4-vgpu
  GRID_DRIVER_URI URI explícita (gs:// o https://) del instalador .run GRID/vGPU (opcional)
  GRID_DRIVER_VERSION Filtro de versión GRID/vGPU al descubrir en GCS (ej. 570.148 o vGPU18)
  GRID_DISABLE_GSP Con 1 aplica NVreg_EnableGSPFirmware=0 en modo grid-vws (default: 1)
  GRID_LICENSE_SERVER Servidor DLS/CLS opcional para /etc/nvidia/gridd.conf (host[:puerto])
  GRID_TOKEN_GCS  URI gs:// de token NLS opcional para licenciamiento vGPU
  DISABLE_SECURE_BOOT Con 1 agrega --no-shielded-secure-boot (automático en grid-vws / grid-g4-vgpu)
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
GPU_PROFILE="${GPU_PROFILE:-l4}"
MAX_RUN_DURATION="${MAX_RUN_DURATION:-3h}"
SERVICE_ACCOUNT="${SERVICE_ACCOUNT:-}"
GRID_DRIVER_URI="${GRID_DRIVER_URI:-}"
GRID_DRIVER_VERSION="${GRID_DRIVER_VERSION:-}"
GRID_DISABLE_GSP="${GRID_DISABLE_GSP:-1}"
GRID_LICENSE_SERVER="${GRID_LICENSE_SERVER:-}"
GRID_TOKEN_GCS="${GRID_TOKEN_GCS:-}"

# Resolver defaults por perfil GPU sin pisar overrides explícitos del llamador
_DEFAULT_MACHINE="g2-standard-8"
_DEFAULT_ACCEL=""
_DEFAULT_DRIVER_MODE="auto"
_DEFAULT_IMAGE_FAMILY="ubuntu-accelerator-2404-amd64-with-nvidia-580"
_DEFAULT_IMAGE_PROJECT="ubuntu-os-accelerator-images"
_DEFAULT_LOCAL_SSD=""

case "${GPU_PROFILE}" in
  l4)
    ;;
  l4-vws)
    _DEFAULT_MACHINE="g2-standard-8"
    _DEFAULT_ACCEL="type=nvidia-l4-vws,count=1"
    _DEFAULT_DRIVER_MODE="grid-vws"
    _DEFAULT_IMAGE_FAMILY="ubuntu-2404-lts-amd64"
    _DEFAULT_IMAGE_PROJECT="ubuntu-os-cloud"
    ;;
  t4)
    _DEFAULT_MACHINE="n1-standard-8"
    _DEFAULT_ACCEL="type=nvidia-tesla-t4,count=1"
    _DEFAULT_DRIVER_MODE="auto"
    ;;
  t4-vws)
    _DEFAULT_MACHINE="n1-standard-8"
    _DEFAULT_ACCEL="type=nvidia-tesla-t4-vws,count=1"
    _DEFAULT_DRIVER_MODE="grid-vws"
    _DEFAULT_IMAGE_FAMILY="ubuntu-2404-lts-amd64"
    _DEFAULT_IMAGE_PROJECT="ubuntu-os-cloud"
    ;;
  g4-vgpu)
    # G4 fraccional (RTX PRO 6000 Blackwell vGPU: g4-standard-6/12/24)
    _DEFAULT_MACHINE="g4-standard-12"
    _DEFAULT_ACCEL=""
    _DEFAULT_DRIVER_MODE="grid-g4-vgpu"
    _DEFAULT_IMAGE_FAMILY="ubuntu-2404-lts-amd64"
    _DEFAULT_IMAGE_PROJECT="ubuntu-os-cloud"
    _DEFAULT_LOCAL_SSD="0"
    ;;
  g4)
    _DEFAULT_MACHINE="g4-standard-48"
    _DEFAULT_ACCEL=""
    _DEFAULT_DRIVER_MODE="auto"
    _DEFAULT_LOCAL_SSD="1"
    ;;
  a100)
    _DEFAULT_MACHINE="a2-highgpu-1g"
    _DEFAULT_ACCEL=""
    _DEFAULT_DRIVER_MODE="datacenter"
    _DEFAULT_LOCAL_SSD="1"
    ;;
  h100)
    _DEFAULT_MACHINE="a3-highgpu-1g"
    _DEFAULT_ACCEL=""
    _DEFAULT_DRIVER_MODE="datacenter"
    _DEFAULT_LOCAL_SSD="1"
    ;;
  *)
    echo "ERROR: GPU_PROFILE inválido '${GPU_PROFILE}' (usa l4|l4-vws|t4|t4-vws|g4-vgpu|g4|a100|h100)." >&2
    exit 2
    ;;
esac

MACHINE_TYPE="${MACHINE_TYPE:-${_DEFAULT_MACHINE}}"
GPU_DRIVER_MODE="${GPU_DRIVER_MODE:-${_DEFAULT_DRIVER_MODE}}"
case "${GPU_DRIVER_MODE}" in
  auto|datacenter|grid-vws|grid-g4-vgpu) ;;
  *)
    echo "ERROR: GPU_DRIVER_MODE inválido '${GPU_DRIVER_MODE}' (usa auto|datacenter|grid-vws|grid-g4-vgpu)." >&2
    exit 2
    ;;
esac

# Ajustar conteo de nvidia-l4-vws si el usuario eligió una G2 multi-GPU sin ACCELERATOR explícito
if [[ "${GPU_PROFILE}" == "l4-vws" && -z "${ACCELERATOR+x}" ]]; then
  case "${MACHINE_TYPE}" in
    g2-standard-24) _DEFAULT_ACCEL="type=nvidia-l4-vws,count=2" ;;
    g2-standard-48) _DEFAULT_ACCEL="type=nvidia-l4-vws,count=4" ;;
    g2-standard-96) _DEFAULT_ACCEL="type=nvidia-l4-vws,count=8" ;;
  esac
fi
ACCELERATOR="${ACCELERATOR-${_DEFAULT_ACCEL}}"

# Si el llamador pidió modo GRID/vWS o máquina G4 fraccional sin cambiar la imagen, preferir Ubuntu 24.04 limpio
if [[ "${GPU_DRIVER_MODE}" == "grid-vws" || "${GPU_DRIVER_MODE}" == "grid-g4-vgpu" ]] \
  || [[ "${MACHINE_TYPE}" =~ ^g4-standard-(6|12|24)$ ]] \
  || [[ "${ACCELERATOR}" == *"-vws"* ]]; then
  _DEFAULT_IMAGE_FAMILY="ubuntu-2404-lts-amd64"
  _DEFAULT_IMAGE_PROJECT="ubuntu-os-cloud"
fi
IMAGE_FAMILY="${IMAGE_FAMILY:-${_DEFAULT_IMAGE_FAMILY}}"
IMAGE_PROJECT="${IMAGE_PROJECT:-${_DEFAULT_IMAGE_PROJECT}}"

IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/clara:${IMAGE_TAG}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STARTUP_LOCAL="${SCRIPT_DIR}/startup_clara.sh"
INSTALL_DRIVER_LOCAL="${SCRIPT_DIR}/install_nvidia_driver.sh"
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
elif [[ "${BENCHMARK_PREPROC:-0}" == 1 ]]; then
  if [[ -n "${CLARA_BENCHMARK_NAME:-}" ]]; then
    [[ "$CLARA_BENCHMARK_NAME" =~ ^clara-preproc-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$ ]] || exit 2
    VM_NAME="$CLARA_BENCHMARK_NAME"
  fi
  OUTPUT_PREFIX="benchmarks/${VM_NAME}"
  STARTUP_GCS="gs://${BUCKET}/${OUTPUT_PREFIX}/startup_clara.sh"
fi

echo "[launch] Subiendo ${STARTUP_LOCAL} -> ${STARTUP_GCS}..."
gcloud storage cp "${STARTUP_LOCAL}" "${STARTUP_GCS}" --quiet
INSTALL_DRIVER_GCS="${STARTUP_GCS%/*}/install_nvidia_driver.sh"
if [[ -f "${INSTALL_DRIVER_LOCAL}" ]]; then
  echo "[launch] Subiendo ${INSTALL_DRIVER_LOCAL} -> ${INSTALL_DRIVER_GCS}..."
  gcloud storage cp "${INSTALL_DRIVER_LOCAL}" "${INSTALL_DRIVER_GCS}" --quiet
fi

# Nota GCP: g2-standard-8 incluye 1x NVIDIA L4 (1 Local SSD); g2-standard-24 exige 2;
# g2-standard-48 exige 4; g2-standard-96 exige 8; g4-standard-6/12/24 (vGPU fraccional) usa 0 por defecto.
if [[ -z "${LOCAL_SSD_COUNT+x}" ]]; then
  if [[ -n "${_DEFAULT_LOCAL_SSD}" ]]; then
    LOCAL_SSD_COUNT="${_DEFAULT_LOCAL_SSD}"
  else
    LOCAL_SSD_COUNT=1
    case "${MACHINE_TYPE}" in
      g2-standard-24) LOCAL_SSD_COUNT=2 ;;
      g2-standard-48) LOCAL_SSD_COUNT=4 ;;
      g2-standard-96) LOCAL_SSD_COUNT=8 ;;
      g4-standard-6|g4-standard-12|g4-standard-24) LOCAL_SSD_COUNT=0 ;;
    esac
  fi
fi
[[ "${LOCAL_SSD_COUNT}" =~ ^[0-9]+$ ]] || {
  echo "ERROR: LOCAL_SSD_COUNT inválido '${LOCAL_SSD_COUNT}'." >&2
  exit 2
}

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

# En modo GRID/vGPU desactivamos el instalador genérico de imagen para evitar
# conflictos con el instalador .run de GRID y desactivamos Secure Boot (módulo DKMS).
INSTALL_GCE_DRIVER_META="True"
NEED_NO_SECURE_BOOT="${DISABLE_SECURE_BOOT:-0}"
if [[ "${GPU_DRIVER_MODE}" == "grid-vws" || "${GPU_DRIVER_MODE}" == "grid-g4-vgpu" ]] \
  || [[ "${MACHINE_TYPE}" =~ ^g4-standard-(6|12|24)$ ]] \
  || [[ "${ACCELERATOR}" == *"-vws"* ]]; then
  INSTALL_GCE_DRIVER_META="False"
  NEED_NO_SECURE_BOOT="1"
fi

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
  --metadata="^|^startup-script-url=${STARTUP_GCS}|install-nvidia-driver=${INSTALL_GCE_DRIVER_META}|INSTALL_DRIVER_GCS=${INSTALL_DRIVER_GCS}|GPU_PROFILE=${GPU_PROFILE}|GPU_DRIVER_MODE=${GPU_DRIVER_MODE}|GPU_ACCELERATOR=${ACCELERATOR}|GRID_DRIVER_URI=${GRID_DRIVER_URI}|GRID_DRIVER_VERSION=${GRID_DRIVER_VERSION}|GRID_DISABLE_GSP=${GRID_DISABLE_GSP}|GRID_LICENSE_SERVER=${GRID_LICENSE_SERVER}|GRID_TOKEN_GCS=${GRID_TOKEN_GCS}|BUCKET=${BUCKET}|IMAGE_URI=${IMAGE_URI}|MATCH_ID=${MATCH_ID}|DRIVE_PATH=${DRIVE_PATH}|START_S=${START_S}|END_S=${END_S}|EXTRA_ARGS=${EXTRA_ARGS}|BENCHMARK_L4=${BENCHMARK_L4:-0}|BENCHMARK_PREPROC=${BENCHMARK_PREPROC:-0}|PREPROC_BENCH_RAW_GCS=${PREPROC_BENCH_RAW_GCS:-}|OUTPUT_SUFFIX=${OUTPUT_SUFFIX:-}|SPOT_CHECKPOINT=${SPOT_CHECKPOINT:-0}|CLARA_CHECKPOINT_FRAMES=${CLARA_CHECKPOINT_FRAMES:-}|CLARA_VBALLNET_COMPACT=${CLARA_VBALLNET_COMPACT:-}|CLARA_OCR_QUOTA_MAX_WAIT_S=${CLARA_OCR_QUOTA_MAX_WAIT_S:-}|CLARA_OCR_QUOTA_MAX_ATTEMPTS=${CLARA_OCR_QUOTA_MAX_ATTEMPTS:-}"
)

if [[ -n "${ACCELERATOR}" ]]; then
  COMMON_GCLOUD_TAIL+=(--accelerator="${ACCELERATOR}")
fi

if [[ "${NEED_NO_SECURE_BOOT}" == "1" ]]; then
  COMMON_GCLOUD_TAIL+=(--no-shielded-secure-boot)
fi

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

  echo "[launch] Creando VM Spot ${VM_NAME} (perfil=${GPU_PROFILE}, ${MACHINE_TYPE}, driver=${GPU_DRIVER_MODE}, ${try_zone}, imagen=${IMAGE_FAMILY})..."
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
  echo "[launch] Sin capacidad ${GPU_PROFILE} Spot en ${try_zone}. Probando ${CANDIDATE_ZONES[0]}..." >&2
done

if [[ -z "${CHOSEN_ZONE}" ]]; then
  echo "[launch] ERROR: sin stock ${GPU_PROFILE} Spot en ninguna zona intentada: ${TRIED_ZONES[*]}" >&2
  exit 1
fi

echo "[launch] VM lanzada."
echo "  Log en vivo: gcloud compute ssh ${VM_NAME} --zone=${CHOSEN_ZONE} --command='tail -f /var/log/clara_run.log'"
echo "  Log final:   gs://${BUCKET}/${OUTPUT_PREFIX}/logs/run.log"
echo "  Salida:      gs://${BUCKET}/${OUTPUT_PREFIX}/"
