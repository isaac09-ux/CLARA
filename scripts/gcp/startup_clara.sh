#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# startup_clara.sh — Runner efimero en VM Spot GCP (multi-GPU NVIDIA: L4, T4,
# G4/vGPU, A100, H100; drivers Datacenter CUDA o GCP GRID/vWS + Local SSD/disco)
# =============================================================================
# Flujo:
#   1. Lee metadatos de instancia (BUCKET, IMAGE_URI, MATCH_ID, DRIVE_PATH,
#      START_S, END_S, EXTRA_ARGS).
#   2. Instala trap EXIT: limpia secretos en /dev/shm, sube log y autodestruye VM.
#   3. Monta Local SSD NVMe en /mnt/scratch.
#   4. Carga secretos (clara-rclone-conf, clara-gemini-key) solo en /dev/shm.
#   5. Sincroniza gs://$BUCKET/modelos/ -> /mnt/scratch/modelos/.
#   6. Checkpoint: si gs://$BUCKET/preproc/${MATCH_ID}_clara.mp4 existe, salta
#      Drive + NVENC; si no, baja de Drive, respalda en raw/, corre
#      video_preprocessor.py en GPU (--encoder nvenc), sube checkpoint y borra raw.
#   7. Ejecuta lucia_pipeline.py en GPU (--device cuda --skip-preprocess) y sube
#      resultados a gs://$BUCKET/out/${MATCH_ID}/.

LOG_FILE="/var/log/clara_run.log"
SECRETS_DIR="/dev/shm/clara_secrets"
SCRATCH="/mnt/scratch"
META_BASE="http://metadata.google.internal/computeMetadata/v1"

exec > >(tee -a "${LOG_FILE}") 2>&1

log() {
  printf '[%s] [clara-gcp] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

meta() {
  local path="$1"
  curl -fsS -H "Metadata-Flavor: Google" "${META_BASE}/${path}" 2>/dev/null || true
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
BENCHMARK_L4="$(meta_attr BENCHMARK_L4)"
BENCHMARK_PREPROC="$(meta_attr BENCHMARK_PREPROC)"
PREPROC_BENCH_RAW_GCS="$(meta_attr PREPROC_BENCH_RAW_GCS)"
GPU_PROFILE="$(meta_attr GPU_PROFILE)"
GPU_DRIVER_MODE="$(meta_attr GPU_DRIVER_MODE)"
GPU_ACCELERATOR="$(meta_attr GPU_ACCELERATOR)"
INSTALL_DRIVER_GCS="$(meta_attr INSTALL_DRIVER_GCS)"
GRID_DRIVER_URI="$(meta_attr GRID_DRIVER_URI)"
GRID_DRIVER_VERSION="$(meta_attr GRID_DRIVER_VERSION)"
GRID_DISABLE_GSP="$(meta_attr GRID_DISABLE_GSP)"
GRID_LICENSE_SERVER="$(meta_attr GRID_LICENSE_SERVER)"
GRID_TOKEN_GCS="$(meta_attr GRID_TOKEN_GCS)"

VM_NAME="$(meta instance/name)"
VM_MACHINE_TYPE_FULL="$(meta instance/machine-type)"
VM_MACHINE_TYPE="${VM_MACHINE_TYPE_FULL##*/}"
OUTPUT_PREFIX="out/${MATCH_ID}"
OUTPUT_SUFFIX="$(meta_attr OUTPUT_SUFFIX)"
if [[ -n "$OUTPUT_SUFFIX" ]]; then
  OUTPUT_PREFIX="out/${MATCH_ID}_${OUTPUT_SUFFIX}"
fi
RUNNER=/app/lucia_pipeline.py
if [[ "${BENCHMARK_L4}" == 1 ]]; then
  OUTPUT_PREFIX="benchmarks/${VM_NAME}"
  RUNNER=/app/scripts/gcp/benchmark_l4.py
elif [[ "${BENCHMARK_PREPROC}" == 1 ]]; then
  OUTPUT_PREFIX="benchmarks/${VM_NAME}"
  RUNNER=/app/scripts/gcp/benchmark_preproc_l4.py
fi
VM_ZONE_FULL="$(meta instance/zone)"
VM_ZONE="${VM_ZONE_FULL##*/}"
TRT_ENGINES_LOCAL="${SCRATCH}/modelos/engines"
HF_CACHE_LOCAL="${SCRATCH}/cache/hf"
NUMBA_CACHE_LOCAL="${SCRATCH}/cache/numba"
ENGINES_SYNCED=0
CACHES_SYNCED=0
ENGINE_WATCHER_PID=""

sync_runtime_caches_to_gcs() {
  if [[ "${CACHES_SYNCED}" == 1 || -z "${BUCKET}" ]]; then
    return 0
  fi
  local synced_any=0
  if [[ "${EXTRA_ARGS}" == *"--vit"* && -d "${HF_CACHE_LOCAL}" ]] && [[ -n "$(ls -A "${HF_CACHE_LOCAL}" 2>/dev/null)" ]]; then
    log "Sincronizando cache HuggingFace ${HF_CACHE_LOCAL}/ -> gs://${BUCKET}/cache/hf/..."
    if gcloud storage rsync -r --preserve-symlinks "${HF_CACHE_LOCAL}/" "gs://${BUCKET}/cache/hf/" --quiet 2>/dev/null \
      || gcloud storage rsync -r "${HF_CACHE_LOCAL}/" "gs://${BUCKET}/cache/hf/" --quiet; then
      synced_any=1
    else
      log "AVISO: no se pudo subir cache HuggingFace a gs://${BUCKET}/cache/hf/."
    fi
  fi
  if [[ -d "${NUMBA_CACHE_LOCAL}" ]] && [[ -n "$(ls -A "${NUMBA_CACHE_LOCAL}" 2>/dev/null)" ]]; then
    log "Sincronizando cache Numba ${NUMBA_CACHE_LOCAL}/ -> gs://${BUCKET}/cache/numba/..."
    if gcloud storage rsync -r "${NUMBA_CACHE_LOCAL}/" "gs://${BUCKET}/cache/numba/" --quiet; then
      synced_any=1
    else
      log "AVISO: no se pudo subir cache Numba a gs://${BUCKET}/cache/numba/."
    fi
  fi
  if [[ "${synced_any}" == 1 ]]; then
    CACHES_SYNCED=1
  fi
}

sync_trt_engines_to_gcs() {
  if [[ "${ENGINES_SYNCED}" == 1 ]]; then
    return 0
  fi
  if [[ -n "${BUCKET}" && -d "${TRT_ENGINES_LOCAL}" ]] && compgen -G "${TRT_ENGINES_LOCAL}/*.engine" >/dev/null; then
    log "Sincronizando engines TensorRT ${TRT_ENGINES_LOCAL}/*.engine -> gs://${BUCKET}/modelos/engines/..."
    if gcloud storage cp "${TRT_ENGINES_LOCAL}"/*.engine "gs://${BUCKET}/modelos/engines/" --quiet; then
      ENGINES_SYNCED=1
    else
      log "AVISO: no se pudieron subir los engines TensorRT a gs://${BUCKET}/modelos/engines/."
    fi
  fi
}

start_trt_engine_watcher() {
  if [[ -z "${BUCKET}" ]]; then
    return 0
  fi
  (
    set +e
    declare -A uploaded=()
    for f in "${TRT_ENGINES_LOCAL}"/*.engine; do
      [[ -f "$f" ]] && uploaded["$(basename "$f")"]=1
    done
    while sleep 20; do
      for f in "${TRT_ENGINES_LOCAL}"/*.engine; do
        [[ -f "$f" ]] || continue
        name="$(basename "$f")"
        if [[ -z "${uploaded[$name]+x}" ]]; then
          if gcloud storage cp "$f" "gs://${BUCKET}/modelos/engines/${name}" --quiet; then
            uploaded["$name"]=1
            log "Engine TensorRT respaldado en vivo: gs://${BUCKET}/modelos/engines/${name}"
          fi
        fi
      done
    done
  ) &
  ENGINE_WATCHER_PID=$!
}

stop_trt_engine_watcher() {
  if [[ -n "${ENGINE_WATCHER_PID}" ]]; then
    kill "${ENGINE_WATCHER_PID}" 2>/dev/null || true
    wait "${ENGINE_WATCHER_PID}" 2>/dev/null || true
    ENGINE_WATCHER_PID=""
  fi
}

cleanup() {
  local rc=$?
  set +e
  log "Finalizando ejecucion (exit=${rc}). Limpiando secretos y subiendo log..."
  stop_trt_engine_watcher
  rm -rf "${SECRETS_DIR}"

  # Subir el log PRIMERO: ante una preempción Spot (ventana de 30 s) el rsync
  # de caches multi-GB puede agotarse antes de terminar; garantizar el log en GCS.
  if [[ -n "${BUCKET}" && -n "${MATCH_ID}" && -f "${LOG_FILE}" ]]; then
    gcloud storage cp "${LOG_FILE}" "gs://${BUCKET}/${OUTPUT_PREFIX}/logs/run.log" --quiet || true
  fi

  sync_trt_engines_to_gcs || true
  sync_runtime_caches_to_gcs || true

  if [[ -n "${BUCKET}" && -n "${MATCH_ID}" && -f "${LOG_FILE}" ]]; then
    gcloud storage cp "${LOG_FILE}" "gs://${BUCKET}/${OUTPUT_PREFIX}/logs/run.log" --quiet || true
  fi

  if [[ -n "${VM_NAME}" && -n "${VM_ZONE}" ]]; then
    log "Autodestruyendo VM ${VM_NAME} en zona ${VM_ZONE}..."
    gcloud compute instances delete "${VM_NAME}" --zone="${VM_ZONE}" --quiet || true
  fi
  exit "${rc}"
}
trap cleanup EXIT

# 1. Validar metadatos obligatorios
for req in BUCKET IMAGE_URI MATCH_ID; do
  if [[ -z "${!req}" ]]; then
    log "ERROR: falta el metadato obligatorio ${req}."
    exit 2
  fi
done

log "Inicio de corrida: MATCH_ID=${MATCH_ID} BUCKET=${BUCKET} IMAGE=${IMAGE_URI}"
log "VM=${VM_NAME} ZONE=${VM_ZONE} MACHINE=${VM_MACHINE_TYPE:-unknown} PROFILE=${GPU_PROFILE:-l4} DRIVER_MODE=${GPU_DRIVER_MODE:-auto} START_S=${START_S:-none} END_S=${END_S:-none}"

# 2. Formatear y montar Local SSD NVMe en /mnt/scratch (con respaldo a disco de sistema si no hay NVMe, ej. G4 vGPU fraccional)
NVME_DEV="/dev/disk/by-id/google-local-nvme-ssd-0"
mkdir -p "${SCRATCH}"
if [[ -b "${NVME_DEV}" ]]; then
  if ! mountpoint -q "${SCRATCH}"; then
    if ! blkid "${NVME_DEV}" >/dev/null 2>&1; then
      log "Formateando ${NVME_DEV} como ext4..."
      mkfs.ext4 -F "${NVME_DEV}"
    fi
    mount -o discard,defaults "${NVME_DEV}" "${SCRATCH}"
    chmod 0777 "${SCRATCH}"
  fi
else
  AVAIL_GB="$(df -BG "${SCRATCH}" 2>/dev/null | awk 'NR==2 {print $4}')"
  log "AVISO: no hay Local SSD NVMe en ${NVME_DEV}; usando disco de sistema en ${SCRATCH} (libre=${AVAIL_GB:-?})."
  chmod 0777 "${SCRATCH}"
fi

mkdir -p \
  "${SCRATCH}/raw" \
  "${SCRATCH}/preproc" \
  "${SCRATCH}/out/${MATCH_ID}" \
  "${SCRATCH}/modelos" \
  "${SCRATCH}/modelos/panns_data" \
  "${SCRATCH}/tmp" \
  "${SCRATCH}/cache/hf" \
  "${SCRATCH}/cache/numba" \
  "${SCRATCH}/cache/torch" \
  "${SCRATCH}/cache/ultralytics"

# 3. Verificar o instalar driver NVIDIA (Datacenter CUDA, GCP GRID/vWS o G4 vGPU fraccional) y Docker + Toolkit
NEED_DRIVER_INSTALL=0
if [[ "${GPU_DRIVER_MODE}" == "grid-vws" || "${GPU_DRIVER_MODE}" == "grid-g4-vgpu" ]]; then
  NEED_DRIVER_INSTALL=1
elif [[ "${VM_MACHINE_TYPE}" =~ ^g4-standard-(6|12|24)$ || "${GPU_ACCELERATOR}" == *"-vws"* ]]; then
  NEED_DRIVER_INSTALL=1
elif ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  NEED_DRIVER_INSTALL=1
fi

if [[ "${NEED_DRIVER_INSTALL}" -eq 1 ]]; then
  DRIVER_SCRIPT_LOCAL="/tmp/install_nvidia_driver.sh"
  DRIVER_SRC="${INSTALL_DRIVER_GCS:-gs://${BUCKET}/scripts/install_nvidia_driver.sh}"
  log "Instalando/verificando driver NVIDIA (modo=${GPU_DRIVER_MODE:-auto}, máquina=${VM_MACHINE_TYPE:-unknown}, fuente=${DRIVER_SRC})..."
  if ! gcloud storage cp "${DRIVER_SRC}" "${DRIVER_SCRIPT_LOCAL}" --quiet; then
    log "ERROR: no se pudo descargar install_nvidia_driver.sh desde ${DRIVER_SRC}."
    exit 4
  fi
  chmod +x "${DRIVER_SCRIPT_LOCAL}"
  DRIVER_ARGS=(--mode "${GPU_DRIVER_MODE:-auto}")
  [[ -n "${VM_MACHINE_TYPE}" ]] && DRIVER_ARGS+=(--machine-type "${VM_MACHINE_TYPE}")
  [[ -n "${GPU_ACCELERATOR}" ]] && DRIVER_ARGS+=(--accelerator "${GPU_ACCELERATOR}")
  [[ -n "${GRID_DRIVER_URI}" ]] && DRIVER_ARGS+=(--grid-uri "${GRID_DRIVER_URI}")
  [[ -n "${GRID_DRIVER_VERSION}" ]] && DRIVER_ARGS+=(--grid-version "${GRID_DRIVER_VERSION}")
  [[ -n "${GRID_DISABLE_GSP}" ]] && DRIVER_ARGS+=(--disable-gsp "${GRID_DISABLE_GSP}")
  [[ -n "${GRID_LICENSE_SERVER}" ]] && DRIVER_ARGS+=(--license-server "${GRID_LICENSE_SERVER}")
  [[ -n "${GRID_TOKEN_GCS}" ]] && DRIVER_ARGS+=(--token-gcs "${GRID_TOKEN_GCS}")
  bash "${DRIVER_SCRIPT_LOCAL}" "${DRIVER_ARGS[@]}"
  rm -f "${DRIVER_SCRIPT_LOCAL}"
fi

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  log "ERROR: nvidia-smi no disponible o sin GPU activa en la VM."
  exit 4
fi
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader
FIRST_GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
GPU_COUNT="$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')"
if [[ "${GPU_COUNT}" -ge 2 ]]; then
  log "Modo Multi-GPU detectado (${GPU_COUNT} GPUs, ${FIRST_GPU_NAME}, $(nproc) vCPUs): GPU 0=YOLO26x-Pose | GPU 1=VBallNet+ReID/Aux+NVENC | CPU=ByteTrack/Analítica"
else
  log "Modo 1 GPU detectado (${GPU_COUNT} GPU, ${FIRST_GPU_NAME}, $(nproc) vCPUs)"
fi

# Detectar GPUs de cómputo puro sin bloque de silicio NVENC (A100, H100, H200, B200, A30)
GPU_HAS_NVENC=1
NVENC_LIB=""
if [[ "${FIRST_GPU_NAME}" =~ (A100|H100|H200|B200|A30) ]]; then
  GPU_HAS_NVENC=0
  log "GPU de cómputo puro (${FIRST_GPU_NAME}): sin silicio NVENC; se omite libnvidia-encode y el pre-proceso usará CPU (libx264)."
fi

# Verificar libnvidia-encode.so.1 en el host (necesario para h264_nvenc en contenedores)
if [[ "${GPU_HAS_NVENC}" -eq 1 ]]; then
NVENC_LIB="$(ldconfig -p | awk '/libnvidia-encode\.so\.1/ {if (!f) f=$NF} END {print f}')"
if [[ -n "${NVENC_LIB}" ]]; then
  log "NVENC host OK: ${NVENC_LIB}"
else
  log "libnvidia-encode.so.1 ausente en el host; detectando rama del driver NVIDIA..."
  DRV_SUFFIX="$({ dpkg-query -W -f='${Status}\t${Package}\n' 'libnvidia-compute-*' 'nvidia-utils-*' 2>/dev/null || true; } \
    | awk '$1=="install" && $2=="ok" && $3=="installed" {if (!s) {pkg=$4; sub(/:.*/, "", pkg); sub(/^(libnvidia-compute|nvidia-utils)-/, "", pkg); sub(/-open$/, "", pkg); s=pkg}} END {print s}')"
  if [[ -z "${DRV_SUFFIX}" ]]; then
    DRV_SUFFIX="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | awk -F. 'NR==1 {gsub(/[^0-9]/, "", $1); print $1}')"
  fi
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq || log "AVISO: apt-get update fallo al buscar libnvidia-encode-*."
  ENCODE_PKG=""
  if [[ -n "${DRV_SUFFIX}" ]]; then
    for cand in \
      "libnvidia-encode-${DRV_SUFFIX}" \
      "libnvidia-encode-${DRV_SUFFIX}-server" \
      "libnvidia-encode-${DRV_SUFFIX%-server}"; do
      if apt-cache show "${cand}" >/dev/null 2>&1; then
        ENCODE_PKG="${cand}"
        break
      fi
    done
  fi
  if [[ -n "${ENCODE_PKG}" ]]; then
    PKG_BRANCH="${ENCODE_PKG#libnvidia-encode-}"
    DECODE_PKG="libnvidia-decode-${PKG_BRANCH}"
    DRV_VER="$({ dpkg-query -W -f='${Status}\t${Version}\n' "libnvidia-compute-${PKG_BRANCH}" 2>/dev/null || true; } \
      | awk '$1=="install" && $2=="ok" && $3=="installed" {if (!v) v=$4} END {print v}')"
    NVENC_SPECS=("${ENCODE_PKG}")
    if [[ -n "${DRV_VER}" ]] && apt-cache madison "${ENCODE_PKG}" 2>/dev/null \
      | awk -F'|' -v v="${DRV_VER}" '{gsub(/^[ \t]+|[ \t]+$/, "", $2); if ($2 == v) found=1} END {exit !found}'; then
      NVENC_SPECS=("${ENCODE_PKG}=${DRV_VER}")
      if apt-cache madison "${DECODE_PKG}" 2>/dev/null \
        | awk -F'|' -v v="${DRV_VER}" '{gsub(/^[ \t]+|[ \t]+$/, "", $2); if ($2 == v) found=1} END {exit !found}'; then
        NVENC_SPECS=("${DECODE_PKG}=${DRV_VER}" "${ENCODE_PKG}=${DRV_VER}")
      fi
    fi
    log "Instalando ${NVENC_SPECS[*]} para habilitar NVENC en contenedores..."
    if apt-get install -y -qq --no-install-recommends "${NVENC_SPECS[@]}"; then
      ldconfig
    else
      log "AVISO: no se pudo instalar ${NVENC_SPECS[*]} (paquetes retenidos/conflictos del driver en el host); continuando sin NVENC host."
    fi
  else
    log "AVISO: no se encontro paquete libnvidia-encode-* para sufijo '${DRV_SUFFIX}'."
  fi
  NVENC_LIB="$(ldconfig -p | awk '/libnvidia-encode\.so\.1/ {if (!f) f=$NF} END {print f}')"
  if [[ -n "${NVENC_LIB}" ]]; then
    log "NVENC host listo: ${NVENC_LIB}"
  else
    log "AVISO: libnvidia-encode.so.1 sigue ausente en el host tras instalar ${ENCODE_PKG:-ningun paquete}."
  fi
fi
fi

NEED_DOCKER_CONFIG=0
if ! command -v docker >/dev/null 2>&1; then
  log "Docker no instalado; instalando docker.io..."
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends docker.io ca-certificates curl gnupg
  systemctl enable --now docker
  NEED_DOCKER_CONFIG=1
else
  systemctl is-active --quiet docker || systemctl start docker
fi

if ! command -v nvidia-ctk >/dev/null 2>&1 && ! docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'; then
  log "nvidia-ctk/runtime NVIDIA no instalado; instalando nvidia-container-toolkit..."
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  if ! apt-cache show nvidia-container-toolkit >/dev/null 2>&1; then
    apt-get install -y -qq --no-install-recommends ca-certificates curl gnupg
    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
      | gpg --batch --yes --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
      | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
      > /etc/apt/sources.list.d/nvidia-container-toolkit.list
    apt-get update -qq
  fi
  apt-get install -y -qq --no-install-recommends nvidia-container-toolkit
  NEED_DOCKER_CONFIG=1
fi

if [[ "${NEED_DOCKER_CONFIG}" -eq 1 ]] || ! docker info --format '{{json .Runtimes}}' 2>/dev/null | grep -q '"nvidia"'; then
  log "Configurando runtime NVIDIA en Docker..."
  nvidia-ctk runtime configure --runtime=docker
  systemctl restart docker
fi

# 4. Cargar secretos en RAM (/dev/shm)
mkdir -p "${SECRETS_DIR}"
chmod 0700 "${SECRETS_DIR}"

RCLONE_CONF="${SECRETS_DIR}/rclone.conf"
if gcloud secrets versions access latest --secret="clara-rclone-conf" > "${RCLONE_CONF}" 2>/dev/null; then
  chmod 0600 "${RCLONE_CONF}"
  log "Secreto clara-rclone-conf cargado en /dev/shm."
else
  rm -f "${RCLONE_CONF}"
  log "AVISO: no se pudo leer clara-rclone-conf (solo necesario si no existe checkpoint en preproc/)."
fi

GEMINI_KEY_FILE="${SECRETS_DIR}/gemini.key"
GEMINI_API_KEY=""
if gcloud secrets versions access latest --secret="clara-gemini-key" > "${GEMINI_KEY_FILE}" 2>/dev/null; then
  chmod 0600 "${GEMINI_KEY_FILE}"
  GEMINI_API_KEY="$(tr -d '\r\n' < "${GEMINI_KEY_FILE}")"
  log "Secreto clara-gemini-key cargado en /dev/shm."
else
  rm -f "${GEMINI_KEY_FILE}"
  log "AVISO: no se pudo leer clara-gemini-key (las rutas CV locales siguen funcionando)."
fi

# 5. Autenticar Docker contra Artifact Registry y descargar imagen
AR_HOST="${IMAGE_URI%%/*}"
log "Autenticando Docker contra ${AR_HOST}..."
gcloud auth configure-docker "${AR_HOST}" --quiet
log "Descargando imagen ${IMAGE_URI}..."
docker pull "${IMAGE_URI}"

# 6. Sincronizar pesos y caches de modelos desde GCS al NVMe
if [[ "${BENCHMARK_PREPROC}" != 1 ]]; then
  log "Sincronizando gs://${BUCKET}/modelos/ -> ${SCRATCH}/modelos/..."
  gcloud storage rsync -r "gs://${BUCKET}/modelos/" "${SCRATCH}/modelos/" --quiet || \
    log "AVISO: gs://${BUCKET}/modelos/ vacio o inaccesible; se descargaran pesos faltantes en runtime."
  mkdir -p "${SCRATCH}/modelos/panns_data" "${TRT_ENGINES_LOCAL}"
  log "Sincronizando cache de engines TensorRT gs://${BUCKET}/modelos/engines/ -> ${TRT_ENGINES_LOCAL}/..."
  gcloud storage rsync -r "gs://${BUCKET}/modelos/engines/" "${TRT_ENGINES_LOCAL}/" --quiet || \
    log "AVISO: gs://${BUCKET}/modelos/engines/ vacio o inexistente; se exportara en runtime si aplica."
  if [[ "${EXTRA_ARGS}" == *"--vit"* ]]; then
    log "Sincronizando cache HuggingFace gs://${BUCKET}/cache/hf/ -> ${HF_CACHE_LOCAL}/..."
    (gcloud storage rsync -r --preserve-symlinks "gs://${BUCKET}/cache/hf/" "${HF_CACHE_LOCAL}/" --quiet 2>/dev/null \
      || gcloud storage rsync -r "gs://${BUCKET}/cache/hf/" "${HF_CACHE_LOCAL}/" --quiet) || \
      log "AVISO: gs://${BUCKET}/cache/hf/ vacio o inexistente; se descargara desde HuggingFace."
    log "Sincronizando cache Numba gs://${BUCKET}/cache/numba/ -> ${NUMBA_CACHE_LOCAL}/..."
    gcloud storage rsync -r "gs://${BUCKET}/cache/numba/" "${NUMBA_CACHE_LOCAL}/" --quiet || \
      log "AVISO: gs://${BUCKET}/cache/numba/ vacio o inexistente; se compilara en runtime."
  fi
else
  mkdir -p "${SCRATCH}/modelos/panns_data" "${TRT_ENGINES_LOCAL}"
  log "Modo BENCHMARK_PREPROC=1: omitiendo descarga de pesos ML y engines TensorRT."
fi

# Construir volumenes y variables exactas esperadas por CLARA (WORKDIR=/app)
DOCKER_BASE_ARGS=(
  --rm
  --gpus all
  --entrypoint /opt/venv/bin/python
  -v "${SCRATCH}:${SCRATCH}"
  -v "${SCRATCH}/modelos:/app/modelos:ro"
  -v "${SCRATCH}/modelos:/app/models"
  -v "${SCRATCH}/modelos/panns_data:/root/panns_data"
  -e "NVIDIA_DRIVER_CAPABILITIES=compute,utility,video"
  -e "CLARA_TRT_CACHE_DIR=/mnt/scratch/modelos/engines"
  -e "HF_HOME=${HF_CACHE_LOCAL}"
  -e "NUMBA_CACHE_DIR=${NUMBA_CACHE_LOCAL}"
  -e "TORCH_HOME=${SCRATCH}/cache/torch"
  -e "CLARA_TMP_DIR=${SCRATCH}/tmp"
  -e "YOLO_CONFIG_DIR=${SCRATCH}/cache/ultralytics"
)

SPOT_CHECKPOINT="$(meta_attr SPOT_CHECKPOINT)"
CHECKPOINT_FRAMES="$(meta_attr CLARA_CHECKPOINT_FRAMES)"
VBALLNET_COMPACT="$(meta_attr CLARA_VBALLNET_COMPACT)"
OCR_QUOTA_MAX_WAIT_S="$(meta_attr CLARA_OCR_QUOTA_MAX_WAIT_S)"
OCR_QUOTA_MAX_ATTEMPTS="$(meta_attr CLARA_OCR_QUOTA_MAX_ATTEMPTS)"
if [[ -n "${VBALLNET_COMPACT}" ]]; then
  DOCKER_BASE_ARGS+=(-e "CLARA_VBALLNET_COMPACT=${VBALLNET_COMPACT}")
fi
if [[ -n "${OCR_QUOTA_MAX_WAIT_S}" ]]; then
  DOCKER_BASE_ARGS+=(-e "CLARA_OCR_QUOTA_MAX_WAIT_S=${OCR_QUOTA_MAX_WAIT_S}")
fi
if [[ -n "${OCR_QUOTA_MAX_ATTEMPTS}" ]]; then
  DOCKER_BASE_ARGS+=(-e "CLARA_OCR_QUOTA_MAX_ATTEMPTS=${OCR_QUOTA_MAX_ATTEMPTS}")
fi
if [[ "$SPOT_CHECKPOINT" == 1 ]]; then
  [[ -n "$OUTPUT_SUFFIX" && "$BENCHMARK_L4" != 1 ]] || exit 2
  CHECKPOINT_URI="gs://${BUCKET}/checkpoints/${MATCH_ID}_${OUTPUT_SUFFIX}"
  # Vincular la recuperación a los bytes de la imagen, aunque se haya reasignado el tag.
  IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$IMAGE_URI")"
  [[ "$IMAGE_ID" =~ ^sha256:[a-f0-9]{64}$ ]] || exit 2
  LAUNCH_INFO="$(gcloud storage cat "$CHECKPOINT_URI/launch.txt")"
  EXPECTED_SHA="${LAUNCH_INFO%% *}"
  [[ "$EXPECTED_SHA" =~ ^[a-f0-9]{40}$ ]] || exit 2
  DOCKER_BASE_ARGS+=(-e "CLARA_CHECKPOINT_URI=$CHECKPOINT_URI" -e "CLARA_CHECKPOINT_IMAGE_ID=$IMAGE_ID"
                     -e "CLARA_CHECKPOINT_REVISION=$EXPECTED_SHA")
  if [[ -n "${CHECKPOINT_FRAMES}" ]]; then
    DOCKER_BASE_ARGS+=(-e "CLARA_CHECKPOINT_FRAMES=${CHECKPOINT_FRAMES}")
  fi
  log "Checkpoint de inferencia: $CHECKPOINT_URI · imagen=$IMAGE_ID"
  IMAGE_URI="$IMAGE_ID"
fi

if [[ -n "${GEMINI_API_KEY}" ]]; then
  DOCKER_ENV_FILE="${SECRETS_DIR}/docker.env"
  printf 'GEMINI_API_KEY=%s\n' "${GEMINI_API_KEY}" > "${DOCKER_ENV_FILE}"
  chmod 0600 "${DOCKER_ENV_FILE}"
  DOCKER_BASE_ARGS+=(--env-file "${DOCKER_ENV_FILE}")
fi

# Montar pesos de raiz (/app/yolo26*.pt, /app/sam3.pt, /app/court_best.pt) si existen en modelos/
# Nota: yolo26x-pose.pt ya viene pre-horneado en /app/yolo26x-pose.pt dentro de la imagen;
# si tambien existe en gs://$BUCKET/modelos/, este montaje lo sobreescribe en :ro.
for w in yolo26m.pt yolo26l.pt yolo26x.pt yolo26x-pose.pt yolo26m-pose.pt sam3.pt court_best.pt; do
  if [[ -f "${SCRATCH}/modelos/${w}" ]]; then
    DOCKER_BASE_ARGS+=(-v "${SCRATCH}/modelos/${w}:/app/${w}:ro")
  fi
done

# Modo dedicado: Benchmark A/B del preprocesador de video v2 en GPU (sin inferencia ML)
if [[ "${BENCHMARK_PREPROC}" == 1 ]]; then
  OUT_LOCAL="${SCRATCH}/out/${MATCH_ID}"
  mkdir -p "${OUT_LOCAL}" "${SCRATCH}/raw"
  BENCH_ENCODER="nvenc"
  if [[ "${GPU_HAS_NVENC}" -ne 1 || -z "${NVENC_LIB}" ]]; then
    BENCH_ENCODER="cpu"
    log "NVENC no disponible en esta GPU/host; corriendo benchmark preproc con --encoder cpu."
  fi
  BENCH_ARGS=(
    /app/scripts/gcp/benchmark_preproc_l4.py
    --out "${OUT_LOCAL}"
    --encoder "${BENCH_ENCODER}"
  )
  if [[ -n "${PREPROC_BENCH_RAW_GCS}" ]]; then
    BENCH_RAW_LOCAL="${SCRATCH}/raw/bench_raw.mp4"
    log "Descargando video raw para benchmark: ${PREPROC_BENCH_RAW_GCS} -> ${BENCH_RAW_LOCAL}..."
    gcloud storage cp "${PREPROC_BENCH_RAW_GCS}" "${BENCH_RAW_LOCAL}" --quiet
    BENCH_ARGS+=(--raw-video "${BENCH_RAW_LOCAL}")
  fi
  if [[ -n "${EXTRA_ARGS}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARR=( ${EXTRA_ARGS} )
    BENCH_ARGS+=("${EXTRA_ARR[@]}")
  fi
  log "Ejecutando ${BENCH_ARGS[*]}"
  rc=0
  docker run "${DOCKER_BASE_ARGS[@]}" "${IMAGE_URI}" "${BENCH_ARGS[@]}" || rc=$?
  log "Subiendo reporte a gs://${BUCKET}/${OUTPUT_PREFIX}/..."
  gcloud storage rsync -r "${OUT_LOCAL}/" "gs://${BUCKET}/${OUTPUT_PREFIX}/" --quiet
  exit "${rc}"
fi

# 7. Checkpoint de pre-procesamiento
PREPROC_GCS="gs://${BUCKET}/preproc/${MATCH_ID}_clara.mp4"
PREPROC_LOCAL="${SCRATCH}/preproc/${MATCH_ID}_clara.mp4"

if gcloud storage ls "${PREPROC_GCS}" >/dev/null 2>&1; then
  log "Checkpoint encontrado en ${PREPROC_GCS}; saltando Drive y NVENC."
  gcloud storage cp "${PREPROC_GCS}" "${PREPROC_LOCAL}" --quiet
elif [[ "${BENCHMARK_L4}" == 1 ]]; then
  log "ERROR: la comparación requiere el mismo checkpoint en ${PREPROC_GCS}."
  exit 5
else
  RAW_GCS="gs://${BUCKET}/raw/${MATCH_ID}.mp4"
  RAW_LOCAL="${SCRATCH}/raw/${MATCH_ID}.mp4"
  if gcloud storage ls "${RAW_GCS}" >/dev/null 2>&1; then
    log "Respaldo raw encontrado en ${RAW_GCS}; evitando re-descarga desde Google Drive."
    gcloud storage cp "${RAW_GCS}" "${RAW_LOCAL}" --quiet
  else
    if [[ -z "${DRIVE_PATH}" ]]; then
      log "ERROR: no hay checkpoint en ${PREPROC_GCS} ni respaldo en ${RAW_GCS}, y DRIVE_PATH esta vacio."
      exit 5
    fi
    if [[ ! -s "${RCLONE_CONF}" ]]; then
      log "ERROR: falta clara-rclone-conf para descargar desde Google Drive."
      exit 6
    fi
    if ! command -v rclone >/dev/null 2>&1; then
      log "Instalando rclone..."
      DEBIAN_FRONTEND=noninteractive apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rclone
    fi

    log "Descargando desde Drive (${DRIVE_PATH}) -> ${RAW_LOCAL}..."
    rclone copyto --config "${RCLONE_CONF}" --stats=30s --stats-one-line "${DRIVE_PATH}" "${RAW_LOCAL}"

    log "Respaldando raw en ${RAW_GCS}..."
    gcloud storage cp "${RAW_LOCAL}" "${RAW_GCS}" --quiet
  fi

  PREPROC_ENCODER="nvenc"
  if [[ "${GPU_HAS_NVENC}" -ne 1 || -z "${NVENC_LIB}" ]]; then
    PREPROC_ENCODER="cpu"
    log "NVENC no disponible en esta GPU/host; usando --encoder cpu (libx264) para pre-proceso."
  fi
  PREPROC_WORKERS="$(meta_attr CLARA_PREPROC_WORKERS)"
  PREPROC_WORKERS="${PREPROC_WORKERS:-auto}"
  PREPROC_ARGS=(
    /app/video_preprocessor.py
    "${RAW_LOCAL}"
    --encoder "${PREPROC_ENCODER}"
    --workers "${PREPROC_WORKERS}"
    --max-height 1080
    --no-faststart
    --timeout 0
  )
  if [[ -n "${START_S}" ]]; then
    PREPROC_ARGS+=(--desde "${START_S}")
  fi
  if [[ -n "${END_S}" ]]; then
    PREPROC_ARGS+=(--hasta "${END_S}")
  fi

  log "Ejecutando video_preprocessor.py (--encoder ${PREPROC_ENCODER}, --workers ${PREPROC_WORKERS})..."
  PREPROC_LOG="${SCRATCH}/tmp/preproc_stdout.log"
  docker run "${DOCKER_BASE_ARGS[@]}" "${IMAGE_URI}" "${PREPROC_ARGS[@]}" 2>&1 | tee "${PREPROC_LOG}"

  # Convertir \r -> \n porque la barra de progreso escribe "\r...\r" sin \n antes de "[preprocessor] Listo:"
  PRODUCED_PATH="$(tr '\r' '\n' < "${PREPROC_LOG}" | sed -n 's/^\[preprocessor\] Listo: //p' | tail -n 1)"

  # Si el parseo fallo o apunto al raw cuando hubo recorte, buscar el *_clara.mp4 real (incl. _t{start}_{end}_clara.mp4)
  if [[ -z "${PRODUCED_PATH}" || ! -s "${PRODUCED_PATH}" || ( "${PRODUCED_PATH}" == "${RAW_LOCAL}" && ( -n "${START_S}" || -n "${END_S}" ) ) ]]; then
    CANDIDATE_PATH="$(find "${SCRATCH}/raw" -maxdepth 1 -type f -name "${MATCH_ID}*_clara.mp4" -size +0c -printf '%T@ %p\n' \
      | sort -n | tail -n 1 | cut -d' ' -f2-)"
    if [[ -n "${CANDIDATE_PATH}" && -s "${CANDIDATE_PATH}" ]]; then
      PRODUCED_PATH="${CANDIDATE_PATH}"
    fi
  fi

  if [[ -z "${PRODUCED_PATH}" || ! -s "${PRODUCED_PATH}" ]]; then
    log "ERROR: no se encontro el archivo preprocesado (*_clara.mp4) tras ejecutar video_preprocessor.py."
    ls -lh "${SCRATCH}/raw" || true
    exit 7
  fi

  # Nunca subir el raw HDR sin procesar por accidente: solo aceptar RAW_LOCAL si no hubo recorte y se confirmo passthrough SDR.
  if [[ "${PRODUCED_PATH}" == "${RAW_LOCAL}" ]]; then
    if [[ -n "${START_S}" || -n "${END_S}" ]] || ! grep -q "No necesita pre-proceso" "${PREPROC_LOG}"; then
      log "ERROR: video_preprocessor.py no produjo un *_clara.mp4 valido (PRODUCED_PATH=${PRODUCED_PATH}, START_S=${START_S:-none}, END_S=${END_S:-none})."
      ls -lh "${SCRATCH}/raw" || true
      exit 7
    fi
    log "Video original ya SDR dentro de limites (passthrough confirmado); usando ${RAW_LOCAL}."
  fi

  if [[ "${PRODUCED_PATH}" != "${PREPROC_LOCAL}" ]]; then
    mv -f "${PRODUCED_PATH}" "${PREPROC_LOCAL}"
  fi

  log "Archivo preprocesado listo: ${PREPROC_LOCAL} ($(du -h "${PREPROC_LOCAL}" | cut -f1))"
  log "Subiendo checkpoint a ${PREPROC_GCS}..."
  gcloud storage cp "${PREPROC_LOCAL}" "${PREPROC_GCS}" --quiet

  log "Liberando espacio NVMe: borrando raw local..."
  rm -rf "${SCRATCH}/raw/"*
fi

# 8. Ejecutar lucia_pipeline.py en GPU NVIDIA
OUT_LOCAL="${SCRATCH}/out/${MATCH_ID}"
mkdir -p "${OUT_LOCAL}"

LUCIA_ARGS=(
  "${RUNNER}"
  "${PREPROC_LOCAL}"
  --out "${OUT_LOCAL}"
  --skip-preprocess
  --device cuda
)

if [[ -n "${EXTRA_ARGS}" ]]; then
  # Permite pasar flags extra desde metadatos (ej. --mode scouting --pose yolo --yolo-half)
  # shellcheck disable=SC2206
  EXTRA_ARR=( ${EXTRA_ARGS} )
  LUCIA_ARGS+=("${EXTRA_ARR[@]}")
fi

log "Ejecutando ${LUCIA_ARGS[*]}"
start_trt_engine_watcher
rc=0
docker run "${DOCKER_BASE_ARGS[@]}" "${IMAGE_URI}" "${LUCIA_ARGS[@]}" || rc=$?
stop_trt_engine_watcher
sync_trt_engines_to_gcs || true
if [[ "${rc}" != 0 && "${BENCHMARK_L4}" != 1 ]]; then
  exit "${rc}"
fi

# 9. Conservar la comparación incluso si no pasa la meta de fps o de paridad.
log "Subiendo resultados a gs://${BUCKET}/${OUTPUT_PREFIX}/..."
gcloud storage rsync -r "${OUT_LOCAL}/" "gs://${BUCKET}/${OUTPUT_PREFIX}/" --quiet
if [[ "${rc}" != 0 ]]; then
  exit "${rc}"
fi
if [[ "$SPOT_CHECKPOINT" == 1 ]]; then
  # Solo una sincronización completa puede publicar la marca de éxito.
  test -s "$OUT_LOCAL/scouting_data.json" && test -s "$OUT_LOCAL/raw_tracks.json" || exit 8
  printf '%s\n' "$VM_NAME" | gcloud storage cp - "gs://${BUCKET}/${OUTPUT_PREFIX}/_SUCCESS" --quiet
fi
log "Corrida completada con exito para ${MATCH_ID}."
