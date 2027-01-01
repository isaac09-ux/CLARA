#!/usr/bin/env bash
# =============================================================================
# install_nvidia_driver.sh — Instalador versátil de drivers NVIDIA para GCP
#
# Soporta GPUs estándar de cómputo y perfiles GRID / RTX Virtual Workstation
# (vWS) / vGPU fraccional de Google Cloud Platform:
#   - auto          : detecta automáticamente por tipo de máquina y acelerador:
#                       * g4-standard-6 / 12 / 24 -> grid-g4-vgpu
#                       * acelerador *-vws         -> grid-vws
#                       * g2 (L4), n1+T4/V100, g4-standard-48+, a2 (A100), a3 (H100) -> datacenter
#   - datacenter    : driver NVIDIA Data Center / CUDA (respeta driver sano preinstalado)
#   - grid-vws      : driver NVIDIA RTX Virtual Workstation (GRID) desde
#                     gs://nvidia-drivers-us-public/GRID/ (L4-vWS, T4-vWS, etc.)
#   - grid-g4-vgpu  : driver NVIDIA vGPU fraccional GCP desde
#                     gs://gce-nvidia-vgpu-drivers/G4_VGPU/ (g4-standard-6/12/24)
#
# Uso directo (en VM GCP) o invocado desde startup_clara.sh:
#   sudo bash scripts/gcp/install_nvidia_driver.sh --mode auto
#   sudo bash scripts/gcp/install_nvidia_driver.sh --mode grid-vws
#   sudo bash scripts/gcp/install_nvidia_driver.sh --mode grid-g4-vgpu
#   bash scripts/gcp/install_nvidia_driver.sh --mode auto --dry-run
# =============================================================================
set -euo pipefail

META_BASE="http://metadata.google.internal/computeMetadata/v1"
MODE="${GPU_DRIVER_MODE:-auto}"
GRID_DRIVER_URI="${GRID_DRIVER_URI:-}"
GRID_DRIVER_VERSION="${GRID_DRIVER_VERSION:-}"
GRID_DISABLE_GSP="${GRID_DISABLE_GSP:-1}"
GRID_LICENSE_SERVER="${GRID_LICENSE_SERVER:-}"
GRID_TOKEN_GCS="${GRID_TOKEN_GCS:-}"
DATACENTER_DRIVER_BRANCH="${DATACENTER_DRIVER_BRANCH:-580}"
MACHINE_TYPE_OVERRIDE="${MACHINE_TYPE_OVERRIDE:-}"
ACCELERATOR_OVERRIDE="${ACCELERATOR_OVERRIDE:-}"
DRY_RUN=0
FORCE=0

usage() {
  cat >&2 <<'EOF'
Uso:
  install_nvidia_driver.sh [opciones]

Opciones:
  --mode <auto|datacenter|grid-vws|grid-g4-vgpu>  Perfil de driver NVIDIA (default: auto)
  --grid-uri <gs://... | https://...>             URL/GCS explícita del instalador .run GRID/vGPU
  --grid-version <ver>                            Filtro de versión GRID/vGPU (ej. 570.148 o vGPU18)
  --datacenter-branch <rama>                      Rama APT fallback para datacenter (default: 580)
  --disable-gsp <0|1>                             Desactiva GSP en vWS si hay conflicto (default: 1)
  --license-server <host[:puerto]>                Servidor DLS/CLS opcional para /etc/nvidia/gridd.conf
  --token-gcs <gs://.../client_configuration_token.tok>  Token NLS opcional de licencia vGPU
  --machine-type <tipo>                           Sobrescribe detección de machine-type (útil en --dry-run)
  --accelerator <tipo>                            Sobrescribe detección de acelerador (ej. nvidia-l4-vws)
  --force                                         Reinstala aunque nvidia-smi ya responda
  --dry-run                                       Muestra plan de instalación sin modificar el host
EOF
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      [[ $# -ge 2 ]] || usage
      MODE="$2"
      shift 2
      ;;
    --grid-uri)
      [[ $# -ge 2 ]] || usage
      GRID_DRIVER_URI="$2"
      shift 2
      ;;
    --grid-version)
      [[ $# -ge 2 ]] || usage
      GRID_DRIVER_VERSION="$2"
      shift 2
      ;;
    --datacenter-branch)
      [[ $# -ge 2 ]] || usage
      DATACENTER_DRIVER_BRANCH="$2"
      shift 2
      ;;
    --disable-gsp)
      [[ $# -ge 2 ]] || usage
      GRID_DISABLE_GSP="$2"
      shift 2
      ;;
    --license-server)
      [[ $# -ge 2 ]] || usage
      GRID_LICENSE_SERVER="$2"
      shift 2
      ;;
    --token-gcs)
      [[ $# -ge 2 ]] || usage
      GRID_TOKEN_GCS="$2"
      shift 2
      ;;
    --machine-type)
      [[ $# -ge 2 ]] || usage
      MACHINE_TYPE_OVERRIDE="$2"
      shift 2
      ;;
    --accelerator)
      [[ $# -ge 2 ]] || usage
      ACCELERATOR_OVERRIDE="$2"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      ;;
    *)
      echo "Opción desconocida: $1" >&2
      usage
      ;;
  esac
done

case "${MODE}" in
  auto|datacenter|grid-vws|grid-g4-vgpu) ;;
  *)
    echo "ERROR: --mode inválido '${MODE}' (usa auto|datacenter|grid-vws|grid-g4-vgpu)." >&2
    exit 2
    ;;
esac

log() {
  printf '[%s] [nvidia-driver] %s\n' "$(date -u +'%Y-%m-%dT%H:%M:%SZ')" "$*"
}

meta() {
  local path="$1"
  curl -fsS --connect-timeout 2 --max-time 4 -H "Metadata-Flavor: Google" "${META_BASE}/${path}" 2>/dev/null || true
}

detect_machine_type() {
  if [[ -n "${MACHINE_TYPE_OVERRIDE}" ]]; then
    printf '%s' "${MACHINE_TYPE_OVERRIDE##*/}"
    return
  fi
  local raw
  raw="$(meta "instance/machine-type")"
  printf '%s' "${raw##*/}"
}

detect_accelerator_hint() {
  if [[ -n "${ACCELERATOR_OVERRIDE}" ]]; then
    printf '%s' "${ACCELERATOR_OVERRIDE}"
    return
  fi
  local hint
  hint="$(meta "instance/attributes/GPU_ACCELERATOR")"
  if [[ -n "${hint}" ]]; then
    printf '%s' "${hint}"
    return
  fi
  meta "instance/attributes/ACCELERATOR"
}

resolve_effective_mode() {
  local req_mode="$1"
  local mtype="$2"
  local accel="$3"
  if [[ "${req_mode}" != "auto" ]]; then
    printf '%s' "${req_mode}"
    return
  fi
  if [[ "${mtype}" =~ ^g4-standard-(6|12|24)$ ]]; then
    printf 'grid-g4-vgpu'
    return
  fi
  if [[ "${accel}" == *"-vws"* ]]; then
    printf 'grid-vws'
    return
  fi
  printf 'datacenter'
}

gpu_supports_nvenc() {
  local gpu_name="${1:-}"
  # A100, H100, H200, B200 y A30 no incluyen bloque de silicio NVENC
  if [[ "${gpu_name}" =~ (A100|H100|H200|B200|A30) ]]; then
    return 1
  fi
  return 0
}

is_grid_driver_loaded() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 1
  fi
  if ! nvidia-smi -L >/dev/null 2>&1; then
    return 1
  fi
  # El daemon nvidia-gridd o la licencia vGPU delatan un driver GRID/vWS activo
  if command -v nvidia-gridd >/dev/null 2>&1 || [[ -f /etc/nvidia/gridd.conf.template ]] || nvidia-smi -q 2>/dev/null | grep -qiE 'vGPU|GRID|RTX Virtual Workstation'; then
    return 0
  fi
  return 1
}

discover_grid_uri() {
  local target_mode="$1"
  if [[ -n "${GRID_DRIVER_URI}" ]]; then
    printf '%s' "${GRID_DRIVER_URI}"
    return 0
  fi
  if ! command -v gcloud >/dev/null 2>&1; then
    echo "ERROR: gcloud es necesario para descubrir el instalador GRID/vGPU desde GCS (o pasa --grid-uri)." >&2
    return 1
  fi

  local pattern=""
  local found=""
  if [[ "${target_mode}" == "grid-g4-vgpu" ]]; then
    if [[ -n "${GRID_DRIVER_VERSION}" ]]; then
      pattern="gs://gce-nvidia-vgpu-drivers/G4_VGPU/*${GRID_DRIVER_VERSION}*grid*.run"
    else
      pattern="gs://gce-nvidia-vgpu-drivers/G4_VGPU/NVIDIA-Linux-x86_64-*-grid-gcp.run"
    fi
    found="$(gcloud storage ls "${pattern}" 2>/dev/null | sort -V | tail -n 1 || true)"
    if [[ -z "${found}" ]]; then
      found="$(gcloud storage ls "gs://gce-nvidia-vgpu-drivers/G4_VGPU/*grid*.run" 2>/dev/null | sort -V | tail -n 1 || true)"
    fi
  else
    # grid-vws: buscar la versión más reciente en gs://nvidia-drivers-us-public/GRID/
    if [[ -n "${GRID_DRIVER_VERSION}" ]]; then
      found="$(gcloud storage ls "gs://nvidia-drivers-us-public/GRID/*${GRID_DRIVER_VERSION}*/*grid*.run" 2>/dev/null | sort -V | tail -n 1 || true)"
      if [[ -z "${found}" ]]; then
        found="$(gcloud storage ls "gs://nvidia-drivers-us-public/GRID/**NVIDIA-Linux-x86_64-*${GRID_DRIVER_VERSION}*grid*.run" 2>/dev/null | sort -V | tail -n 1 || true)"
      fi
    else
      local latest_dir
      latest_dir="$(gcloud storage ls "gs://nvidia-drivers-us-public/GRID/" 2>/dev/null | grep -E '/vGPU[^/]*/$' | sort -V | tail -n 1 || true)"
      if [[ -n "${latest_dir}" ]]; then
        found="$(gcloud storage ls "${latest_dir}NVIDIA-Linux-x86_64-*-grid*.run" 2>/dev/null | sort -V | tail -n 1 || true)"
      fi
      if [[ -z "${found}" ]]; then
        found="$(gcloud storage ls "gs://nvidia-drivers-us-public/GRID/*/*-grid*.run" 2>/dev/null | sort -V | tail -n 1 || true)"
      fi
    fi
  fi

  if [[ -z "${found}" ]]; then
    echo "ERROR: no se encontró ningún instalador .run en GCS para modo '${target_mode}'. Pasa --grid-uri explícito." >&2
    return 1
  fi
  printf '%s' "${found}"
}

prepare_kernel_build_env() {
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends \
    build-essential \
    dkms \
    libglvnd-dev \
    pkg-config \
    "linux-headers-$(uname -r)" || {
      log "AVISO: linux-headers-$(uname -r) exacto no disponible; instalando linux-headers-generic."
      apt-get install -y -qq --no-install-recommends build-essential dkms libglvnd-dev pkg-config linux-headers-generic
    }
}

blacklist_nouveau_and_unload() {
  cat > /etc/modprobe.d/blacklist-nouveau-clara.conf <<'EOF'
blacklist nouveau
options nouveau modeset=0
EOF
  if lsmod | grep -q '^nouveau '; then
    modprobe -r nouveau || true
  fi
  for mod in nvidia_drm nvidia_modeset nvidia_uvm nvidia; do
    if lsmod | grep -q "^${mod} "; then
      modprobe -r "${mod}" || true
    fi
  done
}

configure_grid_runtime() {
  local eff_mode="$1"
  if [[ "${eff_mode}" == "grid-vws" && "${GRID_DISABLE_GSP}" == "1" ]]; then
    log "Configurando NVreg_EnableGSPFirmware=0 para estabilidad GRID/vWS en GCP..."
    printf 'options nvidia NVreg_EnableGSPFirmware=0\n' > /etc/modprobe.d/nvidia-grid-gcp.conf
  fi

  if [[ -n "${GRID_TOKEN_GCS}" ]]; then
    mkdir -p /etc/nvidia/ClientConfigToken
    chmod 0755 /etc/nvidia/ClientConfigToken
    local tok_dest="/etc/nvidia/ClientConfigToken/$(basename "${GRID_TOKEN_GCS}")"
    gcloud storage cp "${GRID_TOKEN_GCS}" "${tok_dest}" --quiet
    chmod 0644 "${tok_dest}"
    log "Token NLS vGPU instalado en ${tok_dest}."
  fi

  if [[ -n "${GRID_LICENSE_SERVER}" || -n "${GRID_TOKEN_GCS}" ]]; then
    mkdir -p /etc/nvidia
    if [[ ! -f /etc/nvidia/gridd.conf && -f /etc/nvidia/gridd.conf.template ]]; then
      cp /etc/nvidia/gridd.conf.template /etc/nvidia/gridd.conf
    fi
    touch /etc/nvidia/gridd.conf
    if ! grep -q '^FeatureType=' /etc/nvidia/gridd.conf; then
      printf '\nFeatureType=1\n' >> /etc/nvidia/gridd.conf
    fi
    if [[ -n "${GRID_LICENSE_SERVER}" ]]; then
      local host="${GRID_LICENSE_SERVER%%:*}"
      local port="${GRID_LICENSE_SERVER#*:}"
      [[ "${port}" == "${host}" ]] && port="7070"
      sed -i '/^ServerAddress=/d;/^ServerPort=/d' /etc/nvidia/gridd.conf
      printf 'ServerAddress=%s\nServerPort=%s\n' "${host}" "${port}" >> /etc/nvidia/gridd.conf
    fi
    if systemctl list-unit-files 2>/dev/null | grep -q 'nvidia-gridd'; then
      systemctl enable --now nvidia-gridd || systemctl restart nvidia-gridd || true
    fi
  fi
}

install_grid_run_installer() {
  local eff_mode="$1"
  local uri="$2"
  local tmpdir
  tmpdir="$(mktemp -d /tmp/clara_grid_XXXXXX)"
  trap 'rm -rf -- "${tmpdir}"' RETURN

  local installer="${tmpdir}/nvidia-grid.run"
  log "Descargando instalador GRID/vGPU: ${uri}..."
  if [[ "${uri}" == gs://* ]]; then
    gcloud storage cp "${uri}" "${installer}" --quiet
  else
    curl -fSL "${uri}" -o "${installer}"
  fi
  chmod +x "${installer}"

  prepare_kernel_build_env
  blacklist_nouveau_and_unload

  # Detener display managers si existieran
  for dm in gdm gdm3 lightdm sddm; do
    systemctl stop "${dm}" 2>/dev/null || true
  done

  if [[ "${eff_mode}" == "grid-vws" && "${GRID_DISABLE_GSP}" == "1" ]]; then
    printf 'options nvidia NVreg_EnableGSPFirmware=0\n' > /etc/modprobe.d/nvidia-grid-gcp.conf
  fi

  log "Ejecutando instalador GRID/vGPU en modo silencioso (--silent --dkms)..."
  if ! "${installer}" --silent --dkms --no-questions --accept-license; then
    log "Reintentando instalador GRID/vGPU con módulos kernel open..."
    "${installer}" --silent --dkms --no-questions --accept-license --kernel-module-type=open
  fi
  ldconfig
  configure_grid_runtime "${eff_mode}"
}

install_datacenter_driver() {
  # 1) Intentar script oficial de GCP compute-gpu-installation
  local tmpdir
  tmpdir="$(mktemp -d /tmp/clara_dc_XXXXXX)"
  trap 'rm -rf -- "${tmpdir}"' RETURN
  if curl -fsSL "https://raw.githubusercontent.com/GoogleCloudPlatform/compute-gpu-installation/main/linux/install_gpu_driver.py" \
      -o "${tmpdir}/install_gpu_driver.py"; then
    log "Instalando driver NVIDIA Data Center vía script oficial GCP (install_gpu_driver.py)..."
    if python3 "${tmpdir}/install_gpu_driver.py"; then
      ldconfig
      return 0
    fi
    log "AVISO: install_gpu_driver.py falló; usando respaldo APT Ubuntu (${DATACENTER_DRIVER_BRANCH})."
  fi

  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  local pkg="nvidia-driver-${DATACENTER_DRIVER_BRANCH}-server-open"
  if ! apt-cache show "${pkg}" >/dev/null 2>&1; then
    pkg="nvidia-driver-${DATACENTER_DRIVER_BRANCH}-open"
  fi
  if ! apt-cache show "${pkg}" >/dev/null 2>&1; then
    pkg="nvidia-driver-${DATACENTER_DRIVER_BRANCH}-server"
  fi
  log "Instalando paquete APT ${pkg}..."
  apt-get install -y -qq --no-install-recommends "${pkg}" "nvidia-utils-${DATACENTER_DRIVER_BRANCH}-server" || \
    apt-get install -y -qq --no-install-recommends "${pkg}"
  ldconfig
}

MACHINE_TYPE="$(detect_machine_type)"
ACCEL_HINT="$(detect_accelerator_hint)"
EFF_MODE="$(resolve_effective_mode "${MODE}" "${MACHINE_TYPE}" "${ACCEL_HINT}")"

log "Detección: requested_mode=${MODE} effective_mode=${EFF_MODE} machine_type=${MACHINE_TYPE:-unknown} accelerator=${ACCEL_HINT:-integrated}"

if [[ "${DRY_RUN}" == 1 ]]; then
  echo "effective_mode=${EFF_MODE}"
  echo "machine_type=${MACHINE_TYPE:-unknown}"
  echo "accelerator=${ACCEL_HINT:-integrated}"
  if [[ "${EFF_MODE}" == "grid-g4-vgpu" ]]; then
    echo "bucket=gs://gce-nvidia-vgpu-drivers/G4_VGPU/"
    echo "secure_boot_note=requires --no-shielded-secure-boot"
  elif [[ "${EFF_MODE}" == "grid-vws" ]]; then
    echo "bucket=gs://nvidia-drivers-us-public/GRID/"
    echo "disable_gsp=${GRID_DISABLE_GSP}"
    echo "secure_boot_note=requires --no-shielded-secure-boot"
  else
    echo "source=preinstalled_or_gcp_datacenter_branch_${DATACENTER_DRIVER_BRANCH}"
  fi
  exit 0
fi

if [[ "${EUID}" -ne 0 ]]; then
  echo "ERROR: ejecuta install_nvidia_driver.sh como root (sudo) o usa --dry-run." >&2
  exit 1
fi

case "${EFF_MODE}" in
  datacenter)
    if [[ "${FORCE}" != 1 ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
      log "Driver NVIDIA Data Center ya activo y saludable; se omite reinstalación."
    else
      install_datacenter_driver
    fi
    ;;
  grid-vws|grid-g4-vgpu)
    if [[ "${FORCE}" != 1 ]] && is_grid_driver_loaded; then
      log "Driver NVIDIA GRID/vGPU ya activo y saludable; se omite reinstalación."
      configure_grid_runtime "${EFF_MODE}"
    else
      RESOLVED_URI="$(discover_grid_uri "${EFF_MODE}")"
      install_grid_run_installer "${EFF_MODE}" "${RESOLVED_URI}"
    fi
    ;;
esac

if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi -L >/dev/null 2>&1; then
  log "ERROR: nvidia-smi no respondió tras instalar el driver (${EFF_MODE}). Si Secure Boot está activo, relanza con --no-shielded-secure-boot."
  exit 4
fi

GPU_INFO="$(nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader)"
log "Driver verificado (${EFF_MODE}):"
printf '%s\n' "${GPU_INFO}"
FIRST_GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
if gpu_supports_nvenc "${FIRST_GPU_NAME}"; then
  log "Silicio NVENC soportado en '${FIRST_GPU_NAME}'."
else
  log "GPU de cómputo puro '${FIRST_GPU_NAME}' (sin NVENC en silicio; el preproc usará CPU libx264 automáticamente)."
fi
