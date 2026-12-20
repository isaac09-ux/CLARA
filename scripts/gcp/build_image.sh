#!/usr/bin/env bash
set -euo pipefail

# =============================================================================
# build_image.sh — Construye imagenes Docker de CLARA en GCP Cloud Build y
# opcionalmente limpia digests sin tag en Artifact Registry.
# =============================================================================
# Modos:
#   ./scripts/gcp/build_image.sh                 # Fast overlay (Dockerfile.gcp -> :latest, ~25s, free tier)
#   ./scripts/gcp/build_image.sh --base          # Base congelada (Dockerfile.base -> :base-cu13)
#   ./scripts/gcp/build_image.sh --prune         # Solo borra digests sin tag (nunca :latest ni :base-cu13)
#   ./scripts/gcp/build_image.sh --build --prune # Fast overlay + poda segura de digests sin tag
#   ./scripts/gcp/build_image.sh --base --prune  # Reconstruye base + poda segura de digests sin tag
#   ./scripts/gcp/build_image.sh --tag <TAG>     # Fast overlay con tag personalizado (admite --prune)

usage() {
  cat <<'EOF'
Uso:
  ./scripts/gcp/build_image.sh [opciones]

Opciones:
  --base         Reconstruye Dockerfile.base -> :base-cu13 (solo al cambiar requirements-gcp.txt o CUDA/TRT).
  --prune        Elimina digests sin tag en Artifact Registry; nunca elimina :latest, :base-cu13 ni tags activos.
                 Usado solo (--prune), únicamente poda sin lanzar Cloud Build.
  --build        Fuerza el build rapido de codigo (util junto con --prune: ./scripts/gcp/build_image.sh --build --prune).
  --tag <TAG>    Tag destino para el overlay de codigo (default: latest).
  -h, --help     Muestra esta ayuda.

Variables de entorno configurables:
  PROJECT_ID        Proyecto GCP (default: gcloud config get-value project)
  REGION            Region Artifact Registry (default: us-central1)
  REPO              Repositorio Artifact Registry (default: clara-repo)
  IMAGE_NAME        Nombre de la imagen (default: clara)
  IMAGE_TAG         Tag por defecto del overlay (default: latest)
  BASE_TAG          Tag de la imagen base congelada (default: base-cu13)
  MACHINE_TYPE      Maquina Cloud Build explicita (vacio en overlay = default free tier)
  BASE_MACHINE_TYPE Maquina Cloud Build para --base (default: e2-highcpu-8; vacio = default)
EOF
}

BUILD_BASE=0
DO_PRUNE=0
EXPLICIT_BUILD=0
TAG_OVERRIDE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --base)
      BUILD_BASE=1
      shift
      ;;
    --prune)
      DO_PRUNE=1
      shift
      ;;
    --build)
      EXPLICIT_BUILD=1
      shift
      ;;
    --tag)
      if [[ $# -lt 2 || -z "$2" ]]; then
        echo "ERROR: --tag requiere un valor." >&2
        exit 1
      fi
      TAG_OVERRIDE="$2"
      EXPLICIT_BUILD=1
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: opcion desconocida: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null)}"
if [[ -z "${PROJECT_ID}" ]]; then
  echo "ERROR: define PROJECT_ID o ejecuta 'gcloud config set project <ID>'." >&2
  exit 2
fi

REGION="${REGION:-us-central1}"
REPO="${REPO:-clara-repo}"
IMAGE_NAME="${IMAGE_NAME:-clara}"
IMAGE_TAG="${TAG_OVERRIDE:-${IMAGE_TAG:-latest}}"
BASE_TAG="${BASE_TAG:-base-cu13}"
MACHINE_TYPE="${MACHINE_TYPE:-}"
BASE_MACHINE_TYPE="${BASE_MACHINE_TYPE-e2-highcpu-8}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
IMAGE_PATH="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${IMAGE_NAME}"

prune_untagged_digests() {
  echo "[prune] Inspeccionando ${IMAGE_PATH} (protegiendo :latest, :${BASE_TAG} y todo digest con tag)..."

  local protected_digests=""
  local tag d
  for tag in "latest" "${BASE_TAG}"; do
    d="$(gcloud artifacts docker images list "${IMAGE_PATH}" \
      --project="${PROJECT_ID}" \
      --include-tags \
      --filter="tags:${tag}" \
      --format="value(digest)" 2>/dev/null || true)"
    if [[ -n "${d}" ]]; then
      protected_digests+=$'\n'"${d}"
    fi
  done

  local rows
  rows="$(gcloud artifacts docker images list "${IMAGE_PATH}" \
    --project="${PROJECT_ID}" \
    --include-tags \
    --format="value(digest,tags)")"

  local deleted=0
  local kept=0
  local digest tags
  while IFS=$'\t' read -r digest tags; do
    digest="${digest%$'\r'}"
    tags="${tags%$'\r'}"
    [[ -z "${digest}" ]] && continue

    # Nunca eliminar digests que tengan algun tag o que correspondan a :latest / :base-cu13
    if [[ -n "${tags}" ]]; then
      kept=$((kept + 1))
      continue
    fi
    if [[ -n "${protected_digests}" ]] && printf '%s\n' "${protected_digests}" | grep -Fxq "${digest}"; then
      kept=$((kept + 1))
      continue
    fi

    echo "[prune] Eliminando digest sin tag: ${IMAGE_PATH}@${digest}"
    # Artifact Registry rechaza en servidor borrar digests que aun tengan tags
    gcloud artifacts docker images delete "${IMAGE_PATH}@${digest}" \
      --project="${PROJECT_ID}" \
      --quiet
    deleted=$((deleted + 1))
  done <<< "${rows}"

  echo "[prune] Completado: ${deleted} digests sin tag eliminados (${kept} etiquetados conservados)."
}

run_cloud_build() {
  local dockerfile="$1"
  local target_tag="$2"
  local machine_type="$3"
  local git_sha
  git_sha="$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)"

  local cmd=(
    gcloud builds submit "${REPO_ROOT}"
    --project="${PROJECT_ID}"
    --config="${REPO_ROOT}/cloudbuild.yaml"
    --substitutions="_REGION=${REGION},_REPO=${REPO},_TAG=${target_tag},_DOCKERFILE=${dockerfile},_BASE_TAG=${BASE_TAG},_GIT_SHA=${git_sha}"
  )
  if [[ -n "${machine_type}" ]]; then
    cmd+=(--machine-type="${machine_type}")
  fi

  echo "[build] ${dockerfile} -> ${IMAGE_PATH}:${target_tag} (CLARA_GIT_SHA=${git_sha}, machine=${machine_type:-default/free-tier})"
  "${cmd[@]}"
}

# Ejecutar build salvo cuando se invoco exclusivamente `--prune`
if [[ "${BUILD_BASE}" -eq 1 ]]; then
  run_cloud_build "Dockerfile.base" "${BASE_TAG}" "${MACHINE_TYPE:-${BASE_MACHINE_TYPE}}"
elif [[ "${DO_PRUNE}" -eq 0 || "${EXPLICIT_BUILD}" -eq 1 ]]; then
  run_cloud_build "Dockerfile.gcp" "${IMAGE_TAG}" "${MACHINE_TYPE}"
fi

if [[ "${DO_PRUNE}" -eq 1 ]]; then
  prune_untagged_digests
else
  echo "[build] Tip: ejecuta './scripts/gcp/build_image.sh --prune' para limpiar digests sin tag en Artifact Registry (conserva :latest y :${BASE_TAG})."
fi
