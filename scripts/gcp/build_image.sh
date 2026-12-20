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

  local python_bin=""
  if command -v python3 >/dev/null 2>&1; then
    python_bin="python3"
  elif command -v python >/dev/null 2>&1; then
    python_bin="python"
  else
    echo "[prune] ERROR: se requiere python3 o python para parsear JSON de Artifact Registry." >&2
    return 1
  fi

  local raw_json
  if ! raw_json="$(gcloud artifacts docker images list "${IMAGE_PATH}" \
    --project="${PROJECT_ID}" \
    --include-tags \
    --format="json")"; then
    echo "[prune] ERROR: fallo al listar imagenes en Artifact Registry; abortando sin borrar." >&2
    return 1
  fi

  local parse_py
  parse_py='
import json
import re
import sys

expected_pkg = sys.argv[1]
digest_re = re.compile(r"^sha256:[0-9a-f]{64}\Z")

raw = sys.stdin.read()
if not raw.strip():
    print("[prune] ERROR: respuesta vacia al listar imagenes; abortando sin borrar.", file=sys.stderr)
    sys.exit(1)

try:
    data = json.loads(raw)
except Exception as exc:
    print(f"[prune] ERROR: JSON invalido desde gcloud ({exc}); abortando sin borrar.", file=sys.stderr)
    sys.exit(1)

if not isinstance(data, list):
    print("[prune] ERROR: se esperaba una lista JSON desde gcloud; abortando sin borrar.", file=sys.stderr)
    sys.exit(1)

states = {}
order = []
skipped_ambiguous = 0
skipped_other_image = 0

def classify_tags(rec):
    if "tags" not in rec or rec["tags"] is None:
        return "unknown"
    tags_val = rec["tags"]
    if isinstance(tags_val, list):
        if len(tags_val) == 0:
            return "empty"
        for item in tags_val:
            if not isinstance(item, str) or not item.strip():
                return "unknown"
        return "tagged"
    if isinstance(tags_val, str):
        if tags_val == "":
            return "empty"
        parts = [p.strip() for p in tags_val.split(",")]
        if not parts or any(not p for p in parts):
            return "unknown"
        return "tagged"
    return "unknown"

for rec in data:
    if not isinstance(rec, dict):
        skipped_ambiguous += 1
        continue

    pkg = rec.get("package")
    if not isinstance(pkg, str) or not pkg.strip():
        skipped_ambiguous += 1
        continue
    if pkg != expected_pkg:
        skipped_other_image += 1
        continue

    raw_version = rec.get("version")
    raw_digest = rec.get("digest")
    valid_refs = [
        v for v in (raw_version, raw_digest)
        if isinstance(v, str) and digest_re.match(v)
    ]

    present = [v for v in (raw_version, raw_digest) if v is not None]
    if (
        not present
        or any(not isinstance(v, str) or not v for v in present)
        or len(set(present)) != 1
    ):
        for ref in valid_refs:
            if ref not in states:
                states[ref] = set()
                order.append(ref)
            states[ref].add("ambiguous")
        skipped_ambiguous += 1
        continue

    digest = next(iter(set(present)))
    if not digest_re.match(digest):
        skipped_ambiguous += 1
        continue

    tag_state = classify_tags(rec)
    if digest not in states:
        states[digest] = set()
        order.append(digest)

    if tag_state == "tagged":
        states[digest].add("tagged")
    elif tag_state == "empty":
        states[digest].add("untagged")
    else:
        states[digest].add("ambiguous")
        skipped_ambiguous += 1

kept_tagged = 0
deletable = []
for digest in order:
    st = states[digest]
    if "tagged" in st:
        kept_tagged += 1
    elif st == {"untagged"}:
        deletable.append(digest)

print(f"STATS:{kept_tagged}:{skipped_ambiguous}:{skipped_other_image}")
for digest in deletable:
    print(f"DELETE:{digest}")
'

  local parsed_output
  if ! parsed_output="$(printf '%s' "${raw_json}" | "${python_bin}" -c "${parse_py}" "${IMAGE_PATH}")"; then
    echo "[prune] ERROR: fallo al parsear listado de imagenes; abortando sin borrar." >&2
    return 1
  fi

  local deleted=0
  local kept=0
  local skipped_ambiguous=0
  local skipped_other=0
  local saw_stats=0
  local line digest
  local -a to_delete=()

  while IFS= read -r line; do
    line="${line%$'\r'}"
    [[ -z "${line}" ]] && continue
    if [[ "${line}" == STATS:* ]]; then
      IFS=':' read -r _ kept skipped_ambiguous skipped_other <<< "${line}"
      saw_stats=1
    elif [[ "${line}" == DELETE:* ]]; then
      digest="${line#DELETE:}"
      if [[ ! "${digest}" =~ ^sha256:[0-9a-f]{64}$ ]]; then
        echo "[prune] ERROR: digest invalido tras parseo (${digest}); abortando sin borrar." >&2
        return 1
      fi
      to_delete+=("${digest}")
    else
      echo "[prune] ERROR: salida inesperada del parser (${line}); abortando sin borrar." >&2
      return 1
    fi
  done <<< "${parsed_output}"

  if [[ "${saw_stats}" -ne 1 ]]; then
    echo "[prune] ERROR: salida incompleta del parser; abortando sin borrar." >&2
    return 1
  fi

  if [[ "${#to_delete[@]}" -gt 0 ]]; then
    for digest in "${to_delete[@]}"; do
      echo "[prune] Eliminando digest sin tag: ${IMAGE_PATH}@${digest}"
      # Artifact Registry rechaza en servidor borrar digests que aun tengan tags
      gcloud artifacts docker images delete "${IMAGE_PATH}@${digest}" \
        --project="${PROJECT_ID}" \
        --quiet
      deleted=$((deleted + 1))
    done
  fi

  echo "[prune] Completado: ${deleted} digests sin tag eliminados (${kept} etiquetados conservados, ${skipped_ambiguous} ambiguos omitidos, ${skipped_other} de otra imagen omitidos)."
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
