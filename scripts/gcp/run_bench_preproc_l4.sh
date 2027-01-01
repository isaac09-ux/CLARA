#!/usr/bin/env bash
# Benchmark A/B del preprocesador de video v2 en 1x NVIDIA L4 Spot (o perfil --gpu).
# Uso:
#   bash scripts/gcp/run_bench_preproc_l4.sh --comprobar [--raw gs://...] [--seconds 20] [--vcpus 8|16|32] [--gpu l4]
#   bash scripts/gcp/run_bench_preproc_l4.sh --ejecutar  [--raw gs://...] [--seconds 20] [--vcpus 8|16|32] [--gpu l4]
#   bash scripts/gcp/run_bench_preproc_l4.sh --resultado
set -euo pipefail

usage() {
  cat >&2 <<'EOF'
Uso:
  bash scripts/gcp/run_bench_preproc_l4.sh --comprobar [--raw gs://...] [--seconds N] [--vcpus 8|16|32] [--gpu l4|t4|g4|a100|h100]
  bash scripts/gcp/run_bench_preproc_l4.sh --ejecutar  [--raw gs://...] [--seconds N] [--vcpus 8|16|32] [--gpu l4|t4|g4|a100|h100]
  bash scripts/gcp/run_bench_preproc_l4.sh --resultado
EOF
  exit 2
}

cd "$(dirname "$0")/../.."
mode="${1:-}"
[[ -n "${mode}" ]] || usage
shift

if [[ "${mode}" == "--resultado" ]]; then
  [[ $# -eq 0 ]] || usage
  last="$HOME/.clara_preproc_bench.ultima"
  test -s "$last" || { echo "Todavía no hay una VM de benchmark de preproc registrada." >&2; exit 1; }
  read -r vm < "$last"
  [[ "$vm" =~ ^clara-preproc-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$ ]] || exit 2
  project="${PROJECT_ID:-$(gcloud config get-value project)}"
  root="gs://${BUCKET:-clara-scouting-$project}/benchmarks/$vm"
  echo "$root"
  if ! gcloud storage cat "$root/benchmark_preproc.json"; then
    gcloud compute instances list --project="$project" --filter="name=$vm"
    echo "Log final cuando esté disponible:"
    echo "gcloud storage cat $root/logs/run.log | tail -n 60"
    exit 1
  fi
  exit 0
fi

[[ "${mode}" == "--comprobar" || "${mode}" == "--ejecutar" ]] || usage

raw_gcs=""
seconds=""
vcpus=8
gpu_profile="${GPU_PROFILE:-l4}"

while (( $# )); do
  case "$1" in
    --raw)
      raw_gcs="${2:-}"
      [[ "${raw_gcs}" == gs://* ]] || { echo "--raw debe ser una ruta gs://..." >&2; exit 2; }
      shift 2 ;;
    --seconds)
      seconds="${2:-}"
      [[ "${seconds}" =~ ^[0-9]+$ && "${seconds}" -ge 10 ]] || { echo "--seconds debe ser entero >= 10" >&2; exit 2; }
      shift 2 ;;
    --vcpus)
      vcpus="${2:-}"
      [[ "${vcpus}" =~ ^(8|16|32)$ ]] || { echo "Usa --vcpus 8, 16 o 32" >&2; exit 2; }
      shift 2 ;;
    --gpu)
      gpu_profile="${2:-}"
      shift 2 ;;
    *)
      echo "Opción inválida: $1" >&2
      usage ;;
  esac
done

if [[ -z "${seconds}" ]]; then
  seconds="$([[ -n "${raw_gcs}" ]] && echo 60 || echo 20)"
fi

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project)}"
[[ -n "$PROJECT_ID" && "$PROJECT_ID" != "(unset)" ]] || { echo 'Falta PROJECT_ID' >&2; exit 2; }

export PROJECT_ID
export BUCKET="${BUCKET:-clara-scouting-$PROJECT_ID}"
export REGION="${REGION:-us-central1}"
export REPO="${REPO:-clara-repo}"
export ZONE="${ZONE:-us-west1-b}"
export GPU_PROFILE="${gpu_profile}"
if [[ "${gpu_profile}" == "l4" || "${gpu_profile}" == "l4-vws" ]]; then
  export MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-${vcpus}}"
fi
export MAX_RUN_DURATION="${MAX_RUN_DURATION:-25m}"
export BENCHMARK_PREPROC=1
export BENCHMARK_L4=0
export SPOT_CHECKPOINT=0
export OUTPUT_SUFFIX=""
export PREPROC_BENCH_RAW_GCS="${raw_gcs}"

sha="$(git rev-parse HEAD)"
export IMAGE_TAG="preproc-${sha:0:12}"

work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
git archive "$sha" -- src scripts lucia_pipeline.py video_preprocessor.py match_report.py \
  Dockerfile.gcp cloudbuild.yaml .dockerignore | tar -x -C "$work"
cd "$work"

for file in Dockerfile.gcp video_preprocessor.py scripts/gcp/benchmark_preproc_l4.py scripts/gcp/startup_clara.sh scripts/gcp/launch_match.sh; do
  test -s "$file" || { echo "Falta $file en el commit $sha" >&2; exit 2; }
done

if [[ -n "${raw_gcs}" ]]; then
  gcloud storage ls "${raw_gcs}" >/dev/null
  source_desc="video real ${raw_gcs} (${seconds}s)"
else
  source_desc="suite sintética 4K HDR10 + 4K SDR + 1080p trim (${seconds}s c/u @ 60fps)"
fi

echo "Benchmark Preproc v2 · ${PROJECT_ID} · ${sha:0:12} · perfil=${GPU_PROFILE} · ${source_desc}"
echo "Límite de la VM: ${MAX_RUN_DURATION} (autodestrucción garantizada al terminar)."

if [[ "${mode}" == "--comprobar" ]]; then
  echo "Entradas disponibles. Sin build ni reserva de GPU."
  exit 0
fi

image_uri="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/clara:${IMAGE_TAG}"
existing_digest="$(gcloud artifacts docker images describe "$image_uri" --project="$PROJECT_ID" --format='value(image_summary.digest)' 2>/dev/null || true)"
if [[ "${FORCE_BUILD:-0}" == 1 || ! "$existing_digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  gcloud builds submit . --project="$PROJECT_ID" --config=cloudbuild.yaml --timeout=20m \
    --substitutions="_REGION=$REGION,_REPO=$REPO,_TAG=$IMAGE_TAG,_DOCKERFILE=Dockerfile.gcp,_BASE_TAG=base-cu13,_GIT_SHA=$sha"
else
  echo "Reutilizando imagen ya compilada ${image_uri} (${existing_digest})."
fi

export CLARA_BENCHMARK_NAME="clara-preproc-$(date -u +%Y%m%d-%H%M%S)-$(python3 -c 'import secrets; print(secrets.token_hex(3))')"
echo "Resultado en gs://${BUCKET}/benchmarks/${CLARA_BENCHMARK_NAME}/benchmark_preproc.json"

extra_args="--seconds ${seconds} --max-height 1080"
bash scripts/gcp/launch_match.sh "preproc_bench" "" "" "" "${extra_args}"

printf '%s\n' "${CLARA_BENCHMARK_NAME}" > "$HOME/.clara_preproc_bench.ultima"
echo "Al terminar (en ~3-5 min) ejecuta:"
echo "  bash ~/CLARA/scripts/gcp/run_bench_preproc_l4.sh --resultado"
