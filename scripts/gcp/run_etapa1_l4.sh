#!/usr/bin/env bash
# A1 B1 B2 A2 sobre el mismo clip. Sólo --ejecutar construye y reserva una L4.
# A usa las transferencias actuales. B compacta las ventanas y mapas de V4c.
# Los tiempos de YOLO (entrada, red y retorno), asociación (NMS + ByteTrack)
# y VBallNet se solapan. Para decidir, usar loop_wall_s y los FPS de bucle.
set -euo pipefail
stage=etapa1
vcpus=8
track_court=0
cal_source_sha=''
if [[ "${1:-}" == "--etapa3" ]]; then
  stage=etapa3
  mode="${2:-}"
  [[ "$mode" == --comprobar || "$mode" == --ejecutar ]] || exit 2
  shift 2
  cpu_set=0
  while (( $# )); do
    case "$1" in
      --vcpus)
        [[ "$cpu_set" == 0 && "${2:-}" =~ ^(8|16|24|32)$ ]] || { echo "Usa --vcpus 8, 16, 24 o 32 una sola vez" >&2; exit 2; }
        vcpus="$2"
        cpu_set=1
        shift 2 ;;
      --cal-seis)
        [[ -z "$cal_source_sha" && "${2:-}" =~ ^[0-9a-f]{64}$ ]] || {
          echo "Usa --cal-seis con el SHA-256 del JSON original" >&2; exit 2;
        }
        cal_source_sha="$2"
        shift 2 ;;
      --track-court)
        [[ "$track_court" == 0 ]] || { echo "--track-court repetido" >&2; exit 2; }
        track_court=1
        shift ;;
      *) echo "Opción de etapa 3 inválida: $1" >&2; exit 2 ;;
    esac
  done
  if [[ -n "$cal_source_sha" && "$track_court" != 1 ]]; then
    echo "--cal-seis requiere --track-court" >&2
    exit 2
  fi
  set -- "$mode"
fi
if [[ $# != 1 || ! "$1" =~ ^--(comprobar|ejecutar)$ ]]; then
  echo "Uso: bash scripts/gcp/run_etapa1_l4.sh --comprobar | --ejecutar" >&2
  exit 2
fi
cd "$(dirname "$0")/../.."
PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project)}"
[[ -n "$PROJECT_ID" && "$PROJECT_ID" != "(unset)" ]] || { echo 'Falta PROJECT_ID' >&2; exit 2; }
export PROJECT_ID BUCKET="${BUCKET:-clara-scouting-$PROJECT_ID}"
if [[ "$stage" == etapa3 ]]; then
  export ZONE="${ZONE:-us-west1-b}"
fi
export REGION="${REGION:-us-central1}" REPO="${REPO:-clara-repo}" ZONE="${ZONE:-us-west1-a}"
export MACHINE_TYPE="g2-standard-$vcpus" MAX_RUN_DURATION="${MAX_RUN_DURATION:-45m}" BENCHMARK_L4=1 SPOT_CHECKPOINT=0 OUTPUT_SUFFIX=""
export CLARA_VISIBLE_CORES=""
if [[ "$vcpus" == 24 ]]; then
  # g2-standard-24 incluye dos L4. En la de una L4, 12 núcleos con SMT dan 24 vCPU.
  MACHINE_TYPE=g2-standard-32
  CLARA_VISIBLE_CORES=12
fi
match=smoke_20261010
model=balon/VballNetV4c_seq9_grayscale_20260908_213829.onnx
cal=${match}_cal.json
sha="$(git rev-parse HEAD)"
export IMAGE_TAG="${stage}-${sha:0:12}"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
git archive "$sha" -- src scripts lucia_pipeline.py video_preprocessor.py match_report.py \
  Dockerfile.gcp cloudbuild.yaml .dockerignore | tar -x -C "$work"
if [[ -n "$cal_source_sha" ]]; then
  git show "$sha:mira/lib/homography.js" > "$work/scripts/gcp/mira-homography.mjs"
fi
cd "$work"
for item in "preproc/${match}_clara.mp4" "modelos/$model" "modelos/$cal"; do
  gcloud storage ls "gs://$BUCKET/$item" >/dev/null
done
if [[ -n "$cal_source_sha" ]]; then
  # El JSON se mantiene fuera del contexto de Cloud Build.
  trial_dir="$(mktemp -d)"
  trap 'rm -rf -- "$work" "$trial_dir"' EXIT
  gcloud storage cat "gs://$BUCKET/modelos/$cal" > "$trial_dir/source.json"
  python3 scripts/gcp/check_court_calibration.py < "$trial_dir/source.json" >/dev/null
  node scripts/gcp/cal_seis.mjs "$cal_source_sha" < "$trial_dir/source.json" > "$trial_dir/candidate.json"
  cal_sha="$(python3 scripts/gcp/check_court_calibration.py < "$trial_dir/candidate.json")"
  [[ "$cal_sha" =~ ^[0-9a-f]{64}$ ]] || exit 2
  cal="${match}_cal_6_${cal_sha}.json"
fi
zones="preferencia $ZONE, respaldo multizona"
if [[ -z "${FALLBACK_ZONES-default}" ]]; then
  zones="solo $ZONE, respaldo desactivado"
fi
dockerfile=Dockerfile.gcp
if [[ "$stage" == etapa3 ]]; then
  dockerfile=scripts/gcp/Dockerfile.etapa3
  for file in "$dockerfile" scripts/gcp/benchmark_players.py src/player_registry.py src/radio_embedder.py; do
    test -s "$file" || { echo "Falta $file en el commit $sha" >&2; exit 2; }
  done
  echo "Etapa 3 · $PROJECT_ID · $sha · 1 L4 Spot ($zones) · segundos 60 a 90 · 1800 cuadros"
  echo "$MACHINE_TYPE · $vcpus vCPU visibles · límite de la VM $MAX_RUN_DURATION"
  if [[ "$vcpus" == 24 ]]; then
    echo "Se factura la g2-standard-32 completa aunque se expongan solo 24 vCPU."
  fi
else
  echo "Etapa 1 · $PROJECT_ID · $sha · 1 L4 Spot ($zones) · 4 pasadas de 1800 cuadros"
fi
args=(
  "--bench-$stage" --mode scouting --no-annotate --imgsz 1280 --min-track-samples 60
  --pose yolo --person-model yolo26x-pose.pt --player-tracker bytetrack
  --yolo-half --yolo-trt --yolo-trt-rect --yolo-trt-batch 4
  --ball-detector vballnet --vballnet-model "/mnt/scratch/modelos/$model"
  --vballnet-trt --vballnet-batch 4 --vballnet-pred-step 1
  --calibration "/mnt/scratch/modelos/$cal"
)
if [[ "$stage" == etapa3 ]]; then
  id_workers="${ID_MAX_WORKERS:-16}"
  [[ "$id_workers" =~ ^([4-9]|1[0-6])$ ]] || { echo "Usa ID_MAX_WORKERS entre 4 y 16" >&2; exit 2; }
  args+=(--vit --vit-model nvidia/C-RADIOv4-SO400M --identify --id-model gemini-helium --id-max-workers "$id_workers" --gcp-project "$PROJECT_ID" --gcp-location global)
  if (( track_court )); then
    if [[ -z "$cal_source_sha" ]]; then
      cal_sha="$(gcloud storage cat "gs://$BUCKET/modelos/$cal" | python3 scripts/gcp/check_court_calibration.py)"
    fi
    [[ "$cal_sha" =~ ^[0-9a-f]{64}$ ]] || exit 2
    args+=(--track-court "--bench-cal-sha256=$cal_sha")
    echo "Calibración dinámica · $cal · SHA-256 $cal_sha"
  else
    echo "Calibración fija · $cal"
  fi
  echo "Opciones del benchmark: ${args[*]}"
fi
if [[ "$1" == --comprobar ]]; then
  echo "Entradas disponibles. Sin build ni reserva de GPU."
  exit 0
fi
if [[ "$stage" == etapa3 ]]; then
  if [[ -n "$cal_source_sha" ]]; then
    # Si otra ejecución ya publicó la misma copia, cotejar los bytes igualmente.
    gcloud storage cp --no-clobber "$trial_dir/candidate.json" "gs://$BUCKET/modelos/$cal"
    stored="$(gcloud storage cat "gs://$BUCKET/modelos/$cal" | python3 scripts/gcp/check_court_calibration.py)"
    [[ "$stored" == "$cal_sha" ]] || { echo "La copia de seis cruces no coincide" >&2; exit 2; }
  fi
  echo "Una pasada con NVIDIA C-RADIOv4-SO400M y Vertex AI de pago (Gemini Helium). Límite de la VM de 45 min."
fi
image_uri="$REGION-docker.pkg.dev/$PROJECT_ID/$REPO/clara:$IMAGE_TAG"
existing_digest="$(gcloud artifacts docker images describe "$image_uri" --project="$PROJECT_ID" --format='value(image_summary.digest)' 2>/dev/null || true)"
if [[ "${FORCE_BUILD:-0}" == 1 || ! "$existing_digest" =~ ^sha256:[0-9a-f]{64}$ ]]; then
  gcloud builds submit . --project="$PROJECT_ID" --config=cloudbuild.yaml --timeout=20m \
    --substitutions="_REGION=$REGION,_REPO=$REPO,_TAG=$IMAGE_TAG,_DOCKERFILE=${dockerfile},_BASE_TAG=base-cu13,_GIT_SHA=$sha"
else
  echo "Reutilizando imagen ya compilada $image_uri ($existing_digest)."
fi
if [[ "$stage" == etapa3 ]]; then
  export CLARA_BENCHMARK_NAME="clara-ids-$(date -u +%Y%m%d-%H%M%S)-$(python3 -c 'import secrets; print(secrets.token_hex(3))')"
  echo "Resultado en gs://$BUCKET/benchmarks/$CLARA_BENCHMARK_NAME/benchmark.json"
fi
bash scripts/gcp/launch_match.sh "$match" "" "" "" "${args[*]}"
if [[ "$stage" == etapa3 ]]; then
  printf '%s\n' "$CLARA_BENCHMARK_NAME" > "$HOME/.clara_etapa3.ultima"
  echo "Al terminar usa bash ~/CLARA/scripts/gcp/run_etapa3_l4.sh --resultado"
fi
echo 'Consulta benchmark.json en la carpeta de salida indicada arriba.'
