#!/usr/bin/env bash
# Prueba aislada de CLARA. Implementado por OpenAI Codex.
set -Eeuo pipefail
umask 077
DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT=gen-lang-client-0253000117
BUCKET="gs://clara-scouting-$PROJECT"
REGISTRY="us-central1-docker.pkg.dev/$PROJECT/clara-repo/clara"
TZONE=us-east1-d
GZONE=us-west1-a
REPO="$(cd "$DIR/../../.." && pwd)"
SHA=$(git -C "$REPO" rev-parse HEAD)
SOLO=0
MODEL=VballNetV4c_seq9_grayscale_20260908_213829.onnx
VIDEO_SHA=12bc6ce136ed77d5ec19e89c2cf12cde490e9093ce8b1d7f48e27dc733583740
MODEL_SHA=8eea11cc5c881fa008ec55b0f5732ab79f2e0e1833d7f586e680f3aaa98e4b8c
DEEP=0
MODE=${1:---comprobar}
die() { echo "ERROR $*" >&2; exit 1; }
source "$DIR/cloud_build.sh"
source "$DIR/supervisar.sh"
case "$MODE" in
 --diagnosticar) h17_build_log "${2:?Indica el UUID de Cloud Build}"; exit ;;
 --ejecutar|--comprobar|--con-deep|--solo-l4|--comprobar-l4)
    if [[ $MODE == --con-deep ]]; then DEEP=1; fi
    if [[ $MODE == --solo-l4 || $MODE == --comprobar-l4 ]]; then SOLO=1; fi
    JOB="hyb-$(date -u +%y%m%d%H%M%S)-$(python3 -c 'import secrets; print(secrets.token_hex(4))')" ;;
 --recoger) JOB=${2:?Indica el identificador de la prueba}; [[ $JOB =~ ^hyb-[0-9]{12}-[0-9a-f]{8}$ ]] || die "Nombre inválido" ;;
 *) die "Usa --comprobar, --comprobar-l4, --solo-l4, --ejecutar, --con-deep, --diagnosticar UUID o --recoger JOB" ;;
esac
ROOT="$BUCKET/out/smoke_20261010_$JOB"
OUT="$HOME/CLARA_pruebas/$JOB"
echo "Prueba $JOB | $ROOT | $OUT"
[[ "$(gcloud config get-value project 2>/dev/null)" == "$PROJECT" ]] || die "Cambia al proyecto $PROJECT en Cloud Shell."
export CLOUDSDK_CORE_PROJECT="$PROJECT" CLOUDSDK_CORE_DISABLE_PROMPTS=1
mkdir -p "$OUT"
# La referencia humana es privada. Sólo se lee en Cloud Shell.
if [[ -n ${CLARA_REFERENCIA:-} ]]; then
  [[ -f "$CLARA_REFERENCIA" ]] || die "No se encontró CLARA_REFERENCIA"
elif [[ -f "$HOME/CLARA_TPU_L4_H17.zip" ]]; then
  export CLARA_REFERENCIA="$HOME/CLARA_TPU_L4_H17.zip"
fi
if [[ -n ${CLARA_REFERENCIA:-} ]]; then
  python3 "$DIR/evaluar.py" --referencia
else
  echo "Sin referencia humana. Sólo se evaluarán rendimiento y consistencia."
fi
recoger() {
  local name
  local -a runs=(l4_byte hibrido_byte serie)
  gcloud storage cp --quiet "$ROOT/preparacion.json" "$ROOT/prueba.json" "$OUT/"
  if python3 -c 'import json,sys;sys.exit(not json.load(open(sys.argv[1]))["solo_l4"])' "$OUT/prueba.json"; then
    runs=(l4_base l4_byte)
  else
    gcloud storage cp --quiet "$ROOT/nvidia_worker_done.json" "$ROOT/start_gpu.txt" "$ROOT/end_gpu.txt" "$OUT/"
    if python3 -c 'import json,sys;sys.exit(json.load(open(sys.argv[1]))["deep"]!=1)' "$OUT/prueba.json"; then runs+=(hibrido_deep); fi
  fi
  for name in "${runs[@]}"; do
    mkdir -p "$OUT/$name"
    gcloud storage cp --quiet "$ROOT/$name/*" "$OUT/$name/"
  done
  python3 "$DIR/evaluar.py" "$OUT"
  (cd "$OUT" && python3 -m zipfile -c "$HOME/$JOB.zip" resumen.json posiciones.csv prueba.json)
  echo "Resumen para compartir en $HOME/$JOB.zip"
  echo "Descarga con cloudshell download $HOME/$JOB.zip"
}
if [[ $MODE == --recoger ]]; then recoger; exit; fi
TMP=$(mktemp -d)
TPU=0
L4=0
release() {
  if [[ $1 == tpu && $TPU == 1 ]]; then
    h17_liberar_tpu
  elif [[ $1 == l4 && $L4 == 1 ]]; then
    gcloud compute instances delete "$JOB-l4" --zone="$GZONE" --quiet && L4=0
  fi
}
cleanup() {
  local rc=$?
  trap - EXIT INT TERM HUP
  set +e
  release l4
  release tpu
  if (( L4 || TPU )); then
    echo "ATENCIÓN. No se confirmó la eliminación. Revisa $OUT/limpiar.sh" >&2
    rc=1
  fi
  rm -rf -- "$TMP"
  if ((rc)); then echo "Conserva este identificador para diagnóstico: $JOB" >&2; fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
echo "1/5  Verificando proyecto, zonas, modelos y versión"
gcloud services list --enabled --format='value(config.name)' > "$TMP/apis"
apis=(compute aiplatform cloudbuild artifactregistry)
if (( !SOLO )); then apis+=(tpu); fi
for api in "${apis[@]}"; do
  grep -Fxq "$api.googleapis.com" "$TMP/apis" || die "Falta $api.googleapis.com en $PROJECT. No se activaron servicios."
done
if (( !SOLO )); then
  gcloud compute tpus tpu-vm accelerator-types list --zone="$TZONE" --format=json > "$TMP/types"
  gcloud compute tpus tpu-vm versions list --zone="$TZONE" --format=json > "$TMP/versions"
  grep -Fq 'v6e-1"' "$TMP/types" || die "No aparece v6e-1 en $TZONE"
  grep -Fq 'v2-alpha-tpuv6e"' "$TMP/versions" || die "Falta v2-alpha-tpuv6e en $TZONE"
fi
gcloud compute machine-types describe g2-standard-8 --zone="$GZONE" --format='value(name)'
gcloud artifacts docker images describe "$REGISTRY:base-cu13" --format=json > "$TMP/base"
gcloud storage ls "$BUCKET/modelos/engines/yolo26x-pose_nvidia-l4_imgsz1280_fp16_trt10.16.engine"
git -C "$REPO" diff --quiet "$SHA" -- scripts/gcp/h17 || die "El lanzador tiene cambios sin confirmar"
echo "Se usará $SHA. La copia de trabajo se conserva."
CTX="$TMP/context"
mkdir -p "$CTX" "$TMP/input"
git -C "$REPO" archive "$SHA" -- src scripts lucia_pipeline.py video_preprocessor.py match_report.py cloudbuild.yaml .dockerignore | tar -x -C "$CTX"
python3 "$DIR/preparar.py" "$CTX" "$TMP"
bash -n "$TMP/worker.sh"
PYTHONPYCACHEPREFIX="$TMP/pycache" python3 -m py_compile "$CTX/src/clara.py" "$CTX/src/yolo_pipeline.py" "$CTX/src/detections_adapter.py" "$DIR/"*.py
python3 "$DIR/comprobar.py" "$CTX"
gcloud storage cp --quiet "$BUCKET/modelos/balon/$MODEL" "$TMP/input/$MODEL"
gcloud storage cp --quiet "$BUCKET/modelos/smoke_20261010_cal.json" "$TMP/input/cal.json"
echo "$MODEL_SHA  $TMP/input/$MODEL" | sha256sum -c -
python3 - "$TMP/input/cal.json" <<'PY'
import json,sys
c=json.load(open(sys.argv[1]))
if c.get("frame_shape")!=[1080,1920] or not c.get("pixel_corners"):
    sys.exit("Calibración incorrecta para la prueba")
PY
gcloud storage cp --quiet "$BUCKET/preproc/smoke_20261010_clara.mp4" "$TMP/original.mp4"
echo "$VIDEO_SHA  $TMP/original.mp4" | sha256sum -c -
if command -v ffmpeg >/dev/null; then BIN=ffmpeg; else
  python3 -m pip install --quiet --disable-pip-version-check --no-deps --target "$TMP/bin" imageio-ffmpeg==0.6.0
  BIN="$(PYTHONPATH="$TMP/bin" python3 -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')"
fi
"$BIN" -loglevel error -nostdin -i "$TMP/original.mp4" -map 0:v:0 -frames:v 1800 -c copy -an -map_metadata -1 "$TMP/input/clip.mp4"
(cd "$TMP/input" && sha256sum clip.mp4 cal.json "$MODEL" > SHA256SUMS)
clip_sha=$(awk 'NR==1{print $1}' "$TMP/input/SHA256SUMS")
cal_sha=$(awk 'NR==2{print $1}' "$TMP/input/SHA256SUMS")
[[ $cal_sha == 5396baaf10ce98c481d886ed7100e04ff04c9d0eaeb8317ba26d8d7c67781ca6 ]] || die "La calibración ya no coincide con el control v13"
echo "Comprobación local lista. La capacidad Spot y los permisos al ejecutar aún dependen de GCP."
if [[ $MODE == --comprobar* ]]; then exit 0; fi
echo "2/5  Preparando imágenes aisladas, sin tocar latest"
gcloud storage cp --quiet "$TMP/input/"* "$ROOT/input/"
build() {
  local kind=$1 role=$2 tag="prueba-h17-$FINGERPRINT-$2" img=""
  if [[ ${RECONSTRUIR:-0} != 1 ]]; then
    img=$(gcloud artifacts docker images describe "$REGISTRY:$tag" --format='value(image_summary.digest)' 2>/dev/null || true)
  fi
  if [[ $img =~ ^sha256:[a-f0-9]{64}$ ]]; then
    echo "Imagen existente para la misma versión del ensayo. $tag $img"
  else
    h17_submit_build "$role" "$CTX" --config="$CTX/cloudbuild.yaml" --timeout=30m \
    --substitutions="_REGION=us-central1,_REPO=clara-repo,_TAG=$tag,_DOCKERFILE=scripts/gcp/Dockerfile.$kind,_BASE_TAG=base-cu13,_GIT_SHA=$SHA"
    img=$(gcloud artifacts docker images describe "$REGISTRY:$tag" --format='value(image_summary.digest)')
  fi
  [[ $img =~ ^sha256:[a-f0-9]{64}$ ]] || die "Digest de imagen no verificado para $tag"
  echo "$REGISTRY@$img" > "$TMP/$role.image"
  {
    echo '#!/usr/bin/env bash'
    for key in JOB ROOT PROJECT BUCKET TZONE MODEL DEEP SOLO; do printf '%s=%q\n' "$key" "${!key}"; done
    printf 'IMAGE=%q\nROLE=%q\n' "$REGISTRY@$img" "$role"
    cat "$TMP/worker.sh"
  } > "$TMP/$role.sh"
  bash -n "$TMP/$role.sh"
}
BASE_DIGEST=$(gcloud artifacts docker images describe "$REGISTRY:base-cu13" --format='value(image_summary.digest)')
[[ $BASE_DIGEST =~ ^sha256:[a-f0-9]{64}$ ]] || die "No se pudo verificar base-cu13"
FINGERPRINT=$({ printf '%s' "$SHA" "$BASE_DIGEST"; cat "$DIR/preparar.py" "$DIR/worker.sh" "$DIR/lanzar.sh"; } | sha256sum | cut -c1-24)
before_images=$SECONDS
if (( SOLO )); then
  : > "$TMP/tpu.image"
else
  build tpu tpu
fi
build deepocsort l4
after_images=$SECONDS
printf '{"job":"%s","git_base":"%s","variante":"h17_e2e","solo_l4":%s,"deep":%s,"clip_sha256":"%s","cal_sha256":"%s","tpu":"%s","l4":"%s"}\n' \
  "$JOB" "$SHA" "$SOLO" "$DEEP" "$clip_sha" "$cal_sha" "$(cat "$TMP/tpu.image")" "$(cat "$TMP/l4.image")" > "$OUT/prueba.json"
gcloud storage cp --quiet "$OUT/prueba.json" "$ROOT/prueba.json"
opts=(--scopes=https://www.googleapis.com/auth/cloud-platform --labels="clara-job=$JOB")
if [[ -n ${SERVICE_ACCOUNT:-} ]]; then opts+=(--service-account="$SERVICE_ACCOUNT"); fi
printf 'gcloud compute instances delete %s-l4 --project=%s --zone=%s --quiet\ngcloud compute tpus tpu-vm delete %s-tpu --project=%s --zone=%s --quiet\n' \
  "$JOB" "$PROJECT" "$GZONE" "$JOB" "$PROJECT" "$TZONE" > "$OUT/limpiar.sh"
if (( SOLO )); then sed -i '2d' "$OUT/limpiar.sh"; fi
echo "3/5  Solicitando recursos Spot. Si se corta la sesión revisa $OUT/limpiar.sh"
before_hosts=$SECONDS
if (( !SOLO )); then
  {
    echo '#!/usr/bin/env bash'
    for key in JOB PROJECT ROOT; do printf '%s=%q\n' "$key" "${!key}"; done
    cat "$DIR/apagado.sh"
  } > "$TMP/apagado.sh"
  bash -n "$TMP/apagado.sh"
  gcloud compute tpus tpu-vm create "$JOB-tpu" --zone="$TZONE" --accelerator-type=v6e-1 --version=v2-alpha-tpuv6e \
    --spot "${opts[@]}" --metadata-from-file="startup-script=$TMP/tpu.sh,shutdown-script=$TMP/apagado.sh"
  TPU=1
fi
deadline=$((SECONDS+1800))
gcloud compute instances create "$JOB-l4" --zone="$GZONE" --machine-type=g2-standard-8 \
  --provisioning-model=SPOT --instance-termination-action=DELETE --max-run-duration=30m --maintenance-policy=TERMINATE \
  --image-family=ubuntu-accelerator-2404-amd64-with-nvidia-580 --image-project=ubuntu-os-accelerator-images \
  --boot-disk-size=100GB --boot-disk-type=pd-balanced "${opts[@]}" --metadata-from-file="startup-script=$TMP/l4.sh"
L4=1
echo "4/5  Esperando preparación y ejecución"
inicio=0
seen=""
last_msg=$SECONDS
while (( SECONDS < deadline )); do
  states=$(gcloud storage ls "$ROOT/estado/*" 2>/dev/null || true)
  if [[ "$states" != "$seen" ]]; then
    printf '%s\n' "$states" | sed 's|.*/||'
    seen=$states
  fi
  if [[ $states == *.error* ]]; then
    for role in tpu l4; do
      if [[ $states == *"/$role.error"* ]]; then
        gcloud storage cat "$ROOT/logs/$role.log" | tail -45 || true
      fi
    done
    die "Worker fallido. Logs en $ROOT/logs/"
  fi
  if (( TPU )) && [[ $states == *"/tpu.apagado"* && $states != *"/tpu.ok"* ]]; then
    die "TPU apagada antes de completar el ensayo. Revisa $ROOT/estado/tpu.apagado"
  fi
  if (( !inicio )) && [[ $states == *"/l4.listo"* && ( $SOLO == 1 || $states == *"/tpu.listo"* ) ]]; then
    if (( !SOLO )); then
      for role in l4 tpu; do gcloud storage cp --quiet "$ROOT/estado/$role.pose" "$TMP/$role.pose"; done
      grep -Eq '^[a-f0-9]{64}$' "$TMP/l4.pose" && cmp "$TMP/l4.pose" "$TMP/tpu.pose" || die "Pesos de pose distintos"
    fi
    printf '{"previos_s":%s,"imagenes_s":%s,"hosts_s":%s,"ensayo":"%s"}\n' \
      "$before_images" "$((after_images-before_images))" "$((SECONDS-before_hosts))" "$FINGERPRINT" > "$TMP/preparacion.json"
    gcloud storage cp --quiet "$TMP/preparacion.json" "$ROOT/preparacion.json"
    date -u +%s > "$TMP/inicio"
    gcloud storage cp --quiet "$TMP/inicio" "$ROOT/estado/inicio"
    inicio=1
    echo "Inicio del procesamiento."
  fi
  if (( L4 )) && [[ $states == *"/l4.ok"* ]]; then release l4 || die "No se pudo liberar L4"; fi
  if (( TPU )) && [[ $states == *"/tpu.ok"* ]]; then release tpu || die "No se pudo liberar TPU"; fi
  if (( !L4 && !TPU )); then break; fi
  if (( SECONDS - last_msg >= 30 )); then
    printf 'En espera de resultados. Quedan hasta %s s de supervisión.\n' "$((deadline - SECONDS))"
    last_msg=$SECONDS
    if (( TPU )); then
      h17_comprobar_tpu || die "Ensayo interrumpido. Revisa $ROOT/logs/tpu.parcial.log"
    fi
    if (( L4 )); then
      nv=$(gcloud compute instances list --filter="name=$JOB-l4" --format='value(status)' 2>/dev/null || echo INCIERTO)
      [[ -n "$nv" && $nv != TERMINATED ]] || die "Se perdió la L4 Spot"
    fi
  fi
  if (( !inicio && SECONDS > deadline-1080 )); then die "Los hosts no quedaron listos en 12 minutos."; fi
  sleep 10
done
(( !L4 && !TPU )) || die "Tiempo máximo agotado. Consulta $ROOT/logs/"
echo "5/5  Recursos liberados. Evaluando la corrida en Cloud Shell"
recoger
