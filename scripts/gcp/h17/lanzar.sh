#!/usr/bin/env bash
# Prueba aislada de CLARA. Implementado por OpenAI Codex.
set -Eeuo pipefail
umask 077
DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT=gen-lang-client-0253000117
BUCKET="gs://clara-scouting-$PROJECT"
REGISTRY="us-central1-docker.pkg.dev/$PROJECT/clara-repo/clara"
TZONE=""
GZONE=""
MAX_ATTEMPTS=${H17_INTENTOS:-2}
CREATING=""
CLAIMED=0
PREV_TPU=""
PREV_L4=""
REPO="$(cd "$DIR/../../.." && pwd)"
LANZADOR=$(git -C "$REPO" rev-parse HEAD)
SHA=$LANZADOR
SOLO=0
MODEL=VballNetV4c_seq9_grayscale_20260908_213829.onnx
VIDEO_SHA=12bc6ce136ed77d5ec19e89c2cf12cde490e9093ce8b1d7f48e27dc733583740
MODEL_SHA=8eea11cc5c881fa008ec55b0f5732ab79f2e0e1833d7f586e680f3aaa98e4b8c
DEEP=0
MODE=${1:---comprobar}
die() { echo "ERROR $*" >&2; exit 1; }
source "$DIR/cloud_build.sh"
source "$DIR/supervisar.sh"
source "$DIR/regiones.sh"
source "$DIR/precarga.sh"
source "$DIR/imagenes.sh"
case "$MODE" in
 --estado|--recuperar-precarga)
    source "$DIR/estado.sh"
    export CLOUDSDK_CORE_PROJECT="$PROJECT" CLOUDSDK_CORE_DISABLE_PROMPTS=1
    if [[ $MODE == --estado ]]; then h17_estado "${2:-}"; else h17_recuperar_precarga "${2:-}"; fi
    exit ;;
 --diagnosticar) h17_build_log "${2:?Indica el UUID de Cloud Build}"; exit ;;
 --precargar|--ejecutar|--comprobar|--con-deep|--solo-l4|--comprobar-l4)
    if [[ $MODE == --con-deep || ( $MODE == --precargar && ${2:-} == --con-deep ) ]]; then DEEP=1; fi
    if [[ $MODE == --solo-l4 || $MODE == --comprobar-l4 ]]; then SOLO=1; fi
    JOB="hyb-$(date -u +%y%m%d%H%M%S)-$(python3 -c 'import secrets; print(secrets.token_hex(4))')" ;;
 --recoger|--reanudar) JOB=${2:?Indica el identificador de la prueba}; [[ $JOB =~ ^hyb-[0-9]{12}-[0-9a-f]{8}$ ]] || die "Nombre inválido" ;;
 *) die "Usa --estado [ID], --recuperar-precarga UUID, --precargar, --comprobar, --comprobar-l4, --solo-l4, --ejecutar, --con-deep, --diagnosticar UUID o --recoger/--reanudar JOB" ;;
esac
RUN=$JOB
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
[[ $MAX_ATTEMPTS =~ ^[1-3]$ ]] || die "H17_INTENTOS debe estar entre 1 y 3"
TMP=$(mktemp -d)
TPU=0
L4=0
release() {
  if [[ $1 == tpu && $TPU == 1 ]]; then
    h17_liberar_tpu || return 1
  elif [[ $1 == l4 && $L4 == 1 ]]; then
    h17_liberar_l4 || return 1
  fi
  if [[ $1 == tpu && ! -e "$TMP/tpu.pending" ]]; then h17_quitar_disco || return 1; fi
}
free_attempt() {
  [[ ! -e $TMP/disk.active && ! -e $TMP/disk.pending ]] || return 1
  (( !L4 && !TPU && CLAIMED && ! ${#CREATING} )) || return 1
  date -u +%s > "$TMP/libre"
  gcloud storage cp --quiet "$TMP/libre" "$ROOT/$ATT/libre" || return 1
  CLAIMED=0
}
cleanup() {
  local rc=$?
  trap - EXIT INT TERM HUP
  set +e
  h17_esperar_altas
  release l4
  release tpu
  if (( L4 || TPU )) || [[ -n $CREATING || -e $TMP/disk.active || -e $TMP/disk.pending ]]; then
    echo "ATENCIÓN. No se confirmó la eliminación. Revisa $OUT/limpiar.sh" >&2
    rc=1
  elif (( CLAIMED )); then
    free_attempt || echo "No se pudo confirmar la liberación en GCS" >&2
  fi
  rm -rf -- "$TMP"
  if ((rc)); then echo "Conserva este identificador para diagnóstico: $RUN" >&2; fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
N=0
if [[ $MODE == --reanudar ]]; then
  gcloud storage cp --quiet "$ROOT/prueba.json" "$TMP/original.json"
  [[ -z ${H17_IMAGENES:-} ]] || die "--reanudar ya fija las imágenes originales"
  SHA=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["git_base"])' "$TMP/original.json")
  h17_compatible "$SHA" || die "El código del ensayo cambió desde $SHA. Recupera la versión original."
  python3 "$DIR/reanudar.py" "$TMP/original.json" "$RUN" "$SHA" "$REGISTRY" "$TMP"
  read -r SOLO DEEP clip_sha cal_sha FINGERPRINT < "$TMP/modo"
  gcloud storage ls "$ROOT/intentos/*/reserva" > "$TMP/reservas"
  N=$(sed -nE 's|.*/intentos/([0-9]+)/reserva$|\1|p' "$TMP/reservas" | sort -n | tail -1)
  [[ $N =~ ^[1-9][0-9]*$ ]] || die "No se identificó el intento anterior"
  if gcloud storage cp --quiet "$ROOT/intentos/$N/zonas" "$TMP/zonas"; then
    IFS=, read -r PREV_TPU PREV_L4 < "$TMP/zonas"
  fi
  if ! gcloud storage ls "$ROOT/intentos/$N/libre"; then
    # Si murió el supervisor, el registro de zonas sólo existe después
    # de completar ambas altas. No inferir bajas de fallos de API.
    [[ -n $PREV_L4 || -n $PREV_TPU ]] || die "Faltan zonas o confirmación de limpieza"
    JOB="$RUN-a$N"
    TZONE=$PREV_TPU
    GZONE=$PREV_L4
    if [[ -n $TZONE ]]; then
      h17_tpu_no_listada || die "La TPU anterior sigue presente o no se puede verificar"
      disks=$(gcloud compute disks list --zones="$TZONE" --filter="name=$JOB-cache" --format='value(name)')
      [[ -z $disks ]] || die "Revisa el disco en $OUT/limpiar.sh"
    fi
    if [[ -n $GZONE ]]; then
      h17_l4_ausente || die "La L4 anterior sigue presente o no se puede verificar"
    fi
    JOB=$RUN
  fi
  cp "$TMP/original.json" "$OUT/prueba.json"
fi
echo "1/5  Verificando proyecto, zonas, modelos y versión"
gcloud services list --enabled --format='value(config.name)' > "$TMP/apis"
apis=(compute aiplatform cloudbuild artifactregistry)
if (( !SOLO )); then apis+=(tpu); fi
for api in "${apis[@]}"; do
  grep -Fxq "$api.googleapis.com" "$TMP/apis" || die "Falta $api.googleapis.com en $PROJECT. No se activaron servicios."
done
if (( !SOLO )); then
  h17_zonas tpu "${H17_TPU_ZONES-us-central1-b,us-east1-d,us-east5-a,us-east5-b}"
  TZONES=("${ZONAS[@]}")
fi
h17_zonas l4 "${H17_L4_ZONES-us-west1-a,us-east1-c,us-central1-b,us-east4-a,us-central1-a}"
GZONES=("${ZONAS[@]}")
if [[ $MODE != --reanudar ]]; then
  BASE_DIGEST=$(gcloud artifacts docker images describe "$REGISTRY:base-cu13" --format='value(image_summary.digest)')
  [[ $BASE_DIGEST =~ ^sha256:[a-f0-9]{64}$ ]] || die "No se pudo verificar base-cu13"
fi
gcloud storage ls "$BUCKET/modelos/engines/yolo26x-pose_nvidia-l4_imgsz1280_fp16_trt10.16.engine"
git -C "$REPO" diff --quiet "$LANZADOR" -- scripts/gcp/h17 || die "El lanzador tiene cambios sin confirmar"
echo "Lanzador $LANZADOR. La copia de trabajo se conserva."
CTX="$TMP/context"
mkdir -p "$CTX" "$TMP/input"
git -C "$REPO" archive "$LANZADOR" -- src scripts lucia_pipeline.py video_preprocessor.py match_report.py cloudbuild.yaml .dockerignore | tar -x -C "$CTX"
H17_BUILD_DEEP="$DEEP" python3 "$DIR/preparar.py" "$CTX" "$TMP"
h17_pose
bash -n "$TMP/worker.sh"
PYTHONPYCACHEPREFIX="$TMP/pycache" python3 -m py_compile "$CTX/src/clara.py" "$CTX/src/yolo_pipeline.py" "$CTX/src/detections_adapter.py" "$DIR/"*.py
python3 "$DIR/comprobar.py" "$CTX"

build() {
  local kind=$1 role=$2 tag
  tag=$(h17_tag "$FINGERPRINT" "$role")
  if [[ -s $TMP/$role.image ]]; then return 0; fi
  [[ -z ${H17_IMAGENES:-} && $SHA == "$LANZADOR" ]] || die "Falta la imagen fijada de $role"
  if [[ ${RECONSTRUIR:-0} != 1 ]] && h17_buscar "$FINGERPRINT" "$role"; then return 0; fi
  h17_submit_build "$role" "$CTX" --config="$CTX/cloudbuild.yaml" --timeout=30m \
    --substitutions="_REGION=us-central1,_REPO=clara-repo,_TAG=$tag,_DOCKERFILE=scripts/gcp/Dockerfile.$kind,_BASE_TAG=$BASE_DIGEST,_GIT_SHA=$SHA"
  h17_buscar "$FINGERPRINT" "$role" || die "Falta la imagen recién construida de $role"
}
if [[ $MODE != --reanudar && -n ${H17_IMAGENES:-} ]]; then
  h17_seleccionar
  h17_exigir_precargas
fi
if [[ $MODE != --reanudar && $MODE != --precargar ]]; then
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
gcloud storage cp --quiet "$TMP/input/"* "$ROOT/input/"
fi
if [[ $MODE != --reanudar ]]; then
  echo "2/5  Preparando imágenes aisladas, sin tocar latest"
  before_images=$SECONDS
  if [[ -z ${H17_IMAGENES:-} ]]; then h17_seleccionar; fi
  if (( SOLO )); then
    : > "$TMP/tpu.image"
  else
    build tpu tpu
  fi
  build deepocsort l4
  after_images=$SECONDS
  if [[ $MODE == --precargar ]]; then
    h17_cache tpu
    h17_cache l4
    echo "Precargas listas. No se solicitaron aceleradores."
    exit 0
  fi
  printf '{"job":"%s","git_base":"%s","git_lanzador":"%s","variante":"h17_e2e","recovery":1,"ensayo":"%s","solo_l4":%s,"deep":%s,"clip_sha256":"%s","cal_sha256":"%s","tpu":"%s","l4":"%s","xla_module_sha256":"%s"}\n' \
    "$JOB" "$SHA" "$LANZADOR" "$FINGERPRINT" "$SOLO" "$DEEP" "$clip_sha" "$cal_sha" "$(cat "$TMP/tpu.image")" "$(cat "$TMP/l4.image")" "$XLA_SHA" > "$OUT/prueba.json"
  gcloud storage cp --quiet "$OUT/prueba.json" "$ROOT/prueba.json"
  gcloud storage cp --quiet "$OUT/prueba.json" "$ROOT/fases/plan"
else
  echo "2/5  Recuperando $RUN con sus imágenes y entradas originales"
  before_images=$SECONDS
  after_images=$SECONDS
fi

if [[ -z ${H17_IMAGENES:-} ]]; then
  if (( !SOLO )); then h17_cache tpu; fi
  h17_cache l4
fi
for ((round=1; round<=MAX_ATTEMPTS; round++)); do
  N=$((N + 1))
  JOB="$RUN-a$N"
  ATT="intentos/$N"
  CURRENT="$ROOT/$ATT"
  TZONE=""
  GZONE=""
  LOST=""
  DONE=$(gcloud storage ls "$ROOT/fases/*" | sed 's|.*/||' | tr '\n' ' ')
  need_tpu=$((1-SOLO))
  need_l4=1
  if [[ " $DONE " == *" l4_byte.fin "* ]]; then need_l4=0; fi
  if [[ " $DONE " == *" serie.fin "* && ( $DEEP == 0 || " $DONE " == *" hibrido_deep.fin "* ) ]]; then need_tpu=0; fi
  if (( !need_l4 && !need_tpu )); then break; fi
  echo "3/5  Intento $N de $RUN. Si se corta la sesión revisa $OUT/limpiar.sh"
  gcloud storage cp --quiet --if-generation-match=0 "$OUT/prueba.json" "$CURRENT/reserva"
  CLAIMED=1
  before_hosts=$SECONDS
  : > "$OUT/limpiar.sh"
  for role in l4 tpu; do
    : > "$OUT/$role.sh"
    printf 'bash %q\n' "$OUT/$role.sh" >> "$OUT/limpiar.sh"
  done
  preferred=""
  if (( need_tpu )); then
    {
      echo '#!/usr/bin/env bash'
      printf 'JOB=%q\nPROJECT=%q\nROOT=%q\n' "$JOB" "$PROJECT" "$CURRENT"
      cat "$DIR/apagado.sh"
    } > "$TMP/apagado.sh"
    bash -n "$TMP/apagado.sh"
    h17_orden "$PREV_TPU" "" "${TZONES[@]}"
    preferred=${ZONAS[0]}
    h17_crear tpu "${ZONAS[@]}" &
    tpu_pid=$!
  fi
  if (( need_l4 )); then
    if [[ -n ${H17_L4_ZONES:-} ]]; then preferred=""; fi
    h17_orden "$PREV_L4" "$preferred" "${GZONES[@]}"
    h17_crear l4 "${ZONAS[@]}" &
    l4_pid=$!
  fi
  h17_esperar_altas || die "Falló la reserva. Liberando las altas confirmadas"
  (( TPU == need_tpu && L4 == need_l4 )) || die "Faltan recursos"
  deadline=$((SECONDS+1800))
  printf '%s,%s\n' "$TZONE" "$GZONE" > "$TMP/zonas"
  gcloud storage cp --quiet "$TMP/zonas" "$CURRENT/zonas"
  echo "4/5  Esperando preparación y ejecución de TPU=${TZONE:-omitida} L4=${GZONE:-omitida}"
  inicio=0
  seen=""
  last_pose=""
  last_msg=$SECONDS
  while (( SECONDS < deadline )); do
    states=$(gcloud storage ls "$CURRENT/estado/*" 2>/dev/null || true)
    if [[ "$states" != "$seen" ]]; then
      printf '%s\n' "$states" | sed 's|.*/||'
      seen=$states
    fi
    if [[ $states == *.error* ]]; then
      for role in tpu l4; do
        if [[ $states == *"/$role.error"* ]]; then
          gcloud storage cat "$CURRENT/logs/$role.log" | tail -45 || true
        fi
      done
      die "Worker fallido. Logs en $CURRENT/logs/"
    fi
    if (( TPU )) && [[ $states == *"/tpu.apagado"* && $states != *"/tpu.ok"* ]]; then
      LOST=tpu
      break
    fi
    if (( !inicio )) && [[ ( $L4 == 0 || $states == *"/l4.listo"* ) && ( $TPU == 0 || $states == *"/tpu.listo"* ) ]]; then
      for role in tpu l4; do
        if [[ $role == tpu && $TPU == 0 || $role == l4 && $L4 == 0 ]]; then continue; fi
        gcloud storage cp --quiet "$CURRENT/$role.arranque.json" "$TMP/$role.arranque.json"
        gcloud storage cp --quiet "$CURRENT/estado/$role.pose" "$TMP/$role.pose"
        grep -Fxq '08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d' "$TMP/$role.pose" ||
          die "Pesos de pose no verificados en $role"
      done
      printf '{"previos_s":%s,"imagenes_s":%s,"hosts_s":%s,"ensayo":"%s","intento":%s,"tpu_zone":"%s","l4_zone":"%s","git_lanzador":"%s","git_base":"%s"}\n' \
        "$before_images" "$((after_images-before_images))" "$((SECONDS-before_hosts))" "$FINGERPRINT" \
        "$N" "$TZONE" "$GZONE" "$LANZADOR" "$SHA" > "$TMP/preparacion.json"
      python3 - "$TMP" "$TPU" "$L4" <<'PYTHON'
import json, sys, pathlib
d = pathlib.Path(sys.argv[1])
p = d / "preparacion.json"
info = json.loads(p.read_text())
info["arranque"] = {r: json.loads((d / (r + ".arranque.json")).read_text())
                    for r, active in zip(("tpu", "l4"), sys.argv[2:]) if int(active)}
print("Tiempos de imagen", info["arranque"])
p.write_text(json.dumps(info))
PYTHON
      gcloud storage cp --quiet "$TMP/preparacion.json" "$CURRENT/preparacion.json"
      gcloud storage cp --quiet "$TMP/preparacion.json" "$ROOT/preparacion.json"
      date -u +%s > "$TMP/inicio"
      gcloud storage cp --quiet "$TMP/inicio" "$CURRENT/estado/inicio"
      inicio=1
      echo "Inicio del procesamiento."
    fi
    if (( L4 )) && [[ $states == *"/l4.ok"* ]]; then release l4 || die "No se pudo liberar L4"; fi
    if (( TPU )) && [[ $states == *"/tpu.ok"* ]]; then release tpu || die "No se pudo liberar TPU"; fi
    if (( !L4 && !TPU )); then break; fi
    if (( SECONDS - last_msg >= 30 )); then
      printf 'En espera de resultados. Quedan hasta %s s de supervisión.\n' "$((deadline - SECONDS))"
      last_msg=$SECONDS
      if (( inicio && TPU )) && [[ -n $XLA_SHA ]]; then
        # Sólo una instantánea. La primera subida puede estar todavía en curso.
        if pose=$(timeout 8s gcloud storage cat "$CURRENT/logs/tpu.parcial.log" 2>/dev/null |
          awk '/^\[H17\/XLA\]/{x=$0} /^\[H17\/CPU\]/{c=$0} /^\[progreso\]/{p=$0}
               END{if(x)print x; if(c)print c; if(p)print p}'); then
          if [[ -n $pose && $pose != "$last_pose" ]]; then
            printf '%s\n' "$pose"
            last_pose=$pose
          fi
        fi
      fi
      if (( TPU )) && ! h17_comprobar_tpu; then LOST=tpu; break; fi
      if (( L4 )); then
        nv=$(gcloud compute instances list --zones="$GZONE" --filter="name=$JOB-l4" --format='value(status)' 2>/dev/null || echo INCIERTO)
        if [[ $nv == TERMINATED || $nv == STOPPING ]] || { [[ -z $nv ]] && h17_l4_ausente; }; then
          LOST=l4
          break
        fi
      fi
    fi
    if (( !inicio && SECONDS > deadline-1080 )); then die "Los hosts no quedaron listos en 12 minutos."; fi
    sleep 10
  done
  if [[ -z $LOST ]]; then
    [[ ! -e $TMP/disk.active && ! -e $TMP/disk.pending ]] || return 1
  (( !L4 && !TPU )) || die "Tiempo máximo agotado. Consulta $CURRENT/logs/"
    free_attempt
    break
  fi
  echo "Se perdió $LOST en el intento $N. Registros en $CURRENT/logs/"
  release l4 || die "No se confirmó la liberación de L4"
  release tpu || die "No se confirmó la liberación de TPU"
  free_attempt
  (( round < MAX_ATTEMPTS )) || die "Límite de intentos. Para continuar usa --reanudar $RUN"
  if [[ $LOST == l4 ]]; then PREV_L4=$GZONE; else PREV_TPU=$TZONE; fi
  echo "Recuperando bloques y fases confirmadas en otra zona."
done
JOB=$RUN
echo "5/5  Recursos liberados. Evaluando la corrida en Cloud Shell"
recoger
