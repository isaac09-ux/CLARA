# NVIDIA L4. El lanzador antepone constantes con printf %q.
set -Eeuo pipefail
export CLOUDSDK_CORE_PROJECT="$PROJECT" CLOUDSDK_CORE_DISABLE_PROMPTS=1
S=/mnt/scratch
LOG="/var/log/$JOB-$ROLE.log"
exec >>"$LOG" 2>&1
log() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
upload() { gcloud storage cp --quiet "$1" "$ROOT/$2"; }
signal_job() {
  local dst="$ATT/estado"
  if [[ $1 == *.fin ]]; then dst=fases; fi
  date -u +%s > "$S/$1"
  upload "$S/$1" "$dst/$1"
}
complete() { [[ " $DONE " == *" $1.fin "* ]]; }
# Una retirada Spot puede detener el host antes del trap EXIT. Mantener
# una copia acotada e independiente del log final, fuera de la inferencia.
partial_logs() {
  local file="$S/$ROLE.parcial.log"
  while kill -0 "$$" 2>/dev/null; do
    if tail -c 65536 "$LOG" > "$file"; then
      timeout -k 2s 12s gcloud storage cp --quiet "$file" "$ROOT/$ATT/logs/$ROLE.parcial.log" \
        >/dev/null 2>&1 || log "No se pudo actualizar el log parcial de $ROLE"
    fi
    sleep 30
  done
}
finish() {
  local status=$?
  trap - EXIT
  set +e
  if [[ -n ${logger_pid:-} ]]; then
    kill "$logger_pid" 2>/dev/null
    wait "$logger_pid" 2>/dev/null
  fi
  log "Fin $ROLE, salida $status"
  upload "$LOG" "$ATT/logs/$ROLE.log"
  if ((status == 0)); then signal_job "$ROLE.ok"; else signal_job "$ROLE.error"; fi
  exit "$status"
}
mkdir -p "$S/out" "$S/engines"
trap finish EXIT
log "Preparando $ROLE en $JOB"
command -v gcloud
[[ $ROLE == l4 && $COMPARAR =~ ^[01]$ ]] || exit 2
partial_logs &
logger_pid=$!
nvidia-smi
# GPU_DOCKER_SETUP
gcloud auth configure-docker us-central1-docker.pkg.dev --quiet
preload=""
if [[ -n $CACHE ]]; then
  preload=/mnt/h17
  mkdir -p "$preload"
  for ((i=0; i<30; i++)); do
    if dev=$(blkid -L CLARA_H17); then break; fi
    sleep 1
  done
  mount -t ext4 -o ro,noload,nosuid,nodev,noexec "${dev:?Falta el disco H17}" "$preload"
fi
python3 - "$IMAGE" "$S" "$preload" <<'H17_PYTHON'
# H17_MEDIR
H17_PYTHON
runtime=$(cat "$S/ejecutable")
if [[ -n $preload ]]; then umount "$preload"; fi
inicio_entradas=$(python3 -c 'import time;print(time.monotonic())')
for obj in clip.mp4 cal.json "$MODEL" SHA256SUMS; do
  gcloud storage cp --quiet "$ROOT/input/$obj" "$S/$obj"
done
gcloud storage cp --quiet "$BUCKET/modelos/engines/yolo26x-pose_nvidia-l4_imgsz1280_fp16_trt10.16.engine" "$S/engines/"
python3 - "$S/arranque.json" "$inicio_entradas" <<'H17_ENTRADAS'
import json, sys, time
from pathlib import Path
path = Path(sys.argv[1])
data = json.loads(path.read_text())
data["entradas_s"] = round(time.monotonic() - float(sys.argv[2]), 3)
path.write_text(json.dumps(data))
H17_ENTRADAS
upload "$S/arranque.json" "$ATT/$ROLE.arranque.json"
(cd "$S" && sha256sum -c SHA256SUMS)
base=(--rm --pull=never --net=host -v "$S:$S" -e "GOOGLE_CLOUD_PROJECT=$PROJECT" -e "YOLO_CONFIG_DIR=/tmp/yolo" -e PYTHONUNBUFFERED=1 -e CLARA_H17_BENCH=1 -e CLARA_NVENC_PREFETCH)
base+=(-e "CLARA_CHECKPOINT_IMAGE_ID=${IMAGE##*@}" -e "CLARA_CHECKPOINT_REVISION=$SHA"
       -e CLARA_CHECKPOINT_URI --gpus all -e CLARA_ACCELERATOR=nvidia
       -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,video)
run_py() { docker run "${base[@]}" --entrypoint python "$runtime" "$@"; }
run_py -c "import shutil; assert shutil.which('ffprobe'), 'Falta ffprobe en la imagen L4'"
run_py -c 'import hashlib;print(hashlib.sha256(open("/app/yolo26x-pose.pt","rb").read()).hexdigest())' > "$S/pose.txt"
upload "$S/pose.txt" "$ATT/estado/$ROLE.pose"
signal_job "$ROLE.listo"
esperar() {
  local inicio=$SECONDS limite=${3:-720}
  until gcloud storage cp --quiet "$ROOT/$1" "$2.part" 2>"$2.err"; do
    if (( SECONDS - inicio >= limite )); then
      log "Se agotó la espera de $1"
      tail -5 "$2.err" >&2
      return 1
    fi
    sleep 4
  done
  mv "$2.part" "$2"
  log "Recibido $1"
}
esperar "$ATT/estado/inicio" "$S/inicio"
ball=(--vballnet-model "$S/$MODEL" --vballnet-threshold 0.5 --vballnet-stride 1 --vballnet-pred-step 1)
# Comprobar el MP4 fuera del tiempo de inferencia. No aceptar fallback a CPU.
check_video() {
  local file=$1 name=$2
  test -s "$file"
  grep -Fq "video anotado (h264_nvenc): $file (1800 frames)" "$LOG"
  run_py -c '
import json, subprocess, sys
from fractions import Fraction
s = json.loads(subprocess.check_output([
    "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
    "-show_entries", "stream=width,height,avg_frame_rate,nb_read_packets,codec_name",
    "-of", "json", sys.argv[1]]))["streams"][0]
if not (int(s["nb_read_packets"]) == 1800 and Fraction(s["avg_frame_rate"]) == 60
        and (s["width"], s["height"], s["codec_name"]) == (1920, 1080, "h264")):
    raise ValueError(s)
print(json.dumps(s))' "$file" > "$S/$name.video.json"
  upload "$S/$name.video.json" "$name/video.json"
  upload "$file" "videos/$name.mp4"
}
trial() {
  local name=$1 tracker=$2
  if complete "$name"; then log "Fase recuperada $name"; return 0; fi
  shift 2
  local dir="$S/out/$name" start workers=16
  local journal="$ROOT/checkpoints/$name"
  local -a items=(progress.json scouting_data.json raw_tracks.json wall_s.txt inicio.txt)
  export CLARA_NVENC_PREFETCH=1
  if [[ $name == l4_base ]]; then workers=12; export CLARA_NVENC_PREFETCH=0; fi
  mkdir -p "$dir"
  log "Ejecutando $name con $workers workers"
  start=$(date +%s.%N)
  echo "$start" > "$dir/inicio.txt"
  CLARA_CHECKPOINT_URI="$journal" \
    run_py /app/lucia_pipeline.py "$S/clip.mp4" --skip-preprocess --out "$dir" --mode scouting \
    --stride 1 --imgsz 1280 --min-track-samples 60 --pose yolo --person-model /app/yolo26x-pose.pt \
    --player-tracker "$tracker" --ball-detector vballnet "${ball[@]}" --calibration "$S/cal.json" \
    --identify --save-ocr-crops --id-model gemini-helium --gcp-project "$PROJECT" --id-max-workers "$workers" "$@"
  python3 -c 'import sys,time;print(round(time.time()-float(sys.argv[1]),3))' "$start" > "$dir/wall_s.txt"
  grep -Fq "[TRT] Cache HIT:" "$LOG"
  if grep -Fq "[TRT] Cache MISS:" "$LOG"; then log "Motor TRT reconstruido, medición inválida"; return 1; fi
  check_video "$dir/annotated.mp4" "$name"
  for item in "${items[@]}"; do
    test -s "$dir/$item"
    upload "$dir/$item" "$name/$item"
  done
  upload "$LOG" "$ATT/logs/$ROLE.log"
  signal_job "$name.fin"
}
flags=(--accelerator cuda --yolo-half --yolo-trt --trt-cache-dir "$S/engines" --no-vballnet-cache)
trial l4_base bytetrack "${flags[@]}"
if (( COMPARAR )); then trial l4_byte bytetrack "${flags[@]}"; fi
