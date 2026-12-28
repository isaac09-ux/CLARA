# Identidad de las imágenes H17 y compatibilidad con cambios sólo de arranque.
# El commit del contenedor queda fijado también en los checkpoints y en el reporte.
h17_compatible() {
  local rev=$1
  [[ $rev =~ ^[0-9a-f]{40}$ ]] || return 1
  [[ $rev != "$LANZADOR" ]] || return 0
  git -C "$REPO" merge-base --is-ancestor "$rev" "$LANZADOR" || return 1
  # La única excepción dentro de src es esta pareja exacta de blobs.
  # La TPU monta el módulo verificado. La L4 conserva su código de imagen.
  local -a pose=()
  if [[ $(git -C "$REPO" rev-parse "$rev:src/yolo_pipeline.py") == 713d5897cb2d3411dd935148ef59e099cc564fe6 &&
        $(git -C "$REPO" rev-parse "$LANZADOR:src/yolo_pipeline.py") == b32902c90d6e04cd3e34c6ddaa9dc83ba5017d80 ]]; then
    pose=(':(exclude)src/yolo_pipeline.py')
  fi
  git -C "$REPO" diff --quiet "$rev" "$LANZADOR" -- src scripts \
    lucia_pipeline.py video_preprocessor.py match_report.py cloudbuild.yaml .dockerignore \
    ':(exclude)scripts/gcp/h17/arranque.py' ':(exclude)scripts/gcp/h17/lanzar.sh' \
    ':(exclude)scripts/gcp/h17/imagenes.sh' ':(exclude)scripts/gcp/h17/README.md' \
    ':(exclude)scripts/gcp/h17/estado.sh' ':(exclude)scripts/gcp/h17/worker.sh' "${pose[@]}"
}

# El digest llega al host por el script de arranque, separado del objeto en GCS.
h17_pose() {
  XLA_SHA=""
  if (( SOLO )) || [[ $MODE == --precargar ]]; then return 0; fi
  local module="$CTX/src/yolo_pipeline.py" expected
  XLA_SHA=$(sha256sum "$module" | cut -d' ' -f1)
  if [[ $MODE == --reanudar ]]; then
    expected=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get("xla_module_sha256",""))' "$TMP/original.json")
    if [[ -z $expected ]]; then
      XLA_SHA=""
      echo "Ensayo anterior. Se conserva la pose original de la imagen."
      return 0
    fi
    [[ $XLA_SHA == "$expected" ]] || die "Cambió el módulo de pose XLA del ensayo"
    gcloud storage cp --quiet "$ROOT/input/yolo_pipeline.py" "$TMP/pose.original"
    cmp -s "$module" "$TMP/pose.original" || die "El módulo de pose en GCS difiere del plan"
  else
    cp "$module" "$TMP/input/yolo_pipeline.py"
  fi
  echo "Pose estática H17/XLA · $XLA_SHA"
  printf 'H17_XLA_SHA256=%q\n' "$XLA_SHA" > "$TMP/pose.worker"
  cat "$TMP/worker.sh" >> "$TMP/pose.worker"
  mv "$TMP/pose.worker" "$TMP/worker.sh"
}

h17_huella() {
  # Reproducir exactamente las etiquetas ya publicadas, incluidos los bytes
  # de los scripts de aquel commit, aunque ahora ejecutemos otro lanzador.
  local rev=$1 file
  {
    printf '%s' "$rev" "$BASE_DIGEST"
    for file in preparar.py worker.sh lanzar.sh; do
      if [[ $rev == "$LANZADOR" ]]; then
        cat "$DIR/$file" || exit 1
      else
        git -C "$REPO" cat-file blob "$rev:scripts/gcp/h17/$file" || exit 1
      fi
    done
  } | sha256sum | cut -c1-24
}

h17_tag() {
  local suffix=$2
  if [[ $2 == tpu && $DEEP == 1 ]]; then suffix=tpu-deep; fi
  printf 'prueba-h17-%s-%s' "$1" "$suffix"
}

h17_buscar() {
  local fingerprint=$1 role=$2 tag digest
  tag=$(h17_tag "$fingerprint" "$role")
  if ! digest=$(gcloud artifacts docker images describe "$REGISTRY:$tag" \
       --format='value(image_summary.digest)' 2>"$TMP/registro.err"); then
    if grep -Eiq 'NOT_FOUND|was not found|does not exist|no image found' "$TMP/registro.err"; then return 1; fi
    cat "$TMP/registro.err" >&2
    die "No se pudo comprobar $tag. No se construirá otra imagen."
  fi
  [[ $digest =~ ^sha256:[a-f0-9]{64}$ ]] || die "Digest de imagen no verificado para $tag"
  echo "$REGISTRY@$digest" > "$TMP/$role.image"
}

h17_seleccionar() {
  local rev fingerprint role found
  local -a roles=(l4) candidatos=("$LANZADOR")
  if (( !SOLO )); then roles+=(tpu); fi
  SHA=$LANZADOR
  FINGERPRINT=$(h17_huella "$LANZADOR")
  if [[ -n ${H17_IMAGENES:-} ]]; then
    [[ $H17_IMAGENES =~ ^[a-f0-9]{7,40}$ ]] || die "Indica el commit de las imágenes en hexadecimal"
    [[ ${RECONSTRUIR:-0} != 1 && ${H17_PRECARGA:-auto} != off && $MODE != --precargar ]] ||
      die "H17_IMAGENES sólo permite usar imágenes y precargas ya existentes"
    rev=$(git -C "$REPO" rev-parse --verify "$H17_IMAGENES^{commit}") || die "Falta el commit solicitado"
    h17_compatible "$rev" || die "El código de las imágenes difiere del ensayo actual"
    candidatos=("$rev")
  elif [[ ${RECONSTRUIR:-0} == 1 ]]; then
    return 0
  else
    # Búsqueda acotada, sin recorrer todo el historial ni mezclar revisiones.
    while read -r rev; do
      [[ $rev != "$LANZADOR" ]] || continue
      h17_compatible "$rev" || break
      candidatos+=("$rev")
    done < <(git -C "$REPO" rev-list --first-parent --max-count=6 "$LANZADOR")
  fi
  for rev in "${candidatos[@]}"; do
    fingerprint=$(h17_huella "$rev")
    found=1
    for role in "${roles[@]}"; do
      if ! h17_buscar "$fingerprint" "$role"; then found=0; break; fi
    done
    if (( found )); then
      SHA=$rev
      FINGERPRINT=$fingerprint
      echo "Reutilizando imágenes de $SHA · $FINGERPRINT"
      return 0
    fi
  done
  [[ -z ${H17_IMAGENES:-} ]] || die "Faltan imágenes de $rev. No se iniciaron builds ni máquinas."
  rm -f "$TMP/tpu.image" "$TMP/l4.image"
}

h17_exigir_precargas() {
  local role
  for role in l4 tpu; do
    if [[ $role == tpu && $SOLO == 1 ]]; then continue; fi
    h17_cache "$role"
    [[ -s $TMP/$role.cache ]] || die "Falta la precarga de $role. No se iniciaron builds ni máquinas."
  done
}
