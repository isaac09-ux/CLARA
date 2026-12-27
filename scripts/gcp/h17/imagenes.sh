# Identidad de las imágenes H17 y compatibilidad con cambios sólo de arranque.
# El commit del contenedor queda fijado también en los checkpoints y en el reporte.
h17_compatible() {
  local rev=$1
  [[ $rev =~ ^[0-9a-f]{40}$ ]] || return 1
  [[ $rev != "$LANZADOR" ]] || return 0
  git -C "$REPO" merge-base --is-ancestor "$rev" "$LANZADOR" || return 1
  # Sólo se excluyen scripts ejecutados en Cloud Shell o en el host. Cambiar
  # preparar.py, un Dockerfile, el pipeline o el modelo invalida la reutilización.
  git -C "$REPO" diff --quiet "$rev" "$LANZADOR" -- src scripts \
    lucia_pipeline.py video_preprocessor.py match_report.py cloudbuild.yaml .dockerignore \
    ':(exclude)scripts/gcp/h17/arranque.py' ':(exclude)scripts/gcp/h17/lanzar.sh' \
    ':(exclude)scripts/gcp/h17/imagenes.sh' ':(exclude)scripts/gcp/h17/README.md' \
    ':(exclude)scripts/gcp/h17/estado.sh' ':(exclude)scripts/gcp/h17/worker.sh'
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
