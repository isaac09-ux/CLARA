# Imágenes de datos por digest. Sólo --precargar genera almacenamiento permanente.
h17_cache() {
  local role=$1 ref digest name found dir size=48
  local file="$TMP/$role.cache"
  : > "$file"
  if [[ ${H17_PRECARGA:-auto} == off && $MODE != --precargar ]]; then return; fi
  ref=$(cat "$TMP/$role.image")
  digest=${ref##*@sha256:}
  [[ $digest =~ ^[a-f0-9]{64}$ ]] || die "Referencia sin digest para $role"
  name="clara-h17-$role-${digest:0:40}"
  if ! found=$(gcloud compute images list --no-standard-images --project="$PROJECT" \
       --filter="name=$name AND status=READY" --format='value(name)'); then
    die "No se pudo consultar $name. Usa H17_PRECARGA=off para descargar desde el registro."
  fi
  if [[ $found != "$name" && $MODE == --precargar ]]; then
    dir="$BUCKET/h17-temporal/$RUN/$role"
    h17_submit_build "cache-$role" --no-source --config="$DIR/precarga.yaml" \
      --substitutions="_IMAGE=$ref,_DIR=$dir,_SIZE=$size" --timeout=40m
    local rc=0
    gcloud compute images create "$name" --project="$PROJECT" --source-uri="$dir/runtime.tar.gz" \
      --storage-location=us --labels="clara-h17=$role" || rc=$?
    gcloud storage rm --quiet "$dir/runtime.tar.gz" || echo "Quedó un temporal en $dir" >&2
    (( rc == 0 )) || die "No se creó $name"
    found=$name
  fi
  if [[ $found == "$name" ]]; then
    echo "$name" > "$file"
    echo "$role usará la precarga $name"
  else
    echo "$role usará Artifact Registry"
  fi
}
