# Selección y reserva por zonas de recursos para H17. Implementado por OpenAI Codex.
h17_zonas() {
  local role=$1 raw=$2 z
  local -a candidates
  [[ $raw =~ ^[a-z]+-[a-z]+[0-9]+-[a-z](,[a-z]+-[a-z]+[0-9]+-[a-z]){0,11}$ ]] ||
    die "Lista de zonas inválida para $role. Separa hasta 12 zonas con comas."
  IFS=, read -ra candidates <<< "$raw"
  local -A seen=()
  ZONAS=()
  for z in "${candidates[@]}"; do
    [[ ! ${seen[$z]+x} ]] || continue
    seen[$z]=1
    if ! gcloud compute machine-types describe g2-standard-8 --zone="$z" --format='value(name)' >/dev/null 2>"$TMP/check.err"; then
      if ! grep -Eiq 'NOT_FOUND|was not found' "$TMP/check.err"; then
        cat "$TMP/check.err" >&2
        die "Fallo consultando L4 en $z"
      fi
      echo "Se omite $z, sin g2-standard-8"
      continue
    fi
    ZONAS+=("$z")
  done
  (( ${#ZONAS[@]} )) || die "Sin zonas compatibles para $role"
  echo "Zonas $role verificadas por catálogo: ${ZONAS[*]}"
}

h17_sin_capacidad() {
  # RESOURCE_EXHAUSTED por sí solo también puede indicar cuota o límite de API.
  ! grep -Eiq 'PERMISSION_DENIED|UNAUTHENTICATED|QUOTA|RATE_LIMIT|ALREADY_EXISTS|INVALID_ARGUMENT' "$1" &&
    grep -Eiq 'ZONE_RESOURCE_POOL_EXHAUSTED|GCE_STOCKOUT|does not have enough resources|not enough (available )?(resources|capacity)|no (more )?(available )?capacity|insufficient (zonal )?capacity|insufficient.*GPU.*resources|unavailable in the zone' "$1"
}

h17_orden() {
  # Ante una retirada, primero otras regiones y al final la zona anterior.
  local prev=$1 z
  shift
  local -a others=() same=() last=()
  for z in "$@"; do
    if [[ $z == "$prev" ]]; then last+=("$z")
    elif [[ -n $prev && ${z%-*} == "${prev%-*}" ]]; then same+=("$z")
    else others+=("$z")
    fi
  done
  ZONAS=("${others[@]}" "${same[@]}" "${last[@]}")
}

h17_limpieza() {
  printf 'gcloud compute instances delete %q --project=%q --zone=%q --quiet\n' \
    "$JOB-l4" "$PROJECT" "$1" > "$OUT/l4.tmp"
  mv "$OUT/l4.tmp" "$OUT/l4.sh"
}

h17_crear() {
  local role=l4 z key rc log CACHE
  CACHE=$(cat "$TMP/l4.cache")
  local -a command opts=(--project="$PROJECT" --scopes=https://www.googleapis.com/auth/cloud-platform --labels="clara-job=$JOB")
  if [[ -n ${SERVICE_ACCOUNT:-} ]]; then opts+=(--service-account="$SERVICE_ACCOUNT"); fi
  for z in "$@"; do
    GZONE=$z
    command=(compute instances create "$JOB-l4" --zone="$z" --machine-type=g2-standard-8
        --provisioning-model=SPOT --instance-termination-action=DELETE --max-run-duration=30m --maintenance-policy=TERMINATE
        --image-family=ubuntu-accelerator-2404-amd64-with-nvidia-580 --image-project=ubuntu-os-accelerator-images
        --boot-disk-size=100GB --boot-disk-type=pd-balanced --metadata-from-file="startup-script=$TMP/l4.sh")
    {
      echo '#!/usr/bin/env bash'
      for key in CACHE JOB ROOT PROJECT BUCKET MODEL COMPARAR SHA ATT DONE; do printf '%s=%q\n' "$key" "${!key}"; done
      printf 'IMAGE=%q\nROLE=%q\n' "$(cat "$TMP/$role.image")" "$role"
      cat "$TMP/worker.sh"
    } > "$TMP/$role.sh"
    bash -n "$TMP/$role.sh"
    h17_limpieza "$z"
    if [[ -n $CACHE ]]; then
      command+=(--create-disk="image=$CACHE,image-project=$PROJECT,auto-delete=yes,type=pd-balanced,device-name=h17")
    fi
    log="$OUT/$JOB-$role-$z.log"
    echo "Solicitando $role Spot en $z"
    echo "$z" > "$TMP/$role.pending"
    if gcloud "${command[@]}" "${opts[@]}" 2>&1 | tee "$log"; then
      mv "$TMP/$role.pending" "$TMP/$role.active"
      return 0
    else
      rc=$?
    fi
    if ! h17_sin_capacidad "$log"; then
      echo "Creación sin confirmar. Comprueba $OUT/limpiar.sh antes de reintentar." >&2
      return "$rc"
    fi
    # La operación falló por capacidad. Confirmar que no dejó un nodo antes
    # de solicitar otro con la misma identidad en otra zona.
    h17_l4_ausente || die "No se pudo descartar una L4 en $z"
    rm -f "$TMP/l4.pending"
    echo "Sin capacidad Spot para $role en $z"
  done
  die "Se agotaron las zonas de $role"
}

# Un alta incierta bloquea la recuperación automática, incluso al cerrar Cloud Shell.
h17_esperar_altas() {
  local rc=0
  if [[ -n ${l4_pid:-} ]]; then
    wait "$l4_pid" || rc=1
    l4_pid=""
  fi
  if [[ -f $TMP/l4.active ]]; then
    GZONE=$(cat "$TMP/l4.active")
    L4=1
    rm -f "$TMP/l4.active"
  fi
  if [[ -f $TMP/l4.pending ]]; then CREATING=unknown; rc=1; fi
  return "$rc"
}
