# Consulta tras una desconexión de Cloud Shell. Implementado por OpenAI Codex.
# Aquí no se solicita capacidad, no se envían builds ni se reanuda inferencia.
h17_estado() {
  local job=$1 d file="" f id state root listing attempt prefix role suffix
  if [[ -z $job ]]; then
    # Ignorar carpetas vacías de --comprobar y elegir el último ID con actividad.
    for d in "$HOME"/CLARA_pruebas/hyb-*; do
      [[ ${d##*/} =~ ^hyb-[0-9]{12}-[0-9a-f]{8}$ ]] || continue
      for f in "$d"/prueba.json "$d"/build-*.log; do
        if [[ -s $f && ( -z $file || $f -nt $file ) ]]; then job=${d##*/}; file=$f; fi
      done
    done
  fi
  [[ $job =~ ^hyb-[0-9]{12}-[0-9a-f]{8}$ ]] || die "Indica --estado hyb-... de la prueba"
  d="$HOME/CLARA_pruebas/$job"
  root="$BUCKET/out/smoke_20261010_$job"
  echo "H17 $job"
  file=""
  for f in "$d"/build-*.log; do
    if [[ -s $f && ( -z $file || $f -nt $file ) ]]; then file=$f; fi
  done
  if [[ ! -s $d/prueba.json && -n $file ]]; then
    id=$(sed -nE 's@.*(/builds/|build )([a-f0-9]{8}(-[a-f0-9]{4}){3}-[a-f0-9]{12}).*@\2@p' "$file" | tail -1)
    [[ -n $id ]] || { tail -15 "$file"; return; }
    state=$(gcloud builds describe "$id" --project="$PROJECT" --format='value(status)')
    echo "${file##*/} · $id · $state"
    h17_build_log "$id" | tail -20
    return
  fi
  listing=$(gcloud storage ls "$root/intentos/**") || die "No se pudieron consultar los intentos de $job"
  attempt=$(sed -nE 's|.*/intentos/([0-9]+)/reserva$|\1|p' <<< "$listing" | sort -n | tail -1)
  [[ $attempt =~ ^[1-9][0-9]*$ ]] || die "Sin intento confirmado para $job"
  prefix="$root/intentos/$attempt"
  echo "Intento $attempt"
  gcloud storage ls "$root/fases/*"
  grep -F "$prefix/estado/" <<< "$listing" || true
  for role in tpu l4; do
    for suffix in "logs/$role.log" "estado/$role.apagado" "logs/$role.parcial.log"; do
      if grep -Fxq "$prefix/$suffix" <<< "$listing"; then
        echo "$suffix"
        gcloud storage cat "$prefix/$suffix" | tail -25
        break
      fi
    done
  done
}

h17_recuperar_precarga() {
  local id=$1 info state dir ref size job role digest name uri status log
  local deadline=$((SECONDS + 2700))
  [[ $id =~ ^[a-f0-9]{8}(-[a-f0-9]{4}){3}-[a-f0-9]{12}$ ]] || die "Indica el UUID del build de precarga"
  while :; do
    info=$(gcloud builds describe "$id" --project="$PROJECT" --format=json) || die "No se pudo consultar el build"
    info=$(python3 -c '
import json,sys
b=json.load(sys.stdin)
s=b.get("substitutions", {})
fields=[b["status"], s.get("_DIR"), s.get("_IMAGE"), s.get("_SIZE")]
if any(not isinstance(x,str) or not x or x.split()!=[x] for x in fields):
    sys.exit("El build no corresponde a una precarga H17")
print(*fields)' <<< "$info") || die "Metadatos de precarga inválidos"
    read -r state dir ref size <<< "$info"
    role=${dir##*/}
    job=${dir%/*}
    job=${job##*/}
    [[ $job =~ ^hyb-[0-9]{12}-[0-9a-f]{8}$ && $dir == "$BUCKET/h17-temporal/$job/$role" ]] ||
      die "Directorio de precarga inválido"
    [[ ( $role == tpu && $size == 16 ) || ( $role == l4 && $size == 48 ) ]] || die "Rol o tamaño inválido"
    log="$HOME/CLARA_pruebas/$job/build-cache-$role.log"
    grep -Fq "/builds/$id" "$log" || die "El identificador no corresponde al registro local $log"
    digest=${ref##*@sha256:}
    [[ $digest =~ ^[a-f0-9]{64}$ && $ref == "$REGISTRY@sha256:$digest" ]] || die "Imagen ajena al registro H17"
    echo "$job · cache-$role · $state"
    case "$state" in
      SUCCESS) break ;;
      QUEUED|PENDING|WORKING)
        (( SECONDS < deadline )) || die "Tiempo de espera agotado. Repite la consulta con el mismo ID."
        sleep 20 ;;
      *) die "No se importó nada. Revisa --diagnosticar $id" ;;
    esac
  done
  name="clara-h17-$role-${digest:0:40}"
  uri="$dir/runtime.tar.gz"
  status=$(gcloud compute images list --no-standard-images --project="$PROJECT" \
    --filter="name=$name" --format='value(status)') || die "No se pudo verificar $name"
  if [[ $status == READY ]]; then echo "$name ya está READY"; return; fi
  [[ -z $status ]] || die "$name ya existe con estado $status. Vuelve a consultarlo más tarde."
  gcloud storage ls "$uri" || die "No se encontró el archivo de transferencia"
  gcloud compute images create "$name" --project="$PROJECT" --source-uri="$uri" \
    --storage-location=us --labels="clara-h17=$role" || die "Falló la importación. Se conserva el temporal."
  status=$(gcloud compute images describe "$name" --project="$PROJECT" --format='value(status)')
  [[ $status == READY ]] || die "Importación pendiente. Se conserva el temporal."
  echo "$name READY. No se solicitaron aceleradores."
  gcloud storage rm --quiet "$uri" || echo "Quedó un temporal en $uri" >&2
}
