# Diagnóstico de Cloud Build para H17. Se carga desde lanzar.sh con pipefail.
h17_build_log() {
  local id=$1 entries
  if [[ ! $id =~ ^[a-f0-9]{8}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{4}-[a-f0-9]{12}$ ]]; then
    echo "Identificador de Cloud Build inválido." >&2
    return 2
  fi
  echo "https://console.cloud.google.com/cloud-build/builds/$id?project=$PROJECT" >&2
  # Pedir primero los últimos eventos y luego invertir el orden de los registros
  # completos para conservar los saltos de línea de los tracebacks de Python.
  entries=$(gcloud logging read "resource.type=\"build\" AND resource.labels.build_id=\"$id\" AND textPayload:*" \
    --project="$PROJECT" --freshness=7d --limit=100 --order=desc --format=json) || return 1
  python3 -c '
import json, sys
messages = [r["textPayload"].rstrip() for r in json.load(sys.stdin) if r.get("textPayload")]
if not messages:
    sys.exit("Sin registros de texto disponibles. Comprueba el enlace de Cloud Build.")
print("\n".join(reversed(messages)))' <<< "$entries"
}

h17_submit_build() {
  local role=$1 rc id log="$OUT/build-$1.log"
  shift
  echo "Construyendo imagen H17 para $role"
  if gcloud builds submit "$@" 2>&1 | tee "$log"; then
    return 0
  else
    rc=$?
  fi
  # Sólo consultar el ID del propio submit. Nunca escoger el último build del proyecto.
  id=$(sed -nE 's@.*(/builds/|build )([a-f0-9]{8}(-[a-f0-9]{4}){3}-[a-f0-9]{12}).*@\2@p' "$log" | tail -1)
  if [[ -n $id ]]; then
    echo "Falló la imagen $role. Últimos mensajes de Cloud Build ($id)" >&2
    h17_build_log "$id" 2>&1 | tee -a "$log" >&2 || echo "Reintenta sólo la consulta con --diagnosticar $id" >&2
  fi
  echo "Registro local en $log" >&2
  return "$rc"
}
