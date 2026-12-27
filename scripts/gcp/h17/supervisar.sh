# Ciclo de vida de la TPU de esta prueba. Implementado por OpenAI Codex.
# Un fallo de red o permisos nunca permite dar un recurso por eliminado.
h17_tpu_ausente() {

  grep -Fq 'NOT_FOUND:' "$TMP/tpu.err" || return 1
  h17_tpu_no_listada
}

h17_tpu_no_listada() {
  local names name
  names=$(gcloud compute tpus tpu-vm list --project="$PROJECT" --zone="$TZONE" \
    --format='value(name)') || return 1
  while IFS= read -r name; do
    [[ ${name##*/} != "$JOB-tpu" ]] || return 1
  done <<< "$names"
}

h17_comprobar_tpu() {
  local state
  if state=$(gcloud compute tpus tpu-vm describe "$JOB-tpu" --project="$PROJECT" \
      --zone="$TZONE" --format='value(state)' 2>"$TMP/tpu.err"); then
    case "$state" in
      PREEMPTED|TERMINATED|STOPPING|STOPPED|DELETING|FAILED)
        echo "La TPU $JOB-tpu pasó a $state antes de terminar." >&2
        return 1 ;;
    esac
  elif h17_tpu_ausente; then
    TPU=0
    echo "La TPU $JOB-tpu ya no existe en $TZONE y falta tpu.ok." >&2
    return 1
  else
    cat "$TMP/tpu.err" >&2
    echo "Estado de TPU incierto. Se volverá a consultar." >&2
  fi
}

h17_liberar_tpu() {
  if gcloud compute tpus tpu-vm delete "$JOB-tpu" --project="$PROJECT" \
      --zone="$TZONE" --quiet 2>"$TMP/tpu.err" || h17_tpu_ausente; then
    TPU=0
  else
    # El apagado y el borrado de GCP pueden coincidir.
    if grep -Eiq 'FAILED_PRECONDITION|being deleted|deletion in progress|DELETING' "$TMP/tpu.err"; then
      local i
      for ((i=0; i<12; i++)); do
        sleep 5
        if h17_tpu_no_listada; then TPU=0; return 0; fi
      done
    fi
    cat "$TMP/tpu.err" >&2
    return 1
  fi
}

h17_l4_ausente() {
  local names
  names=$(gcloud compute instances list --project="$PROJECT" --zones="$GZONE" \
    --filter="name=$JOB-l4" --format='value(name)') || return 1
  [[ -z $names ]]
}

h17_liberar_l4() {
  if gcloud compute instances delete "$JOB-l4" --zone="$GZONE" --project="$PROJECT" \
      --quiet 2>"$TMP/l4.err" || h17_l4_ausente; then
    L4=0
  else
    cat "$TMP/l4.err" >&2
    return 1
  fi
}
