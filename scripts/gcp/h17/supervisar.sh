# Antes de repetir una reserva de L4 hay que confirmar la baja.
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
