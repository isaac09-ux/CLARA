#!/usr/bin/env bash
# Una pasada de 30 s sobre otro intervalo. Reutiliza el perfil e imagen base de etapa 1.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# != 1 ]]; then
  echo "Uso: bash scripts/gcp/run_etapa3_l4.sh --comprobar | --ejecutar | --resultado" >&2
  exit 2
fi
case "$1" in
  --comprobar|--ejecutar)
    exec bash scripts/gcp/run_etapa1_l4.sh --etapa3 "$1"
    ;;
  --resultado)
    last="$HOME/.clara_etapa3.ultima"
    test -s "$last" || { echo "Todavía no hay una VM de etapa 3 registrada" >&2; exit 1; }
    read -r vm < "$last"
    [[ "$vm" =~ ^clara-ids-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$ ]] || exit 2
    project="${PROJECT_ID:-$(gcloud config get-value project)}"
    root="gs://${BUCKET:-clara-scouting-$project}/benchmarks/$vm"
    echo "$root"
    if ! gcloud storage cat "$root/benchmark.json"; then
      gcloud compute instances list --project="$project" --filter="name=$vm"
      echo "Log final cuando esté disponible"
      echo "gcloud storage cat $root/logs/run.log | tail -n 60"
      exit 1
    fi
    ;;
  *) echo "Opción desconocida" >&2; exit 2 ;;
esac
