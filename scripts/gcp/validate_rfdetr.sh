#!/usr/bin/env bash
# Desde Cloud Shell. Empaqueta exclusivamente el commit seleccionado.
set -euo pipefail
root="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
cd "$root"
sha="$(git rev-parse --verify HEAD)"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
git archive "$sha" | tar -x -C "$work"
echo "Cloud Build RF-DETR, commit $sha"
gcloud builds submit "$work" --region=us-central1 --machine-type=e2-highcpu-8 \
  --timeout=30m --config="$work/scripts/gcp/cloudbuild_rfdetr.yaml" \
  --substitutions="_GIT_SHA=$sha"
echo "Imagen experimental lista. Para launch_match.sh usa IMAGE_TAG=rfdetr-$sha"
