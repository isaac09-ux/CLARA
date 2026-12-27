# El lanzador antepone JOB, PROJECT y ROOT. Durante un apagado la red
# puede desaparecer en cualquier momento. Publicar el aviso y el log juntos.
set -uo pipefail
if [[ -e /mnt/scratch/tpu.ok || -e /mnt/scratch/tpu.error ]]; then exit 0; fi
preempted=$(curl -fsS --max-time 2 -H "Metadata-Flavor: Google" \
  http://metadata.google.internal/computeMetadata/v1/instance/preempted) || preempted=UNKNOWN
case "$preempted" in TRUE|FALSE) ;; *) preempted=UNKNOWN ;; esac
{
  printf '%s TPU %s apagándose. preempted=%s\n' "$(date -u +%FT%TZ)" "$JOB" "$preempted"
  tail -c 65536 "/var/log/$JOB-tpu.log" 2>/dev/null || true
} | timeout -k 2s 12s gcloud storage cp --project="$PROJECT" --quiet - "$ROOT/estado/tpu.apagado"
