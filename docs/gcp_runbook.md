# Runbook operativo — CLARA en Google Cloud (VM Spot NVIDIA L4)

Flujo efímero para procesar partidos de **>50 GB** directo desde Google Drive en una VM Spot `g2-standard-8` (1× NVIDIA L4 + 375 GB Local SSD NVMe) que se autodestruye al terminar.

---

## 1. Setup de una sola vez (desde Cloud Shell)

Define tus variables base:

```bash
export PROJECT_ID="tu-proyecto-gcp"
export REGION="us-central1"
export ZONE="us-central1-a"
export BUCKET="clara-scouting-${PROJECT_ID}"
export REPO="clara-repo"
export SA_NAME="clara-runner"
export SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

gcloud config set project "${PROJECT_ID}"
```

### 1.1 Habilitar APIs y verificar cuota L4 Spot

```bash
gcloud services enable \
  compute.googleapis.com \
  artifactregistry.googleapis.com \
  cloudbuild.googleapis.com \
  secretmanager.googleapis.com \
  storage.googleapis.com
```

En la consola de GCP (**IAM & Admin → Quotas**), confirma cuota `>= 1` para **`PREEMPTIBLE_NVIDIA_L4_GPUS`** en `us-central1`.

### 1.2 Bucket GCS con borrado automático de `raw/` a los 3 días

```bash
gcloud storage buckets create "gs://${BUCKET}" \
  --location="${REGION}" --uniform-bucket-level-access

cat <<'EOF' > /tmp/lifecycle.json
{
  "rule": [
    {
      "action": { "type": "Delete" },
      "condition": { "age": 3, "matchesPrefix": ["raw/"] }
    }
  ]
}
EOF
gcloud storage buckets update "gs://${BUCKET}" --lifecycle-file=/tmp/lifecycle.json
```

### 1.3 Artifact Registry y build de imagen Docker

```bash
gcloud artifacts repositories create "${REPO}" \
  --repository-format=docker --location="${REGION}"

gcloud builds submit --config cloudbuild.yaml \
  --substitutions="_REGION=${REGION},_REPO=${REPO},_TAG=latest,_GIT_SHA=$(git rev-parse --short HEAD)"
```

### 1.4 Service Account con permisos mínimos

```bash
gcloud iam service-accounts create "${SA_NAME}" --display-name="CLARA Spot Runner"

for role in \
  roles/storage.objectAdmin \
  roles/artifactregistry.reader \
  roles/secretmanager.secretAccessor \
  roles/compute.instanceAdmin.v1; do
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${SA_EMAIL}" --role="${role}"
done
```

> `roles/compute.instanceAdmin.v1` permite que `startup_clara.sh` autodestruya su propia VM al terminar (incluso si falla).

### 1.5 Secret Manager (solo en `/dev/shm` en runtime)

```bash
# 1) Configuración de rclone para Google Drive (subir tu rclone.conf local)
gcloud secrets create clara-rclone-conf --replication-policy="automatic"
gcloud secrets versions add clara-rclone-conf --data-file="~/.config/rclone/rclone.conf"

# 2) API key de Gemini (opcional para CV-only; requerida para video_judge / clara_vlm)
gcloud secrets create clara-gemini-key --replication-policy="automatic"
printf '%s' "${GEMINI_API_KEY}" | gcloud secrets versions add clara-gemini-key --data-file=-
```

### 1.6 Subir pesos locales a `gs://${BUCKET}/modelos/`

Sube los pesos que usará el pipeline (desde tu máquina local o Drive):

```bash
gcloud storage cp \
  yolo26m.pt \
  VballNetV1_seq9_grayscale_148_h288_w512.onnx \
  sam3.pt \
  "gs://${BUCKET}/modelos/"
```

Si usas `rtmlib` offline o `panns_inference`, sube también `rtmpose-m_body7.zip` a `gs://${BUCKET}/modelos/` y el caché de PANNs a `gs://${BUCKET}/modelos/panns_data/`. Si ya tienes un `cal.json` de MIRA, súbelo a `gs://${BUCKET}/modelos/cal_<partido>.json` y pásalo en `EXTRA_ARGS`.

---

## 2. Uso diario (desde Cloud Shell)

### Caso A — Partido nuevo en Google Drive (>50 GB, recorte por sets)

```bash
export BUCKET="clara-scouting-${PROJECT_ID}"
export SERVICE_ACCOUNT="clara-runner@${PROJECT_ID}.iam.gserviceaccount.com"

./scripts/gcp/launch_match.sh \
  copa_20261010 \
  "gdrive:Volley/20261010_174417.mp4" \
  300 \
  2100 \
  "--calibration /mnt/scratch/modelos/cal_copa.json --ball-detector vballnet --vballnet-model /mnt/scratch/modelos/VballNetV1_seq9_grayscale_148_h288_w512.onnx --pose rtmlib --track-court"
```

### Caso B — Modo scouting rival sin calibración previa

```bash
./scripts/gcp/launch_match.sh \
  rival_semifinal \
  "gdrive:Volley/rival_4k_hdr.mp4" \
  "" "" \
  "--mode scouting --ball-detector vballnet --vballnet-model /mnt/scratch/modelos/VballNetV1_seq9_grayscale_148_h288_w512.onnx"
```

### Caso C — Re-ejecutar inferencia aprovechando checkpoint en `preproc/`

Si una VM Spot es interrumpida después del pre-proceso o quieres re-correr con otros flags, lanza el mismo `MATCH_ID`: `startup_clara.sh` detecta `gs://${BUCKET}/preproc/${MATCH_ID}_clara.mp4` y salta Drive + NVENC automáticamente.

### Revisar logs y descargar salida

```bash
gcloud storage cat "gs://${BUCKET}/out/copa_20261010/logs/run.log"
gcloud storage rsync -r "gs://${BUCKET}/out/copa_20261010/" "./out/copa_20261010/"
```
