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

### 1.3 Artifact Registry y build de imagen Docker (base congelada + overlay rápido)

La imagen está dividida en dos capas para evitar reconstruir PyTorch/CUDA/TensorRT en cada cambio de código:

- **`Dockerfile.base` → `:base-cu13`**: imagen congelada con CUDA 13, `cuDNN 9` vía pip unificado, TensorRT `10.16.1.11`, `onnxruntime-gpu==1.27.0` y `yolo26x-pose.pt` pre-horneado. Solo se reconstruye si cambian `requirements-gcp.txt` o versiones de CUDA/cuDNN/TensorRT.
- **`Dockerfile.gcp` → `:latest`**: overlay liviano solo de código sobre `:base-cu13` (~25 s en la máquina default del free tier de Cloud Build).

```bash
gcloud artifacts repositories create "${REPO}" \
  --repository-format=docker --location="${REGION}"

# 1) Una sola vez (o al cambiar requirements-gcp.txt / CUDA / TRT):
./scripts/gcp/build_image.sh --base

# 2) Iteración diaria solo código (~25 s, free tier de Cloud Build):
./scripts/gcp/build_image.sh

# 3) Limpieza segura de digests sin tag en Artifact Registry (conserva :latest y :base-cu13):
./scripts/gcp/build_image.sh --prune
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

## 3. Medir el perfil de YOLO26x-pose en una L4

El modo `BENCHMARK_L4=1` usa una sola VM y dos procesos nuevos sobre el mismo
`preproc/${MATCH_ID}_clara.mp4`. Requiere que ya exista ese video. Guarda las
dos salidas y el log en `gs://${BUCKET}/benchmarks/<VM_NAME>/`. El lanzamiento
normal conserva su configuración y su carpeta `out/`.

Desde Cloud Shell, usa el ID del clip y los argumentos de la corrida de
referencia. Conserva la calibración, `--imgsz`, los umbrales y la opción de
video anotado. El valor de `--imgsz` se puede consultar en
`run.inference_resolution` de `scouting_data.json`. Si se omite, LUCIA puede
elegir 640 para video 1080p. Usa los valores de la sección 1 para proyecto,
bucket, repositorio y cuenta de servicio.

```bash
export IMAGE_TAG="l4-ab-$(date -u +%Y%m%d-%H%M%S)"
export SERVICE_ACCOUNT="${SA_EMAIL}"
./scripts/gcp/build_image.sh --tag "${IMAGE_TAG}"

# MATCH_ID y EXTRA_ARGS corresponden a la misma corrida de referencia.
BENCHMARK_L4=1 ./scripts/gcp/launch_match.sh \
  "${MATCH_ID:?ID del checkpoint}" "" "" "" "${EXTRA_ARGS:?Flags de referencia}"
```

El comparador usa `--stride 1 --pose-stride 1 --vballnet-stride 1` y desactiva
la lectura y escritura del caché de balón. Mantiene YOLO26x-pose con la
precisión elegida, VballNet FP32 y un único ByteTrack. Prueba primero la ruta
original y después grupos de cuatro imágenes. Cada pasada de la red sigue
recibiendo una imagen. CUDA Graph solo se activa tras comprobar igualdad exacta
con el cálculo directo. El campo `cuda_graph` indica si se activó.

Lee `benchmark.json` en la ruta que imprime el lanzador. `fps_loop` mide el
bucle. `fps_final` incluye posprocesado, escritura y video anotado si estaba
activo. `fps_process` incluye además el arranque de Python, los modelos y el
reporte de LUCIA. Ninguna cifra incluye la creación de la VM o la descarga.
Los tiempos de YOLO y VballNet se solapan, por lo que no se suman.

La prueba exige todos los cuadros, el mismo video, pesos, precisión, calibración,
tracks crudos, poses, detecciones de balón y métricas. `passed` requiere además
`candidate.fps_final > 30` sin redondear. Para 10 800 cuadros el límite es
menos de 360 s. Si no se alcanza, se conserva el informe y la VM devuelve error.
Si pasa y mejora la referencia, añade `--yolo-group-size 4` a los argumentos
normales. Para volver a la ruta original, omítelo o usa `--yolo-group-size 1`.

---

## 4. Baseline validado en L4 Spot (CLARA `v6.1`, congelado)

Corrida de producción validada punta a punta con parámetros de inferencia y tracking congelados:

| Concepto | Valor medido (`v6.1`) |
|---|---|
| VM / GPU | `g2-standard-8` Spot (1× NVIDIA L4 + 375 GB Local SSD NVMe, driver 580 / CUDA 13.0) |
| Detección + pose | `yolo26x-pose @ 1280` TensorRT FP16 (`Cache HIT` desde `gs://${BUCKET}/modelos/engines/`) |
| Balón | `VballNet` en `CUDAExecutionProvider` (CUDA 13 unificado + `cuDNN 9` vía pip) |
| Throughput sostenido | **`~24.9 fps` efectivos** (`yolo_track 38.6 ms/f`, `vballnet 30.4 ms/f` solapados) |
| Calidad / scouting | **`quality 71/100`** (`14 rallies`, `14 saques`, `zonas 25/25`) |

---

## 5. Flujo de control de costos

- **Builds rápidos solo código en `:base-cu13`**: usar `./scripts/gcp/build_image.sh` (~25 s en la máquina default dentro del free tier de Cloud Build). Reservar `./scripts/gcp/build_image.sh --base` únicamente para cambios de `requirements-gcp.txt` o stack CUDA/cuDNN/TensorRT.
- **Podar digests sin tag en Artifact Registry**: ejecutar periódicamente `./scripts/gcp/build_image.sh --prune` (o `./scripts/gcp/build_image.sh --build --prune`). Elimina únicamente digests huérfanos sin tag y nunca borra `:latest`, `:base-cu13` ni tags activos.
- **Mantener L4 Spot (`g2-standard-8`) como punto dulce costo/NVENC**: ofrece `h264_nvenc` por hardware (pre-proceso + video anotado), TensorRT FP16 con caché en GCS (`modelos/engines/`), checkpoint en `preproc/` para sobrevivir interrupciones Spot y autodestrucción garantizada en `EXIT`.
