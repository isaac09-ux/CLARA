# CLARA: Ejecución Explícita en Cloud TPU, NVIDIA L4 y Modo Híbrido Paralelo (`TPU + NVIDIA`)

CLARA **no usa modo `auto`**: cada corrida declara explícitamente qué silicio utiliza (`--accelerator nvidia` / `cuda`, `--accelerator tpu` o la orquestación paralela `TPU + NVIDIA` en una misma corrida vía GCS), **sin reducir pesos, resolución ni continuidad de tracking**.

Los Dockerfiles de producción NVIDIA (`Dockerfile.base` y `Dockerfile.gcp`) y su lanzador (`scripts/gcp/launch_match.sh`) permanecen **100% intactos**.

---

## 1. Tres modos explícitos de operación

### A) Híbrido Paralelo `TPU + NVIDIA L4` en la misma corrida (`launch_match_hybrid.sh`) — *Máxima velocidad pared*
Lanza simultáneamente una **Cloud TPU Spot** (`v6e-1` / `v5litepod-1`) y una **NVIDIA L4 Spot** (`g2-standard-8`) coordinadas atómicamente sobre GCS (`gs://$BUCKET/out/<MATCH_ID>/.hybrid_*/`):

1. **Worker NVIDIA L4 (`--accelerator nvidia`, `src/hybrid_coordinator.py nvidia-worker`)**:
   - Preprocesa el video con **NVDEC + NVENC** si aún no existe `preproc/<MATCH_ID>_clara.mp4`.
   - Corre **`VBallNetV4c` FP32 al 100% en `CUDAExecutionProvider`** (sin competir con YOLO por la GPU) **al mismo tiempo** que la TPU procesa esqueletos, publicando `vballnet_cache.json` verificado criptográficamente por SHA-256.
   - Al recibir `render_manifest.json` de la TPU, codifica `annotated.mp4` por hardware en **`h264_nvenc` (`-preset p2`)**.
2. **Worker Cloud TPU (`--accelerator tpu --hybrid-sync-uri gs://...`)**:
   - Dedica el **100% de las MXUs** a `yolo26x-pose.pt` en lotes estáticos `bfloat16` `[B, 3, H, W]` con **`LetterBox` bilinear + relleno + reescalado de cajas y 17 keypoints COCO fusionados dentro del propio grafo XLA** y caché persistente de compilación XLA (`gs://$BUCKET/modelos/xla_cache/`).
   - Corre **0 forwards de balón** y **0 codificación de video** en la CPU de la TPU.
   - Mantiene `BYTETracker` o `Deep OC-SORT` cuadro a cuadro sin partir el partido en trozos temporales (cero fragmentación de IDs), fusiona al cerrar el bucle el `vballnet_cache.json` de la L4 proyectando con `HomographyHistory`, resuelve dorsales en Vertex AI y publica `scouting_data.json` + `render_manifest.json`.

```bash
BUCKET=clara-scouting-prod \
TPU_TYPE=v6e-1 \
TPU_ZONE=us-east1-d \
NVIDIA_ZONE=us-central1-a \
./scripts/gcp/launch_match_hybrid.sh \
  copa_20261010 "gdrive:Volley/20261010_174417.mp4" 300 2100
```

### B) Solo NVIDIA L4 (`--accelerator nvidia` / `cuda`, `launch_match.sh`)
Ruta clásica L4 100% intacta (`yolo26x-pose` TensorRT FP16 `.engine` + `VBallNetV4c` ORT CUDA + `h264_nvenc`):

```bash
BUCKET=clara-scouting-prod \
./scripts/gcp/launch_match.sh \
  copa_20261010 "gdrive:Volley/20261010_174417.mp4" 300 2100
```

### C) Solo Cloud TPU (`--accelerator tpu`, `launch_match_tpu.sh`)
Corre todo el partido en una sola Cloud TPU VM (`yolo26x-pose` `bf16` estático con LetterBox en XLA + `VBallNetV4c` asíncrono en `ort_cpu_parallel` + `ffmpeg libx264 -preset veryfast`):

```bash
BUCKET=clara-scouting-prod \
TPU_TYPE=v6e-1 \
TPU_ZONE=us-east1-d \
./scripts/gcp/launch_match_tpu.sh \
  copa_20261010 "gs://clara-scouting-prod/preproc/copa_20261010_clara.mp4"
```

---

## 2. Construir imagen Docker TPU (`Dockerfile.tpu`)

```bash
PROJECT_ID="$(gcloud config get-value project)"
IMAGE_URI="us-central1-docker.pkg.dev/${PROJECT_ID}/clara-repo/clara:tpu-latest"
GIT_SHA="$(git rev-parse --short HEAD)"

gcloud builds submit . --config /dev/stdin <<EOF
steps:
  - name: gcr.io/cloud-builders/docker
    args: ["build", "-f", "scripts/gcp/Dockerfile.tpu", "--build-arg", "CLARA_GIT_SHA=${GIT_SHA}", "-t", "${IMAGE_URI}", "."]
images: ["${IMAGE_URI}"]
EOF
```
