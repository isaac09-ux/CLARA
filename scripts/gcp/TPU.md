# CLARA en Google Cloud TPU (`v6e-1` / `v5litepod-1`)

Este despliegue es **100% aislado** de la ruta de producción NVIDIA L4 (`Dockerfile.base` + `Dockerfile.gcp` permanecen intactos).

## Arquitectura de ejecución en Cloud TPU

- **Detección automática (`--accelerator auto` / `CLARA_ACCELERATOR`)**:
  1. Si `torch.cuda.is_available()` es verdadero → perfil **NVIDIA CUDA** (`fp16`, TensorRT `.engine`, ONNX Runtime `CUDAExecutionProvider`, `h264_nvenc`).
  2. Si no hay CUDA y existen señales de hardware/entorno TPU (`PJRT_DEVICE=TPU`, `TPU_NAME`, `/dev/accel*`, `/dev/vfio/*` con PCI Google `0x1ae0`, o metadato GCE `accelerator-type`) → perfil **Cloud TPU** (`torchtpu` o `torch_xla`).
  3. En caso contrario → fallback a `mps` o `cpu`.
- **Reparto MXU (TPU) + vCPUs del Host**:
  - **TPU (`bfloat16`, formas estáticas `[B, 3, H, W]`, `B=8` por defecto)**: corre `yolo26x-pose.pt` fusionado (`TPUYoloPoseAdapter`), pre-calentando el grafo XLA una sola vez antes del bucle, reutilizando el **caché persistente de compilación XLA** (`gs://${BUCKET}/modelos/xla_cache/`, análogo a los `.engine` TensorRT en L4) para arrancar en ~1–2 s en corridas Spot subsecuentes, y rellenando con ceros el lote final (`< B`) para garantizar **cero recompilaciones** durante todo el partido.
  - **Host vCPUs (paralelo asíncrono)**: mientras la TPU ejecuta cada lote de 8 cuadros de `yolo26x-pose`, `VBallNetV4c` (<1 MB) corre en paralelo sobre `CPUExecutionProvider` (`ort_cpu_parallel`, hilos afinados sin spin-wait), seguido en CPU por `BYTETracker` o `Deep OC-SORT` (`--player-tracker {bytetrack,deepocsort}` con `/app/yolo26x-cls.pt` pre-horneado), desempacado COCO-17, cosecha de dorsales y codificación de video multi-hilo con `ffmpeg libx264 -preset veryfast`.

## 1. Construir imagen Docker TPU

```bash
PROJECT_ID="$(gcloud config get-value project)"
REGION="us-central1"
REPO="clara-repo"
GIT_SHA="$(git rev-parse --short HEAD)"
IMAGE_URI="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/clara:tpu-latest"

gcloud builds submit . \
  --config /dev/stdin <<EOF
steps:
  - name: gcr.io/cloud-builders/docker
    args:
      - build
      - -f
      - scripts/gcp/Dockerfile.tpu
      - --build-arg
      - CLARA_GIT_SHA=${GIT_SHA}
      - -t
      - ${IMAGE_URI}
      - .
images:
  - ${IMAGE_URI}
EOF
```

Durante el build se ejecuta `python /app/scripts/gcp/check_tpu_stack.py --build-only`, y al arrancar la TPU VM se ejecuta `python /app/scripts/gcp/check_tpu_stack.py` en vivo (matmul estático `bfloat16` + `sync_device` + `onnxruntime` CPU + `ffmpeg libx264`).

## 2. Lanzar un partido en Cloud TPU Spot

```bash
# Trillium v6e-1 (default, zona us-east1-d):
BUCKET=clara-scouting-prod \
OUTPUT_SUFFIX=tpu_v6e_b8 \
./scripts/gcp/launch_match_tpu.sh \
  copa_20261010 "gs://clara-scouting-prod/preproc/copa_20261010_clara.mp4"

# TPU v5e (v5litepod-1, zona us-central1-a):
BUCKET=clara-scouting-prod \
TPU_TYPE=v5litepod-1 \
TPU_ZONE=us-central1-a \
TPU_BATCH_SIZE=8 \
OUTPUT_SUFFIX=tpu_v5e_b8 \
./scripts/gcp/launch_match_tpu.sh \
  copa_20261010 "gdrive:Volley/20261010_174417.mp4" 300 2100
```

## 3. Telemetría y validación A/B contra NVIDIA L4

`progress.json` y `scouting_data.json` registran de forma aditiva (sin alterar ninguna clave existente):

- `accelerator`: `"cuda" | "tpu" | "cpu"`
- `tpu_runtime`: `"torchtpu" | "torch_xla" | null`
- `precision`: `"fp16" | "bf16" | "fp32"`
- `video_encoder`: `"h264_nvenc" | "libx264"`
- `device_name`: identificador del hardware (`"NVIDIA L4"`, `"Cloud TPU (v6e-1)"`, etc.)

Para auditar paridad de balón (`VBallNetV4c`) y FPS efectivos frente a una corrida L4:

```bash
python scripts/compare_ball_detectors.py \
  out_l4/scouting_data.json \
  out_tpu/scouting_data.json
```
