# CLARA

**Computer vision tentacle of LUCIA — Las Chispas volleyball analytics**

CLARA processes match video into structured scouting data: player tracks, ball trajectories, zone-by-zone heatmaps, COCO-17 biomechanical pose data, jersey numbers, live progress/timing telemetry, and a self-reported quality score.

```text
┌─────────────────────────────────────────────────────────────────────────┐
│  CLARA · TENTÁCULO DE VISIÓN DE LUCÍA                                   │
│                                                                         │
│   video.mp4  →  lucia_pipeline.py / src/clara.py                        │
│                 ├── scouting_data.json  (+ run provenance & timing)     │
│                 ├── raw_tracks.json     (bboxes + COCO-17 keypoints)    │
│                 ├── topdown.png         (+ first/second half heatmaps)  │
│                 ├── diagnostic.png      (+ pose_sample.png, progress)   │
│                 ├── annotated.mp4       (h264_nvenc / CPU, opt-out)     │
│                 ├── birdseye.mp4/.png   (optional --birdseye)           │
│                 └── scouting_report.html (via src/clara_report.py)      │
└─────────────────────────────────────────────────────────────────────────┘
```

## What CLARA does

- **Player detection & tracking**: YOLO26 (`yolo26m.pt` / `yolo26x-pose.pt`) + ByteTrack with FPS-scaled occlusion buffers, net-barrier + velocity-gated track stitching (`stitch_tracks`), and optional appearance embeddings (`--vit`, SigLIP / DINOv2).
- **Pose estimation (`--pose`, COCO-17)**:
  - **`yolo`** (recommended on CUDA; default in `lucia_pipeline.py --mode scouting`): single-pass `yolo26x-pose.pt` with `--yolo-half` (FP16), cached TensorRT FP16 engine (`--yolo-trt`), and batched CUDA Graph groups (`--yolo-group-size`).
  - **`rfdetr`** (opt-in native PyTorch FP32): RF-DETR Keypoint Preview (`--imgsz 576` or `888`) preserving COCO-17 alignment across ByteTrack confidence splits.
  - **`rtmlib`**: RTMPose ONNX (`--pose-mode lightweight|balanced|performance`, `--pose-stride`).
  - **`none`**: bounding boxes only.
- **Ball detection (`--ball-detector`)**:
  - **`vballnet`** (recommended without custom training): VBallNet V4c explicit contract, opt-in `--vballnet-pred-step 3`, versioned cache with completeness/decoder validation, and per-frame homography projection under `--track-court`.
  - **`yolo`**: base YOLO class 32 or hardened dedicated `--ball-model` (`.pt`/`.engine` validated as `task="detect"`, explicit `--ball-class`, `--ball-imgsz`, decoupled from person boxes, full telemetry).
  - **`rfdetr`** (opt-in): single-class native RF-DETR volleyball checkpoint (`.pth`).
  - **Aerial & pan-aware filtering**: pixel-space ball validity extends up to the top of the image (`y_top = 0.0`) so high defensive arcs are never clipped, and warps per frame during camera pans (`--track-court`).
- **Player identification (`--identify`, OCR V8)**: zero-GPU-impact pose-guided torso harvesting during tracking (privacy-cropped strictly below the nose) + post-stitch adaptive 2-pass multimodal OCR with **Vertex AI `gemini-helium`** (Paid Tier, full 1–99 jersey domain, per-side exclusivity, anti-ID-switch detection) + fast human review UI ([src/ocr_review_ui.py](src/ocr_review_ui.py)).
- **Court calibration & MIRA**:
  - Manual / visual calibration with **MIRA** (`mira/` Next.js app or OpenCV UI via `--calibrate` / `--calibrate --ui`), supporting full-court, half-court, lateral, and corner (`esquina`) camera angles, plus `--track-court` optical-flow homography tracking.
  - Training-free auto-calibration chain: keypoints (`--court-model`) → segmentation (`--court-seg-model`) → **SAM 3** floor segmentation (`--court-sam`), plus assisted calibration (`src/calibrate_assisted.py`).
  - Supports uncalibrated scouting runs (`--mode scouting` / `--force`).
- **Video preprocessing & GCP L4 Spot runner**: automatic HDR10→SDR tonemapping + resolution scaling (`lucia_pipeline.py`), pre-loop GPU warmup, `h264_nvenc` hardware video writing, and a 2-layer Docker stack (`Dockerfile.base` + `Dockerfile.gcp`) for ephemeral NVIDIA L4 Spot VMs processing >50 GB Drive matches.
- **Analytics & quality**: volleyball zones 1–6 per side, foreground occluder filtering, biomechanical metrics (torso lean, stance width, knee flexion), audio events (`--audio`), deterministic `run` provenance + `run_signature`, and an honest 0–100 quality score.

> **Rama hermana — CLARA-VLM** (`src/clara_vlm.py`, guía en [docs/clara_vlm.md](docs/clara_vlm.md)):
> percepción *semántica* con Gemini — lee tendencias, patrones y debilidades de un clip rival → scouting estructurado en JSON. Corre independiente de esta rama CV; LUCÍA fusiona ambas por `clip_id`.

---

## Quick start

### Local installation

```bash
pip install -r requirements.txt
```

### 1. Calibrate the court (one-time per camera angle)

```bash
# Option A — MIRA web calibrator integrated into CLARA (recommended; requires Node.js)
python src/clara.py video.mp4 --calibrate-only --ui --calibration cal.json

# Option B — Assisted calibration (segmentation proposes corners, you refine)
python src/calibrate_assisted.py video.mp4 --court-seg-model court_best.pt --out cal.json

# Option C — Classic 4-click manual calibration
python src/setup_calibration.py video.mp4 --out cal.json

# Option D — Auto-calibration inside clara.py (no manual clicks):
# pass --court-sam sam3.pt, --court-seg-model best.pt, or --court-model court_kp.pt
```

### 2. Run the pipeline

Use `lucia_pipeline.py` (recommended entry point: handles HDR10→SDR preprocessing and scouting GPU defaults) or call `src/clara.py` directly:

```bash
# A — Recommended GPU scouting profile (auto-enables yolo26x-pose + FP16 + cached TensorRT on CUDA)
python lucia_pipeline.py video.mp4 --mode scouting --calibration cal.json \
    --ball-detector vballnet --vballnet-model VballNetV1_seq9_grayscale_148_h288_w512.onnx \
    --stride 1 --out results/

# B — Dedicated custom YOLO volleyball detector (validated detect task + decoupled from pose)
python lucia_pipeline.py video.mp4 --mode scouting --calibration cal.json \
    --ball-detector yolo --ball-model volleyball.pt --ball-imgsz 960 \
    --stride 1 --out results/

# C — Opt-in native RF-DETR pose (576 or 888) and/or RF-DETR single-class ball (.pth)
python lucia_pipeline.py video.mp4 --mode scouting --calibration cal.json \
    --pose rfdetr --imgsz 576 \
    --ball-detector rfdetr --ball-model volleyball.pth \
    --stride 1 --out results/

# D — With jersey identification (Vertex AI Gemini Helium, Paid Tier) + crop export for review UI
python lucia_pipeline.py video.mp4 --mode scouting --calibration cal.json \
    --ball-detector vballnet --vballnet-model VballNetV1_seq9_grayscale_148_h288_w512.onnx \
    --identify --roster roster.json --save-ocr-crops \
    --out results/

# E — Direct clara.py invocation with RTMPose fallback + moving camera tracking
python src/clara.py video.mp4 --calibration cal.json \
    --ball-detector vballnet --vballnet-model VballNetV1_seq9_grayscale_148_h288_w512.onnx \
    --pose rtmlib --pose-mode balanced --track-court \
    --out results/
```

### 3. Generate reports & review OCR

```bash
# HTML scouting report
python src/clara_report.py results/scouting_data.json --topdown results/topdown.png

# 30-second human review UI for jersey OCR (requires --save-ocr-crops)
python src/ocr_review_ui.py results/
```

---

## Ball detectors & A/B comparison

| Detector (`--ball-detector`) | Weights | Highlights |
|---|---|---|
| **`vballnet`** | `.onnx` (9-frame seq) | Motion-based (~34–68% recall without training), `--vballnet-threshold`, `--vballnet-stride`, opt-in `--vballnet-pred-step 3`, versioned cache with completeness checks |
| **`yolo`** (dedicated) | `--ball-model .pt/.engine` | Hardened `task="detect"` & ball-class validation (`--ball-class`, `--ball-imgsz`), decoupled from pose boxes, per-call latency & candidate telemetry |
| **`yolo`** (shared base) | Base YOLO class 32 | Zero setup, low recall (cannot be paired with pose-only person models) |
| **`rfdetr`** (opt-in) | `--ball-model .pth` | Native PyTorch FP32 single-class RF-DETR volleyball detector (runs asynchronously with stride) |

### Comparing ball runs cleanly

Use [scripts/compare_ball_detectors.py](scripts/compare_ball_detectors.py) to run matched A/B comparisons (VBallNet, strict `--mode yolo-ball`, or cross-commit `--mode parity --allow-change`):

```bash
# VBallNet matched A/B
python scripts/compare_ball_detectors.py BASE/scouting_data.json CANDIDATE/scouting_data.json

# Strict YOLO-ball comparison (verifies completion & controls)
python scripts/compare_ball_detectors.py --mode yolo-ball --expect model-only \
    BASE/scouting_data.json CANDIDATE/scouting_data.json

# Threshold sweep without re-running ONNX inference
python src/ball_threshold_sweep.py video.mp4 --model VballNetV1_seq9_grayscale_148_h288_w512.onnx
```

See [docs/vballnet.md](docs/vballnet.md) and [docs/training_vballnet.md](docs/training_vballnet.md) for threshold tuning and fine-tuning.

---

## Player identification (`--identify`, OCR V8)

Legacy local OCR (PARSeq + GLM-OCR) has been replaced by a **cloud-multimodal Vertex AI pipeline** ([src/jersey_id.py](src/jersey_id.py)):

1. **Zero-GPU harvesting during tracking**: `observe()` runs on CPU only, gated per raw track interval, using COCO-17 keypoints to extract tight and wide torso crops (strictly below the nose when visible to exclude faces), rejecting blurry or arm-occluded crops, and spilling raw `.npy` crops lazily.
2. **Post-stitch merging & lazy PNG preparation**: crops are merged across stitched ByteTrack fragments and prepared as lossless Lanczos-upscaled PNGs only inside `resolve()`.
3. **Vertex AI `gemini-helium` adaptive 2-pass cascade (Paid Tier)**:
   - **Pass 1**: 4 sharp temporally spread crops (3 tight + 1 wide).
   - **Pass 2 (escalation)**: up to 12 individual PNGs only when Pass 1 is `None`, `< 0.85` confidence, `< 2` agreeing crops, or flags `mixed_identities`.
   - Full **1–99** jersey domain, per-image anti-ID-switch schema, global per-side exclusivity (Side A / Side B), and post-conflict `ocr_stitch_candidates`.
   - Optional `--roster roster.json` (`{number: name}`, copy from `roster.example.json`) acts as disambiguation context; without it, CLARA runs full open-set discovery (`#1`–`#99`).
4. **Human supervision UI**: run `python src/ocr_review_ui.py <out_dir>` (when `--save-ocr-crops` was enabled) to triage red/yellow/green tracks, confirm or edit numbers atomically back into `scouting_data.json`, and regenerate `ocr_audit_summary.html`.

Set `GOOGLE_CLOUD_PROJECT` (or pass `--gcp-project` / `--gcp-location`, default `global`) with Vertex AI credentials active.

---

## Pose estimation (`--pose`)

| Mode | Engine | Best for |
|---|---|---|
| **`yolo`** | `yolo26x-pose.pt` (single-pass CUDA, optional `--yolo-half` / `--yolo-trt` / `--yolo-group-size`) | Production GPU scouting on NVIDIA L4 / CUDA |
| **`rfdetr`** | RF-DETR Keypoint Preview (`--imgsz 576` or `888`, PyTorch FP32) | Opt-in A/B accuracy evaluation (see [scripts/gcp/RFDETR.md](scripts/gcp/RFDETR.md)) |
| **`rtmlib`** | RTMPose ONNX (`--pose-mode lightweight\|balanced\|performance`, `--pose-stride`) | CPU / DirectML / OpenVINO / A/B fallback |
| **`none`** | Bounding boxes only | Fastest baseline without keypoints |

All pose backends emit 17 COCO keypoints per tracked sample into `raw_tracks.json` and compute per-track biomechanical stats (`torso_lean_deg`, `stance_width`, `knee_flexion`) in `scouting_data.json`.

---

## Cloud execution (Google Cloud Spot NVIDIA L4)

For full matches (>50 GB in Google Drive), CLARA runs on ephemeral `g2-standard-8` Spot VMs (1× NVIDIA L4 + 375 GB Local SSD) with automatic shutdown and `preproc/` resume checkpoints:

- **`Dockerfile.base` → `:base-cu13`**: frozen GPU runtime (CUDA 13, unified cuDNN 9, TensorRT `10.16.1.11`, `onnxruntime-gpu==1.27.0`, `yolo26x-pose.pt`) verified by [scripts/gcp/check_gpu_stack.py](scripts/gcp/check_gpu_stack.py).
- **`Dockerfile.gcp` → `:latest`**: lightweight code-only overlay (~25 s in Cloud Build free tier) that re-verifies the base stack before shipping code.
- **`scripts/gcp/Dockerfile.rfdetr`**: experimental RF-DETR image validated by `bash scripts/gcp/validate_rfdetr.sh`.

```bash
# Build frozen base image (only when CUDA/TensorRT/requirements-gcp.txt change)
./scripts/gcp/build_image.sh --base

# Fast code-only overlay build (~25 s)
./scripts/gcp/build_image.sh

# Launch a match on a Spot L4 VM from Google Drive
./scripts/gcp/launch_match.sh copa_20261010 "gdrive:Volley/match.mp4" 300 2100 \
    "--mode scouting --calibration /mnt/scratch/modelos/cal_copa.json --ball-detector vballnet --vballnet-model /mnt/scratch/modelos/VballNetV1_seq9_grayscale_148_h288_w512.onnx --identify --save-ocr-crops"
```

Full setup (APIs, GCS lifecycle, Secret Manager, IAM, L4 benchmarking, and RF-DETR A/B protocol): [docs/gcp_runbook.md](docs/gcp_runbook.md) and [scripts/gcp/RFDETR.md](scripts/gcp/RFDETR.md).

---

## Post-processors & MIRA

All post-processors operate on CLARA's exported JSONs without re-decoding the video:

- **Touch & rally detection (`src/touch_machine.py`)**: finds ball contacts from trajectory acceleration peaks and attributes them to players (`*_enriched.json`). Automatically invokes **`src/touch_gate.py`** (pixel-space silhouette/limb proximity check using `raw_tracks.json`) to reject phantom attributions. See [docs/touch_gate.md](docs/touch_gate.md) and [docs/integrations.md](docs/integrations.md).
- **Video & audio touch fusion (`src/touch_video_fusion.py`, `src/video_judge.py`, `src/touch_audio_fusion.py`)**: second-stage multimodal verification of candidate touches. See [docs/touch_video_fusion.md](docs/touch_video_fusion.md).
- **Play gate (`src/play_gate.py`)**: ball-independent PLAY/NO-PLAY rally segmentation from player motion energy & court occupancy. See [docs/play_gate.md](docs/play_gate.md).
- **Jump index (`src/jump_index.py`)**: relative jump height ranking normalized by player standing height from `raw_tracks.json`.
- **Event labels (`src/event_labels.py`)**: weak-label bootstrap for E2E-Spot / T-DEED event spotting. See [docs/event_spotting.md](docs/event_spotting.md).
- **Rival heatmaps & coach zones (`src/heatmaps_rivales.py`, `src/coach_zones.py`)**: per-jersey heatmaps and zone review bridges for **MIRA** ([mira/README.md](mira/README.md), [docs/coach_zones.md](docs/coach_zones.md)).

```bash
python src/touch_machine.py results/scouting_data.json
python src/play_gate.py results/scouting_data.json
python src/jump_index.py results/raw_tracks.json --roster roster.json
```

---

## Quality score

CLARA evaluates every run across 5 dimensions (0–100):

| Component | Max | What it measures |
|---|---|---|
| Tracks identified | 30 | Clean tracks vs. expected (`sides_in_frame × players_per_side`) |
| Zone coverage | 25 | Zones with meaningful activity |
| Ball detection rate | 20 | Real (non-interpolated) ball detection coverage |
| Filter acceptance | 15 | Detections kept vs. rejected as foreground |
| Track stability | 10 | Average track duration |

- **80–100**: scouting confiable, datos accionables
- **60–79**: scouting útil con caveats
- **40–59**: insight de zonas, no de jugadoras individuales
- **<40**: re-grabar o re-calibrar

---

## Local hardware dispatch (AMD-first GPU+CPU split)

On local machines, CLARA enforces a vendor-agnostic GPU+CPU split (`src/device_utils.py`): neural nets run on the accelerator and tracking/homography/analytics run on CPU. Requesting CPU-only (`--no-gpu` / `--device cpu` / `CLARA_DEVICE=cpu`) aborts on non-AMD hardware; **AMD CPUs (Ryzen/EPYC)** are an explicit valid compute target (accelerated via `zentorch`/ZenDNN when installed).

| Hardware | Accelerator | Extra runtime |
|---|---|---|
| **NVIDIA (L4 / RTX / Jetson)** | CUDA + TensorRT FP16 + NVENC | `torch` CUDA + `onnxruntime-gpu` + `tensorrt` |
| **AMD discrete RDNA4 (RX 9070/9060)** | ROCm → `torch.cuda` (HIP) | PyTorch ROCm wheels |
| **AMD iGPU (Radeon 780M / Vega)** | DirectML (Windows) / ROCm (Linux) | `onnxruntime-directml` (Win) / ROCm (Linux) |
| **AMD CPU (Ryzen/EPYC)** | CPU valid standalone target | `zentorch` (optional) |
| **Intel iGPU (UHD/Iris)** | OpenVINO `HETERO:GPU,CPU` + `xpu` | `onnxruntime-openvino` + IPEX |
| **Apple Silicon (M1–M4)** | PyTorch `mps` / CoreML | Built-in |

Diagnose your environment without processing video:

```bash
python src/clara.py --device-check
```

See [docs/amd_compatibility.md](docs/amd_compatibility.md) for the per-module AMD compatibility matrix.

---

## Project structure

```text
CLARA/
├── lucia_pipeline.py             — unified match ingestion CLI (preprocessing + scouting defaults)
├── Dockerfile.base               — frozen CUDA 13 + cuDNN 9 + TensorRT 10.16 + yolo26x-pose image
├── Dockerfile.gcp                — fast code-only overlay image for Cloud Build
├── src/
│   ├── clara.py                  — core CV pipeline (tracking, pose, ball, calibration, metrics)
│   ├── yolo_pipeline.py          — GPU warmup & SequentialPosePredictor (CUDA Graph groups)
│   ├── rfdetr_backend.py         — opt-in native RF-DETR Keypoint & Ball adapters
│   ├── ball_vballnet.py          — VBallNet V4c ONNX adapter, pred-step 1/3, versioned cache
│   ├── ball_tracker.py           — 2D Kalman ball tracker
│   ├── ball_trajectory.py        — parabolic flight reconstruction
│   ├── ball_trajectory_physics.py — image-space outlier gating & time-aware robust comparison helpers
│   ├── jersey_id.py              — OCR V8: pose-guided torso harvest + Vertex AI Gemini Helium
│   ├── ocr_review_ui.py          — local web triage & human verification UI for jersey OCR
│   ├── pose_rtmlib.py            — RTMPose ONNX wrapper + biomechanics
│   ├── court_tracker.py          — optical-flow homography tracking (--track-court)
│   ├── court_keypoints.py / court_segmentation.py / sam_court_calibration.py — auto-calibration
│   ├── detections_adapter.py     — annotated video writer (h264_nvenc / supervision)
│   ├── team_classifier.py / vit_processor.py — SigLIP + UMAP + KMeans appearance branch
│   ├── device_utils.py           — mandatory GPU+CPU dispatch (CUDA / ROCm / DirectML / MPS / OpenVINO)
│   ├── run_provenance.py / run_signature.py — deterministic run regime & SHA-256 provenance
│   ├── clara_report.py           — HTML scouting report generator
│   ├── touch_machine.py / touch_gate.py / touch_video_fusion.py / video_judge.py
│   ├── play_gate.py / jump_index.py / event_labels.py / audio_events.py / birdseye.py
│   ├── coach_zones.py / heatmaps_rivales.py / mira.py / setup_calibration.py
│   └── clara_vlm.py              — semantic scouting via Gemini (independent branch)
├── scripts/
│   ├── compare_ball_detectors.py — matched A/B ball comparator (vballnet / yolo-ball / parity)
│   └── gcp/                      — Spot L4 runner, Cloud Build, check_gpu_stack.py, RF-DETR A/B
├── mira/                         — Next.js web calibrator & touch/zone reviewer
├── calibration/                  — example calibration JSONs
├── tests/                        — unit & integration test suite (pytest)
├── docs/                         — architecture, GCP runbook, training & integration guides
└── roster.example.json           — roster template for --identify
```

---

## Versioning & recent milestones

- **v0.1–v0.5**: HTML prototype → YOLOv8/YOLO11 + ByteTrack + homography + HTML reports + half-court mode + quality score.
- **v0.6**: VballNet ONNX integration, RTMPose biomechanics, foreground filter hardening.
- **v0.7**: Jersey identification (`--identify`), MIRA web calibrator, post-processors (`touch_machine`, `touch_gate`, `play_gate`, `jump_index`).
- **v0.8**:
  - **GCP L4 Spot & GPU perf**: 2-layer Docker stack (`:base-cu13` + `:latest`), unified CUDA 13/cuDNN 9/TensorRT 10.16 build gate, single-pass `yolo26x-pose` FP16 + cached TensorRT engine, `h264_nvenc` writer, pre-loop GPU warmup, redesigned topdown heatmap UI.
  - **OCR V8**: replaced PARSeq/GLM with Vertex AI `gemini-helium` adaptive 2-pass multimodal OCR, zero-GPU pose-guided harvest gating, conservative stitching, and local `ocr_review_ui.py`.
  - **Ball detection V4c & reliability**: explicit VBallNet V4c contract + `--vballnet-pred-step 3` + validated versioned cache, hardened decoupled YOLO ball detector + telemetry, high-arc pixel region (`y_top = 0.0`) + per-frame pan region, and `compare_ball_detectors.py`.
  - **RF-DETR (opt-in)**: native RF-DETR Keypoint Preview (`--pose rfdetr`) and single-class volleyball detector (`--ball-detector rfdetr`) with L4 validation workflow.

## License

Reserved — internal Las Chispas project. CLARA is the visual perception tentacle of the LUCIA analytics system.

> *"Until the last star falls."*
