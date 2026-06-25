# CLARA

**Computer vision tentacle of LUCIA — Las Chispas volleyball analytics**

CLARA processes match video into structured scouting data: player tracks, ball trajectories, zone-by-zone heatmaps, biomechanical pose data, and a self-reported quality score.

```
┌────────────────────────────────────────────────────────┐
│  CLARA · TENTACULO DE LUCIA                            │
│                                                        │
│   video.mp4  →  CLARA  →  scouting_data.json           │
│                       →  topdown.png                   │
│                       →  scouting_report.html          │
│                       →  pose_sample.png (opcional)    │
│                       →  diagnostic.png                │
└────────────────────────────────────────────────────────┘
```

## What CLARA does

- **Player tracking** via YOLO26 + ByteTrack
- **Ball detection** in 3 modes:
  - YOLO26 base (no setup, low recall)
  - YOLO26 custom (high recall in trained gym, requires labeling)
  - **VballNet** (motion-based, ~70% recall in any gym, **no training needed**)
- **Pose estimation** via RTMPose (optional): 17 keypoints per player
- **Player identification** (optional): reads jersey numbers via OCR and
  matches them to a known roster — turns anonymous track IDs into named players
- **Court projection** via homography from 4 corner points
- **Auto-calibration** (no manual corner marking): 4 training-free backends —
  keypoints (`--court-model`), segmentation (`--court-seg-model`), motion
  (`--court-motion`), and **SAM 3** (`--court-sam`) — the last being the most
  robust on multi-use / oblique gyms, segmenting the floor and ignoring other
  sports' painted lines (requires gated `sam3.pt`)
- **Zone analytics** mapped to official volleyball zones 1-6 per side
- **Foreground filtering** discards spectators between camera and court
- **Quality scoring** 0-100 self-evaluation
- **Biomechanical analytics**: torso lean, stance width, knee flexion

> **Rama hermana — CLARA-VLM** (`src/clara_vlm.py`, guía en `docs/clara_vlm.md`):
> percepción *semántica* con Gemini — lee tendencias, patrones y debilidades de un
> clip rival → scouting estructurado en JSON. Corre **independiente** de esta rama
> CV (no usa YOLO/homografía/calibración); LUCÍA fusiona ambas por `clip_id`.

## Quick start

```bash
# 1. Install
pip install -r requirements.txt

# 2. Calibrate (one-time per camera position) — manual, 4 clicks:
python src/setup_calibration.py video.mp4 --out cal.json
#    …o ASISTIDA (recomendada): la segmentación propone las 4 esquinas y tú
#    solo arrastras las que salieron mal (con --side-view si la cámara está
#    al costado de la cancha):
python src/calibrate_assisted.py video.mp4 --court-seg-model court_best.pt \
    --out cal.json
#    …o sáltalo con auto-calibración: pásale a clara.py uno de
#    --court-sam sam3.pt  /  --court-motion  /  --court-seg-model best.pt
#    y genera cal_auto.json solo (SAM 3 es el más robusto en gimnasios multiuso).

# 3. Process video (3 modes)

# A — Solo YOLO26 base (rápido, low recall en balón)
python src/clara.py video.mp4 --calibration cal.json --out results/

# B — Con modelo YOLO26 custom entrenado
python src/clara.py video.mp4 --calibration cal.json \
    --ball-detector yolo --ball-model clara_balon_v1.pt \
    --out results/

# C — Con VballNet (recomendado: motion-based, sin entrenar)
python src/clara.py video.mp4 --calibration cal.json \
    --ball-detector vballnet --vballnet-model VballNetV1_seq9_grayscale_148_h288_w512.onnx \
    --out results/

# D — Full multimodal: VballNet + pose
python src/clara.py video.mp4 --calibration cal.json \
    --ball-detector vballnet --vballnet-model VballNetV1_seq9_grayscale_148_h288_w512.onnx \
    --pose rtmlib \
    --out results/

# E — Con identificación de jugadora por número de jersey
#     (copia roster.example.json -> roster.json y pon tus jugadoras primero)
python src/clara.py video.mp4 --calibration cal.json \
    --identify --roster roster.json \
    --out results/

# E2 — Identificación SIN roster (open-set): descubre todos los dorsales
#      1-99 que logre leer y los nombra #N (útil para scoutear rivales)
python src/clara.py video.mp4 --calibration cal.json \
    --identify \
    --out results/

# 4. Generate HTML report
python src/clara_report.py results/scouting_data.json --topdown results/topdown.png
```

## Player identification (`--identify`)

CLARA's ByteTrack IDs are anonymous and reset every video: track #5 today is
not track #5 tomorrow. With `--identify`, CLARA reads the jersey number of
each track via OCR and matches it to a roster, so `scouting_data.json` carries
a real player name per track.

1. Copy `roster.example.json` to `roster.json` and fill in your players
   (`{jersey_number: name}`).
2. Run with `--identify --roster roster.json`.

It works best alongside `--pose rtmlib` (pose keypoints crop the number region
precisely), but falls back to a bbox-ratio crop without pose.

**How it stays robust:** the number is only legible in a fraction of frames,
so CLARA votes across the whole track instead of trusting any single frame —
each OCR read is a confidence-weighted vote, the dominant number wins. Votes
survive track stitching: if ByteTrack split a player into several IDs that
CLARA later sews back together, her OCR evidence is folded into the surviving
track. Only numbers present in the roster count, so OCR misreads are discarded
and rival players (not in the roster) stay anonymous on purpose. Output per
track: `identity = {number, name, confidence, votes, weight}`.

**OCR engine — a two-stage cascade (`--id-engine`, default `cascade`):** two
complementary readers working *together*, not one or the other:

1. **PARSeq-small** ([`baudm/parseq`](https://github.com/baudm/parseq), PARSeq-S
   loaded via `torch.hub`) — a compact, fast scene-text-recognition model. It's
   the **fast reader**: it runs on *every* pose-cropped torso and, when it reads
   a roster number with high confidence, votes and moves on. This is the cheap
   path that handles the bulk of clean frames.
2. **GLM-OCR** ([`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR), a
   Z.ai multimodal VLM via `transformers`) — heavier but far more robust to low
   contrast and blur. It's the **adjudicator**: invoked *only* when PARSeq is
   unsure (blurry crop, low-contrast Kit Casa, half-turned back) — exactly the
   hard frames where a big VLM wins. Its read votes too.
3. When **both engines agree** on the same number, that number gets an
   **agreement bonus** — two independent models concurring is strong evidence.

Both feed the **same per-track ballot** and pass the **same roster filter**, so
the cascade just splits the cost: PARSeq does the easy work fast and reserves
the expensive VLM for the hard cases. It **degrades gracefully** — if PARSeq's
deps are missing the cascade runs GLM-only (the prior behaviour); if GLM is
missing it runs PARSeq-only. Use `--id-engine parseq` or `--id-engine glm` to
force a single engine.

Both are fully local (no API key). Needs `transformers>=5.1.0`, `torch`,
`torchvision`, `timm`, `pytorch-lightning` and `pillow`
(`pip install -r requirements.txt`). They use CUDA/MPS automatically if present;
on CPU it's slower, so raise `--id-stride` / `--stride`.

**Device dispatch (iGPU + CPU, mandatory):** both OCR engines (PARSeq-small and
GLM-OCR) are PyTorch models, so they follow CLARA's vendor-agnostic device split
(`device_utils`): the integrated GPU runs the nets, the CPU runs the rest. The
split is **not selectable and there is no CPU-only mode** — see the *GPU
integrada + CPU* section below. By hardware:

| Hardware | Accelerator | How |
|----------|-----------|-----|
| **AMD discrete RDNA4 (RX 9070 / 9060), Windows or Linux** | cuda (ROCm/HIP) | torch ROCm wheels |
| **AMD iGPU (Radeon 780M etc.), Windows** | dml | `torch-directml` (OCR); person-det on CPU |
| **AMD discrete (any), Linux** | cuda (ROCm/HIP) | torch ROCm |
| NVIDIA (discrete/Jetson) | cuda | torch CUDA |
| Apple Silicon | mps | torch MPS |
| **Intel iGPU** | xpu | intel-extension-for-pytorch |

Install the right runtime for your hardware (see `requirements.txt`). On an **AMD
RDNA4 discrete card (RX 9070)** the Windows ROCm PyTorch wheels expose `cuda`
(HIP), so the OCR nets run on the GPU. On an **AMD iGPU (780M)** ROCm isn't
available on Windows, so OCR runs on the iGPU via `torch-directml` and person
detection falls back to CPU (ultralytics doesn't take the DML device) — still a
real GPU+CPU split.

**CPU optimizations:** on CPU the cascade itself is the biggest win — PARSeq-small
is tiny and fast, so it clears most frames and the heavy VLM only fires on the
hard ones. GLM-OCR runs in float32 with a capped image resolution
(`--ocr-max-side`, default 448 — fewer vision tokens), all cores (`--threads`),
and `inference_mode`. INT8 quantization is **off by default**: quantizing the
vision encoder corrupts the read (it turned `21`→`IH` on clean crops) and
decoder-only INT8 gave no CPU speedup over float32 — enable the safe
decoder-only variant with `--quantize` if your CPU benefits. Tune for speed:
lower `--ocr-max-side` (e.g. 320), `--max-new-tokens` (e.g. 8), raise `--stride`
/ `--id-stride`, or force `--id-engine parseq` to skip the VLM entirely. (These
tune the CPU half of the split — there is no CPU-only mode to force.)

### Standalone: descubrir el roster (`jersey_id.py`)

`jersey_id.py` is also runnable on its own to **discover the numbers** in a
video or image(s) without a pre-known roster:

```bash
# Open-set: escupe TODOS los dorsales que detecta (1-99)
python src/jersey_id.py partido.mp4 --stride 6 --out roster_detectado.json

# Conjunto cerrado + nombres: filtra por tu roster y nombra a las jugadoras
python src/jersey_id.py partido.mp4 --roster roster.json

# También acepta una imagen o una carpeta de imágenes
python src/jersey_id.py fotos_equipo/
```

It detects people with YOLO (`--detector`, default `yolo26m.pt`), tracks them
across the video so reads accumulate per player, runs the **cascade OCR**
(PARSeq-small → GLM-OCR, pick with `--engine cascade|parseq|glm`) on each torso
crop, and prints a roster table (`#número  nombre  tracks  conf  peso`). Without
`--roster` names default to `#<número>`; with `--roster` they map to your
players. Use `--out` to also dump JSON (`{engine, roster, tracks}`).

## Ball detector comparison

| Detector | Setup | Recall (own gym) | Recall (new gym) | Training |
|---|---|---|---|---|
| `yolo` (base) | None | ~0% | ~0% | None |
| `yolo --ball-model custom.pt` | Label + train | 14-30% | 5-15% | 2-4 hours |
| **`vballnet`** | Download .onnx | **34%** | **68%** | **None** |

VballNet uses 9-frame temporal context — ignores static lamps/banners, catches blurred/occluded balls.

Get the pretrained model: https://github.com/asigatchov/fast-volleyball-tracking-inference (models/ folder)

### Tuning ball recall (it gates everything downstream)

Ball recall feeds `segment_rallies` *and* `touch_machine`, so raising it is the
single best lever. From cheapest to most involved:

- **`--vballnet-threshold`** (default 0.5): lower it (e.g. `0.35`) to trade
  precision for recall. The trajectory fit and `touch_machine` tolerate isolated
  false balls, so lowering usually wins. It's part of the cache key, so changing
  it recomputes.
- **`src/ball_threshold_sweep.py`**: runs VballNet once and sweeps the threshold
  by confidence (no re-inference). With a labeled `ball.csv`
  (`Frame,Visibility,X,Y`) it reports **real** recall/precision/F1 per threshold
  and marks the best F1.
- **Fine-tune VballNet** on your gym (same `seq9` architecture, just better
  weights) — see [docs/training_vballnet.md](docs/training_vballnet.md).

## Pose estimation (rtmlib)

When `--pose rtmlib`, CLARA extracts 17 COCO keypoints per detected player and computes:

- **Torso lean angle** — forward lean indicator (useful for spike approach analysis)
- **Stance width** — distance between ankles (defensive readiness)
- **Knee flexion** — depth of defensive stance

Output goes into `scouting_data.json` under each `tracks[].pose_stats`.

## Quality score

CLARA evaluates its own output across 5 dimensions:

| Component | Max | What it measures |
|---|---|---|
| Tracks identified | 30 | Tracks found vs. expected (12 full / 6 half) |
| Zone coverage | 25 | Zones with meaningful activity |
| Ball detection rate | 20 | % of frames with ball (50%+ = max) |
| Filter acceptance | 15 | Detections kept vs. rejected as foreground |
| Track stability | 10 | Average track duration |

**Interpretation:**
- **80-100:** scouting confiable, datos accionables
- **60-79:** scouting útil con caveats
- **40-59:** insight de zonas, no de jugadoras individuales
- **<40:** re-grabar o re-calibrar

## Touch & rally detection (post-processor)

`src/touch_machine.py` turns a `scouting_data.json` into per-touch and per-rally
data **without re-reading the video**. It finds ball contacts as spikes in the
ball's acceleration and attributes each to the nearest player:

```bash
pip install scipy
python src/touch_machine.py results/scouting_data.json   # -> *_enriched.json
```

It adds `touches[]` (frame, position, attributed `track_id`) and `rallies[]`
(grouped by ball silence). Runs on CLARA v0.8.1+ output as-is — it needs
`ball_track` + `track_samples`, both emitted by default. See
[docs/integrations.md](docs/integrations.md#touch_machine-touch--rally-detection).

## Touch gate — guarda espacial de la atribución (post-processor)

`src/touch_gate.py` fixes a perspective trap in the attribution above. `touch_machine`
asigna cada toque a la jugadora más cercana **en metros**, pero en el contacto el
balón está 2-3 m de altura y la homografía (plano del piso) lo proyecta lejos de
los pies — en scrambles eso cuelga toques fantasma (balón al otro lado de la
cancha). `touch_gate` verifica **en píxeles** que el balón tocó de verdad la
silueta de esa jugadora (keypoints + segmentos de extremidades, escalado por
torso), usando el `bbox`/`pose` que CLARA ya guarda en `raw_tracks.json`:

```bash
python src/clara.py video.mp4 --pose rtmlib              # exporta raw_tracks.json
python src/touch_machine.py results/scouting_data.json   # gatea solo si está el raw
#   -> *_enriched.json: cada toque con gate_verdict (real/suspect/reject/unknown),
#      gate_ratio y contact_confidence; los reject se DESATRIBUYEN (no se borran).
```

Corre **sola** dentro de `touch_machine` cuando `raw_tracks.json` está junto al
JSON (sin él, comportamiento idéntico al anterior); o como post-filtro standalone
para re-validar salidas viejas: `python src/touch_gate.py results/scouting_data_enriched.json`.
Confirma **proximidad, no causalidad** — el upgrade de fondo sigue siendo el
event-spotting. See [docs/touch_gate.md](docs/touch_gate.md).

## Jump index (post-processor)

`src/jump_index.py` ranks players by how high they spring **relative to their
own height**, straight from the pose keypoints CLARA already saves in
`raw_tracks.json` when run with `--pose rtmlib`:

```bash
pip install scipy
python src/jump_index.py results/raw_tracks.json --roster roster.json
```

It finds each takeoff as a dip in hip-center `y` (in image space, jumping makes
`y` decrease) and normalizes the rise by the player's standing height in pixels,
so the index is comparable across players and ~invariant to camera distance. It
reports a **relative index, not centimeters** — a single floor-calibrated camera
can't honestly recover cm once a player leaves the ground. `--out jump.json`
saves the ranking. See
[docs/integrations.md](docs/integrations.md#jump_index-relative-jump-height).

## Play gate — PLAY/NO-PLAY sin depender del balón (post-processor)

`src/play_gate.py` segments play from the **players**, not the ball:
`segment_rallies` cuts rallies on *ball-detection gaps*, so VballNet's 34-68%
recall partes los rallies de más. `play_gate` reads `track_samples` (player court
positions CLARA already emits) and gates play on **motion energy + court
occupancy** — signals that survive ball dropouts:

```bash
pip install scipy   # numpy ya viene; scipy lo comparte con los otros post-proc
python src/play_gate.py results/scouting_data.json   # -> *_enriched.json
```

It writes `play_segments[]` and, if the JSON has the ball-based `rallies`,
a cross-check (`gate_only_play_s` = play the ball recall lost). Training-free
version of the PLAY/NO-PLAY gate in `masouduut94/volleyball_analytics`; the
learned upgrade plugs into the same output contract. See
[docs/play_gate.md](docs/play_gate.md).

## Event labels — bootstrap para Precise Event Spotting (post-processor)

`src/event_labels.py` turns `touch_machine`'s `touches[]` into **training labels**
for a learned event spotter (E2E-Spot / T-DEED), so you can fine-tune a real
action-spotting model instead of labeling from scratch:

```bash
python src/touch_machine.py results/scouting_data.json          # -> *_enriched.json
python src/event_labels.py results/scouting_data_enriched.json --format both
#   -> *_e2espot.json  +  *_soccernet_labels.json
```

These are **weak labels** (serve = first touch of the rally, rest contact) to
correct in a labeler and train. The trained spotter then beats the heuristic and
is ball-recall-independent. Full plan in
[docs/event_spotting.md](docs/event_spotting.md).

## GPU/CPU AMD-first (reparto OBLIGATORIO, con excepción AMD CPU)

CLARA está **orientada a AMD** y **reparte la inferencia entre la GPU y la CPU**.
La GPU corre las redes; la CPU corre el resto del pipeline y los ops que la GPU
no soporte. **No hay modo solo-CPU en hardware no-AMD:** si pides correr solo en
CPU (`--no-gpu` / `--device cpu` / `CLARA_DEVICE=cpu`), CLARA **aborta** y te
obliga al reparto GPU+CPU; y si **ningún** motor alcanza una GPU (falta el
runtime), también aborta —con código 2 y el `pip install` exacto—.

**Excepción AMD (AMD-first):** una **CPU AMD** (Ryzen/EPYC) es un objetivo de
cómputo válido por sí sola. En una máquina AMD sin GPU utilizable CLARA **NO
aborta**: corre en la CPU AMD (acelerada con **ZenDNN/zentorch** si está
instalado) y solo-CPU está permitido. Si hay una GPU AMD sin runtime, te avisa
para que lo instales pero **no bloquea**.

| Hardware | Acelerador usado | Extra a instalar |
|---|---|---|
| **AMD discreta RDNA4 (RX 9070/9060)** | ROCm → torch `cuda` (HIP): YOLO/ViT/SAM en GPU | Win: `pip install --index-url https://rocm.nightlies.amd.com/v2/gfx1201/ --pre torch torchvision` · Linux: torch ROCm (pytorch.org) |
| **AMD iGPU (Radeon 780M / Vega)** | Win: DirectML (ONNX/OCR; YOLO/ViT en CPU) · Linux: ROCm + `HSA_OVERRIDE_GFX_VERSION` | `onnxruntime-directml` (Win) · torch ROCm + override (Linux) |
| **AMD CPU (Ryzen/EPYC)** | CPU vía ZenDNN/zentorch; objetivo válido **sin GPU** | `pip install zentorch` |
| NVIDIA (discreta) | CUDA | `onnxruntime-gpu` + torch CUDA |
| Intel iGPU (UHD/Iris) | OpenVINO `HETERO:GPU,CPU` + `xpu` | `onnxruntime-openvino` (+ `intel-extension-for-pytorch`) |
| Apple Silicon (M1/M2/M3) | PyTorch `mps` / CoreML | — (out-of-the-box) |

```bash
python src/clara.py video.mp4 --calibration cal.json                # reparto GPU+CPU (si hay GPU)
python src/clara.py video.mp4 --calibration cal.json --no-gpu       # CPU AMD: ✓ corre · no-AMD: ✖ ABORTA
python src/clara.py video.mp4 --calibration cal.json --device cpu   # idem: solo-CPU permitido en CPU AMD
```

En hardware con GPU el dispositivo **no se elige:** `--device` solo sirve para
pedir solo-CPU (permitido únicamente en **CPU AMD**); cualquier otro valor
(`auto`/`gpu`/`cuda`/…) produce el mismo reparto GPU+CPU.

**Diagnóstico (sin procesar video):**

```bash
python src/clara.py --device-check     # o:  python src/device_utils.py
```

imprime a qué dispositivo va cada motor y, si la iGPU está presente pero **sin
runtime**, el `pip install` exacto para tu hardware.

Las variantes de `onnxruntime` (`-openvino` / `-directml` / `-gpu`) son
**mutuamente excluyentes**: desinstala `onnxruntime` antes de instalar otra. Ver
las notas en `requirements.txt`.

**Compatibilidad AMD por recurso** (YOLO/ViT/SAM3/VballNet/RTMPose/OCR, con
estado verificado y caveats): [docs/amd_compatibility.md](docs/amd_compatibility.md).

## Project structure

```
clara/
├── src/
│   ├── clara.py              — main pipeline (v0.8.0)
│   ├── device_utils.py       — selección de dispositivo (GPU integrada + CPU)
│   ├── clara_report.py       — HTML report generator
│   ├── touch_machine.py      — touch & rally detection (post-processor)
│   ├── touch_gate.py         — spatial guard for touch attribution (post-processor)
│   ├── jump_index.py         — relative jump-height index (post-processor)
│   ├── ball_threshold_sweep.py — VballNet threshold sweep (recall/precision/F1)
│   ├── play_gate.py          — PLAY/NO-PLAY gate, ball-recall-independent (post-proc)
│   ├── event_labels.py       — event-spotting label bootstrap (post-processor)
│   ├── ball_vballnet.py      — VballNet adapter
│   ├── pose_rtmlib.py        — RTMPose wrapper + biomechanics
│   ├── jersey_id.py          — jersey number identification (GLM-OCR, ejecutable)
│   ├── setup_calibration.py  — interactive calibration
│   ├── extract_frames.py     — frame extraction for training
│   └── clara_vlm.py          — CLARA-VLM: semantic scouting via Gemini (independent branch)
├── roster.example.json       — roster template for --identify
├── calibration/              — example calibration JSONs
├── docs/
│   ├── architecture.md
│   ├── training.md           — custom YOLO training guide
│   ├── vballnet.md           — VballNet integration notes
│   ├── training_vballnet.md  — VballNet threshold + fine-tune guide
│   ├── play_gate.md          — PLAY/NO-PLAY gate design + learned upgrade
│   ├── touch_gate.md         — spatial guard for touch attribution (px contact check)
│   ├── event_spotting.md     — E2E-Spot / T-DEED roadmap + label bootstrap
│   └── clara_vlm.md          — CLARA-VLM (Gemini) setup & usage
└── clara_train_colab.ipynb   — Colab notebook for YOLO training
```

## Versioning

- **v0.1**: HTML prototype with TensorFlow.js
- **v0.2-0.3**: Python pipeline with YOLOv8 + ByteTrack + homography
- **v0.4**: HTML reports, zone-marked topdowns
- **v0.5**: Half-court mode, foreground filter, quality score
- **v0.5.1**: Bug fixes (score rebalancing, ball filter, efficiency)
- **v0.6**: VballNet integration, rtmlib pose estimation
- **v0.6.1-0.6.2**: Foreground filter fixes (horizon band, bottom edge)
- **v0.7.0**: Player identification by jersey number (`--identify`)
- **v0.8.0**: YOLO11m detector, honest quality metrics, coach-ready per-player scouting data, multi-gym validation

## License

Reserved — internal Las Chispas project. CLARA is the visual perception tentacle of the LUCIA analytics system.

> *"Until the last star falls."*
