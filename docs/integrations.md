# CLARA v0.6 integrations

## VballNet (motion-based ball detector)

Source: https://github.com/asigatchov/fast-volleyball-tracking-inference

VballNet is a TrackNetV4-based model that detects the ball using 9 consecutive grayscale frames. Because it uses motion rather than appearance, it ignores static objects (ceiling lamps, banners) that confuse single-frame detectors.

### Setup

1. Download a pretrained ONNX model from the upstream repo:
   ```bash
   git clone https://github.com/asigatchov/fast-volleyball-tracking-inference
   cp fast-volleyball-tracking-inference/models/VballNetV1_seq9_grayscale_148_h288_w512.onnx .
   ```

2. Install ONNX runtime: `pip install onnxruntime`

3. Run CLARA with VballNet:
   ```bash
   python src/clara.py video.mp4 --calibration cal.json \
       --ball-detector vballnet \
       --vballnet-model VballNetV1_seq9_grayscale_148_h288_w512.onnx
   ```

   > El checkpoint `_148` es el más preciso (Acc@5px 87.25%; `_2048` 85.95%,
   > `_330` 82.35%) — misma arquitectura seq9 grayscale, solo cambia el epoch.

### Benchmark on Las Chispas footage

| Gym | Recall | Notes |
|---|---|---|
| Copa (where YOLO custom was trained) | 34.6% | Outperforms custom YOLO (14.4%) |
| New gym AZUL (unseen) | 68.7% | Custom YOLO would need new labels |

### Architecture

- Input: tensor `(1, 9, 288, 512)` — 9 grayscale frames stacked
- Output: heatmaps per frame, peak = ball position
- Inference: ~30 FPS on CPU
- Model size: small (~200KB ONNX)

The `src/ball_vballnet.py` adapter handles the sequence buffering and heatmap-to-coordinates conversion. It returns CLARA-compatible ball detection dicts.

### Caching

The VballNet pass (stride-1 inference over the whole video) is the slowest part
of the pipeline. CLARA caches its **raw** output (pixel coordinates) to disk next
to the video as `<video>.vballnet_cache.json`. Re-runs with the same
video/model/stride load the cache and skip the pass entirely — handy while
iterating on calibration or thresholds.

The cache is **calibration-independent**: court projection and the polygon filter
are redone on load, so recalibrating does not invalidate it. The key tracks the
video (name/size/mtime), model name, threshold, and stride; change any of those
and it recomputes. Writes are atomic, and an unreadable/stale cache falls back to
recomputing without failing.

```bash
# Disable caching (always recompute):
python src/clara.py video.mp4 --calibration cal.json \
    --ball-detector vballnet --vballnet-model VballNetV1.onnx \
    --no-vballnet-cache
```

---

## rtmlib (RTMPose keypoints)

Source: https://github.com/Tau-J/rtmlib

rtmlib is a lightweight wrapper around RTMPose models. No mmcv/mmpose/mmdet dependencies. Apache 2.0.

### Por qué rtmlib y no OpenPose

OpenPose (CMU) es el clásico, pero es un mal encaje para CLARA y por eso **no** se integra:

| Eje | OpenPose (CMU) | rtmlib (RTMPose) |
|---|---|---|
| Enfoque | bottom-up (PAF): re-detecta todo el frame | top-down: recibe el bbox de cada jugadora ya trackeada |
| Dependencias | Caffe + CUDA/cuDNN + build C++ | `pip install rtmlib onnxruntime` |
| CUDA | obligatorio de facto (en CPU se desploma) | **no requiere CUDA**; corre por ORT/DirectML |
| iGPU AMD (la caja real) | sin soporte → CPU C++ ≈ inviable a video | acelera en la 780M vía DirectML (`device_utils`) |
| Licencia | **no comercial** (CMU) | **Apache 2.0** |
| Manos/cara/pies | sí (133-135 kp) — su único diferenciador | sí, vía el modelo **wholebody** (ver abajo) |

Lo único que OpenPose hacía mejor (manos/cara/pies) se **canibaliza** sin reintroducir CUDA ni la licencia no-comercial: el modelo **RTMW wholebody (133 kp)** corre en el mismo runtime ONNX/DirectML.

### Setup

```bash
pip install rtmlib
```

First run downloads the model (~50MB) to `~/.cache/rtmlib/`.

### Usage

```bash
python src/clara.py video.mp4 --calibration cal.json --pose rtmlib
```

### Output

For each track that has valid pose detections, CLARA records in `scouting_data.json`:

```json
{
  "id": 5,
  "samples": 234,
  "pose_stats": {
    "samples_with_pose": 187,
    "torso_lean_deg_avg": 12.4,
    "torso_lean_deg_max": 38.7,
    "stance_width_px_avg": 45.2,
    "knee_flexion_deg_avg": 142.1
  }
}
```

### Biomechanical metrics

The wrapper `src/pose_rtmlib.py` computes 3 base metrics:

- **`torso_lean_deg`**: angle of torso from vertical. 0 = upright. Positive = leaning forward (typical of approach to spike). Useful for analyzing spike approach mechanics.
- **`stance_width_px`**: ankle-to-ankle distance in pixels. Wider = more defensive stance.
- **`knee_flexion_deg`**: hip-knee-ankle angle. 180 = straight leg. <150 = good defensive squat.

These are derived from the 17 COCO keypoints. Easy to extend in `pose_rtmlib.py`:

```python
def my_metric(keypoints, scores, min_score=0.5):
    # keypoints[5] = left shoulder, [9] = left wrist, etc.
    if scores[9] < min_score: return None
    # ... compute and return
```

### Wholebody (133 keypoints) — manos/cara/pies

`PoseEstimator(keypoint_set="wholebody")` carga el modelo RTMW de 133 keypoints
en vez de los 17 COCO. **Los índices 0-16 son idénticos a COCO**, así que todas
las métricas de cuerpo (torso/stance/rodilla/salto) y `touch_gate` siguen igual
sin tocarse; encima quedan disponibles:

| Rango | Región | Helper |
|---|---|---|
| 0-16 | cuerpo (COCO) | `torso_lean_angle`, `stance_width`, `knee_flexion` |
| 17-22 | pies | — |
| 23-90 | cara (68) | — (se estima, no se dibuja) |
| 91-111 | mano izquierda (21) | `hand_center(..., "left")` |
| 112-132 | mano derecha (21) | `hand_center(..., "right")`, `hands_overhead(...)` |

- **`hand_center(keypoints, scores, side)`** — centro robusto de la mano (promedio
  de sus 21 puntos), la posición **real** de la mano (no solo la muñeca COCO).
  Útil para contacto del balón y forma de colocación.
- **`hands_overhead(keypoints, scores)`** — manos sobre la cabeza + su separación
  en px (≈ ancho de bloqueo / ventana de colocación).

```bash
# Prueba el modelo wholebody sobre una imagen
python src/pose_rtmlib.py jugadora.jpg --wholebody --out pose_wb.jpg
```

> Coste: el modelo wholebody es un poco más pesado que body (más keypoints a
> decodificar). Úsalo solo cuando analices contacto/manos; para métricas de
> cuerpo y salto, `body` (default) basta y es más barato.

### Performance cost

Pose adds ~3-5x to processing time (one inference per player per sampled frame). For long videos, expect tradeoffs:
- 30s clip @ stride 5 + 6 players: +10-15s
- 5min match @ stride 5 + 12 players: +3-5 min

For exploration runs, leave `--pose none`. Enable only when analyzing specific plays.

---

## jersey_id (player identification — cascade OCR)

Source: [`baudm/parseq`](https://github.com/baudm/parseq) (PARSeq) + [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR)

`src/jersey_id.py` turns anonymous ByteTrack IDs into named players by reading
the jersey number and matching it to a roster. It runs inside CLARA
(`--identify`) and standalone (`python src/jersey_id.py …`). It **reuses what
CLARA already builds**: ByteTrack track IDs (votes accumulate per track),
RTMPose keypoints (`--pose rtmlib` crops the number region precisely), and the
roster closed-set filter.

### The cascade: PARSeq-small + GLM-OCR working together

Two complementary OCR engines, not one:

| Stage | Engine | Role | When it runs |
|---|---|---|---|
| 1 | **PARSeq-small** (PARSeq-S via `torch.hub`) | fast scene-text reader | every pose-cropped torso |
| 2 | **GLM-OCR** (Z.ai VLM via `transformers`) | heavy adjudicator, robust to low contrast/blur | only when PARSeq is unsure |

Flow per observation (`JerseyIdentifier.observe`):

1. PARSeq reads the crop. If it returns a **roster number above
   `fast_accept_conf`**, it casts a confidence-weighted vote and stops — the
   cheap path that covers most clean frames (GLM is never invoked).
2. If PARSeq is unsure (blur, low contrast, no valid number), the read
   **escalates to GLM-OCR**, which casts its own vote. GLM escalations are
   capped per track (`max_strong_per_track`) to bound the expensive VLM.
3. If both engines **agree** on the same number, it gets an **agreement bonus**
   (`agreement_bonus`) — independent concurrence is strong evidence.
4. If GLM can't help, a weak-but-valid PARSeq read is still salvaged at half
   weight; per-track voting buries it if it was wrong.

Both engines feed the **same per-track ballot** (weighted by each engine's
confidence, normalized to [0,1]) and pass the **same roster filter**.
`resolve()` then names a track only if the dominant number clears
`vote_threshold` and `min_dominance`.

### Graceful degradation

The cascade loads each engine lazily and independently. If PARSeq's deps
(`timm`, `pytorch-lightning`) are missing, the cascade runs **GLM-only** (the
prior behaviour — zero regression). If GLM is missing, it runs **PARSeq-only**.
`--id-engine {cascade,parseq,glm}` forces a specific configuration.

### Track stitching

Votes survive `stitch_tracks`: when ByteTrack fragments a player into several
IDs that CLARA later sews together, `stitch_tracks` now exposes the merge map
(`aliases`), and `resolve(aliases=…)` folds each merged track's votes into its
survivor — so a stitched player keeps all her OCR evidence.

### Setup

```bash
pip install -r requirements.txt        # transformers, torchvision, timm, pytorch-lightning, pillow
```

First run downloads PARSeq (`~/.cache/torch/hub/`) and GLM-OCR
(`~/.cache/huggingface/`). Both honour CLARA's device split (`device_utils`):
the GPU runs the nets, the CPU runs the rest.

### Usage

```bash
# Inside CLARA — names tracks in scouting_data.json (identity per track)
python src/clara.py video.mp4 --calibration cal.json \
    --identify --roster roster.json --pose rtmlib --out results/

# Force a single engine, or space out the (expensive) OCR on CPU
python src/clara.py video.mp4 --calibration cal.json \
    --identify --roster roster.json --id-engine glm --id-stride 3

# Standalone — discover the roster (open-set) or match a known one
python src/jersey_id.py partido.mp4 --engine cascade --out roster.json
```

### Tuning knobs (`JerseyIdentifier.__init__`)

- `fast_accept_conf` (0.75) — PARSeq confidence above which GLM is skipped.
- `max_strong_per_track` (12) — cap on GLM escalations per track (cost guard).
- `agreement_bonus` (0.5) — extra weight when PARSeq and GLM agree.
- `fast_weight` / `strong_weight` (1.0) — relative engine vote weights.
- `vote_threshold` (1.5) / `min_dominance` (0.5) — naming thresholds.
- `ocr_max_side` (448) — caps crop resolution sent to the OCR (CPU speed).

---

## touch_machine (touch & rally detection)

`src/touch_machine.py` is a **standalone post-processor**: it reads a
`scouting_data.json` produced by CLARA and writes an enriched copy with
per-touch and per-rally data. It never re-reads the video, so you can re-tune
thresholds and re-run it in seconds.

### What it produces

- **`touches[]`** — each frame where the ball trajectory breaks (a contact),
  with image/court position, the acceleration magnitude that triggered it, and
  the attributed player (`track_id`, `player_distance_m`).
- **`rallies[]`** — touches grouped into continuous play by ball silence
  (default gap 3.5 s), with per-player touch counts.

### How it works

1. Aligns `ball_track` into a per-frame array, interpolating short gaps.
2. Computes the **magnitude of the ball's acceleration** (px/frame²) — it
   spikes wherever the ball abruptly changes direction (a contact).
3. Picks peaks (`scipy.signal.find_peaks`): above an acceleration percentile,
   spaced apart, and prominent over the local baseline.
4. Attributes each touch to the **nearest player** in court coordinates,
   interpolating every track's position to the touch frame.
5. Groups touches into rallies by temporal gap.

### Prerequisites (auto-satisfied by CLARA v0.8.1+)

`scouting_data.json` must contain two fields, both emitted by `clara.py`
automatically:

| Field | Provides |
|---|---|
| `ball_track` | real ball detections in pixels (`img_x/img_y`) + `court_x/court_y` |
| `track_samples` | per-frame court positions of each player track |

`track_samples` is a **dedicated** field — it does **not** replace the
coach-facing `tracks` summary (which keeps `samples` as a count plus
reliability, zones, speed, etc.). The post-processor reads `track_samples`;
the HTML report keeps using `tracks`.

> Older JSONs (pre-0.8.1) lack `track_samples` — just re-run CLARA. For
> backward compatibility, `touch_machine` also accepts a `tracks` field that
> already contains the raw sample lists.

### Install & run

```bash
pip install scipy        # only required extra (matplotlib optional, for --plot)

python src/touch_machine.py results/scouting_data.json
# -> results/scouting_data_enriched.json

python src/touch_machine.py results/scouting_data.json --out enriched.json --plot
# --plot writes a PNG: ball-y track + acceleration with detected touches marked
```

### Tuning knobs

All near the top of `touch_machine.py`:

- `ACCEL_PCT_THRESHOLD` (92) — acceleration percentile to qualify as a peak.
- `MIN_TOUCH_SPACING_FRAMES` (12) — minimum frames between touches (~0.2 s @ 60 fps).
- `MIN_PEAK_PROMINENCE` (3.0) — how much a peak must stand out from baseline.
- `MAX_ATTRIBUTION_DIST_M` (1.5) — beyond this, a touch is left unattributed.
- `RALLY_GAP_SECONDS` (3.5) — ball-silence gap that ends a rally.

> Note: CLARA already emits its own ball-heuristic `rallies`/`play_summary`
> (segmented from ball motion). `touch_machine`'s `rallies[]` are a separate,
> touch-based view of play — keep the two distinct when reading the JSON.

---

## touch_gate (spatial guard for attribution)

`src/touch_gate.py` is a **spatial guard** over `touch_machine`'s attribution. The
attribution picks the nearest player **in meters**, with a deliberately loose
`MAX_ATTRIBUTION_DIST_M` (the ball is 2-3 m up at contact and the floor-plane
homography projects it well past the player's feet). In scrambles that loose radius
mis-attributes ghost touches. `touch_gate` re-checks each attribution **in pixels**:
is the ball actually on that player's body silhouette?

### What it produces

Per touch (in `touches[]`):

- **`gate_verdict`** — `real` / `suspect` / `reject` / `unknown`.
- **`gate_ratio`** — ball→silhouette distance ÷ apparent body height (in "statures").
- **`contact_confidence`** — `1.0` at contact, decaying to `0.0` across the suspect band.
- **`gate_rejected_track_id`** — on a `reject`, the now-removed `track_id` (the touch
  is **un-attributed**, not deleted: `track_id → None`).

Plus `touch_gate_version` + `touch_gate_summary` on the JSON root.

### How it works

1. Ball→body distance **in pixels** = min over the player's COCO-17 keypoints **and**
   limb segments (arms *and* legs, so a low dig/pancake near the feet counts).
   No usable pose → falls back to the bbox edge.
2. Normalizes by **apparent body size** (torso ×2.2 ≈ standing height, floored at
   bbox height) — robust to a crouched dig where the bbox shrinks but the torso holds.
3. Per-keypoint confidence (`sc`) drops hallucinated keypoints, so a mis-estimated
   wrist on top of a far ball can't fake a `real`.
4. `ratio <= 0.50` → `real`; `< 1.00` → `suspect` (kept, marked); `>= 1.00` → `reject`
   (un-attributed).

### Prerequisites

| Field | Provides | From |
|---|---|---|
| `touches[].img_x/img_y` | ball pixel position at the touch | `touch_machine` |
| `raw_tracks.json` (`bbox` + `pose`) | per-frame player pixels | `clara.py --pose rtmlib` |

`raw_tracks.json` is written **pre-stitch**, but a stitched survivor keeps its
original id (`stitch_tracks` merges B into A and keeps A), so a post-stitch
`touch.track_id` still keys into it. The nearest-frame lookup is bounded by
`MATCH_WINDOW_S` (0.30 s); outside it the touch is `unknown` (kept, never dropped).

### Run

```bash
# Inline — runs automatically inside touch_machine when raw_tracks.json is present:
python src/touch_machine.py results/scouting_data.json     # --no-gate to disable

# Standalone post-filter — re-validate / audit older outputs (like play_gate):
python src/touch_gate.py results/scouting_data_enriched.json
python src/touch_gate.py results/clip30s_scout             # or point at the folder
```

### Tuning knobs

Near the top of `touch_gate.py`: `ACCEPT_RATIO` (0.50), `REJECT_RATIO` (1.00),
`KP_CONF_MIN` (0.30), `MATCH_WINDOW_S` (0.30 s).

> Honest limit: this confirms **proximity, not causality** — it kills the
> spatially impossible (over half of real-game attributions) but doesn't prove
> contact. That's the temporal event-spotter's job (see `event_spotting.md`); this
> guard also pre-filters candidates for it.

---

## jump_index (relative jump height)

`src/jump_index.py` is a **standalone post-processor**, like `touch_machine`: it
reads the `raw_tracks.json` CLARA dumps and ranks players by vertical spring. It
never re-reads the video, so you can re-tune thresholds and re-run it in seconds.

### What it measures (and what it does not)

- **Yes** — a **relative** jump index: what fraction of her own pixel height a
  player's body rises on each takeoff. Good for **comparing** players/prospects
  and tracking whether a player's spring improves match to match.
- **No** — height in centimeters. With a single camera calibrated to the floor,
  a jumping player leaves that plane and perspective distorts her; honest cm
  needs more geometry. The relative index sidesteps this by normalizing by the
  player's own on-screen size (which scales with distance just like the jump).

### How it works

1. **Signal** — hip-center `y` (keypoints 11/12, the most reliable). In image
   space `y` grows downward, so a jump makes `y` **drop**.
2. **Scale** — the track's median bbox height (≈ standing height in px). It
   scales with distance just like the jump, so the ratio is ~distance-invariant.
   Falls back to `~5 ×` torso length when a frame has no bbox.
3. **Local baseline** — the lowest body position in a window around each peak
   (feet planted), computed **locally** so walking toward/away from the camera
   (which also moves `y`) isn't mistaken for a jump.
4. **Peaks** — `scipy.signal.find_peaks` on the inverted signal; each peak is a
   takeoff, kept only if it rises past a fraction of standing height.

### Prerequisites (auto-satisfied by CLARA with `--pose rtmlib`)

`raw_tracks.json` is a dict `{track_id: [samples]}`; each sample carries the
fields `jump_index` reads:

| Field | Provides |
|---|---|
| `frame` | the sampled frame number |
| `bbox` | `[x1, y1, x2, y2]` — `y2 - y1` is the standing-height scale |
| `pose` | `{"kp": [[x, y], …], "sc": […], "avg": …}` — 17 COCO keypoints |

`clara.py` writes `raw_tracks.json` to the `--out` dir on every run; the `pose`
block is only present when CLARA ran with `--pose rtmlib`. Run with a low
`--stride` so takeoffs aren't sampled away.

### Install & run

```bash
pip install scipy        # only required extra (numpy comes with CLARA)

python src/jump_index.py results/raw_tracks.json
# prints a ranked table: dorsal · nombre · salto máx · top3 · #saltos · muestras

python src/jump_index.py results/raw_tracks.json --roster roster.json --out jump.json
# --roster names known jerseys (opponents stay anonymous); --out saves the JSON
```

Each player entry holds `max_index`, `topN_mean_index` (average of the best
jumps), `n_jumps`, `scale_px`, `pose_samples`, and a `jumps[]` list of the top
takeoffs (`frame`, `rise_px`, `index`). Players with too few reliable pose
frames are dropped; players who never leave the ground stay with `n_jumps: 0`.

### Tuning knobs

All near the top of `jump_index.py`:

- `MIN_KP_CONF` (0.30) — minimum per-keypoint confidence to trust a hip/shoulder.
- `MIN_POSE_SAMPLES` (20) — pose frames a track needs before it's evaluated.
- `JUMP_MIN_PROMINENCE_FRAC` (0.08) — a peak counts if it rises ≥ 8% of height.
- `JUMP_MIN_SPACING_FRAMES` (10) — minimum frames between takeoffs.
- `BASELINE_WIN` (20) — window for the local "feet planted" floor estimate.
- `TOPN` (3) — how many best jumps to average into `topN_mean_index`.

---

## ball_threshold_sweep (VballNet recall tuning)

`src/ball_threshold_sweep.py` runs VballNet **once** at the lowest threshold and
sweeps it by confidence (no re-inference), so you can pick `--vballnet-threshold`
with data. With a labeled `ball.csv` (`Frame,Visibility,X,Y`) it reports real
recall/precision/F1 per threshold and marks the best F1. Ball recall gates
`segment_rallies` and `touch_machine`, so this is the cheapest high-leverage
knob. Full guide (and the fine-tune path): [training_vballnet.md](training_vballnet.md).

```bash
python src/ball_threshold_sweep.py video.mp4 --model VballNet.onnx \
    --ground-truth ball.csv --plot
```

---

## play_gate (PLAY/NO-PLAY, ball-recall-independent)

`src/play_gate.py` is a **standalone post-processor** that segments play from
`track_samples` (player court positions), not the ball — so it survives VballNet
dropouts that fragment `segment_rallies`. It gates on player motion energy +
court occupancy (adaptive threshold), bridges short gaps, and cross-checks the
ball-based `rallies` already in the JSON (`gate_only_play_s` = play the ball
recall lost). Training-free version of `masouduut94/volleyball_analytics`'s game
-state gate; the learned upgrade plugs into the same `play_segments[]` contract.
Full design + openvolley interop note: [play_gate.md](play_gate.md).

```bash
python src/play_gate.py results/scouting_data.json   # -> *_enriched.json (play_segments[])
```

---

## event_labels (event-spotting label bootstrap)

`src/event_labels.py` converts `touch_machine`'s `touches[]` into training labels
for a learned spotter — E2E-Spot (`*_e2espot.json`) and SoccerNet/T-DEED
(`*_soccernet_labels.json`). Weak labels (serve = first touch of the rally, rest
contact) to correct in a labeler and train; the trained spotter then beats the
heuristic and is ball-recall-independent. Full roadmap: [event_spotting.md](event_spotting.md).

```bash
python src/touch_machine.py results/scouting_data.json          # -> *_enriched.json
python src/event_labels.py results/scouting_data_enriched.json --format both
```
