# CLARA — Roadmap de mejoras (de revisar 7 repos de referencia)

Resultado de comparar CLARA con 7 repos (jun 2026) y mapear prácticas transferibles a
ángulos concretos. CLARA **no** es un LLM: lo valioso es la ingeniería, no el dominio.
Repos: rasbt/LLMs-from-scratch · labmlai/annotated_deep_learning_paper_implementations ·
roboflow/supervision · rohitg00/ai-engineering-from-scratch · wkentaro/labelme ·
CMU/openpose · eugeneyan/applied-ml.

## Cuellos reales (medidos esta sesión, no opinión)

1. **Recall del balón** ~34% gym propio / ~68% otro (`docs/integrations.md:33-34`). Gatea
   TODO aguas abajo (rallies, toques). Subirlo es el multiplicador.
2. **Precisión de toques ~24%** (GT etiquetado, ver `src/ball_tracker.py` cabecera). El
   heurístico de picos de aceleración (`touch_machine.detect_touches`) es el cuello; el fix
   es event-spotting temporal.

Casi todo lo high-value cae en estos dos. Lo demás es disciplina de eval y limpieza.

---

## ⭐ Ramas fuertes / buenas wins (empezar por aquí)

Las que vi más fuertes por (impacto × bajo esfuerzo × desbloquean lo que ya hacemos):

- ⭐ **W1 — ball.csv con GUI (labelme POINT).** Desbloquea el Paso 1 del balón **y** el
  fine-tune. labelme ya trae SAM3 (que CLARA usa). `S` · *labelme*.
- ⭐ **W2 — Arreglar el notebook de fine-tune.** `clara_train_colab.ipynb` entrena **YOLO/
  Roboflow**, no VballNet (verificado: 0 hits de vballnet/seq9), pero `training_vballnet.md:92`
  promete un notebook VballNet. Crear el real desde el checkpoint `_148` con **eval-cadence
  in-loop usando `ball_threshold_sweep` como métrica de selección**. Plantilla:
  `train_court_model.py` ya tiene el patrón (split/patience/best-checkpoint). `M` · *LLMfs*.
- ⭐ **W3 — `ball_threshold_sweep` → splits nombrados** (misma métrica en train/val/held-out)
  + opcional `sv.MeanAveragePrecision`/`ConfusionMatrix` en vez del cálculo casero. `S`.
- ⭐ **W4 — ONNX `SessionOptions` tuneadas** (graph-opt + hilos) a VballNet, el modelo que
  gatea todo. Velocidad gratis. `S` · *ai-eng/hardware*.
- ⭐ **W5 — Cabezal temporal de event-spotting para toques** (la apuesta grande que ataca el
  ~24%). Ver Tier 2-A. `M→L`.

---

## Tier 1 — Quick wins (S, high)

| # | Win | Repo | Archivos |
|---|-----|------|----------|
| W1 | ball.csv via labelme POINT → `Frame,Visibility,X,Y` | labelme | `ball_threshold_sweep.py:141` (load_truth_csv), `ball_smoke.py` |
| W3 | sweep con splits nombrados + sv metrics | supervision/ai-eng | `src/ball_threshold_sweep.py:88-129` |
| W4 | ONNX SessionOptions (graph-opt+threads) | ai-eng | `src/device_utils.py`, `src/ball_vballnet.py` |
| — | **Split anti-leakage**: `val = clip/sesión distinta, nunca frames del mismo rally`; sobre-muestrear los FN del preentrenado (reusa oversampling de `train_court_model.py:96-98`) | LLMfs | `docs/training_vballnet.md`, `src/train_court_model.py` |

## Tier 2 — Apuestas grandes (atacan los cuellos)

**A. Cabezal temporal de event-spotting para toques** `M→L` `high`.
Reemplaza `detect_touches` (`touch_machine.py:212-251`) por un **attention 1D** sobre la
secuencia que CLARA **ya emite** (trayectoria balón + features pose). Bootstrap de labels
desde **`src/event_labels.py` (ya existe)**; A/B contra el heurístico con **`touch_gt.py`
como arnés de GT** (ya construido). La attention anotada de **labml** de-riesga el build.
→ Fix directo del ~24%.

**B. Fine-tune de VballNet disciplinado** `M` `high` (= W2).
Notebook real desde `_148`, **partial-freeze / LoRA-conv** (anti-overfit con pocos clips),
eval-cadence con `ball_threshold_sweep`, warmup+cosine+grad-clip+early-stop.
→ Sube recall del balón = sube todo (y reduce interpolación del Kalman → menos artefactos
de toque, cerrando el lazo con el hilo del Kalman).

## Tier 3 — Vale la pena (med)

- **Confianza honesta (evidential/uncertainty, labml)** → reemplaza el `contact_confidence`
  ad-hoc y la `P` poco fiable del Kalman (deuda ya marcada). `src/ball_tracker.py`,
  `src/touch_gate.py`.
- **Keypoints de mano/cuerpo-completo vía rtmlib (NO OpenPose)** en `touch_gate` para el
  contacto balón-mano del remate/dedos. `src/touch_gate.py`, `src/pose_rtmlib.py`.
- ~~**INT8** de VballNet~~ — **MEDIDO Y DESCARTADO** (jun 2026): INT8 dinámico hace
  VballNet **8× MÁS LENTO** (187→1489 ms/inf) y degrada la posición (p90 157px, acuerdo
  ≤2px solo 68%). El overhead QDQ domina en un modelo conv-pequeño (9 convs) y DirectML
  no aprovecha INT8 ONNX. Harness reusable: `src/quantize_vballnet.py`.
- **Monitoreo train-serve skew + drift de recall** entre gyms (la brecha 34↔68 ES eso) +
  firma/lineage de cada corrida en el JSON. *applied-ml/ai-eng*. `src/clara.py`.
- **Cerrar supervision**: `src/detections_adapter.py` ya existe + `supervision>=0.29` ya en
  `requirements.txt:38`; cablear `sv.Detections`+`PolygonZone` en el loop, `sv` annotators/
  `VideoSink` para diagnostic. Limpieza, no urgente. `M`.

## 🚫 NO hacer (descartes honestos)

- **No** migrar ByteTrack a supervision (ya tuneado en YOLO) ni el **Kalman del balón** a
  sv-smoothing (afinado contra GT esta sesión).
- **No** adoptar OpenPose (pesado, CUDA/Caffe; RTMPose es lo correcto para AMD). El ángulo
  útil de OpenPose se cubre con rtmlib (manos).
- **No** reemplazar los labelers de loop-cerrado (`touch_gt`, `dorsal_annotator` Mode B,
  `kp_annotator`) con labelme — labelme **solo** para el ball.csv que falta.
- **No** migrar el eval de toques a supervision (toques = eventos temporales, no boxes).
- El grueso de *LLMs-from-scratch* y *ai-engineering-from-scratch* es dominio LLM → no aplica.

## Hallazgos verificados (anclas, no opinión)

- `clara_train_colab.ipynb` = YOLO/Roboflow (5×Roboflow, yolo26m, 0 vballnet) ≠ lo que
  promete `docs/training_vballnet.md:92`.
- `src/detections_adapter.py` existe (skeleton) + `supervision>=0.29` en requirements:38, sin usar.
- `src/event_labels.py` existe → groundwork de event-spotting para el cabezal de toques.
- `src/train_court_model.py` = loop disciplinado de casa (split/patience/best-ckpt) = plantilla.
- Ya existen labelers ricos: `touch_gt.py`, `dorsal_annotator.py` (Mode A/B), `kp_annotator.py`,
  `sam_court_calibration.py` → la capa de etiquetado NO es greenfield.

## Estado balón (Paso 0, jun 2026)

Smoke test @0.1 sobre `Test1_clip` (`ball_smoke.py`): cobertura 3688@0.5 → 7192@0.1; **0%
de huecos vacíos a 0.1** (descarta detección-ciega); candidatos de hueco caen en zona de
juego (cerca de red/jugadoras), **no en luces de techo** (descarta ruido puro). 31% on-traj
es subestimado (interp lineal vs parábola). **Veredicto: se inclina a UMBRAL/recuperable**;
fijar el corte con el Paso 1 (ball.csv etiquetado + `ball_threshold_sweep --ground-truth`).
Recomendación: probar `--vballnet-threshold 0.25-0.3` (W1+W3 lo confirman con datos).
