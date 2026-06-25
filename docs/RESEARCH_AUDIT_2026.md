# CLARA — Reporte de investigación: literatura (CV/DL/LLM) ↔ código actual

> Fecha: 2026-06-25. Auditoría de los 9 grupos de subsistemas de CLARA contra el estado del arte, con 100+ fuentes citadas (ver **Referencias**). El **roadmap ejecutable priorizado** (Waves 1–3) vive en el archivo de plan aprobado; este documento es el reporte de investigación + candidatos rechazados + crítica de completitud + referencias.

## Cómo se produjo
- **Mapa de código:** 3 agentes extrajeron la implementación exacta (arquitecturas, umbrales hardcodeados, límites admitidos, `file:line`).
- **Literatura:** 14 búsquedas web (~100 documentos) + workflow multi-agente con WebFetch a fuentes primarias.
- **Workflow de auditoría:** 72 agentes → 9 investigadores → 60 candidatos → verificación adversarial 1-por-candidato vs restricciones reales de CLARA → 49 sobrevivientes, 11 rechazados → síntesis.
- **Verificación manual:** se corrigió una falsa alarma de la crítica (`ball_label.py`/`touch_gt.py` SÍ existen, en la raíz del repo, no en `src/`).

**Restricciones que condicionan toda propuesta:** AMD iGPU + CPU (sin CUDA; ONNX por DirectML, PyTorch en CPU = horas); footage 720p de tribuna oblicua con jugadoras ~38px; dev solo sin equipo de etiquetado; cuello medido = `detect_touches` (~24%); el recall del balón gatea todo aguas abajo. Las 4 ideas ya rechazadas por CLARA (desacople Kalman, subir Q, OCR en 720p, detector de red RF-DETR) no se re-proponen.

---

## Reporte por subsistema

### Balón (detección, tracking, 3D)
- **CLARA hoy:** VballNet (TrackNetV4, 9-frame grayscale) ONNX, heatmap por `argmax` global (thr 0.5), 1 det/frame → `cv2.KalmanFilter` CV; 3D monocular drag+Magnus con prior de altura, gateado por observabilidad.
- **SOTA:** WASB-SBDT (tracker online que elige el pico consistente con la predicción, trae pesos volleyball — broadcast/GPU, HRNet); sub-píxel soft-argmax/DARK (alta-res); TOTNet (aug de oclusión + pérdida por visibilidad) y TrackNetV5 (motion-diff) — tenis/bádminton broadcast GPU.
- **Veredicto:** **ADAPT** selección gateada de pico (palanca #1; de-risk offline top-K→Kalman); **ADOPT** sub-píxel (juzgar por dpx/rmse, no F1@12); **ADAPT** WASB con gate de throughput primero (HRNet + 3 frames RGB es incompatible con el adapter single-input); **ADAPT** fine-tune in-domain (SIN el loop de pseudo-labels Kalman: refuerza positivos fáciles e ignora los FN ocluidos reales); **ADAPT** pérdida por visibilidad TOTNet (la dirección transfiere, no el 37→7 RMSE); **REJECT** TrackNetV5 standalone; **REJECT** reparam 3D monocular (módulo no está en el path vivo).

### Toques / contacto y event spotting
- **CLARA hoy:** `find_peaks` sobre |aceleración| de la traza Kalman (pct 92, prominencia fija 3) + atribución a jugadora más cercana; `touch_gate` revalida en píxeles. `temporal_touch_head.py` TCN acausal SIN entrenar. **Cuello #1 ≈24%** (y ese número es model-labeled, `ball_tracker.py:42`).
- **SOTA:** TCN solo-trayectoria (arXiv:2302.09657, tenis de mesa monocular, 87%) — casi el diseño de CLARA, transferible; T-DEED/E2E-Spot establecen el PRINCIPIO (cabeza aprendida > peak-picking) pero son video-RGB GPU; teachers pose+balón grafo (UMEG-Net) broadcast/GPU.
- **Veredicto:** **ADOPT** GT honesto + scoring clip-held-out (el "24%" no es confiable hoy; `run_ab` usa split con fuga); **ADAPT** entrenar la TCN existente (consume la misma traza Kalman → esquiva el fallo de desacople 81→56); **ADAPT** features pose+deformación (tras check de discriminabilidad AUC); **ADAPT** eventos por geometría (gateado por plausibilidad-piso); **ADAPT** umbrales adaptativos (enviar solo el percentil deslizante si mueve el 24%); **REJECT** distilación de teacher-grafo (prematuro; el teacher falla a 38px).

### Calibración y homografía
- **CLARA hoy:** Producción = click manual de 4 esquinas en MIRA. Auto = SAM3 → morfología → `approxPolyDP` → `findHomography`; tiers geométricos MAGSAC + Canny/Hough; QC line-alignment por hits de Canny. Commit reciente añadió diagnóstico de cobertura (`cal_diagnose.py`).
- **SOTA:** No Bells Just Whistles (homografía + líneas), TVCalib (alineación diferenciable), KaliCalib (keypoints densos) — broadcast soccer/básquet GPU, sobre líneas limpias (justo lo que rompe en tribuna 720p multiuso, como hundió el detector RF-DETR).
- **Veredicto:** **ADAPT** correspondencias por intersección de líneas (algoritmo ya existe — cablear a MIRA; el fallo manual medido es falsa confianza por extrapolación); **ADAPT** QC chamfer (SOLO dentro de ROI); **ADAPT** refinamiento LM (nunca sobre esquinas manuales; aceptar solo si QC independiente mejora); **ADAPT** modelo YOLO-pose de keypoints (ya construido — entrenar el script existente; bonus); **ADAPT** half/full explícito (arreglar `auto_calibrate_headless.py:67`); **ADAPT** mediana de esquinas SAM (variante estricta-dominante, sin subir `n_sample_frames`).

### Detección de jugadoras y MOT
- **CLARA hoy:** YOLO26m + ByteTrack (solo motion+IoU); filtro foreground por tamaño/borde; drop por proyección; `stitch_tracks` post-hoc por embeddings SigLIP/DINOv2. **No es cuello medido.**
- **SOTA:** Deep-EIoU + Global Tracklet Association; BoT-SORT (apariencia+CMC, IDF1 en MOT17/20 broadcast GPU); SportMamba. Todos en crops broadcast, no 38px tribuna mismo-uniforme.
- **Veredicto:** **ADAPT** splitter de tracklets en `stitch_tracks` (merge-only no deshace ID-merges; señal = geometría); **ADAPT** calibrar `new_track_thresh`/`track_high_thresh` JUNTO con el re-filtro `person_conf=0.40`; **ADAPT** prior por-lado + reasociación por distancia (soft, nunca cap duro de 12); **ADAPT** BoT-SORT A/B con GMC off (medir wall-clock CPU); **REJECT** OSNet x0.25 (no-cuello); **REJECT** SAHI tiling (esfuerzo subestimado, no-cuello); **REJECT** filtro projection-first (ya es el diseño enviado).

### Clasificación de equipos y embeddings
- **CLARA hoy:** SigLIP → UMAP+KMeans (o 2-means esférico), voto/track, gate `team_sep≥0.15` else court-half geométrico. Secundario.
- **SOTA:** color-KMeans ~86% en soccer broadcast; ReID contrastivo/auto-supervisado (hockey, PRTreID) y voto cross-frame — broadcast+GPU. Nada en 720p tribuna 38px kits mismo-color.
- **Veredicto:** **ADAPT** sub-crop torso (reusar `torso_crop`, A/B obligatorio); **ADAPT** fusión geométrica suave / bajar el 0.15 (el nombrado por court-half se rompe con cambio de lado entre sets); **ADAPT** A/B DINOv2 vs SigLIP (mean-pool vs mean-pool); **ADAPT** histograma HSV fast-path (parcialmente redundante con `side`); **REJECT** cabeza contrastiva por-clip (aprende de los mismos embeddings débiles); **REJECT** pase espacio-temporal (duplica `stitch_tracks`+`side`).

### Dorsales / OCR
- **CLARA hoy:** cascade PARSeq→GLM-OCR; crop torso por pose; voto/track; filtro roster. `models/jersey_temporal` (EfficientNet+BiLSTM) huérfano. **FALLO conocido: 0/44 en 720p tribuna (<40px); solo 1080p/cercano.**
- **SOTA:** pipeline Koshkina (87.45% SoccerNet vía legibilidad + crop pose + voto + STR — crops broadcast limpios); super-res de texto (GPU). Confirman: se necesitan datos in-domain; los números broadcast no transfieren.
- **Veredicto:** **ADOPT** GT pequeño de dorsales (hace medible todo); **ADAPT** gate de legibilidad (solo la mitad gratis: orientación pose + varianza de Laplaciano); **ADAPT** checkpoint vocab-dígitos Koshkina (zero-shot, scope 1080p); **ADAPT** gate anti-alucinación GLM (solo la mitad standalone); **REJECT** agregación por-dígito (la config GANADORA del paper fue el voto que CLARA ya hace); **REJECT** PARSeq ONNX/DirectML (ya corre en CPU); **REJECT** revivir BiLSTM huérfano; **REJECT** super-res a <40px.

### Pose y biomecánica
- **CLARA hoy:** RTMPose (192×256, 17 COCO kp, min_score 0.5); consumidores `jump_index`, `touch_gate` body-scale, ángulos. Aguas abajo del cuello.
- **SOTA:** RTMO/YOLO-pose one-stage; suavizado OneEuro/Savitzky-Golay (multi-cámara ≥60Hz lab); 26-kpt Halpe BodyWithFeet, STAR-Pose — lab/GPU.
- **Veredicto:** **ADAPT** OneEuro acotado a `jump_index` (NO toca `detect_touches`; cuidado: puede romar el ROM y PERDER saltos — A/B); **ADAPT** normalizar + guarda de ángulos (flag "2D/dependiente-de-vista"); **ADAPT** A/B YOLO26-pose (AP 71.6 < RTMPose-m 75.3 — probable regresión); **ADAPT** super-res gateada (solo Lanczos; RTMPose ya reescala ~5× — probable no-op); **REJECT** 26-kpt BodyWithFeet (pies son los kp de menor confianza a 38px).

### VLM scouting y razonamiento/destilación LLM
- **CLARA hoy:** Gemini (`response_mime_type` sin schema, retry solo en 503) + Ollama (`format=json` sin schema, `SystemExit` ante parse malo, sin consenso). `confianza` verbalizada. Valor = robustez/honestidad.
- **SOTA:** Pydantic `response_schema` (Gemini) y gramáticas GBNF (Ollama LOCAL — Cloud no soporta structured outputs); validate-and-retry-con-feedback (Instructor); agregación multi-pass/ensemble. El benchmark SoB: schema-validez ⊥ value-accuracy. Cambios de config/texto → restricciones AMD casi no aplican.
- **Veredicto:** **ADOPT** post-procesador `confianza` determinista (todas las señales existen); **ADAPT** schema Ollama local + validate/retry (hoy un parse flaky mata la corrida TRAS la subida); **ADAPT** `response_schema` Gemini (conservar fallback `_raw`); **ADAPT** down-rank dorsales no corroborados; **ADAPT** score de acuerdo en destilación (contar en Python); **ADAPT** extender `clara_drift` a salud del razonamiento; **ADAPT** unificación tipo-Instructor (hand-roll, sin la dependencia).

### Entrenamiento, fine-tuning e infra
- **CLARA hoy:** `train_utils` (WarmupCosine, BestCheckpoint), `lora.py` (LoRA clásico, sin DoRA/QLoRA, sin consumidor vivo), `train_court_model.py` (YOLO-pose, oversampling por copia, split por timestamp), `quantize_vballnet.py` (solo INT8 dinámico), `device_utils.py` (orden EP, OMP/MKL pin 2 hilos). **Sin CI/regresión ML, sin tracking.**
- **SOTA:** golden-clip regression; INT8-static + fp16 ONNX (INT8-GPU necesita Tensor-Core/VNNI que la 780M no tiene → fp16 matchea la iGPU); tuning de hilos ORT; sample-weighting + AL; DoRA (con benchmarks de visión); guía LR "LoRA Without Regret" (solo-LLM, no transfiere a adapter de visión).
- **Veredicto:** **ADOPT** logging JSONL (no MLflow); **ADAPT** test golden-clip (GT N=2 → empezar por snapshot determinista); **ADAPT** INT8-static+fp16 (inerte hasta arreglar `compare()` al EP DirectML); **ADAPT** tuning de hilos ORT (cuidado oversubscription con `mp.Process`); **ADAPT** sample-weighting+AL (matar el `shutil.copy` byte-idéntico + split por timestamp; reformular "peak entropy"); **ADAPT** fp16 first-class (de-risk: confirmar DirectML activo; RTMPose fp16 diferido); **ADAPT (diferir)** modernizar `lora.py` (sin consumidor vivo; cuando llegue uno, solo DoRA).

---

## Candidatos RECHAZADOS (para no perder tiempo)
1. **Reparam/gate de 3D monocular** — `fit_ball_monocular` no está cableado al pipeline vivo; ya devuelve `observable`.
2. **Teacher pose+balón grafo → distilar a TCN CPU** — prematuro; gateado por una TCN nunca entrenada; el teacher degrada a 38px.
3. **OSNet x0.25 ONNX/DirectML para stitch** — optimiza un no-cuello (embeddings offline, capados a 20 obs/track).
4. **Filtro foreground projection-first** — ya es el diseño enviado.
5. **Cabeza contrastiva por-clip (equipos)** — no-cuello; aprende de los mismos embeddings débiles a 38px.
6. **Pase de consistencia espacio-temporal (labels de equipo)** — duplica `stitch_tracks` + `side`.
7. **Agregación probabilística por-dígito** — la config ganadora del paper fue el voto heurístico que CLARA ya hace (85.22 < 87.45).
8. **PARSeq ONNX/DirectML (OnnxTR)** — OnnxTR no lista DirectML; PARSeq ya corre en CPU.
9. **Revivir BiLSTM `jersey_temporal`** — el ganador SoccerNet usó voto mayoritario; agregar crops ilegibles da salida ilegible.
10. **Super-res de texto en crops <40px** — ataca el síntoma; ya hay upscale cúbico a 256.
11. **26-kpt Halpe BodyWithFeet** — pies son los kp de menor confianza a 38px; cae a hip-y.

---

## Gaps transversales (sin dueño)
- **Sin harness de eval unificado / scoreboard:** eval fragmentada (`ball_threshold_sweep`, `run_ab`, `eval_jersey` propuesto), sin manifiesto de clips train/held-out → el bug de split con fuga reaparecerá.
- **Sin CI/regresión ML:** ~41 archivos de test pero ninguno asume un piso de métrica; nada corre eval ante un cambio.
- **Monitoreo en producción:** no se persiste la confiabilidad por-corrida (`ball_rate`, `quality_score`, `n_touches`) en un registro durable graficar entre clips.
- **Pose sub-servida:** se consume en todos lados pero ningún item mide su calidad a 38px (sanity-check de confianza de kp por tamaño).

---

## Referencias (100+ fuentes)

Ver la lista completa, agrupada por tema, en el archivo de plan aprobado (sección **Referencias**): `~/.claude/plans/snappy-wondering-grove.md`. Resumen de fuentes ancla:

- **Balón/TrackNet:** WASB-SBDT (github.com/nttcom/WASB-SBDT), TrackNetV4 (arXiv:2511.17045), TrackNetV5 (arXiv:2512.02789), TOTNet (arXiv:2409.10995), DARK (arXiv:1910.06278), vball-net (github.com/asigatchov/vball-net).
- **Calibración:** PnLCalib (arXiv:2404.08401), TVCalib (arXiv:2207.11709), KaliCalib (arXiv:2209.07795), ClearLines (arXiv:2505.00452).
- **Eventos/toques:** T-DEED (arXiv:2404.05392), E2E-Spot (arXiv:2207.10213), TCN trayectoria (arXiv:2302.09657), UMEG-Net (arXiv:2511.14186), SoccerNet ball action spotting.
- **MOT:** Deep-EIoU (arXiv:2306.05989), BoT-SORT (arXiv:2206.14651), Deep OC-SORT (arXiv:2302.11813), GTATrack (arXiv:2602.00484), SportMamba (arXiv:2506.03335).
- **ReID/dorsal:** PRTreID (arXiv:2401.09942), Koshkina jersey pipeline (arXiv:2405.13896, github.com/mkoshkina/jersey-number-pipeline), SoccerNet GSR (arXiv:2404.11335, 2504.06357), TextZoom/TSRN (arXiv:2005.03341).
- **Pose:** RTMO (arXiv:2312.07526), STAR-Pose (arXiv:2506.16061), Pose2Sim (github.com/perfanalytics/pose2sim).
- **LLM/VLM:** Instructor (github.com/567-labs/instructor), SoB benchmark (arXiv:2604.25359), VLM-KD (arXiv:2408.16930), In-Context Distillation (arXiv:2510.18117), ensemble judging (arXiv:2505.10772, 2508.06225).
- **Cuant/infra/LoRA:** ONNX Runtime quantization (onnxruntime.ai), DoRA (arXiv:2402.09353), pose active learning WACV2024 (arXiv:2401.09657).
- **DA/self-training:** SF-YOLO (arXiv:2409.16538), SimROD (arXiv:2107.13389), UDA survey (arXiv:2105.13502).
- **Stacks voleibol:** volleyball_analytics (github.com/masouduut94/volleyball_analytics), VolleyVision (github.com/shukkkur/VolleyVision), openvolley, SportsGPT (arXiv:2512.14121).
