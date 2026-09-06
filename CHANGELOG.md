# Changelog

## 2026-08-07 — Política de datos: un solo documento

La regla de manejo de datos estaba repartida en docstrings de 9 archivos y en
una sección de `docs/PLAN_FINETUNE_GEMMA.md`. Se borró de todos ellos y ahora
vive completa y únicamente en **`docs/DATOS.md`**. Ningún cambio de
comportamiento: el código que la implementa (parseo local de rosters,
`data_collection: deny` en el broker, `.gitignore` de `roster.json` y
`data/rosters/`) quedó intacto.

## 2026-07-30 — Profundidad monocular YOLO26: evaluada con números (sin cablear)

A raíz del anuncio de Ultralytics (YOLO26-depth nativo), sonda sobre frame real
(`20260720_seg1_ancla.jpg`) cruzando profundidad métrica vs tu calibración
verificada (homografía + PnP). Doc: `docs/depth_monocular_yolo26.md`; artefactos
en `scratchpad/depth_yolo26/`. **No se toca `clara.py` ni el venv de producción.**

### Evaluated
- `yolo26n-depth` (6.4M, zero-shot, CPU 6.1 s/frame): rangos 6.4–25.9 m sanos;
  Spearman(depth, dist_real) **0.895** en piso (n=159) y **1.000** en 6 jugadoras
  bien separadas; tras anclaje afín al plano de cancha, abs_rel **0.122** piso /
  **0.039** jugadoras (RMSE 0.30 m). abs_rel de gimnasio ≈ NYU del modelo (0.109).
- **Negativo declarado (inspección visual)**: el gentío del lado **lejano** se
  funde con la pared — depth fuerte en media cancha cercana, mushy en la lejana.
  La escala cruda está sesgada (afín 1.67×−6.7 m): necesita el plano de cancha.
- **Valor real para CLARA**: no es capacidad nueva (`transformers` ya trae Depth
  Anything V2), sino **footprint 6.4M + mismo framework YOLO** que ya corres →
  viable en fierro chico sin CUDA. Cuatro asientos identificados (prior de balón
  3D, anclaje métrico, z-order cercano, jump_index cm); los dos puentes ya existen.

## 2026-07-05 → 2026-07-08 — Torneo ISSSTE de punta a punta (PRs #61-#68)

Primer torneo real procesado completo: **5 videos → CLARA → dorsales → LUCIA →
agente respondiendo**. Entregable en `out/torneo_2026-07-05/` (REPORTE con
hallazgos de coach, bitácora, artefactos, zip).

### Added
- **Aduana de video automática** (`video_preprocessor.py` + gate en `clara.py`):
  detecta HDR10 (BT.2020/PQ) y genera proxy SDR tonemapeado (zscale+hable) —
  OpenCV decodificaba los originales lavados. `--no-preprocess` para saltar.
- **Adaptador LM Studio** en `clara_reason.py` (`--lmstudio`): auto-detección
  del modelo cargado, structured output, reintentos ante recargas JIT.
- **MIRA lateral**: red en los 4 lados (near/far/left/right) con rotación
  propia del mapeo, mini-mapa de orientación clickeable y galería de frames —
  los videos reales se graban desde gradas (banda), no desde el fondo.
- **Auto-cal por líneas de color** (`scratchpad/cal_por_lineas.py`, Motor C):
  máscara HSV amarilla en cascada + Hough + intersecciones analíticas. Recetas
  del gimnasio ISSSTE documentadas (vóley amarillo/basket blanco, central
  blanca como ancla de red, cuerda tensora y reflejos como trampas).
- **Marcador de progreso**: `out/<run>/progress.json` cada 2s (frame, pct,
  fps efectivo, ETA) + log flusheado — habilitó todo el tuning posterior.
- **`docs/OPTIMIZACIONES.md`**: inventario de perf con impacto MEDIDO
  (filosofía: el hardware chico es el microscopio). 6 palancas aplicadas
  (0.33 → 2.6 fps acumulado), condicionales documentadas y derrotas incluidas
  (GLM-int8, PARSeq grande, PP-OCRv5 — todas medidas antes de descartar).
- **`scratchpad/reid_offline.py`**: re-identificación offline por crops de
  CALIDAD sobre raw_tracks — complementa (no compite con) la identificación
  en línea; el flujo ganador es en-línea + refuerzo offline.
- **`scratchpad/lanzar_run_optimizado.ps1`**: lanzador desacoplado con todas
  las palancas (vballnet-stride 2, OMP 8, VballNet FP16 iGPU, track-court 30Hz).
- Docs de continuidad: `docs/RESUME_2026-07-07.md` (estado canónico) y
  `docs/HANDOFF_IA_2026-07-07.md` (para retomar sin contexto).

### Fixed
- **BUG HISTÓRICO del OCR**: `valid_persons` solo se poblaba con pose/ViT →
  `--identify` sin pose daba **0 dorsales EN SILENCIO** (la razón de que los
  clips de validación "funcionaran" y los videos reales no). Fix de 1 línea
  (`or identifier`); la identificación en línea pasó a 6-9 dorsales/equipo.
- Deadlock de ffmpeg en el preprocessor (stderr=PIPE sin drenar).
- Tope de hilos BLAS fijo en 2 → núcleos físicos (2.5→9.1 efectivos,
  override `CLARA_CPU_THREADS`).
- onnxruntime CPU pisando a -directml (receta en requirements.txt).

### Changed
- `--track-court` (cal adaptable por flujo óptico) ahora trackea cada 2do
  frame (~10-15% menos costo, sin deriva — ancla a keyframes).
- Regla de `--imgsz` CONDICIONAL medida: 640 solo con bbox mediana >220px;
  en vistas de tilt alto 960 da +27% de detecciones.

## Unreleased

- **Hardening del Kalman del balón: limpieza, invariantes y cierre validado con
  ground-truth.** Investigación sobre el filtro de Kalman del balón
  (`ball_tracker.py`, CV 2D `[x,y,vx,vy]`) y su acoplamiento con `touch_machine`
  y `touch_gate`. Resultado neto: **0 cambios de comportamiento** (solo borrado de
  código muerto, guardas y documentación); la cirugía arquitectónica que se evaluó
  **NO se hizo** porque el ground-truth la refutó.
  - **`filter_ball_detections`: eliminada la perilla muerta `max_gap`.** No se
    usaba en el cuerpo ni la pasaba ningún llamador; sugería un segundo corte de
    hueco inexistente. Único punto de verdad para el corte: `MAX_MISSED_FRAMES`
    (vía `BallKalmanTracker.predict()→(None,None)`).
  - **Guarda de frames consecutivos para ByteTrack** (`clara.py`): su Kalman
    interno asocia por IoU asumiendo frames consecutivos; si alguien reintroduce
    `vid_stride`/decimado **antes** del tracker, fragmenta IDs **en silencio**.
    Ahora un salto lanza `RuntimeError` (no-op en la ruta feliz; `if/raise` en vez
    de `assert` para no desaparecer con `python -O`).
  - **Diagnóstico de la "doble penalización" de interpolación:** las dos
    penalizaciones (`_interpolation_confidence` de ball_tracker vs la de gap de
    touch_gate) **NO se componen** — son cantidades distintas (la primera solo es
    desempate por-frame en `reconstruct_ball`, nunca llega al toque). Además la
    rama exponencial de `touch_gate` está **inerte** (los toques de
    `detect_touches` no llevan `gap_frames` → siempre `×0.6` fijo). Documentado;
    `contact_confidence` no decide conteo ni atribución.
  - **Conclusiones validadas con ground-truth** (toques etiquetados sobre
    `Test1_clip`; documentadas en la cabecera de `ball_tracker.py`): **(a)**
    `PROCESS_NOISE` alto NO mejora la detección de toques —`touch_machine` ya
    re-suaviza (`SMOOTH_WINDOW=3`) + umbral por percentil; con señal cruda salen
    ~igual o menos toques. Bajar Q es seguro pero **solo aporta a la
    visualización**. **(b)** Desacoplar `touch_machine` para leer las detecciones
    crudas es **pérdida neta de recall** (81%→56% medido); la interpolación del
    Kalman recupera toques reales en oclusión → el Kalman ayuda. **(c)** El cuello
    de botella de los toques es `detect_touches` (~24% de precisión, igual en
    frames reales que interpolados), **no** el filtro — mejorarlo es otra
    investigación (gate espacial más estricto / event-spotting / heurístico de
    picos). **Decisión: no "split de señal" (Fase 3), no bajar Q.**
  - **`touch_gt.py`** (nuevo): labeler mínimo de ground-truth de toques —genera
    montajes por candidato (balón marcado, zoom nativo) + plantilla, y puntúa
    precisión/recall de la señal filtrada vs cruda contra las etiquetas. Para
    auditar/medir cualquier cambio futuro a `detect_touches` contra GT.

- **Dispositivo AMD-first: ROCm (RDNA4), DirectML (iGPU 780M/Vega) y CPU AMD
  (ZenDNN).** `device_utils.py` pasa a estar orientado a AMD, cubriendo toda la
  gama sin romper la autodetección del resto de fabricantes.
  - **AMD discreta RDNA4 (RX 9070/9060, gfx1201/gfx1200) → ROCm.** Ahora que hay
    wheels de PyTorch ROCm para Windows, una RDNA4 expone `torch.cuda` (HIP) y
    **YOLO/ViT/SAM corren en la GPU también en Windows** (antes quedaban en CPU
    porque solo había DirectML). El `install_hint` es sensible al modelo: detecta
    la arquitectura gfx y da el `pip install --index-url …/v2/gfx1201/ --pre
    torch torchvision` correcto (gfx1200 para RX 9060).
  - **iGPU AMD (Radeon 780M, Vega 8/11, 600M/700M/800M, "Radeon Graphics") →
    DirectML en Windows** (ROCm no las soporta ahí: no están en la allowlist y
    `HSA_OVERRIDE` no aplica en Windows). En **Linux** corren con ROCm spoofeando
    una gfx soportada vía `HSA_OVERRIDE_GFX_VERSION` (9.0.0 Vega, 11.0.0 RDNA3,
    10.3.0 RDNA2), que el hint ahora sugiere. `detect_gpus` clasifica RX 9000
    como `dgpu` (ruta ROCm) y las iGPU como `igpu` (ruta DirectML).
  - **CPU AMD (Ryzen/EPYC) como objetivo válido + ZenDNN/zentorch.** `detect_cpu`
    reconoce el fabricante; `maybe_zentorch_compile()` acelera el torch path en
    CPU AMD (best-effort, no rompe si falta zentorch). **Excepción a la política
    de no-solo-CPU:** en una máquina AMD sin GPU utilizable CLARA ya **no aborta**
    — corre en la CPU AMD y `--device cpu` está permitido (`reject_cpu_only` /
    `require_acceleration` relajados solo para AMD; el veto sigue en no-AMD). Si
    hay GPU AMD sin runtime, avisa pero no bloquea. El doctor/banner muestran la
    CPU y el estado de zentorch.
  - README, requirements.txt y docs/architecture.md actualizados a AMD-first.
    +21 tests (RDNA4/iGPU/Vega, HSA override, CPU AMD, zentorch) — 64 en total.
  - **Auditoría de compatibilidad AMD por recurso** (`docs/amd_compatibility.md`):
    matriz YOLO/ViT/SAM3/VballNet/RTMPose/OCR/torchao × RDNA4/iGPU/CPU AMD,
    estática + por docs (no en hardware todavía). Hallazgos: `numpy<2` ya
    pineado casa con los wheels ROCm; ultralytics/SAM3/torchao tienen ruta AMD.
  - **Fix RTMPose/ROCm:** `rtmlib_device_backend` ya no anuncia `cuda` cuando el
    torch es ROCm (no existe CUDAExecutionProvider en ROCm → ORT caía a CPU en
    silencio); ahora devuelve `cpu` honesto. +2 tests (66 en total).

- **touch_gate: guarda espacial contra los toques fantasma de la atribución.**
  `touch_machine` atribuye cada toque a la jugadora más cercana **en metros**, con
  `MAX_ATTRIBUTION_DIST_M` laxo a propósito (el balón está 2-3 m de altura en el
  contacto y la homografía al piso lo proyecta lejos de los pies). En los scrambles
  ese radio cuela toques imposibles —balón al otro lado de la cancha, cocientes de
  10-37× la estatura—. `touch_gate.py` re-chequea cada atribución **en píxeles**:
  mide balón→silueta contra los keypoints **y** los segmentos de extremidades
  (brazos *y* piernas, para el dig bajo), escalado por torso (robusto a la postura
  agachada), descartando keypoints alucinados por su `sc`. Insumo: el `bbox`/`pose`
  que CLARA ya guarda en `raw_tracks.json` (`--pose`).
  - **Wired en touch_machine, no destructivo.** Corre sola tras la atribución si
    `raw_tracks.json` está junto al JSON; anota cada toque con
    `gate_verdict` (real/suspect/reject/unknown), `gate_ratio` y
    `contact_confidence`, y **DESATRIBUYE** los `reject` (`track_id→None`,
    guardando `gate_rejected_track_id`) antes de agrupar rallies — el toque no se
    borra. Sin `raw_tracks.json` el comportamiento es idéntico al anterior
    (`--no-gate` para apagarla). También standalone como post-filtro (idiom de
    play_gate): `python src/touch_gate.py *_enriched.json`.
  - Casa el frame del toque con `raw_tracks.json` (pre-stitch) por el id
    superviviente (post-stitch conserva su id original) con ventana temporal
    `MATCH_WINDOW_S` — fuera de ella, `unknown` (se conserva, nunca se tira por
    falta de dato). Confirma **proximidad, no causalidad** (eso es el
    event-spotting); pre-filtra candidatos para él. `docs/touch_gate.md`. +16 tests.

- **Refuerzo del balón + dos rutas nuevas (caminos 1/2/3).** El recall del balón
  (VballNet 34-68%) gatea `segment_rallies` y `touch_machine`, así que se ataca
  primero y se abren dos caminos que ya no dependen de él. Todo en módulos
  standalone, opt-in y reversibles (mismo idiom que touch_machine/jump_index);
  el core del pipeline no cambia de comportamiento.
  - **Camino 1 — recall del balón.** `clara.py` expone `--vballnet-threshold`
    (default 0.5, sin cambio; entra en la clave del cache). `ball_threshold_sweep.py`
    corre VballNet una vez y barre el umbral por confianza sin re-inferir; con un
    `ball.csv` (Frame,Visibility,X,Y) da recall/precision/F1 reales y marca el
    mejor F1. `docs/training_vballnet.md`: barrido + fine-tune (misma arquitectura
    seq9, Colab→ONNX/OpenVINO, validación). +11 tests.
  - **Camino 2 — gate PLAY/NO-PLAY independiente del balón.** `play_gate.py`
    segmenta el juego desde las JUGADORAS (`track_samples`): energía de
    movimiento + ocupación con umbral adaptativo; cruza contra los `rallies` del
    balón y reporta `gate_only_play_s` (PLAY que el balón perdió). Versión
    training-free del gating de masouduut94/volleyball_analytics; el upgrade
    aprendido enchufa en el mismo contrato. `docs/play_gate.md` (+ nota de interop
    openvolley). +10 tests.
  - **Camino 3 — bootstrap de Precise Event Spotting.** `event_labels.py`
    convierte los `touches[]` de touch_machine en labels de E2E-Spot y
    SoccerNet/T-DEED (labels débiles serve/contact para corregir y entrenar).
    `docs/event_spotting.md`: roadmap E2E-Spot→T-DEED, vocabulario de clases de
    VolleyVision, eval mAP@tolerancia, y cómo el spotter aprendido reemplaza
    touch_machine emitiendo el mismo `touches[]`. +8 tests.

- **CLARA-REASON: destilación Gemini→Ollama + métricas ricas al LLM**
  (`src/clara_reason.py`). Decisión de arquitectura: Gemini (API Files) se
  queda para videos NUEVOS; para videos YA analizados por Gemini, Ollama
  destila SIN re-gastar cuota:
  - `--vlm-json <ruta>`: ingiere el `*_scouting.json` de clara_vlm y el LLM
    CONTRASTA cada afirmación del scout visual contra las métricas de CLARA-CV
    (CONFIRMADA/REFUTADA/NO_EVALUABLE citando el dato). Mismo esquema de
    salida — `source` sigue siendo `CLARA-REASON`; la destilación se distingue
    por `metadata.modo="destilacion"` + `metadata.vlm_source` (LUCÍA intacta).
    Validado E2E contra Ollama Cloud real (glm-4.6): refutó "ataque por zona 4"
    citando `zonas_lado_B: B3=748 vs B4=190`.
  - `resumir_metricas` ahora manda al LLM lo que antes NUNCA veía: toques por
    jugadora + secuencias por rally (del JSON enriquecido de touch_machine,
    que se auto-prefiere si existe el `*_enriched.json` hermano), pose por
    track (torso/rodilla/stance), perfil de zonas, posición media y tiempo
    seguido. `--roster` etiqueta los toques con dorsal/nombre. Presupuesto
    ≤ ~2.5k tokens con topes.
  - Gate de visión: `--keyframes` exige un modelo de VISIÓN explícito (el
    default glm-4.6:cloud es de texto); host cloud sin OLLAMA_API_KEY aborta
    claro (antes: warn + 401 críptico); payload sin `message` aborta con
    snippet. `clara_vlm`: `GEMINI_MODEL` por entorno + error accionable si la
    API rechaza el modelo.
  - +18 tests (`tests/test_clara_reason.py`).

- **Auditoría 2 (OCR/SAM3): fixes verificados.**
  - jersey_id: el bono de acuerdo PARSeq↔GLM exigía coincidencia pero no
    credibilidad (una lectura conf 0.1 que coincidía por azar sumaba bono) —
    ahora requiere `conf >= ocr_conf_min`; un fallo transitorio de GLM ya no
    quema la cuota de escaladas del track. `requirements.txt` añade `nltk`
    (dependencia transitiva de PARSeq que faltaba: sin ella el cascade corría
    solo-GLM en silencio).
  - sam_court_calibration: el subcomando `run` crasheaba (AttributeError por
    el `--device` eliminado); homografías degeneradas se descartan; **umbral
    `min_score=0.45`**: si las líneas interiores no alinean (p.ej. SAM agarró
    el piso ENTERO, medido interior=0.32 en un gym real), devuelve None y cae
    a calibración asistida en vez de emitir una cal basura silenciosa; emite
    `net_y`; sin imread redundante por frame.
  - clara.py: warning fuerte si una auto-cal llega sin `pixel_corners`;
    `validate_calibration` rechaza NaN/Inf. setup_calibration: `--ppm` en CLI.

- **Auditoría de bugs/inconsistencias (115 agentes + verificación adversarial)
  — 30 hallazgos confirmados arreglados.** Los gordos:
  - **`setup_calibration.py` producía homografías TRANSPUESTAS** (cancha
    completa: la baseline de 9 m caía sobre el eje de 18 m → zonas y distancias
    basura; media cancha: cercana/lejana invertidas respecto al comentario y
    `net_y` al revés). Corregido al mapeo canónico (lejana→y=0, cercana→y=18)
    con candados en `tests/test_setup_calibration.py`. ⚠ Si generaste un
    cal.json con esta herramienta, REGENÉRALO (los de `calibrate_assisted`/
    auto-cal no se afectan).
  - **`court_segmentation`/`court_keypoints` no emitían `pixel_corners`** →
    clara degradaba el filtro del balón a proyección y perdía la mayoría de
    las detecciones aéreas. Ahora lo emiten; con auto-cal el `ball_filter`
    del JSON debe decir `pixel_polygon` (espera MÁS balones que antes).
  - **`--ball-model` con ruta inexistente se saltaba EN SILENCIO** (corrida
    entera con cero balones, sin error) → ahora `FileNotFoundError` antes del
    tracking. `validate_calibration()` da error claro si al cal.json le falta
    una clave (antes KeyError críptico).
  - **`scouting_data.json` ahora trae `fps` y `pixels_per_meter`**;
    `touch_machine` los usa (antes INFERÍA el fps del último balón visto) y
    escribe `touch_rallies` SIN pisar los `rallies` de clara (esquemas
    distintos); el spacing de toques escala con el fps real; la atribución
    usa también la trayectoria reconstruida.
  - **Windows**: `python src/device_utils.py` crasheaba con UnicodeEncodeError
    en consolas cp1252 (utf-8 forzado en los 15 entry points);
    `detect_gpus()` ahora detecta la GPU física en Windows
    (Win32_VideoController) — antes decía "no se detectó GPU física" en una
    máquina con Radeon iGPU; hint AMD/Windows honesto (DirectML acelera la
    ruta ONNX; YOLO/ViT siguen en CPU); `ball_vballnet` ya no tiene un
    fallback CUDA hardcodeado que ignoraba DirectML/OpenVINO.
  - Robustez: fps=0 del container no revienta; `team` nunca queda None;
    fallos parciales del co-exec de SigLIP se refillean en CPU (antes filas
    en cero silenciosas); keyframes temporales de clara_reason se borran;
    `calibrate_assisted` emite `net_y`/`--net-side`, valida `--init-cal` y ya
    no graba las esquinas default como "semilla" del aprendizaje;
    `stitch_tracks` pierde su param `stride` muerto; +25 tests (143 en total).

- **Reparto iGPU+CPU OBLIGATORIO — se elimina la elección de dispositivo**
  (`device_utils.py`, `clara.py`). Antes el reparto GPU integrada + CPU era el
  default pero se podía evitar (`--device cpu`, `--no-gpu`, `CLARA_DEVICE=cpu`,
  `--device auto` degradaba a CPU en silencio). Ahora el reparto es la **única**
  política y no se elige:
  - **`normalize_prefer()` es el único punto de control**: ignora el argumento y
    cualquier variable de entorno (`CLARA_DEVICE`, `CLARA_OPENVINO_DEVICE`) y
    devuelve siempre el modo forzado. La iGPU corre la inferencia; la CPU el
    resto. Todos los motores (YOLO, ViT/SigLIP, SAM3, VballNet, RTMPose, OCR de
    jersey, calibración por movimiento) heredan la política por este chokepoint.
  - **Solo-CPU PROHIBIDO**: pedir correr solo en CPU (`--no-gpu`, `--device cpu`,
    `CLARA_DEVICE=cpu`) **aborta con error** (`reject_cpu_only` →
    `CpuOnlyForbiddenError`, código 2) y obliga al reparto iGPU+CPU, en vez de
    arrancar degradado. `--device`/`--no-gpu` siguen existiendo solo para emitir
    ese error; cualquier otro valor de `--device` produce el mismo reparto.
  - **Sin GPU = no arranca**: si NINGÚN motor alcanza una GPU (falta el runtime),
    `require_acceleration()` aborta con el `pip install` exacto en vez de caer a
    CPU en silencio (ya no hay excepción para `auto`).
  - `--device-check` (diagnóstico) y el fallback de `make_ort_session` ante un EP
    que falla al inicializar se conservan. La calibración por movimiento
    (`court_motion_calibration.py`) ahora también pasa por `device_utils` (antes
    solo miraba `torch.cuda`, ignorando iGPUs Apple/Intel).
  - Se quitan los flags `--device`/`--vit-device` redundantes de los runners
    standalone (`ball_vballnet`, `pose_rtmlib`, `jersey_id`, `sam_court_calibration`,
    `court_motion_calibration`): heredan el reparto fijo. Tests actualizados.

- **CLARA-REASON — capa de razonamiento vía Ollama (local o cloud), sin Gemini**
  (`src/clara_reason.py`). Complementa (no reemplaza) a CLARA-VLM: en vez de
  "mirar el video" con Gemini, RAZONA sobre las MÉTRICAS que CLARA-CV ya midió
  (`scouting_data.json`) con un LLM de **Ollama** → informe táctico accionable.
  LOCAL (gratis, modelo de texto en CPU/iGPU) o CLOUD (clave de API, modelos
  grandes tipo `gpt-oss:120b` sin cargar la máquina). No necesita el video, así
  que es rápido aunque corra en CPU. `resumir_metricas()` comprime el JSON a las
  señales que importan (zonas por lado, tempo/rallies, tracks con lado/equipo/
  zona/dorsal, caveats de calidad) antes de mandarlo, y la salida usa el MISMO
  esquema que CLARA-VLM (`source: "CLARA-REASON"`) para que LUCÍA fusione ambas
  ramas igual. Salida JSON forzada (`format=json`), temperatura baja, respeta los
  caveats de calidad para hedgear la confianza. Modo HÍBRIDO opcional
  (`--keyframes N` + un modelo de visión) adjunta frames de los rallies. Config
  por entorno: `OLLAMA_HOST` (default `https://ollama.com`), `OLLAMA_API_KEY`.
  Sin dependencias nuevas (urllib + json; cv2 solo para keyframes). Verificado
  end-to-end contra Ollama Cloud (`gpt-oss:120b`): informe fundado en los números
  reales medidos.
- **Rama "color" de equipos FORTALECIDA: SigLIP → UMAP → KMeans, repartida
  iGPU+CPU** (`src/team_classifier.py`; default de `--vit` en `clara.py`). La
  rama "color" del gate de equipos deja de ser un 2-means esférico sobre un ViT
  ImageNet y pasa a la receta de **roboflow/sports**: **SigLIP**
  (`google/siglip-base-patch16-224`) extrae features de cada recorte, **UMAP**
  reduce a 3D y **KMeans** agrupa en 2 equipos — sobre los recortes de VARIOS
  frames, no solo la mediana por track. SigLIP es ahora el embebedor de
  apariencia por default (`--vit-model`), así fortalece TAMBIÉN el cosido/re-ID;
  DINOv2 sigue disponible con `--vit-model facebook/dinov2-small`.
  - **Reparto iGPU+CPU REAL (ambos trabajan a la vez)**: SigLIP es lo pesado y se
    reparte de verdad — **dos workers en paralelo** (uno en la iGPU `xpu/mps/cuda`
    y otro en la CPU, cada uno con su copia del modelo) jalando lotes de una
    **cola compartida**: el device más rápido jala más lotes → auto-balanceo. Sin
    iGPU, un solo worker CPU. UMAP+KMeans corren en CPU (no usan GPU) — esa es la
    parte del reparto que le toca a la CPU. Coherente con la filosofía de
    `device_utils.py` (iGPU = inferencia, CPU = lógica), llevada al nivel de
    inferencia.
  - **El GATE no cambia**: `team_sep ≥ 0.15` sigue decidiendo si confiar en el
    color o caer a `side` (geometría). La separación se mide SIEMPRE en espacio
    coseno (centroides de los dos grupos × balance), así el umbral sigue valiendo:
    el **clip de un solo color (negro)** da separación ≈ 0 → el gate cae a `side`
    aunque SigLIP haya corrido. *Ni con SigLIP se arruina el clip de negro.*
  - **Degradación con gracia**: si faltan `umap-learn`/`scikit-learn`, la rama
    color cae al 2-means esférico de `vit_processor` (comportamiento previo, sin
    regresión); si falta `transformers`, DINOv2/ViT sigue siendo el embebedor.
    OFF por default (sin `--vit`, salida idéntica). Tests en
    `tests/test_team_classifier.py`.

- **CLARA-VLM — rama de percepción semántica con Gemini** (`src/clara_vlm.py`;
  guía en `docs/clara_vlm.md`): rama COMPLEMENTARIA a la rama CV de CLARA. En vez
  de medir con precisión (metros, trayectoria del balón, heatmaps), usa **Gemini**
  (Files API + `generate_content`) para LEER el juego de un clip de partido rival y
  devolver **scouting estructurado en JSON**: saque, recepción, armado, ataque,
  bloqueo, defensa de campo, rotaciones, jugadoras a neutralizar/atacar y
  recomendaciones tácticas — con un campo `confianza` (alta/media/baja) por bloque
  y un bloque `limitaciones` (un solo clip infiere, no certifica). Corre
  INDEPENDIENTE: no necesita YOLO, homografía ni calibración. La salida lleva
  `source`/`clip_id` para que LUCÍA la fusione con el JSON métrico de CLARA-CV.
  Requiere `google-genai` y `GEMINI_API_KEY`. Modelo default `gemini-3-pro`
  (requiere billing); para probar gratis pasa un modelo Flash con `--model`.

- **Auto-calibración por SAM 3** (`src/sam_court_calibration.py`; flag
  `--court-sam <sam3.pt>` en `clara.py`): cuarto backend de calibración SIN
  entrenar y el MÁS ROBUSTO en gimnasios multiuso / ángulo oblicuo. SAM 3
  segmenta el PISO de la cancha por prompt de texto → se fitea un cuadrilátero a
  la máscara → homografía contra el rectángulo FIVB 9×18. La máscara descarta las
  líneas de básquet que envenenan a los métodos por apariencia/líneas, atacando
  el domain gap en la fuente. El wrapper `auto_calibrate_sam()` muestrea N frames,
  se queda con el de mejor `interior` score (alineación de la línea central + las
  de ataque proyectadas, que NO se usan para fitear → validación honesta) y
  devuelve el MISMO `cal.json` que los demás backends (convención verificada: las
  4 esquinas px proyectan a `[0,0][9,0][9,18][0,18]` m). HONESTIDAD: requiere los
  pesos GATEADOS `sam3.pt` (3.3 GB, `facebook/sam3` en HuggingFace, login + acceso
  aprobado); ultralytics NO los auto-descarga. En CPU es lento (~3–4 min/frame) y
  hay que forzar FP32 (el NMS en FP16 no existe en CPU). La máscara por default
  sale parcial → se completa con cierre morfológico + multi-prompt. Mediana
  `interior` ~0.74 sobre 8 encuadres. SIEMPRE revisa el `cal_check.jpg`.

- **Embeddings de apariencia con ViT** (`src/vit_processor.py`; flag `--vit` en
  `clara.py`): embedding por jugadora para FORTALECER el cosido/re-ID (gate
  de coseno en `stitch_tracks`) y asignar equipo A/B por apariencia (clustering,
  con guard anti-degenerado que cae a geometría si los uniformes no separan).
  Añade `team` + `appearance_embedding` a `scouting_data.json`. OFF por default
  (sin `--vit`, salida idéntica). Requiere `transformers`. *(La rama "color" de
  equipos y el embebedor por default se fortalecieron luego a SigLIP→UMAP→KMeans
  repartido iGPU+CPU — ver el primer punto de esta sección; `vit_processor`
  queda como la ruta DINOv2/ViT-CLS y el fallback esférico.)*

- **Calibración asistida sembrable** (`src/calibrate_assisted.py`): flag
  `--init-cal <cal.json>` para sembrar las 4 esquinas iniciales desde un `cal.json`
  existente (p.ej. la salida del motion-cal) en vez del modelo de segmentación →
  hybrid auto-seed + ajuste manual con mucho menos arrastre.

- **OCR de jersey en CASCADE: PARSeq-small + GLM-OCR trabajando juntos**
  (`src/jersey_id.py`) **y enchufado a `clara.py` (`--identify`)**. El motor de
  lectura deja de ser un solo OCR y pasa a un **cascade de dos** que se
  complementan: **PARSeq-small** (PARSeq-S, `baudm/parseq` vía `torch.hub`) es el
  **lector rápido** —corre en CADA recorte de torso cropeado por pose y, si lee
  un número del roster con alta confianza, vota y termina (camino barato que
  cubre la mayoría de frames nítidos)—; **GLM-OCR** (el VLM que ya teníamos) es
  el **adjudicador**, que sólo se invoca cuando PARSeq DUDA (blur, bajo contraste
  Kit Casa, espalda a medias), justo los frames difíciles donde gana un VLM
  grande. Si ambos coinciden, el número recibe un **bono de acuerdo**. Ambos
  votan en la MISMA urna por track (ponderada por confianza, normalizada a
  [0,1]) y pasan el MISMO filtro de roster (conjunto cerrado). El cascade
  **degrada con gracia**: si faltan las deps de PARSeq (`timm`,
  `pytorch-lightning`) corre **sólo-GLM** (comportamiento previo, sin regresión);
  si falta GLM, **sólo-PARSeq**. Selector `--id-engine cascade|parseq|glm`.
  Refactor a motores enchufables (`ParseqEngine`, `GlmOcrEngine`) con interfaz
  común `read(pil)->(texto,conf)`; toda la lógica de **votación por track**,
  **crop por pose** (`torso_crop`) y **matching contra roster** se reutiliza tal
  cual. Nuevas deps opcionales: `torchvision`, `timm`, `pytorch-lightning`.
  Tests en `tests/test_jersey_id.py` (motores inyectados, sin descargar modelos).

- **`--identify` realmente integrado en el pipeline de `clara.py`.** Antes
  `jersey_id.py` sólo corría standalone (el README documentaba `--identify` pero
  `clara.py` no lo tenía). Ahora `clara.py --identify [--roster roster.json]`
  observa el número de cada jugadora EN EL LOOP principal —reusando el frame ya
  decodificado por ByteTrack, el bbox y, con `--pose rtmlib`, el recorte cropeado
  por pose— y escribe `identity = {number, name, confidence, votes, weight}` por
  track en `scouting_data.json` (más `roster_detected` agregado). Flags:
  `--identify`, `--roster`, `--id-engine`, `--id-stride`. Los **votos sobreviven
  al cosido de tracks**: `stitch_tracks` ahora expone su mapa de fusiones
  (parámetro opcional `aliases`, path-compressed para cadenas B→A→C) y
  `JerseyIdentifier.resolve(aliases=…)` pliega los votos de los IDs fusionados al
  superviviente, así una jugadora partida por ByteTrack no pierde evidencia de
  OCR. `stitch_tracks` mantiene su valor de retorno (no rompe llamadas previas).

- **Forzar la iGPU: el reparto GPU+CPU deja de caer a CPU en silencio**
  (`device_utils.py`, `clara.py`). El reparto iGPU+CPU ya existía, pero en un
  install pelado —sin el runtime de la iGPU (`onnxruntime-openvino` /
  `intel-extension-for-pytorch` / `onnxruntime-directml`...)— `auto` degradaba a
  CPU **sin avisar**, así que parecía que "solo se usa la CPU". Tres cambios:
  (1) **`--device gpu` (y los explícitos `cuda|mps|xpu|openvino|dml`) ahora
  FUERZAN**: si NINGÚN motor (PyTorch/ONNX/rtmlib) alcanza una GPU, CLARA aborta
  con código 2 y un mensaje accionable —qué `pip install` para tu hardware— en
  vez de correr todo en CPU. `auto` y `cpu` siguen degradando a propósito.
  (2) **Detección de GPU física vendor-agnóstica sin depender de torch/ort**
  (`detect_gpus`, vía sysfs `/sys/class/drm` en Linux y `platform` en macOS):
  detecta que TIENES una iGPU Intel/AMD/NVIDIA aunque su runtime de cómputo no
  esté instalado —justo el caso que dejaba todo en CPU— para poder decir "tienes
  una iGPU Intel, instala onnxruntime-openvino". (3) **`--device-check`** (y
  `python src/device_utils.py [prefer]`): diagnostica el reparto sin procesar
  video —imprime a qué dispositivo va cada motor, si la iGPU se usa, y el
  `pip install` exacto si falta el runtime—. El banner `describe()` ahora también
  muestra el hint de instalación cuando hay GPU física pero sin runtime, en vez
  de un mudo "todo en CPU". API nueva en `device_utils`: `detect_gpus`,
  `install_hint`, `is_force`, `acceleration_plan`, `require_acceleration`,
  `run_doctor`, `NoAcceleratorError`. Las funciones previas (`pick_torch_device`,
  `onnx_providers`, `rtmlib_device_backend`, `describe`) conservan su firma y
  semántica. Tests nuevos en `tests/test_device_utils.py` (forzado lanza/no lanza,
  detección, hints, plan), validados offline sin GPU/torch/onnxruntime.

- **`jump_index.py` — índice de salto relativo por jugadora** (post-procesador
  nuevo, `src/jump_index.py`). Lee el `raw_tracks.json` que CLARA ya vuelca y
  mide cuánto despega cada jugadora respecto a su PROPIA estatura en píxeles, a
  partir de los keypoints de pose (caderas 11/12) que se guardan con
  `--pose rtmlib`. No toca CLARA: igual que `touch_machine.py`, es un
  post-procesador que se re-tunea y re-corre en segundos sin reprocesar el video.
  Señal = y del centro de cadera (saltar = la y baja); escala = alto mediano del
  bbox (≈ estatura de pie, así el cociente es ~invariante a la distancia); línea
  base LOCAL por salto para no confundir el despegue con caminar hacia/desde la
  cámara; picos con `scipy.signal.find_peaks`. Devuelve un índice RELATIVO
  (fracción de estatura), NO centímetros —una sola cámara calibrada al piso no
  recupera cm honestos cuando la jugadora despega del plano—, útil para COMPARAR
  jugadoras y ver si el resorte mejora partido a partido. CLI:
  `python src/jump_index.py raw_tracks.json [--roster roster.json] [--out jump.json]`
  imprime una tabla rankeada y nombra los dorsales del roster (las rivales quedan
  anónimas). Tests en `tests/test_jump_index.py` (solo numpy + scipy, sin el
  stack pesado).

- **OCR de jersey migrado a GLM-OCR** (`src/jersey_id.py`). El motor de lectura
  de números pasa de `easyocr` a **`zai-org/GLM-OCR`** (VLM multimodal de Z.ai)
  cargado vía `transformers` (`GlmOcrForConditionalGeneration` + `AutoProcessor`).
  Sigue siendo 100% local y sin API key, pero lee mejor en bajo contraste/blur
  por ser un modelo de visión grande. Como GLM es generativo y no entrega una
  "confianza" por lectura como easyocr, la derivamos de la probabilidad media
  de los tokens generados (`output_scores`), de modo que la votación ponderada
  por confianza por track (y los umbrales `vote_threshold`/`ocr_conf_min`)
  sigue funcionando igual. Usa GPU (CUDA/MPS) si hay; en CPU es más lento, así
  que conviene subir `--id-stride`. La interfaz pública (`observe`/`resolve`) no
  cambia. Nuevas dependencias: `transformers>=5.1.0` (GLM-OCR se añadió en
  5.1.0) y `pillow`; se elimina `easyocr`.

- **`jersey_id.py` ahora es ejecutable** (CLI) y escupe un roster de números.
  `python src/jersey_id.py <video|imagen|carpeta>` detecta personas con YOLO,
  las trackea, corre GLM-OCR sobre cada torso y imprime una tabla de roster
  (`#número  nombre  tracks  conf  peso`), con `--out` para volcar JSON. Nuevo
  modo **open-set**: sin `--roster` descubre TODOS los dorsales (1-99) y los
  nombra `#N`; con `--roster` filtra al conjunto cerrado y pone nombres reales.
  `JerseyIdentifier(roster_path=None)` activa el modo abierto programáticamente.
  Funciones nuevas: `run_on_source()` y `build_roster()`.

- **GLM-OCR enchufado al reparto de dispositivo de CLARA** (`device_utils`).
  GLM-OCR es un modelo PyTorch, así que se dirige igual que YOLO/ViT/SAM: la GPU
  corre la red y la CPU el resto. `--device` (prefer `auto|gpu|cpu|cuda|mps|xpu|
  dml`, respeta `$CLARA_DEVICE`) ahora gobierna **YOLO y GLM-OCR** vía
  `pick_torch_device`. Cobertura por hardware: NVIDIA discreta/Jetson y **AMD
  discreta (ROCm/Linux)** → `cuda` (HIP se expone como cuda); Apple Silicon →
  `mps`; **iGPU Intel** → `xpu` (intel-extension-for-pytorch); **iGPU AMD (APU)
  o cualquier GPU DX12 en Windows** → DirectML vía `torch-directml` (cableado
  explícito porque torch no la expone como cuda/mps/xpu). CPU AMD/Intel usa la
  ruta CPU normal. Si el OCR queda en DirectML, la detección YOLO corre en CPU
  (ultralytics no soporta el device DML) — sigue siendo reparto GPU+CPU. El CLI
  imprime el banner `device_utils.describe()`.

- **GLM-OCR optimizado para CPU.** Sin GPU el VLM es el cuello de botella, así
  que: (1) **cuantización dinámica INT8** de las capas Linear del decoder
  (vía `torchao` — `quantize_` + `Int8DynamicActivationInt8WeightConfig`, el
  reemplazo del `torch.quantization.quantize_dynamic` deprecado; degrada con
  gracia a float32 si torchao no está instalado o la arquitectura no la soporta);
  (2) tope de
  resolución del recorte `ocr_max_side=448` — el costo del encoder de visión
  escala con el área, recortar el lado mayor baja mucho el cómputo sin perder
  el dorsal; (3) `torch.set_num_threads(todos los cores)`; (4)
  `torch.inference_mode()` + `low_cpu_mem_usage=True`. Nuevos knobs en
  `JerseyIdentifier` y en el CLI: `--device`, `--ocr-max-side`, `--quantize`,
  `--threads`, `--max-new-tokens`. `--device` ahora también dirige a GLM-OCR
  (antes solo a YOLO).

- **Fix cuantización GLM-OCR (corrompía el OCR):** la cuantización INT8 estaba
  ON por default y cuantizaba el MODELO ENTERO, incluido el encoder de visión
  (CogViT, `model.visual`) — eso destrozaba la lectura del dorsal (verificado
  sobre recortes nítidos: `'21'`→`'IH'`/`'1'`, `'4'`→`'X'`/`'B'`). Ahora está
  **OFF por default** y, cuando se activa (`--quantize`), un `filter_fn`
  cuantiza SOLO el decoder de lenguaje (`model.language_model` + `lm_head`) y
  deja la visión en float32. Además, cuantizar solo el decoder salió más lento
  que float32 en el CPU de prueba, por eso queda opt-in. CLI: `--no-quantize`
  → `--quantize`. Aplica a `GlmOcrEngine` y `JerseyIdentifier`.

- **Reparto GPU integrada + CPU, vendor-agnóstico** (`device_utils.py`, módulo
  nuevo; flag `--device` / `--no-gpu` en `clara.py`). Antes CLARA solo conocía
  CUDA (NVIDIA discreta) o CPU, y varios motores estaban clavados a `cpu`
  (RTMPose, SAM3). Ahora detecta en runtime la GPU integrada **que sea** —Apple
  `mps`, Intel `xpu`/OpenVINO, AMD/Windows DirectML, NVIDIA `cuda`— y reparte el
  trabajo con la CPU sin que el usuario configure nada (`--device auto`, default).
  Dos rutas: los modelos PyTorch (YOLO26, ViT, SAM3) corren en el acelerador y
  el resto del pipeline (asociación de tracks, homografía, analítica, encoding)
  en CPU; los modelos ONNX (VballNet, RTMPose con backend onnxruntime) reciben
  una lista de execution providers con el EP de la iGPU PRIMERO y
  `CPUExecutionProvider` SIEMPRE al final, de modo que ORT manda a CPU los ops
  que la iGPU no soporta (reparto real del grafo). Para Intel, el OpenVINO EP se
  pide con `device_type=HETERO:GPU,CPU`, que divide los subgrafos entre iGPU y
  CPU. Degrada con elegancia: si no hay acelerador o falla al inicializar (driver/
  dll), cae a CPU sin tumbar el run. Overrides por entorno `CLARA_DEVICE` y
  `CLARA_OPENVINO_DEVICE`. La iGPU Intel/AMD requiere instalar el runtime
  adecuado (`onnxruntime-openvino` / `onnxruntime-directml`, y opcionalmente
  `intel-extension-for-pytorch` / `torch-directml`); ver `requirements.txt`.
  Apple Silicon funciona out-of-the-box. `--vit-device` ahora sigue a `--device`
  por defecto (sigue aceptando override explícito). Validado offline sin
  GPU/torch/onnxruntime por `tests/test_device_utils.py` (prioridad de
  acelerador, CPU siempre último, HETERO:GPU,CPU, fallback a CPU).

- **Migración del detector a YOLO26** (`yolo11m.pt` → `yolo26m.pt`). El
  detector de personas/jugadoras de `clara.py` (`person_model`), de
  `court_motion_calibration.py` (auto-calibración por movimiento) y del
  subsistema `court/` (`analyzer.py`, `run_clara.py`, antes `yolov8x.pt`) ahora
  usan la generación YOLO26 de Ultralytics. YOLO26 es end-to-end (sin NMS) y
  hasta ~43% más rápido en CPU que YOLO11, lo que favorece el procesado offline
  de CLARA sin perder recall. El notebook de Colab (`clara_train_colab.ipynb`)
  entrena ahora sobre base `yolo26m.pt`. Requiere `ultralytics>=8.4.0` (primera
  versión con los pesos YOLO26; se descargan solos en el primer uso). Los
  modelos custom entrenados con generaciones previas siguen cargando vía
  `--ball-model` / `--player-model`.

- **Auto-calibración por MOVIMIENTO** (`court_motion_calibration.py`, módulo
  nuevo; flag `--court-motion` en `clara.py`): tercer backend de calibración SIN
  entrenar, hermano de `court_segmentation.py`. Pensado para gimnasios multiuso /
  ángulo oblicuo donde la segmentación pre-entrenada falla (la cancha sale con
  ≤6.5% del frame y las líneas de basket confunden al modelo de apariencia). En
  vez de mirar cómo se VE la cancha, deduce DÓNDE está a partir de DÓNDE se mueven
  las jugadoras: pasada ligera de YOLO26m sobre frames muestreados → punto de pie
  por jugadora → densidad 2D (umbral por percentil para tirar calentamiento/
  run-off) → huella binaria → esquinas → homografía. Reusa la geometría/QC de
  `court_segmentation` (`corners_from_mask`, `draw_qc_overlay`) y produce el MISMO
  `cal.json` (misma convención de coordenadas, así que `zone_for_court_pos` sigue
  válido), más `pixel_corners` a nivel raíz (activa el filtro de balón por imagen
  que el backend de segmentación omitía). CPU y GPU (auto-selecciona device).
  Tamaño de cancha AUTO (media 9×9 vs completa 9×18) por rectificación métrica
  desde el rectángulo (dos puntos de fuga + restricción de paralelogramo): el
  ancho es 9 m en ambos casos, el aspecto largo/corto (~1 vs ~2) discrimina.
  HONESTIDAD: la rectificación métrica requiere cámara OBLICUA (el caso de este
  gimnasio); con cámara centrada sobre el eje de la cancha el ancho es
  fronto-paralelo, el aspecto queda indeterminado y se asume FULL avisando — usa
  `--court-size {full,half}` para forzar. El snap de bordes a líneas reales
  (Hough) es opcional (`--snap-lines`) y conservador. SIEMPRE revisa el
  `cal_check.jpg`. Validado offline sin modelos por `test_motion_cal.py`
  (geometría: round-trip de homografía, zonas, aspecto métrico exacto en cámara
  oblicua, orientación).
- **ROI de jugadoras en espacio de imagen** (`clara.py`): `is_in_court()` filtra
  en coordenadas proyectadas, pero la homografía extiende el plano del piso — el
  público detrás del fondo y la banca del lado lejano se proyectan DENTRO del
  rango numérico de la cancha y pasaban el filtro. El ROI nuevo
  (`court_roi_polygon` + `point_in_polygon`) toma la huella de la cancha
  (expandida `--roi-margin` metros, default 2), la reproyecta a la imagen —donde
  esa gente SÍ está separada— y valida ahí el punto de pie de cada jugadora. Se
  dibuja en verde en `diagnostic.png` para verificarlo; se apaga con `--no-roi`.
  Unifica además las dos pruebas punto-en-polígono que había (cv2 + ray-casting)
  en una sola (`point_in_polygon`, cv2).
- **Parche del balón: filtro en PÍXELES, no por proyección** (`clara.py`): el
  balón vuela ENCIMA del piso; la homografía mapea el piso, así que un balón
  aéreo "aterriza" fuera de las líneas y el filtro viejo (`is_in_court` sobre su
  proyección) mataba ~96% de lo detectado. Ahora se filtra en píxeles contra la
  cancha-en-imagen estirada hacia arriba (`ball_valid_region`, sobre
  `pixel_corners`); `court_x/court_y` se conserva sólo como pista fiable cerca
  del piso. `filter_ball_tracks` agrupa por píxeles (salto coherente con la
  velocidad del balón) en vez de metros de cancha. Calibración vieja sin
  `pixel_corners` → cae al filtro por proyección y avisa.
- **Reconstrucción de trayectoria del balón** (`ball_trajectory.py`, módulo
  nuevo, sólo numpy/cv2): VballNet detecta ~1 de cada 3 frames; entre dos
  contactos el balón vuela en arco, así que los frames perdidos NO se adivinan —
  están determinados por el vuelo que los rodea. Se ajusta el vuelo en espacio
  de imagen (recta en x, parábola en y por gravedad) y se reproyecta a cancha.
  Los contactos se detectan como "donde una sola parábola deja de ajustar"
  (split-and-fit recursivo por residual), sin umbrales de ángulo frágiles.
  HONESTIDAD: los puntos interpolados van marcados `interp=True` y NO cuentan
  para el recall ni el score — sólo densifican la trayectoria para zonas, tempo y
  visualización. Sale en `scouting_data.json` como `ball_track_reconstructed`
  (+ `ball_track` con las detecciones reales y `ball_reconstruction`, el resumen).
- **Tasa de balón con denominador honesto** (`clara.py`): `ball_detection_rate`
  dividía frames de balón (tasa completa) entre `samples_processed` (que va con
  stride) — unidades distintas, tasa subestimada. Ahora divide entre los frames
  que el detector REALMENTE evaluó (`ball_frames_evaluated`: para vballnet,
  `total_frames // vballnet_stride`; para yolo, `samples_processed`).
- **Reporte HTML coach-facing** (`clara_report.py`): bloque de Calidad arriba
  (score + veredicto en lenguaje de coach), caveat de sobre-deteccion (avisa
  cuando hay muchos mas tracks que jugadoras esperadas y el dato por jugadora es
  aproximado), y tabla "Jugadoras seguidas" que usa los campos nuevos
  (nombre/identidad, fiabilidad, tiempo en cancha, zona principal + reparto de
  zonas %). El aviso de balon ahora recomienda VballNet. Fix: el card de balon
  leia una llave inexistente (`ball_model`) -> ahora `ball_detector`.
- **Fix Windows**: `sys.stdout.reconfigure(utf-8)` en `clara.py` y
  `clara_report.py` — el banner (┌─│ ✓ ⏳ ★) reventaba con UnicodeEncodeError en
  una PowerShell normal (cp1252). Ahora corre igual en terminal que a archivo.
- **Tests de no-regresion** (`tests/test_clara_logic.py`, stdlib unittest):
  blindan el score `tracks` simetrico, el blend de `estabilidad`, el stitch y la
  geometria. Añade `TestROI` (poligono ROI + `point_in_polygon`: dentro/fuera,
  margen, homografia singular) y `TestBallTrajectory` (relleno de huecos de un
  vuelo, reproyeccion a cancha, passthrough con pocos puntos, no-puenteo de
  huecos muertos, corte en contacto). 27 tests en total. Correr:
  `python -m unittest discover tests`.
- **Máquina de toques** (`touch_machine.py`, post-procesador nuevo; sólo numpy +
  scipy): lee `scouting_data.json` y escribe una copia enriquecida con
  `touches[]` (frame, posición, jugadora atribuida) y `rallies[]` (agrupados por
  silencio del balón). Detecta cada contacto como un pico de la MAGNITUD de la
  aceleración del balón (`scipy.signal.find_peaks`) y lo atribuye a la jugadora
  más cercana en cancha. No reprocesa el video: tuneas los umbrales y re-corres.
  Para alimentarlo, `clara.py` ahora exporta `track_samples` (serie por jugadora,
  frame a frame, en court coords) APARTE del resumen `tracks` — no lo pisa, así
  el reporte coach-facing queda intacto. `scipy` entra como dependencia opcional.
  El `_extract_tracks` prefiere `track_samples` e ignora sin reventar un `tracks`
  que sólo traiga el conteo (antes: `TypeError` con `sorted(int)`). Tests en
  `tests/test_touch_machine.py` (contrato del JSON, detección de quiebres,
  atribución al jugador más cercano, corte de rallies; corren sin el stack
  pesado de cv2/ultralytics).
- **Cache de la pasada de VballNet** (`clara.py`): la inferencia de VballNet
  (stride 1 sobre todo el video) es lo más lento del pipeline; ahora su salida
  CRUDA (coords en píxeles) se cachea a disco junto al video
  (`<video>.vballnet_cache.json`, escritura atómica). En re-corridas con el mismo
  video/modelo/stride se carga del cache y se salta la pasada — clave al iterar
  calibración o thresholds. El cache NO depende de la calibración: la proyección
  a cancha y el filtro de polígono se rehacen al cargar, así que recalibrar no lo
  invalida. Se apaga con `--no-vballnet-cache`; un cache ilegible/obsoleto cae a
  recomputar sin reventar. Tests en `TestVballNetCache`.

## v0.8.0 (2026-05-25) — Detector YOLO11 + métricas honestas para el coach

### Datos para el coach + validacion multi-gimnasio

Se corrio CLARA en 4 clips reales (3 gimnasios, media y cancha completa, 720p y
848x478) para validar que las mejoras de tracking no estuvieran sobre-ajustadas a
un solo video. Hallazgos y cambios:

- **Score `tracks` arreglado (era el ultimo sub-score que premiaba cantidad).**
  La vieja `min(30, len/esperado*30)` daba 30/30 a CUALQUIER conteo >= esperado:
  48 tracks para 6 jugadoras puntuaba 30/30 y la CALIDAD global salia
  91/EXCELENTE -> mentira peligrosa para el coach. Ahora es un ratio SIMETRICO
  `30 * min(n,esp)/max(n,esp)`: premia ACERTAR el numero de jugadoras y penaliza
  sobre-deteccion tanto como sub-deteccion. Efecto medido: WA5 (48/6) 91->65,
  test (8/6) 80->72, 174341 (21/12) 85->72, WA6 (82/12) 91->65. Todos bajan a
  "BUENO" — honesto: ninguno tiene tracking limpio por jugadora.

- **Esquema de track enriquecido para el coach** (`scouting_data.json`):
  `seconds_tracked` (el coach piensa en tiempo, no en "muestras"),
  `zone_profile_pct` (% de tiempo por zona de CADA jugadora — revela la tendencia
  posicional que el histograma global ocultaba; el "72% en A4" agregado era el
  track mas largo dominando, no el equipo) y `reliability` (alta/media/baja por
  nº de muestras, para que el coach sepa de cuales tracks fiarse).

- **`stitch_tracks` 5s/6m: validado, NO universal.** Barrido en metros sobre los
  4 clips (herramienta: el `raw_tracks.json` que se vuelca + un sweep offline,
  sin re-trackear). 5/6 es optimo donde el problema es fragmentacion (test) e
  inofensivo donde no (los demas hacen plateau). NO se cambio: no hay numero
  magico, el optimo depende del clip. Criterio anti-over-merge: el SPREAD
  espacial de cada track — si aflojar sube el spread maximo, se estan uniendo
  jugadoras distintas.

- **Modo de falla dominante = sobre-deteccion, no fragmentacion.** En 3 de 4
  clips (cancha completa o gym apretado) salen MUCHOS mas tracks que jugadoras
  (21/12, 48/6, 82/12): ambos equipos + arbitros + suplentes + publico cercano
  proyectado en cancha, y en 848x478 el ID-churn por baja resolucion. El stitch
  NO puede arreglarlo (no son fragmentos de la misma jugadora). Callejones sin
  salida verificados offline (para que nadie los reintente): filtrar tracks
  casi-inmoviles NO sirve (los extra se mueven) y subir el umbral de confianza NO
  generaliza (conf>=0.6 limpia algo en WA6 pero destruye test, que cae de 8 a 4).
  El arreglo real pediria footage de mayor resolucion, un detector de personas
  especifico de voleibol, o enmascarar zonas de publico — fuera del alcance de un
  parametro. Mientras tanto, el score honesto y `reliability` se lo advierten al
  coach.

### Tracking y métrica de calidad

Contexto: una corrida sobre `data/test.mp4` (media cancha 9×9, 108 s) producía
18 tracks "limpios" para ~6 jugadoras reales, balón ~0% y `estabilidad 1/10`.
La investigación reveló que parte del diagnóstico estaba *roto*, no solo el
tracking. Los cambios y su razón:

- **Métrica `estabilidad` reescrita** (`compute_quality_score`). La vieja era
  `media(duración_de_track) / total_de_muestras`, con 50% para sacar 10/10.
  Eso medía *presencia*, no *continuidad de identidad*, y marcaba ~1/10 hiciera
  lo que hiciera el tracker (jugadoras que entran/salen nunca promedian 50% del
  clip). Peor: **peleaba contra la sub-métrica `tracks`** — más fragmentos subían
  `tracks` (premia cantidad) y hundían `estabilidad` (baja la media). La nueva es
  un **blend 50/50**: `persistencia` (qué fracción del video duran las
  `expected_tracks` más largas, ignorando la cola de fragmentos) + `consolidación`
  (`1 - |#tracks - esperado| / esperado`, penaliza sobre-segmentar Y sub-detectar).
  El breakdown ahora expone ambos componentes. Si tocas esta métrica, recuerda:
  debe *responder* a la fragmentación, no leer constante.

- **`stitch_tracks` aflojado a `max_gap_s=5.0`, `max_jump_m=6.0`** (antes 1.5/2.5,
  pasó por 3.0/4.0). Voleibol tiene oclusiones largas (red, bloqueos) que parten
  una jugadora en varios IDs. Los valores se eligieron **midiendo, no a ojo**: un
  barrido sobre `raw_tracks.json` mostró que 5/6 baja de 14→8 tracks SIN aumentar
  el *spread espacial máximo* (4.08 m, idéntico a 3/4) — o sea fusiona fragmentos
  sin unir jugadoras distintas; a 8/8 ya colapsa a 4 (menos que las 6 reales =
  over-merge). Validado end-to-end: 8 tracks, `estabilidad 6/10`, CALIDAD 70→80.

- **`match_thresh` en `bytetrack_clara.yaml` subido 0.85 → 0.90.** OJO, la
  intuición engaña: en Ultralytics el costo de asociación es `1 - IoU` y un par
  se acepta si `costo <= match_thresh` (ver `trackers/utils/matching.py`), o sea
  **IoU >= 1 - match_thresh**. Por eso *subir* el umbral lo hace MÁS permisivo
  (0.90 acepta hasta IoU≥0.10) y reduce los cambios de ID. *Bajarlo* (p.ej. a 0.80)
  lo haría más estricto (IoU≥0.20) y EMPEORARÍA la fragmentación. No lo bajes
  "para ser más estricto" sin leer el código primero.

- **`track_buffer` subido 90 → 300** (`bytetrack_clara.yaml`). Desde que el tracker
  procesa el video completo (sin saltar frames), 90 frames eran solo ~3 s a 30 fps.
  300 (~10 s) recupera la tolerancia a oclusión que daba el modo viejo.

- **`raw_tracks.json` se vuelca al `--out`** (tracks crudos pre-cosido). Permite
  iterar los parámetros de stitch *offline* importando `stitch_tracks`, sin
  re-trackear (lo caro: ~15 min/corrida). Es la herramienta que se usó para el
  barrido de arriba.

- **Fix de etiqueta**: el campo `"raw_tracks"` del JSON reportaba el conteo
  *post-cosido* (porque `raw_tracks` se reasignaba antes de reportarlo). Ahora
  reporta el crudo real y se añade `"tracks_after_stitch"`.

- **Hallazgo de detección de balón** (no es cambio de código, es para quien corra
  esto): el modo `--ball-detector yolo` base tiene ~0% recall en voleibol y es el
  peor caso. **VballNet es obligatorio para el balón** (`--ball-detector vballnet
  --vballnet-model <.onnx>`): pasó de 0.9% a 12.9% on-court en `test.mp4`. La
  mayoría de los "tracks crudos" descartados (≈78%) son el equipo del fondo
  (inherente a media cancha) + público, no fragmentación.

### Migración del detector a YOLO11

- Detector de personas migrado de YOLOv8 a **YOLO11m** (`src/clara.py`,
  `person_model = YOLO("yolo11m.pt")`). Mejor recall en jugadoras
  chicas/lejanas/borrosas de footage de celular; menos huecos en los tracks.
- El balón en modo `--ball-detector yolo` base ahora sale de la clase COCO 32
  del mismo modelo YOLO11m.
- `clara_train_colab.ipynb`: el detector de balón custom ahora se entrena sobre
  base `yolo11m.pt` (antes `yolov8n.pt`).
- Calibración de cancha (`court_keypoints.py`) y docs actualizados a nomenclatura
  YOLO11. Los modelos entrenados existentes (`clara_balon_v1.pt`, court-pose)
  siguen cargando, pero para migrarlos de verdad hay que reentrenar sobre base v11.

## v0.7.0 — Identificación de jugadora por número de jersey

- NEW: módulo `src/jersey_id.py`. Convierte un track anónimo de ByteTrack en
  una jugadora con nombre. Lee el número del jersey con OCR (easyocr) y cruza
  contra un roster conocido. Run con `--identify --roster roster.json`.
- Diseño: **votación por track, no por frame**. El número solo es legible en
  una fracción de los frames; cada lectura de OCR se acumula como un voto
  ponderado por confianza sobre el track, y el número con más peso gana. Una
  mala lectura aislada queda enterrada por las buenas.
- **Conjunto cerrado**: solo cuentan votos por números presentes en el roster.
  Un OCR que lee un número inexistente se descarta — filtra casi todos los
  errores sin entrenar nada. Consecuencia útil: las rivales (fuera del roster)
  se quedan como tracks anónimos, que es lo deseable para scouting.
- Reusa la pose de `--pose rtmlib` cuando está disponible: hombros (5,6) y
  caderas (11,12) recortan la zona del número con precisión. Sin pose, cae a
  un recorte por proporciones del bbox.
- Preprocesamiento con CLAHE para rescatar números de bajo contraste (kit Casa
  hueso/rosa palo).
- Costo de OCR acotado por `--id-stride` (cada N muestras) y por un tope
  interno de observaciones por track (`max_obs_per_track`).
- JSON: cada `tracks[]` gana un campo `identity` con `{number, name,
  confidence, votes, weight}`; nuevo campo raíz `identified_players`.
- ADITIVO: con `--identify` apagado, CLARA se comporta idéntico a v0.6.2.
- Nuevo CLI: `--identify`, `--roster <path>` (default `roster.json`),
  `--id-stride N` (default 6). Nueva dependencia opcional: `easyocr`.
- Limitación conocida: una rival con un número que coincide con el roster se
  etiqueta mal. Mitigación: filtrar por `side` (A/B) en el reporte.

## v0.6.2 — Filtro de borde inferior (fg_at_edge)

- FIX: `classify_detection` ya no rechaza toda caja cuyo borde inferior toque el frame. El check `y2 >= frame_h - 5` descartaba CUALQUIER detección pegada al borde, asumiendo que era público cortado. En video de baja resolución (p.ej. 848x478) las jugadoras llenan buena parte del alto y muchas tocan el borde en algún frame — el filtro tiró 3699 detecciones válidas en un caso real, dejando 0 tracks y score 0/100. Ahora `fg_at_edge` solo rechaza si la caja toca el borde **y además** es grande (>35% del alto), patrón de un espectador/entrenador en primer plano. Jugadoras lejanas cuyos pies se cortan un poco se conservan; si quedaran fuera de cancha, `is_in_court()` las filtra tras la proyección. Los balones tocando el borde ya no se descartan (antes: `ball_fg_at_edge`).
- Nuevo parámetro `edge_reject_height_ratio` en `classify_detection` (default 0.35).

## v0.6.1 — Filtro de horizonte & VballNet stride

- FIX: `classify_detection` ya no rechaza por banda de píxeles en torno a `court_horizon_y`. La banda fija (±5%/+10% del alto) asumía cámara casi frontal; en ángulos elevados u oblicuos rechazaba jugadoras reales (un día tiró 1911 detecciones y dejó 1 sola jugadora en pie). El filtrado válido se hace post-proyección con `is_in_court()`, que ya estaba activo aguas abajo. `court_horizon_y` sigue aceptado en la calibración para retrocompatibilidad pero es ignorado; se conservan los checks de altura/ancho relativos y el guard de borde inferior.
- NEW: `--vballnet-stride N` (default 1). Alimenta el buffer de 9 frames de VballNet sólo cada N frames del video — reduce ~N× las inferencias y el footprint de RAM del session ONNX que reventaba en clips largos. Recall baja proporcionalmente.

## v0.6 — Multimodal scouting

### New features
- **VballNet ball detector**: TrackNetV4-based motion detection. Run with `--ball-detector vballnet --vballnet-model VballNet.onnx`. ~70% recall in any gym without training. Wrapper: `src/ball_vballnet.py`.
- **rtmlib pose estimation**: RTMPose 17-keypoint extraction per player. Run with `--pose rtmlib`. Adds `torso_lean_deg`, `stance_width_px`, `knee_flexion_deg` per track. Wrapper: `src/pose_rtmlib.py`.
- **Pose sample image**: when `--pose rtmlib`, CLARA renders `pose_sample.png` with skeletons overlaid on a representative frame.
- **JSON output**: now includes `ball_detector`, `pose_mode`, and per-track `pose_stats`.

### CLI changes
- New: `--ball-detector {yolo,vballnet}` (default `yolo`)
- New: `--vballnet-model <path>` (required if `--ball-detector vballnet`)
- New: `--pose {none,rtmlib}` (default `none`)

## v0.5.1 — Bug fixes

- FIX: Quality score rebalanced. Ball detection rate of 10% no longer gives full 20/20. Now requires 50%+ for max. Copa test: 14.4% balls → 78/100 (was 94/100).
- FIX: Stability score formula corrected. 50%+ presence for max.
- FIX: Foreground filter now applied to ball detections too.
- FIX: `out.mkdir(parents=True)` for nested paths.
- FIX: Ball loop uses `cap.set(POS_FRAMES)` to skip frames efficiently.
- FIX: `zone_for_court_pos` and `is_in_court` margin consistency.

## v0.5

- Half-court mode for partial court views
- Foreground filter for spectators
- Quality score 0-100 with breakdown
- Diagnostic image showing rejected detections

## v0.4

- HTML report generator
- Topdown with zones A1-A6/B1-B6 marked
- Custom ball model support via `--ball-model`

## v0.3

- Python pipeline: YOLOv8 + ByteTrack + homography + zone analytics

## v0.1-0.2

- HTML/JS prototype
