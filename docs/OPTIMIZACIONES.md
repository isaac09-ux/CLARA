# Inventario de optimizaciones — cazadas en hardware chico

> Filosofía: CLARA corre en fierro modesto A PROPÓSITO. La lentitud es el
> microscopio: aquí duele (y se ve) lo que en una GPU grande se pagaría como
> factura invisible. Cada entrada lleva impacto MEDIDO, no adivinado.
> Referencia de hardware: Ryzen 5 5625U (6C/12T), Radeon iGPU (DirectML),
> 15.3 GB RAM, video 1080p60 ~10 min (~35k frames).

## Aplicadas (2026-07-05/06)

| # | Optimización | Antes → Después | Dónde |
|---|---|---|---|
| 1 | Tope de hilos BLAS/OMP era 2 fijo | 2-3 → 9.1 núcleos efectivos | `device_utils.setup_runtime_env` (`CLARA_CPU_THREADS`) |
| 2 | onnxruntime CPU pisaba a -directml (DML muerto) | VballNet/RTMPose de CPU → iGPU | receta en `requirements.txt` |
| 3 | OCR de jersey corría en CADA muestra (`--id-stride 1`) | id-stride 12: ~0.33 → ~1.0 fps equiv. | flag CLI |
| 4 | YOLO a imgsz 1280 en CPU | imgsz 640: ~2x en detección (vista lateral aguanta: jugadoras 200-300px) | flag CLI |
| 5 | Sin observabilidad de avance (stdout bufferizado) | `progress.json` + log flusheado — habilitó TODO el tuning | `clara.py` loop |
| 6 | Combo 3+4 sin pose | 0.33 → 2.45-2.65 fps (7-8x) | receta de runs |

## Identificadas, pendientes de aplicar

| # | Optimización | Estado | Ganancia estimada | Costo |
|---|---|---|---|---|
| 7 | `--vballnet-stride 2` (balón cada 2do frame; el Kalman interpola a 60fps) | 🟡 en `lanzar_run_optimizado.ps1`, por medir | ~15-20% | flag |
| 8 | Flujo óptico del `--track-court` cada 2do frame | ✅ APLICADA y MEDIDA en batalla: run 960+palancas dio 1.36 fps sostenidos donde 960 solo daría ~0.9 (recuperación ~40-50% del combo #7+#8+#9+#13) | ~10-15% | hecho |
| 9 | OMP 6 → 8 hilos | 🟡 en `lanzar_run_optimizado.ps1`, por medir | ~5% | env |
| 10 | Re-encode de proxies SDR a 30fps para análisis — POR VALIDAR: afecta ByteTrack/balón | ⬜ | hasta ~2x | experimento |
| 11 | GLM-OCR cuantizado | ❌ INT8 torchao YA probado en este CPU: MÁS LENTO (sin kernels INT8; cuantizar visión rompe OCR — ver jersey_id.py). Camino vivo: GGUF/Vulkan en LM Studio (con Isaac) | OCR 3-5x si Vulkan | investigación |
| 11b | PARSeq GRANDE | ❌ MEDIDO 2026-07-07: acepta 6.7% vs 4.4% del small — GLM carga con ~95% igual; ahorro 1.5% (389→383 s/100 crops). La palanca real: GLM-Vulkan o selección de crops en línea | — | descartada |
| 12 | Batch de crops OCR (hoy uno por uno) | ⬜ scoped | menor | `jersey_id` |
| 13 | VballNet FP16 para iGPU DML (INT8 no acelera en 780M-class, sin S8S8) | 🟡 convertido (`*_fp16.onnx`, 144KB), veredicto pixel-a-pixel pendiente | balón ~1.5-2x en iGPU | hecho conversión |

## Qué cambia con hardware grande (anotado, NO es la respuesta a la lentitud)

- GPU discreta: YOLO/SAM/GLM a GPU → runs de ~6h pasan a ~20-30 min.
- Los ítems 1-9 SIGUEN valiendo ahí: son eficiencia estructural, no parches
  — en GPU se traducen en más streams paralelos / menor costo por partido.

## Método

1. Medir con `progress.json` (fps efectivos) antes y después de cada palanca.
2. Un cambio a la vez; validar calidad (dorsales/toques/quality_score) además
   de velocidad — velocidad que degrada datos no es optimización.
3. Documentar aquí con números; lo no medido no se anota como logro.


## Hallazgo condicional (2026-07-07)

- imgsz 640 es seguro SOLO con bbox mediana >220px (vistas cercanas: Tokio 7.8 y Kyoto 6.4 jugadoras simultáneas de 6 esperadas). En vistas de tilt alto degrada cobertura (Athenas 5.0, GoldenCUU 4.0) — MEDIDO: +27% detecciones a 960. Regla: medir bboxes del video antes de elegir imgsz. Athenas/GoldenCUU quedan candidatas a re-run a 960.

## A/B PP-OCRv5 vs cascada (2026-07-07, medido — PR #67)

Sobre 90 crops reales (embudo Tokio): PARSeq 49ms / PP-OCRv5 79ms / GLM
2,634ms por crop. Consistencia por track: GLM es el ÚNICO que converge fuerte
(t8: '44'×4/9, conf de los '44' en 0.753-0.998 — el conf 1.00 de ese track
es de un '26' ERRÓNEO en el primer crop; el "conf 1.00" del mensaje del
commit 85a9d43 es impreciso, el crudo manda); PP-OCR da confianzas 0.14-0.35
en crops difíciles y discrepa de GLM donde importa. VEREDICTO: PP-OCR NO
reemplaza la cascada ni mejora el pre-filtro (49→79ms sin ganancia de
convergencia). La palanca del OCR sigue siendo GLM→Vulkan/GGUF o selección
de crops de calidad en línea. Crudos: out/scout_134010/ppocr_ab_test.json.

## Regla de paro GLM por acuerdo entre crops (2026-07-11, medido OFFLINE)

Simulación sobre el mismo JSON (cero GPU, cero llamadas nuevas): parar GLM
tras k lecturas consecutivas idénticas en el track.
- k=2: ahorra 28/90 llamadas (31%) pero VOLTEA 3/10 veredictos (t8 caería
  en '266', 1643 en '99', 636 en '6') → NEGATIVO, no usar.
- k=3: ahorra 6/90 (7%) con 0 veredictos cambiados → seguro pero marginal.
Lección: la conf por crop NO discrimina (los crops engañosos de t8 van al
INICIO con conf 0.98-1.00); el paro tiene que ser por ACUERDO, y aún así
la ganancia real está en presupuestar/ordenar crops por legibilidad antes
de gastar GLM, no en cortar la cola. Producción hoy (src/jersey_id.py):
tope de 12 escaladas GLM por track (max_strong_per_track), sin regla de
paro — la urna cierra en resolve(). Crudos: out/scout_134010/ppocr_ab_test.json.

## Prototipos de canibalización (2026-07-09, medidos)

- **volleyball_analytics (YOLOv8 6 acciones)**: NEGATIVO en nuestro footage —
  0 detecciones de acción sobre frames de toques reales (full-frame Y crops,
  conf hasta 0.05). Brecha de dominio fatal: broadcast profesional cerrado vs
  amateur lateral ancho. Camino C2 real: fine-tune con footage propio
  (VolleyVision como cantera) o juez visual post-GPU. El gamestate (VideoMAE
  957MB) queda SIN probar (mismo riesgo, costo CPU alto).
- **sportsreid OSNet_x1_0 (re-id, checkpoint SoccerNet)**: DIRECCIONAL pero no
  concluyente — la #21 de Kyoto-p1 vs p2 da la similitud MAS ALTA de todos los
  pares (0.614, rank 1/6) pero el margen sobre el mejor control (0.575, la #1
  del mismo equipo) no supera el umbral prerregistrado (+0.05). Causa: el
  uniforme domina el embedding; distinguir COMPANERAS es lo dificil. El modelo
  si corre comodo en CPU (2.2M params). Siguiente palanca: seleccion de crops
  por CALIDAD (grandes/quietos, como reid_offline) + matching por mejor-par en
  vez de media-de-medias. Script: scratchpad/proto_reid_cruzado.py.

## Sustrato biomecánico — hallazgos de la aduana (2026-07-12, medidos)

Cadena construida: pose quirúrgica en toques (2,635 poses/12min) → vocabulario
v1 (4 métricas geométricas) → ADUANA de doble compuerta (momento: dist balón
<=1.5m; identidad: OSNet rank-1 vs galerías por dorsal). En Athenas purgó 95
momentos muertos + 24 cuerpos ajenos de 273 contactos.

Hallazgos que definen el techo actual:
1. La atribución de identidad al contacto es el eslabón débil (QC de VANESA:
   esqueletos perfectos sobre cuerpos equivocados) — la aduana lo mitiga pero
   deja pocas muestras verificadas (galerías requieren conf>=0.7).
2. SESGO DEL DETECTOR DE TOQUES: por umbral de aceleración, ve contactos
   DUROS; la colocada (el toque más suave) queda sub-representada — VANESA
   acomodadora dio 16% manos-arriba en verificados y NO es error de pose ni
   de timing (probado en ±5 frames): es la muestra. El vocabulario mide
   "contactos detectables", no todos. Camino: fusión de audio (onsets suaves)
   o deflexión de trayectoria del balón para recuperar toques suaves.

## Partido 2026-07-12 en el gimnasio naranja (medido en batalla)

- **Fusión audio→toques: NEGATIVO en este gimnasio.** Auto-descalificada
  (`offset_unreliable`, peak_z 1.85, 132 onsets): paredes negras + eco no
  dan correlación audio/video estable. 0 confirmados, 0 rescatados, 0
  contaminación del canónico — el auto-diagnóstico pagó su diseño. Camino
  para colocadas sigue abierto (acústica mejor o deflexión de trayectoria).
- **Pose quirúrgica con cámara ELEVADA: 98-99% usable, score ~0.77-0.78**
  (765 y 187 poses; 337 ms/pose). vs torneo con cámara baja: los fantasmas
  casi desaparecen — la altura de cámara es palanca de calidad de pose.
- **Refit cv2/LM de la cal (PR #80) en producción**: marcado bueno de Isaac
  (6 puntos) dio RMS 2.99-3.43 y el refit solo pudo rascar 0.01-0.02 px —
  cuando el marcado es consistente no hay nada que rescatar; el refit es
  red de seguridad, no muleta.
- **Velocidad del run**: 1.04 fps sostenidos a 960 en cancha completa
  lateral (31k y 11.4k frames) — mismo ritmo que media cancha del torneo.

## A/B Gemini vs cascada OCR (2026-07-12, medido — 90 crops del embudo)

Gemini `flash-lite-latest` sobre los MISMOS 90 crops de ppocr_ab_test.json,
dos brazos: CIEGO (crop por crop, mismo examen que los locales) y JUEZ (los
9 crops del track + las lecturas de PARSeq/GLM en el prompt). Crudos:
out/scout_134010/gemini_ocr_ab.json.

- Tiempos: Gemini 1,498 ms/crop (red incluida) vs GLM 2,634 local — 1.76x.
  Leyó algo en 58/90. Costo: centavos (free tier con paciencia de 429).
- Calidad ciego: EMPATE SUCIO con GLM — cada uno engañado distinto por los
  mismos crops. El JUEZ con contexto corrige a su propio ciego (t876:
  ciego 7 → juez 4, alineado con PARSeq 5/9).
- REVELACIÓN (ojo humano sobre los crops de t8): el dorsal vive tapado por
  el cabello y los crops traen CUERPOS AJENOS — el '26' conf 1.00 es de la
  compañera; y '44' NO existe en el roster de Tokio (foto 2026-07-12):
  el "44 convergencia fuerte de GLM" era casi seguro la #4 leída doble.
  PARSeq (mayoría 4) tenía razón y nadie le creyó.
- VEREDICTO: ningún motor arregla crops contaminados — tercera confirmación
  independiente de que el techo es LEGIBILIDAD, no el motor. El roster
  cerrado mata los '44'; el crop multi-cuerpo es la herida real (palanca:
  filtrar por un-solo-torso antes de gastar OCR). Gemini: no reemplaza la
  cascada; candidato a JUEZ de casos difíciles post-run.
- Operativo cloud: los alias `-latest` son la puerta estable del free tier
  (2.5-flash-lite directo da 404 'no longer available'); checkpoint
  incremental por crop o el rate limit te quema el experimento (pagado con
  ~100 llamadas perdidas).

## Careo del JUEZ DE VIDEO (2026-07-14, medido — Gemini flash-lite sobre clips)

Diseño: 15 CONTROLES (clips de 3s centrados en toques detectados) + sondas
HONESTAS (balón a <=1.5m de jugadora SIN toque detectado en ±1.5s — la
exclusión iguala al clip; la v1 con exclusión de ±0.5s fugaba toques vecinos
al clip y se corrigió). Crudos: out/scout_20260712_p1/careo_juez_video.json.

- SENSIBILIDAD: 14/15 controles confirmados (93%), clasificación sensata
  (saque/recepción/colocada/ataque coherentes con seq_in_rally).
- SONDAS: 7/7 con contacto según el juez — TODOS eventos a >1.5s de
  cualquier toque registrado. 2 COLOCADAS (f9775, f15710; frames
  consistentes a ojo: balón sobre zona de colocadora) + 5 duros.
- HALLAZGO MAYOR: el detector de aceleración pierde MÁS de lo documentado —
  no solo colocadas: ataques y saques enteros (f7305 verificado a ojo:
  balón en vuelo post-remate sin registro). Sospecha: huecos del ball-track
  sobre las ZONAS NEGRAS del piso naranja (riesgo fichado al ver la cancha).
- Costo: ~37 clips × ~1-3s de API, centavos. 3.2s/clip de latencia.
- VEREDICTO HUMANO (Isaac, 2026-07-14): 2/2 contactos suaves REALES
  confirmados (1 colocada de ABA + 1 pase de la líbero que el juez llamó
  colocada) — contact/softness FIABLE; la etiqueta de acción es APROXIMADA
  (nivel heuristic_seq, declararla así en la integración).
- VEREDICTO: el juez de video FUNCIONA como auditor post-run quirúrgico
  (Python elige ventanas de sonda; el juez dictamina; el humano verifica
  muestras). Pendiente de diseño: cómo entran sus hallazgos al enriched
  sin romper la frontera dura (candidato: touches con label_source=
  'video_judge' + verificación, como los heuristic_seq).
- RESUELTO (2026-07-15): diseño por panel 3×3 en docs/touch_video_fusion.md
  e implementado como touch_video_fusion v0.1 + video_judge v0.1. El
  candidato original (emitir label_source='video_judge') se DESCARTÓ en el
  panel: LUCIA ir.py:702-704 asciende cualquier label presente a señal
  fuerte e ignora el label_source entrante — v0.1 no emite label; la acción
  viaja como sustrato vjudge_action (reservado para v0.2 coordinado).

## Integración del juez de video (2026-07-15, medido — touch_video_fusion v0.1)

Implementación del diseño (docs/touch_video_fusion.md): los hallazgos entran
como filas source='video_recovered' con track_id=null, tras 3 candados
fail-closed (run_mismatch, sensitivity_low por partido, verificación humana
de muestra s/n/d). El juez NUNCA descarta; sin label ni contact_confidence.

- NO-REGRESIÓN byte a byte REAL: touch_machine (rama nueva, sin flag) sobre
  scouting_data.json de p1 → enriched IDÉNTICO al canónico de 637 toques
  (sha256 8524e2e36caac58b, régimen 750f5464fa0a0398). Divergencias: cero.
- EQUIVALENCIA de selección: video_judge.py reproduce EXACTAMENTE las 7
  sondas del careo histórico (f2395/6010/6405/7305/8310/9775/15710) y ahora
  propaga el sustrato que el scratchpad tiraba: ball_court_x/y + candidatos
  (p.ej. f2395: track 9 a 0.34 m) → vjudge_nearest_* en la fila recuperada.
- 35/35 tests (candados, contrato de fila, invariante toque_idx, anti-doble
  conteo ±0.2s, max_add, idempotencia por window_id). De paso: los 2 tests
  end-to-end de touch_machine llevaban rotos desde la regla dura del bloque
  run (2026-07-12) — fixtures sin `run`; reparados y declarados.
- Bug cazado en auto-revisión (los agentes de revisión chocaron con el
  límite de sesión): el resume del checkpoint conservaba el dictamen pagado
  pero TIRABA la marca review de Isaac — una ventana 'd' (dudosa) re-entraba
  a la fusión tras reanudar. Además: si el lote crece tras un --review, la
  human_verification previa se INVALIDA sola (el gate valida lotes, no
  ventanas sueltas).
- El careo_juez_video.json histórico NO es fusible (sin audited_run_id ni
  candidatos): para fusionar p1 se re-audita con video_judge.py (centavos).
- Revisión adversarial (2ª pasada, 17 agentes con repro ejecutable): 10
  raíces confirmadas, todas corregidas — candado enriched_mismatch (el
  run_id no cambia al re-correr con otros flags; el sha del enriched
  auditado ahora SÍ se verifica), anti-doble-conteo por VENTANA DE
  SELECCIÓN (±1.5s, no ±0.2s: un audio-recover a 0.5s de la sonda duplicaba
  el contacto), ventanas derivadas del fps real (90f fijos rompían la
  exclusión a 120fps), clips segregados por run+fingerprint del video,
  resume que re-intenta errores 429, review con checkpoint por respuesta y
  marcas 'n' previas contando en el veredicto del lote.

## ESTRENO del juez de video en p1 (2026-07-16, medido en vivo)

Flujo completo auditoría → review humano → fusión, pagado y verificado:

- Auditoría: 22 ventanas (15 controles + 7 sondas — la selección determinista
  reprodujo EXACTAMENTE las 7 del careo histórico). Sensibilidad por partido:
  13/15 (86.7%) — pasa el gate ≥0.8; NOTA: el careo histórico dio 14/15 y
  esta corrida volteó f13488 a falso negativo → varianza real del alias
  gemini-flash-lite-latest entre corridas; el gate por partido existe
  exactamente para esto.
- Candado en vivo: fusión SIN review → sample_not_verified, 0 filas, 637
  toques byte-intactos, diag declarado. "El código procesa, Isaac decide"
  demostrado con datos reales.
- Review humano (Isaac, por chat con --marcar): 5/5 contactos reales (2
  colocadas + saque + 2 remates). MATIZ DE ISAAC en f6010: contacto real
  pero BALÓN MUERTO (pase antes del saque, no jugada) — el juez acertó el
  contacto y erró el contexto. El diseño lo declara solo: f6010 quedó SIN
  rally_id (cayó entre rallies), la marca de balón-muerto es la AUSENCIA de
  esa clave. LIMITACIÓN FICHADA: las sondas no distinguen juego de balón
  muerto (balón cerca de jugadora es el único criterio); los consumidores
  deben tratar video_recovered sin rally_id como contacto fuera-de-jugada.
- Fusión real (a archivo de estreno, canónico intacto pendiente de decisión
  de Isaac): reliable=True, 7 recuperados → 644 toques; las 2 colocadas
  invisibles (f9775, f15710) YA EXISTEN en un enriched con procedencia
  completa (vjudge_*, candidato espacial, human_verified=true). El hueco de
  colocadas del detector tiene su primer parche medido.
- El review interactivo no tiene stdin en sesión de Claude Code → nació
  --marcar: veredictos en batch POR LA HERRAMIENTA (reviewer+fecha), clips
  vistos por chat. El checkpoint por respuesta pagó su diseño en el primer
  intento (interrupción sin pérdida).

## Careo de jueces: MiMo v2.5 vs Gemini flash-lite (2026-07-18, medido)

Hallazgo previo del sondeo (scratchpad/sondeo_openrouter.py): Muse Spark de
Meta DESCARTADO con fail-fast real (403 "only available in the United
States" desde México); el endpoint DIRECTO de Xiaomi (api.xiaomimimo.com,
el mismo del narrador de LUCIA) SÍ acepta video → mini-careo de MiMo como
juez sobre las 22 ventanas del estreno de p1 (scratchpad/careo_mimo_juez.py,
costo ~medio centavo, crudos en out/scout_20260712_p1/careo_mimo_juez.json).

- MiMo: sensibilidad 10/12 (83%, pasa el gate raspando) · sondas 6/7 (perdió
  f7305, el remate verificado a ojo) · etiquetas de acción RUIDOSAS (llamó
  'reception' a la colocada f9775, 'block' a f15710, 'attack' al saque) ·
  3/22 respuestas rotas aun con max_tokens de razonador · ~14s/clip.
- LECCIÓN de plomería: mimo-v2.5 es RAZONADOR — con max_tokens=300 el
  pensamiento se come el presupuesto y el content llega vacío (19/22 rotas
  en el primer intento); presupuestar >=2000.
- VEREDICTO: SUPLENTE calificado, no destrona al titular (Gemini flash-lite:
  87%, 7/7, estable, 3s/clip). Valor real: respaldo operativo en cuenta ya
  fondeada y proveedor independiente de Google.
- PERLA: los errores de ambos jueces NO se traslapan — MiMo vio bien f13488
  y f16134 (los falsos negativos de Gemini, incluido el histórico de ambas
  corridas). Un ENSAMBLE de dos jueces recuperaría los falsos negativos de
  cada uno. Fichado para v2 del careo triple post-León.

## Liga de jueces (2026-07-18, medido — careo multi-modelo sobre p1)

Con $5 de OpenRouter (Isaac) + cuenta Xiaomi + key Gemini: 5 jueces más
medidos con LA MISMA VARA del titular (22 ventanas del estreno; crudos en
out/scout_20260712_p1/careo_or_juez.json y careo_35flash_nativo.json):

| juez | vía | sens | sondas | nota |
|---|---|---|---|---|
| flash-lite (TITULAR) | nativa | 13/15 87% | 7/7 | estable, 3s/clip |
| nemotron-omni-30b | OpenRouter GRATIS | 12/13 92%* | 4/6 | *3/22 rotas |
| mimo-v2.5 | Xiaomi directo | 10/12 83% | 6/7 | suplente |
| gemini-3.5-flash | NATIVA | 8/15 53% | 5/7 | REPROBADO |
| gemini-3.5-flash | OpenRouter | 7/15 47% | 3/7 | reprobado + submuestreo |
| qwen3.5-flash | OpenRouter | n=1 falló | — | 88 s/clip, fuera |

- HALLAZGO 1: el "líder de video" (3.5 Flash, I/O 2026) REPRUEBA nuestro
  gate por 30+ puntos INCLUSO por API nativa — su hermano chico lo dobla.
  Tercera confirmación del patrón PARSeq-grande/GPT-5.6-OCR: más nuevo y
  más caro ≠ mejor en el nicho; solo el careo lo sabe.
- HALLAZGO 2 (tubería): OpenRouter entrega ~200 tokens de video por clip
  (≈1 frame) vs ~700-1000 del API nativo/Xiaomi — medir SIEMPRE la vía,
  no solo el modelo ("el balón está suspendido en el aire" = dictamen
  sobre una foto).
- HALLAZGO 3 (el gordo): los errores de flash-lite (f13488, f16134),
  nemotron (f27026, f2395, f7305) y mimo NO SE TRASLAPAN. Unión
  flash-lite + nemotron-GRATIS = 15/15 controles. El ensamble de 2 jueces
  pasó de idea a caso medido — v2 del juez de video.
- Gasto total del careo: ~$0.25. gemma-4-31b:free se saturó (429 eterno);
  completado por la vía de PAGO del mismo modelo (~1 centavo):
  | gemma-4-31b-it | OpenRouter pago | 11/15 73% | 6/7 | 0 rotas, REPRUEBA |
  Cachó f13488 (el fallo del titular) pero falló 4 controles. IMPLICACIÓN:
  73% es el TECHO del linaje Gemma-4 con video completo → el careo del
  12B QAT local (frames) queda DESPRIORIZADO: difícilmente pasa el gate
  que su hermano 2.6× más grande reprueba. El candidato local serio sigue
  siendo Cosmos-Reason1-7B (afinado para juzgar video, post-León).
- Tubería OpenRouter: OK para gemma/nemotron (~600-800 tokens de video);
  el submuestreo (~200) fue específico del proveedor de Gemini ahí.
- KIMI K3 por FRAMES (imagen-only, 8 fotogramas): clavó la colocada f9775
  que 3.5 Flash falló con video completo — tubería de frames VALIDADA
  (habilita jueces imagen-only), pero K3 como juez NO conviene
  (~$0.02-0.04/clip por razonamiento a $15/M + 45-70s/clip).

## Cinco ocurrencias de modelos de texto (2026-07-18, todas medidas)

Lote paralelo pre-nacional (scripts en scratchpad/, crudos junto a cada uno):

1. **Auditor de secuencias (Python determinista, 0 LLM)** — 6 reglas de
   voleibol sobre rallies. VEREDICTO MATIZADO: las reglas intra-rally solas
   cubren 1/7 de las sondas confirmadas del juez; con la regla de FRONTERAS
   entre rallies: 7/7, pero gruesa (20 ventanas, ≤30% precisión). El
   selector espacial de video_judge sigue más quirúrgico (7/7 en 7). Camino:
   COMPONER — fronteras+gaps como ranking encima del filtro espacial. BONUS:
   41 ventanas 'misma_jugadora consecutiva' en p1 = lote de sondas jamás
   explorado. p1: 123 anomalías; p2: 54. Tests 5/5.
2. **Parser de rosters 100% LOCAL (gemma-4-12b-qat)** — 15/16 dorsales y
   15/15 nombres en rosters sintéticos; distractores ignorados. El único
   fallo: '#1' encimado a líneas de bracket leído '11' (la lección
   dorsal-dígito-doblado reaparece en papel). LATENCIA BRUTAL en esta
   máquina: 8.5-15 MIN por imagen (fierro grande: segundos). Usable para
   León con --confirmar humano; pendiente foto real.
3. **Contra-plan adversarial (Ultra genera, Super refuta)** — corrió
   end-to-end sobre Kyoto: 5 recomendaciones, 1 SOSTENIDA, 4 DÉBIL, 0
   refutadas. HALLAZGO MAYOR: el generador INVENTÓ dorsales (#9, #12
   inexistentes) y el refutador NO lo cachó — lo detectó la auditoría
   DETERMINISTA de código. LLM-vs-LLM no basta: el contra-plan necesita su
   propio narration_is_grounded (checador de citas por código) antes de
   usarse en León. El patrón LUCIA se confirma fuera de LUCIA.
4. **Analista longitudinal (bundle lucia.db → Ultra free)** — la
   confirmación más limpia de la doctrina jamás medida: citas DIRECTAS del
   bundle 61/62 correctas (98%); cifras que el modelo CALCULÓ él mismo:
   4/13 (31%). El LLM copia bien y calcula mal — 'el LLM no calcula' deja
   de ser doctrina y pasa a ser dato. Fix: precomputar TODA agregación en
   el bundle. Plomería: nemotron tokeniza español/markdown a ~2.1
   chars/token (no 4) — presupuestar 2× al estimar contexto.

5. **Careo de narradores (MiMo vs Super vs Ultra, vara =
   narration_is_grounded)** — 9/9 narraciones (3 jugadoras Kyoto × 3
   modelos) con CERO violaciones de grounding en los tres: el rol de
   narrador está COMMODITIZADO cuando los facts y el prompt de producción
   mandan. La vara no coronó calidad (empate limpio); coronó costo y
   latencia: nemotron-super :free narra igual de grounded que MiMo, GRATIS
   y 2× más rápido (8.5s vs 14.2s). Producción no cambia (MiMo funciona y
   ya está cableado); Super/Ultra quedan como respaldos VALIDADOS a $0.
   Crudos: scratchpad/careo_narradores_resultados.json.

## Careo del ADIVINO (2026-07-16, medido — NEGATIVO)

¿Un VLM anticipa a dónde saldrá el ataque viendo el clip HASTA el contacto
del acomodo (+0.2s, sin ver el ataque)? Diseño falsable: 15 jugadas de p1
con acomodo y ataque medidos; zona de red (cercana/centro/lejana, orientación
derivada de corr(img_y, court_x)=+0.55 del propio partido); verdad = tercio
court_x del contacto de ataque (seq 3). Crudos: out/scout_20260712_p1/
careo_adivino.json; script: scratchpad/careo_adivino.py.

- ADIVINO (gemini-flash-lite): 5/15 = 33% — EXACTAMENTE azar. Nunca predijo
  'centro' (0/15) contra 5 centros reales; sesgo fuerte a 'cercana' (10/15).
- Baseline moda local: 6/15 (40%). El único predictor que ha ganado al azar
  sigue siendo la FRECUENCIA MEDIDA (Kyoto 75-89% al tercio derecho en 2
  partidos de torneo — scratchpad/predictor_acomodos.py, 2026-07-15).
- VEREDICTO: la anticipación táctica NO está en el VLM barato con este
  diseño (n=15, un partido, zonas gruesas, sin baseline humano — límites
  declarados). La predicción de acomodos con evidencia vive en las
  frecuencias longitudinales (Minerva) alimentadas por touch_video_fusion +
  el nacional. Cierra el arco del veredicto de Cosmos: los world models
  tampoco eran el camino; los datos propios sí.

## Careo relámpago: Grok 4.5 como juez de video (2026-07-20, medido)

Contexto: lanzado 2026-07-08 ("clase Opus" según xAI, $2/$6 vía OpenRouter),
Isaac pidió probarlo YA. No acepta video en OpenRouter (input: text, image,
file) → corrió por la TUBERÍA DE FRAMES del sondeo Kimi (8 frames a 640px
por ventana), la misma que usaría cualquier juez imagen-only (Cosmos-Reason
local incluido). Vara completa de p1: 15 controles + 7 sondas. Crudos:
out/scout_20260712_p1/careo_grok_frames.json; script:
scratchpad/careo_grok_frames.py.

- **Grok 4.5 (frames): sens 10/15 · sondas 3/7 = 13/22 (59%)** · 0 rotas ·
  $0.21 total · ~25s/dictamen (con ~1,100 tokens de razonamiento cada uno).
- Falló f16134 (el control que solo el titular con thinking high acierta) y
  f9775 (la colocada, 2 veces: sondeo + careo). SÍ vio 3 colocadas soft
  (f6405, f7305, f15710) — la tubería de frames no es ciega a los toques
  suaves per se.
- Referencias: titular gemini-3.1-flash-lite --thinking high = 22/22 pleno
  (vía clips); MiMo directo 83% (clips); 3.5-flash 8/15 (reprobado).
- VEREDICTO: 6ª confirmación de que el precio/hype no predice el nicho — el
  "clase Opus" de código queda a 59% donde el flash-lite barato saca pleno.
  Sin asiento. CAVEAT declarado: frames ≠ clips; para aislar el costo de la
  tubería, FICHADO para careo v3: correr al TITULAR por frames (mismo
  modelo, dos tuberías) — si el titular por frames también cae, la tubería
  carga la culpa; si no, es el modelo.

## A/B imgsz 960 vs 1280 en video estabilizado por relevo (2026-07-21, NEGATIVO medido)

Contexto: seg2 de Kioto-Halcones (posición B de SportCam, con zooms) warpeado
al ancla ancha. Run a 960: ball 71.4% pero 0 tracks limpios (680 crudos,
mediana 6 muestras, bbox mediana 106px — bajo el umbral "mediana <220px").
Hipótesis: subir imgsz recupera a las jugadoras chicas.

- **1280: detecciones ×2 (17,731 vs 8,710) — el recall de DETECCIÓN sí sube.**
- **Pero tracking igual de pulverizado: 1,133 crudos, mediana 6, 0 limpios.**
  bbox mediana 101px (bajó: el 1280 caza gente aún más chica, corre la mediana).
- Costo: 6.96h (0.77 fps) vs 4.1h (1.31 fps) — +70% de tiempo para 0 tracks.
- LECCIÓN: imgsz arregla recall, NO arregla resolución que el warp tiró. El
  ancla ancha de un segmento con zooms encoge a las jugadoras por debajo de
  lo trackeable; la palanca correcta es la RESOLUCIÓN DEL LIENZO, no la del
  detector. Rutas fichadas: (a) re-estabilizar a ancla más apretada que aún
  contenga la cancha (cal se transforma algebraicamente, sin re-marcado) o
  (b) crop+upscale de la región de cancha antes de detectar.
- seg1 (posición A, sin zooms fuertes: bbox 202px) NO sufrió esto: 73 tracks.
  El contraste 202px→73 tracks vs 101px→0 tracks acota el umbral real de
  tracking en este régimen entre 101 y 202px.

## Careo de SUCESIÓN del juez (2026-07-21, medido) — los herederos REPRUEBAN

Contexto: Google lanzó gemini-3.6-flash y gemini-3.5-flash-lite ("token-
efficient, lower-cost", email a Isaac 2026-07-21). El titular del juez es
gemini-3.1-flash-lite pineado → el reloj de deprecación corre. Careo
inmediato en la vara de p1 (22 ventanas, modo @high del titular), API
nativa, checkpoint acumulado en careo_gemini_chidos.json:

| modelo | sens | sondas |
|---|---|---|
| **gemini-3.1-flash-lite@high (titular)** | **15/15** | **7/7** |
| gemini-3.5-flash-lite@high (heredero del nombre) | 7/15 | 5/7 |
| gemini-3.6-flash@high | 6/15 | 3/7 |
| (referencias: 3.5-flash 8/15 · 3-flash-preview 10/15 · pro-latest 6/15) |

- El heredero DIRECTO del nombre (3.5-flash-lite) rinde PEOR que su hermano
  grande reprobado. El 3.6-flash empata con el peor juez medido (pro-latest).
- 7ª confirmación: precio/novedad no predicen el nicho. La generación
  "eficiente" nueva pierde exactamente la retención multi-frame que el juez
  necesita.
- PLAN DE SUCESIÓN (cuando deprequen al 3.1): (a) sostener 3.1 pineado
  mientras exista; (b) ensamble flash-lite+nemotron omni :free (unión 15/15
  ya medida); (c) juez LOCAL (Cosmos-Reason1-7B, careo v3 post-León) =
  soberanía, sin reloj de deprecación ajeno. NO migrar dentro de la familia
  Gemini sin careo que lo gane.

## Adenda careo por frames: Kimi K3 = "el juez tartamudo" (2026-07-21, medido)

Lanzamiento oficial de kimi-k3 (2.8T, visión nativa, $0.30/M in cacheado ·
$15/M out). Misma vara por frames que Grok (22 ventanas de p1), checkpoint +
1 retry. Crudos: out/scout_20260712_p1/careo_frames_kimi-k3.json.

- **sens 8/15 · sondas 4/7 · ROTAS 8 (36%) · costo $0.71** (2 pasadas).
- El dato fino: cuando CONTESTA, acierta 12/14 (86%) — mejor tasa que Grok
  (59%) e incluye colocadas suaves (f6405/f7305/f8310). Pero ENMUDECE
  reproduciblemente (2 pasadas, mismas ventanas): se hunde en su propio
  razonamiento hasta agotar max_tokens y devuelve vacío — sesgado a las
  ventanas DIFÍCILES (f9775 la colocada, f15710, f27026). Mismo vicio
  medido el 2026-07-18 (1,997/2,000 tokens pensando, content=None).
- VEREDICTO: inaceptable como juez operativo (mudez del 36% concentrada
  donde importa; a $15/M cada mudez cuesta más que un dictamen del titular).
  FICHADO para ensamble v2 post-León: probar `reasoning_effort: low` (la
  perilla que el propio vendor documenta para esto) — si arregla la mudez
  conservando el 86%, sería tercer voto de calidad.

## El techo de FOV del ancla apretada (2026-07-21, NEGATIVO medido — 3er punto del bracket)

Rescate seg2b: re-estabilizar al ancla más apretada que contuviera los
puntos de cancha (t=484, escala x1.46, relevo 99.9%) + run a 1280 (7.04h).
Resultado: **ball_rate 23.8% (vs 71.4% con ancla ancha), bbox mediana 95px,
0 tracks** — PEOR en todo.

- CAUSA: el criterio de selección del ancla validó cobertura del PISO
  (puntos marcados de la cal) pero no del AIRE. El voleibol vuela: el balón
  sale del encuadre apretado constantemente (ball_rate se desploma) y las
  jugadoras clipean en los bordes (menos detecciones, bboxes truncadas).
- LECCIÓN: la "escalera de escala por ancla" tiene TECHO DE FOV — el
  criterio correcto habría sido proyectar el ball_track medido (71.4% de
  posiciones) al ancla candidata y exigir ~95% dentro de cuadro; con ese
  criterio la escala viable queda ~x1.1-1.2 → bbox ~115px, aún bajo el
  umbral de tracking. CONCLUSIÓN: el eje ancla no alcanza; la palanca real
  para segmentos con zoom es CROP-REGION en detección (procesar la región
  de cancha a resolución efectiva mayor, cal intacta) — fichada post-León.
- Bracket de tracking en régimen estabilizado (3 puntos): 95-106px → 0
  tracks · 202px → 73 tracks. El umbral vive entre 106 y 202; sin datos
  intermedios aún.
- Estado seg2 (set 2 parcial de Kioto-Halcones): queda en tier BALL-ONLY
  con el run de ancla ancha (ball 71.4%): rallies/tempo sí, identidades no.
  Honesto y declarado; el set 1 (seg1) está completo y cerrado.


## Identidades SIN tracks: OCR sobre detecciones crudas — y auditoría de caídas con clamp (2026-07-22)

El régimen chico mató los tracks de Hormigas, pero raw_tracks.json conserva
las detecciones con bbox + court_x/y proyectados. El "como sí":

- Selección lado cercano (court_y≥9, en cancha) con diversidad temporal
  (12 ventanas × 2 bboxes más altas), torso 12-55% de la bbox, upscale ×3.
- 48 crops (segE/segC, h 268-593px) → gemini-3.1-flash-lite como OCR
  multi-jugadora (todos los dorsales legibles por crop, color + texto).
- **44 avistamientos de números del roster Kyoto en blanco (2,4,6,11,16,18,
  21,23), cero naranjas** → mapeo lado↔equipo RESUELTO sin tracks: Kioto =
  cercano en los 4 segmentos (la cámara sigue a Kioto). Bonus: #18 en
  LAVANDA ×2 (jersey de líbero). Costo: ~48 requests de flash-lite.
- Límite honesto: segA/B no tienen detecciones EN cancha en raw_tracks
  (todas bench/grada, mediana court_x≈-6) — el acantilado de detección se
  comió a las jugadoras chicas ANTES de ByteTrack; ahí el mapeo salió por
  inspección visual de frames (#21/#16 CHIHUAHUA cercanas).

Auditoría del reporte ball-only que esto destapó:

- Las "caídas" v1 NO acotaban a cancha: proyecciones de balón AÉREO
  (court_y hasta 174) contaban como "cercano/der". Solo 30-47% eran
  en-cancha. Lección: **todo conteo por zona lleva clamp a
  [-0.5,9.5]×[-0.5,18.5] — el piso valida la proyección, el aire no**.
- Convención court_y≥9=cercano verificada por física en los 4 segmentos
  (img_y mediana de caídas cercanas 890-997 vs lejanas 680-730).
- El hallazgo SOBREVIVE y se afila: set 1 carga centro-der de Kioto
  (196 caídas, cierre 67% der), set 2 volteo a izq 97% (59/61). Presión
  total 344 vs 62 (5.5:1) sobre la cancha de Kioto.


## Tracking por COLOR de la líbero + scoreboard como fuente de verdad (2026-07-22)

Teoría de Isaac ("la líbero es inconsistente") testeada sin tracks, con dos
técnicas nuevas del tier ball-only:

1. **Localización por color**: el jersey de líbero (lavanda, hue~155 S30-95)
   es una firma HSV única en cancha → máscara + blobs tamaño-jugadora + pie
   estimado (fondo del blob + 1.2×alto) + proyección con la **H del run
   recuperada por RANSAC de las correspondencias img↔court del ball_track**
   (las cals de los out dirs fueron refiteadas post-run y NO reproducen la
   convención almacenada — err 1-108m; la H recuperada: 1-2cm). Rendimiento:
   posición de la líbero en 40-79% de las muestras, QC visual verificado.
2. **Scoreboard SportCam como estructura del partido**: crops del overlay
   inicio/fin por segmento + mosaico cada 15s → corrigió la segmentación:
   segA+B+E = SET 1 completo (3-5→20-25), segC = interludio (~150s de
   warmup que contaminaba los conteos) + inicio del set 2 (muere en 3-5).

Hallazgo táctico (Hormigas): la carga NO fue a la líbero — fue al espejo.
Set 1: líbero en izq, muertes centro-der 86% (cierre: dist mediana líbero↔
muerte 7.0m). Set 2: líbero a centro, muertes izq 15/16. OCR de la
defensora más cercana a cada muerte: **#16 en la zona de muerte 7 veces en
5 caídas del cierre del set 1** — la castigada tiene dorsal. El pipeline
completo (crops → OCR → cruce) costó ~110 requests de flash-lite.

## R0 crop-region: gates NEGATIVOS en Hormigas — y el pivote a detector-input (2026-07-22)

Preflight del rescate crop (plan R0) sobre segA/B/E de Kioto-Hormigas, con
la validación aérea instituida tras seg2b:

- **El balón usa TODO el ancho**: p99_x = 1879-1885 de 1920, máximos 1906-1912.
- **Jugadoras en los bordes**: border_touch_ratio 3.8-5.4% (gate < 2%).
- Ventana resultante = frame completo → **gain de detector 1.00x. El crop no
  tiene de dónde cortar en estas posiciones de cámara** (cancha ancha, poco
  zoom — el caso que los gates de tiles anticipaban).
- Valor del preflight: 5 minutos de cómputo evitaron 9 horas de re-runs
  destinados al mismo 0. Los gates pagan.

PIVOTE (misma teoría, otra palanca): la métrica rectora es
bbox_px_DETECTOR_INPUT = bbox_fullframe × (imgsz sobre 1920):
- intentos previos: 110px con imgsz 960 → 55px input (muerto); con 1280 →
  73px (muerto). Nadie ha probado input ≥ 90px en estos partidos.
- **Sonda en curso**: segE full-frame con imgsz 1920 → input = 110px nativo =
  el punto dulce de seg1 (202px con 960 = 101px input). Costo 4× por frame
  (~3h el segmento corto). Si da tracks: teoría validada y la decisión pasa
  a ser costo (imgsz alto) vs tiles (R2). Si no: tiles directo.



## Sonda imgsz-1920: veredicto — y la resurrección de segE/segC (2026-07-22)

La sonda terminó (3.6h para 92s de video, vía tarea programada tras 3
muertes de proceso en background). El A/B en segE trajo DOS sorpresas:

1. **El disco corrigió a la memoria**: segE @960 ya tenía 28 tracks
   filtrados y 6 identidades — la cola nocturna con cals refiteadas revivió
   segE (bbox real 193px, input ~96px) y segC (63 tracks). El "0 tracks en
   los 4 segmentos" era un dato viejo arrastrado por resumen de sesión.
   **Lección: verificar el estado en disco antes de actuar sobre hechos
   resumidos.** Los muertos reales son segA/segB (110px, bench-only).
2. **A/B segE 960 vs 1920**: input 96→178px dio 28→32 tracks filtrados,
   calidad 75→71, MENOS identidades (6→2), mismo ball 85.2%, a costo ~6×.
   **NEGATIVO para upscaling en segmentos sanos**: pasado el umbral de
   entrada, más resolución no compra nada. Bracket refinado: input ≤73px
   muerto · ≥96px sano. El rescate de segA/B (110px full) a imgsz 1920
   costaría 40-50h/segmento → **tiles (R2) confirmado como el camino** para
   régimen muerto; el primer bloque `regime` R1 en producción clasificó
   "ok" correctamente.

Estreno de producción del juez endurecido (PR #90) sobre los resucitados:

- segE: controles 5/10 · sondas 0/2. segC: controles 6/10 · sondas 2/8.
- Contra 30/30 de seg1-Halcones: **los toques de régimen chico-marginal son
  ~50% verificables — el juez como aduana de tier funcionando**: segE/segC
  quedan en tier "tracks+identidades+balón" con toques BAJO REVISIÓN
  (review de Isaac pendiente para el veredicto fino).
- Operativo: schtask esquiva al asesino de procesos background (4 intentos:
  3 muertos como hijos de sesión, 1 completado como tarea); el Add-Content
  del wrapper no escribe en contexto schtask (bitácora por run.log).


## Pose quirúrgica sobre los toques del nacional: NEGATIVO medido — y el cuello real es la ATRIBUCIÓN (2026-07-23)

Pregunta de Isaac: ¿corrimos pose sobre los toques? No — receta estándar sin
`--pose`, gate espacial en fallback bbox. Ruta quirúrgica ejecutada esa
noche (RTMW-dw-l-m WHOLEBODY-133, manos/pies, modo performance): pose SOLO
en las muestras que el gate casa (±0.3s del toque, 2 vecinas), inyectada a
raw_tracks (backup .pre_pose), atribuciones bbox-rechazadas RESTAURADAS para
re-evaluación justa, touch_gate standalone encima. ~103 poses, minutos de
cómputo vs 6-8h del re-run completo.

- **Veredictos: sin cambio neto.** seg1 (sombra, canónico intacto): 0
  cambios. segC: 0 (los 19 rechazos bbox re-cayeron con keypoints). segE: 1
  (suspect→reject). El gate bbox-only ya decidía bien a nivel veredicto —
  la pose afina ratios (contactos reales quedan a 0.05-0.06 estaturas) y
  confidences, no decisiones. **Pose sobre toques: fichado como mejora de
  precisión fina, NO como palanca del 5-6/10 del juez.**
- **El hallazgo que sí importa: la ATRIBUCIÓN es el cuello.** Toques sin
  jugadora: seg1 40% · segE 69% · segC 68%. En régimen chico-marginal los
  tracks ralos dejan al balón sin candidata a ≤3m — el juez confirma ~50%
  de controles porque la mitad de lo "medido" es ruido de atribución, no
  porque falten keypoints.
- Bug fichado de paso: clara `--pose rtmlib` se auto-rechaza (guarda de
  proveniencia: rtmlib sin `__version__`); fix pendiente vía
  importlib.metadata. El run A/B completo de segE+pose murió ahí.
- Datos quirúrgicos con proveniencia propia: bloque `pose_quirurgico` en
  los enriched (modelo, versión rtmlib, poses, fecha).


## Careo del ADIVINO: el VLM no ve el futuro — 5/15, puro azar (2026-07-23, NEGATIVO medido)

La otra mitad del experimento de predicción (fichada 2026-07-15, corrida al
llegar la key): gemini-3.1-flash-lite ve el clip HASTA el contacto del
acomodo (+0.2s, sin ver el ataque) y predice la zona de red del ataque.
15 jugadas K1-like de p1 (Kyoto-Tokio), 100% falsables contra el seq-3
medido: **adivino 5/15 (33%) = azar de 3 zonas, DEBAJO del baseline moda
local (6/15)**. Sesgo claro a "cercana" (10/15 de sus apuestas).

Veredicto: la anticipación NO vive en el VLM — vive en la estadística
longitudinal (predictor v0: Kyoto 75-89% al tercio derecho). El rol
"adivino VLM" queda descartado; el predictor estadístico es el titular
del futuro y LUCIA su casa.


## Noche de calidad (directriz "mejor calidad a costo de tiempo"): segC pagó, segE en su techo, y el techo REAL de la atribución tiene nombre (2026-07-24)

Re-runs nocturnos con pose balanced + --min-track-samples 8: segE a 960
(57 min) y segC a **1280** (4h49m; su input estaba al filo: 92→114px).

- **segC: la palanca correcta.** Tracks 63→79 (+25%), atribución NETA
  post-gate 40→57 (+42%, los rechazos del gate cayeron de 19 a ~5),
  identidades mucho más ricas (+4, +16, +18, +23×2). Re-ingerido a LUCIA
  (Kyoto 43 / Hormigas 36 tracks vs 38/25 del run viejo).
- **segE: plano** (attr 17→16, +2 ids distintas −2 otras) — ya estaba en su
  techo a 960; el bracket predijo bien. NO se re-ingirió (el canónico queda).
- **OCR dorsal-por-toque** (165 toques de segE+segC): 29 con dorsal confiable
  (~18% — espaldas/oclusión limitan). Señal: la líbero #18 aparece tocando
  7 veces (recepción) — coherente con su rol.
- **El techo real de la atribución, con nombre**: subir tracks +25% movió la
  atribución solo del 21→30%. La causa estructural es que touch_machine
  atribuye en COORDS DE CANCHA y el balón en contacto vuela a 2-3m — su
  proyección de piso cae a metros de quien lo tocó (mismo fenómeno que
  motivó touch_gate en píxeles). **Palanca fichada: atribución en ESPACIO
  DE PÍXELES** (balón img vs bbox/pose), no más fuerza bruta de tracking.
- Gotcha del flujo LUCIA: `etiquetar-dual` procesa TODOS los pendientes del
  video — el enriched viejo pisó al hp8 en la misma pasada; se forzó por
  store.ingest_rival_match directo. Para upgrades: purgar/etiquetar el
  pendiente correcto, no el video entero.
- El asesino de procesos también caza schtasks (estab s1c) → defensa
  definitiva: granularidad por unidad + reintento con éxito verificable en
  disco (los 9 segmentos de Bizutec salieron así).


## Dos techos rotos en un día: CAL AUTÓNOMA y atribución en píxeles (2026-07-25)

**1. Cal autónoma (pedido de Isaac: "diseña una cal que puedas sacar tú").**
Arquitectura de 3 escalones: retrieval de la biblioteca de anclas marcadas
(ORB + transferencia) → imantación de líneas ICP (snap de las líneas del
template proyectadas a las líneas blancas REALES, refit RANSAC, ×3 iter) →
gates automedibles (calce de líneas ≥85%, residuo ≤2.5px, ojo propio en
overlay). POS2 de Tokio-Bizutec: **calce 91%, residuo 1px, cero clicks
humanos**; clara la aceptó con refit RMS 0.12px y los 3 segmentos POS2
corren en producción con ella. Best-of-frames vence oclusión (s1f 84→89%).
Contrato aprendido a golpe: la cal necesita court_size_m y pixels_per_meter
o clara la rechaza. POS1 (cancha lejana/chica) resiste: imán cae en mínimo
local (franjas de pasillo/cancha vecina, ~67%); pendiente el sistema de
VOTOS multi-propuesta (idea de Isaac) + init VLM (timeouts en 1er intento).

**2. Atribución en ESPACIO DE PÍXELES (PR #94)** — la palanca fichada ayer,
ordenada por Isaac hoy ("intenta hacer esto de una vez"): rescate de toques
huérfanos por distancia balón→silueta en píxeles (varas del gate, ratio
≤0.9; el rescate propone, el gate dispone). Medido: **hp8_segC 33%→85%
atribuidos (gate real 6→79, 3.1% caídos) · h_segE 31%→85%**. Default court
byte-idéntico. Pendiente declarado: validación no-circular con el juez de
video (el gate comparte geometría con el rescate).


## Cal autónoma v2: certificado honesto — qué resuelve, qué rechaza y qué delega (2026-07-25)

Directriz de Isaac ("hazla lo más precisa que puedas") ejecutada en
`scratchpad/cal_autonoma.py` (graduable a src/ post-León):

- **Ridge consciente de PERSPECTIVA**: el ancho esperado de la tape (5cm ×
  escala local de la H) manda — de cerca 30px, de lejos 3. Mata al
  distractor de franjas de pasillo y corrige el bug v2-temprano que
  rechazaba las líneas verdaderas del campo cercano (ancho fijo 14px).
- **Snap subpixel** (centroide ponderado del perfil, muestreo bilineal 0.5px)
  + consistencia por LÍNEA progresiva (RANSAC por línea, laxa al arrancar y
  estricta al cerrar — estricta desde iter 0 estrangula el arranque) +
  región de confianza adaptativa (tope de salto ∝ mediana de offsets) +
  pulido LM + sistema de VOTOS multi-init (idea de Isaac).
- **Benchmark contra las cals HUMANAS** (9 perturbaciones × 3 anclas):
  reveló que la verdad humana solo calza 51-70% en anclas close-up
  ocluidas — el umbral de auto-aceptación (85%) es MÁS estricto que el
  estándar humano. En close-ups el refinador aún no converge, pero
  **0 falsos aceptados en todos los intentos fallidos**: el sistema
  rechaza y delega, nunca traga basura.
- **En producción**: POS2 Tokio-Bizutec (91% calce, 1px) + cals derivadas
  s1e/s1f/ra (88-89%) corriendo la cola real; clara las aceptó con refit
  RMS 0.12px. **Frontera declarada**: POS1 (vista lejana multi-cancha,
  3 arquitecturas medidas: encadenado 67%, VLM-init con timeouts, v3 26%)
  queda en MIRA humano — 1 cal de Isaac por partido difícil en vez de
  todas: el cuello humano bajó ~75%.


## LA REFORMA JUDICIAL (2026-07-25/26): la pregunta de Isaac que volteó el sistema de careos

Arrancó con curiosidad ("¿de verdad reprueban o calificamos mal?") y terminó
en refundación. Cronología de hallazgos, todos medidos:

1. **Control nunca hecho**: el titular por la tubería de frames de los
   retadores → pierde 4-6 pts (el handicap es TEMPORAL: el contacto cae
   entre fotogramas; frames HD 960×12 no ayudaron a nadie).
2. **Isaac miró los frames** ("no veo nada") → se detectó que el contrato
   PROHIBÍA decir "no sé" y que el apostador "siempre-sí" sacaba 15/22.
3. **Isaac auditó los 15 controles en clips nativos** (tras un fps-gate mío:
   clips cortados a 30fps en video de 60 — ronda anulada y re-cortada):
   **8/15 controles eran CHATARRA** (red, agarrado, botes, patadas, nada).
   La "verdad del detector" estaba podrida a la mitad.
4. **Las 7 sondas auditadas**: 4/7 contenían RALLIES ENTEROS con acomodos
   que touch_machine nunca midió — el hueco de recall del detector,
   cuantificado con verdad humana. Y el titular NO confabulaba en ellas:
   veía colocadas reales (4/6 de sus "set" eran verdad).
5. **Batería v3 final: 22 ventanas, 11 JUEGO / 11 CHATARRA** (balance que
   mata todo exploit de prior), pregunta PRECISA de toque de juego,
   verdad 100% humana (Isaac, clip por clip).

RESULTADOS (vara vieja → humana-flat → humana-thinking, misma tubería HD):

| juez | vieja | flat | think |
|---|---|---|---|
| gemini-3.5-flash-lite | 7/15 "REPROBADO" | **18/22** | 15/22 |
| qwen3.8-max-preview | 8/22 "reprobado" | 17/22 (CHATARRA 11/11) | 16/22 |
| gemini-3.6-flash | 6/15 "REPROBADO" | 16/22 | — |
| grok-4.5 | 13/22 | 15/22 | — |
| titular 3.1 (frames) | 18/22 | 14/22 | 14/22 |
| titular 3.1 (VIDEO, prod) | "22/22" | **11/22 = moneda** | — |

VEREDICTOS:
- **La sucesión se invierte**: 3.5-flash-lite (flat, sin thinking = más
  barato) es el mejor juez por frames; qwen3.8 subcampeón con chatarra
  perfecta — ENSAMBLE complementario natural (uno fuerte en JUEGO, otro
  perfecto en CHATARRA). Los "reprobados" eran honestos; la vara vieja
  premiaba seguirle la corriente al detector.
- **El thinking NO compra discriminación en frames** (flat ≈ think en los
  3 medidos) — esfuerzo alto solo para video nativo si acaso.
- **La corona 22/22 del titular era artefacto** de la pregunta literal
  ("¿hay contacto?" — agarrar el balón ES contacto) + sesgo al sí. En su
  DESCARGO: en producción su sí-a-todo recupera las colocadas reales de
  las sondas (4 buenas de 7) y el review humano ya filtraba el resto — el
  diseño con humano-en-el-lazo estaba compensando sin saberlo.
- **Pendiente declarado**: examen v3 en VIDEO nativo (modalidad de
  producción) antes de mover el pin del juez de producción; para careos
  por frames y etiquetado del dataset Gemma, el pin nuevo es 3.5-lite
  flat + qwen3.8 de segundo lector. n=22: diferencias de ±2 son ruido;
  las brechas grandes no.
- La batería (scratchpad/vara_v3_verdad_humana.json) es el examen de
  titulación heredable — cada etiqueta con firma de cancha de Isaac.


## Cierre de la reforma: trono decidido y examen v4 documentado (2026-07-26)

El pendiente declarado arriba se saldó: examen v3 en VIDEO nativo +
thinking sobre la bateria humana dio 3.5-flash-lite 18/22 (0 rotas) vs
titular 3.1 10/22 (CHATARRA 1/11, 6 rotas) - careo ganado en AMBAS
modalidades. gemini-3.5-flash-lite es el juez de produccion (PRs #95/#96:
prompt v3 con visibility + MODELO_DEFAULT). Retadores posteriores:
glm-5.2 = maquina-de-NO perfecta (0/11 JUEGO, 11/11 CHATARRA = 11/22 =
apostador ciego, 8a confirmacion de la regla del nicho); qwen3.6-flash
7/22 y ademas colgado 3h a media bateria (resistencia rota).

El protocolo completo para medir CUALQUIER modelo nuevo quedo documentado
en docs/EXAMEN_JUECES_V4.md: las 7 rondas (filtro de CV, bateria humana
balanceada, preguntas trampa, honestidad calibrada, consistencia,
diagnostico vocacional y jornada de resistencia), tabla vigente, fichas
de posicion y arnes con comandos. Regla eterna: nadie asciende sin careo
ganado; nadie se descarta sin ficha de posicion.


## El caso del "asesino de procesos": RESUELTO (2026-07-26/27)

Un año de lore en una noche de forense. El asesino que mataba corridas
de día (y jamás de noche), que cazaba hasta schtasks y no dejaba rastro,
por fin tiene expediente completo:

**Descartados con evidencia** (todos verificados en logs de Windows):
batería (la laptop llevaba una semana entera en AC sin dormir — aunque
las tareas SÍ tenían el gatillo StopIfGoingOnBatteries armado de fábrica,
nunca disparó), suspensión, logoff, reinicios, crashes (0 WER), OOM
(0 eventos), Defender (0 detecciones), triggers suicidas (IgnoreNew),
fratricidio de scripts propios (0 kills en los .ps1), RAT/remoto
(solo sesión de consola, 0 listeners, 0 eventos RDP).

**La evidencia que cerró el caso**: dos muertes en días consecutivos a
la MISMA hora de reloj (~15:15 y ~15:21) con duraciones de corrida
distintas (5h vs 53min) = asesino por horario, no por duración. La tarea
"Task Manager\Interactive" de Windows (se dispara al abrir el
Administrador de Tareas) corrió a las 15:23:14, a ~1 min de la muerte
estimada por velocidad de pared (0.85 u/s). Y los timestamps de los
mensajes de Isaac muestran que AMBAS muertes caen exactamente dentro de
huecos de 20-30 min entre sus mensajes — estaba en el escritorio,
esperando respuestas largas, con la laptop al 100% de CPU sintiéndose
trabada. Reflejo natural (y post-RAT, hasta correcto): Administrador de
Tareas → python desconocido comiéndose 8 núcleos → finalizar tarea.

**El veredicto**: el asesino era el reflejo humano ante una máquina que
se siente muerta. La culpa era NUESTRA por correr al 100% con prioridad
Normal. Sin motivo no hay crimen.

**Fixes aplicados**:
1. **DOCTRINA: todo python pesado corre BelowNormal** (lanzar con
   start /b /wait /belownormal dentro del cmd; los hijos heredan la
   clase). Misma velocidad con máquina sola; cede el paso al humano.
   Aplicado en caliente al run vivo y al script de la cola.
2. Gatillos de batería removidos de las 13 tareas CLARA en reposo
   (pistola cargada para León si algún día se desconecta el cargador);
   la cola en ejecución se parchea al terminar.
3. La nana (watchdog 30 min) queda permanente — ahora sabemos de quién
   nos protege.
4. Lecciones de forense Windows fichadas: el log del Task Scheduler viene
   DESHABILITADO (habilitarlo requiere admin; sin él no hay actas de
   defunción de tareas); el venv python.exe es un lanzador (0 CPU) y el
   intérprete real es hijo del Python312 base — no confundir con doble
   corrida; run.log en append preserva los cadáveres de corridas
   anteriores (la última línea de progreso fecha la muerte).


## Estreno del examen v4 el mismo día: ling-3.0-flash (noticia → ficha en 1 hora) (2026-07-26)

Isaac encontró la noticia (Ant Group, 124B MoE, hype de agentes) horas
después de documentar el examen. Protocolo aplicado tal cual:

- **R1**: OpenRouter lo lista `:free` pero SOLO TEXTO → eliminado para
  juez sin gastar un centavo. 9ª confirmación de la regla del nicho
  (benchmarks de agentes/código no hablan de nuestro core de visión).
- **R6 (diagnóstico vocacional de texto, $0)**: narrador 3/3 sin
  violaciones de grounding (vara de producción de LUCIA); **refutador-
  trampa 3/3 invenciones cazadas con 0 falsas alarmas — PRIMER modelo
  que la pasa** (el hueco medido 2026-07-18: ningún LLM cazaba
  invenciones, solo el código); analista longitudinal con 15/15 citas
  puntuales exactas PERO 3/4 composiciones de agregados falsas (casó el
  freeball total-de-equipo con el total sin-dorsal — números reales,
  relación inventada). 0 mudez en 5/5, latencias 3-15s.
- **Ficha**: sin rol de visión; narrador de respaldo; candidato SERIO a
  refutador/QA (puesto vacante) condicionado a trampa dura (invenciones
  en prosa + composiciones cruzadas — exactamente el error que su propio
  modo analista comete) y maratón R7. Anexo nuevo en EXAMEN_JUECES_V4.md.

Lección de proceso: del TikTok a la ficha con evidencia en ~1 hora y $0.
El examen documentado funciona como se diseñó.


## La trampa dura del refutador: MiMo caza lo que nadie — y el ensamble hace 8/8 (2026-07-27)

Siguiente episodio del estreno del examen v4 (pedido de Isaac: "córrele
la trampa dura y mídelo contra MiMo"). Reporte en prosa corrida con 6
mentiras plantadas de las clases difíciles (composiciones cruzadas de
agregados, invento sutil, misatribución de dorsal, agregado falso, n
falso) + 2 falsedades accidentales del redactor (superlativos que
resultaron falsos contra el bundle) = 8 falsedades reales.

- **mimo-v2.5: 6/8, 0 falsas alarmas** — cazó TODAS las plantadas,
  incluidas las 2 composiciones cruzadas (números reales casados mal),
  la clase que ningún modelo había cazado desde que se midió el hueco
  (2026-07-18). Y con elegancia de contrato: no recalculó (el bundle lo
  prohíbe), señaló la relación inventada. 55s (razonador).
- **ling-3.0-flash: 6/8, 0 falsas alarmas** — 4 plantadas + los 2
  superlativos falsos que MiMo ignoró. Ciego EXACTAMENTE a las
  composiciones cruzadas: su propio vicio de analista. 9s y gratis.
- **Ensamble Ling+MiMo: 8/8 con 0 falsas alarmas.** La doctrina del
  panel (complementariedad > campeón único) se repite en texto igual
  que en los jueces de video (3.5-lite JUEGO + qwen3.8 CHATARRA).

La corazonada de Isaac sobre MiMo ("caza cosas que nadie más") pasó de
intuición a medición. El puesto de refutador/QA (vacante desde el
2026-07-18) tiene por fin plantilla candidata: Ling primera pasada
rápida, MiMo lector profundo. Pendiente antes de producción: R5
(consistencia) y R7 (maratón). n=1 por modelo, declarado.


## La redención del mudo: kimi-k3 hace 8/8 SOLO en la trampa dura (2026-07-27)

Pedido de Isaac: "¿y Kimi?". El reprobado de R1 en visión (mudez 36%,
sin ficha en la tabla de jueces) resultó ser el MEJOR auditor de texto
medido: 8/8 en la trampa dura — las 6 mentiras plantadas MÁS los 2
superlativos accidentales que ni MiMo ni el marcador automático habían
contado. 0 falsas alarmas, 86s, ~$0.07.

Calidad de auditor, no solo puntería: sumó los componentes de la tabla
por-partido para PROBAR la composición cruzada ("los freeball sin dorsal
suman 494 = 76+216+61+141" — suma multi-término correcta, la clase donde
los LLM fallaban 69% el 07-18) y auditó con precisión sub-frase (en
"#18 medida en 3 partidos y sus 10 toques todos freeball" marcó lo falso
Y defendió lo verdadero de la misma oración).

Lecciones: (1) la doctrina "nadie se descarta sin ficha de posición"
pagó su primera gran dividenda — el mudo de visión era el orfebre de
texto; (2) la mudez de Kimi era del CONTRATO JSON-sobre-frames, no del
modelo; (3) plantilla del puesto de refutador/QA: kimi-k3 titular
candidato, ensamble Ling+MiMo como alternativa $0. Pendiente R5/R7.
Tabla completa en EXAMEN_JUECES_V4.md (anexo texto).


## R5 del refutador: Kimi perfecto ×3, MiMo pierde su superpoder al barajar (2026-07-27)

Consistencia sobre la trampa dura (pedido de Isaac): reporte A repetido
+ reporte B con las MISMAS 13 afirmaciones en otro orden. Tres corridas
por auditor:

- **kimi-k3: 8/8 en LAS TRES corridas, 0% flip, 0 falsas alarmas** — las
  6 plantadas y los 2 superlativos, siempre. R5 aprobada con score
  perfecto. Solo le falta R7 (maratón) para la silla de producción.
- **ling: núcleo perfectamente estable** (4/6 idénticas ×3, 0% flip)
  pero sus cacerías bonus de la corrida 1 (superlativos) no volvieron a
  aparecer. Estable con techo conocido: barrido rápido gratis.
- **mimo-v2.5: 33% flip** — cazó L1/L2 (composiciones cruzadas) dos
  veces en el reporte A y las PERDIÓ en el barajado; a cambio, cazó en B
  el superlativo que había ignorado en A. La inconsistencia del
  refutador LLM (hallazgo genérico del 07-18) ahora tiene nombre y
  apellido. Su titularidad real (narración en LUCIA) queda intocada.
- Corolario: el ensamble "Ling+MiMo 8/8 a $0" NO sobrevivió R5 — en el
  reporte barajado ambos fallan las mismas dos (unión 4/6). La
  redundancia solo suma si los errores no están correlacionados con el
  ORDEN del documento.

Plantilla final: kimi-k3 candidato único consistente a refutador/QA.
Tabla completa en EXAMEN_JUECES_V4.md (anexo texto, sección R5).


## Ascenso: kimi-k3 TITULAR de refutador/QA — y la regla que lo hizo posible (2026-07-27)

Decisión de Isaac: titular de una vez (careo ganado: trampa dura 8/8 en
las 3 corridas de R5, 0% flip, 0 falsas alarmas, único consistente);
R7 (maratón) fichada post-León. Pin aplicado en el arnés del contra-plan
(MODELO_REFUTADOR = moonshotai/kimi-k3, ~$0.07/llamada). MiMo conserva
su titularidad de narración en LUCIA; Ling queda de barrido rápido $0.

Y la revelación de diseño: Isaac confesó que todo este arco (fichas de
posición, la redención del mudo, MiMo medido en vez de descartado) fue
él aplicando una regla nacida en la cancha de las Chispas: **"ninguna
niña es mala, solo está mal acomodada."** El diagnóstico vocacional del
examen v4 resulta ser esa regla vuelta protocolo — el scouting de
modelos y el scouting de jugadoras son el mismo oficio. kimi-k3 (mudez
36% en frames, 8/8 impecable en texto) es su primera prueba viviente:
no era malo, estaba mal acomodado.


## R7 del contrapeso: Kimi 50/50 PERFECTAS — el titular queda blindado para lotes (2026-07-28)

Orden de Isaac ("vamos a hacer la prueba de resistencia porque vas a
sacar casi todos los lotes"). Maratón alternando reportes A/B de la
trampa dura, bloques de 25, reintentos=2 (la resistencia registra
fallas, no las esconde), kimi con guardia de créditos ($4, cortó en 50
llamadas — declarado).

- **kimi-k3: 6.00/6 de exactitud EN LAS 50 LLAMADAS** (ni una mentira
  sin cazar, ni una falsa alarma, 0 colapsos, p50 26s — más rápido que
  en frío por el cacheo del prompt). R7 aprobada con perfección; el
  titular del contrapeso queda RATIFICADO para jornada de lotes.
- **ling: 99/100 y MEJORÓ con la jornada** (4.56→5.08 por bloque, p50
  9s clavado). El barrendero gratis es un reloj también en maratón.
- **mimo: resistencia mecánica intachable** (100/100, 0 colapsos) pero
  13 falsas alarmas repartidas parejo — su ruido de puntería (visto en
  R5) es de carácter, no de cansancio. Narración intocada.

Costo total del blindaje: ~80 pesos. Antecedente de contraste:
qwen3.6-flash se colgó 3h a media batería de 22 — por eso esta ronda
existe. Acta cruda en scratchpad/r7_*.jsonl + r7_maraton.log.


## La escala de inteligencia (madrugada 2026-07-29): LUCIA completa, higiene, y el estreno DOBLE del contrapeso

Cerrada la cola 5/5 (~00:00), Isaac ordenó la escala completa. Bitácora:

1. **Lados probados, no adivinados**: OCR-de-identidades vs roster (Kioto
   = lado B en 14qm por su trío 18/16/23) + frames con mitad sombreada +
   zoom de jerseys (pantera morada = Panteras; huddle CHIHUAHUA = Osaka).
   Hallazgo de patrón: las 5 cámaras SportCam filman del lado ABA → ABA
   siempre lado B (coincide con la era Tokio-Bizutec). La sospecha de
   cambio-de-lado en 1Epg (dorsales duplicados en ambos lados) se
   descartó con 3 sondas visuales (20/50/80%): era ruido de OCR lejano.
2. **LUCIA al día: 27 equipo-partidos** — los 5 del SportCam ingestados
   por etiquetar-dual explícito (fecha 2026-07-25 declarada como techo).
   Gotcha replicado: etiquetar-dual requiere el pendiente del watcher
   (corrió a mano para 1DGc).
3. **Higiene**: fantasma Kyoto #44→#4 exorcizado (2 filas; #4 queda con
   historia coherente 4+3+42 toques). Fantasmas de Tokio #6/#16/#26
   (fuera de roster) ANOTADOS sin adivinar alias. Era-mixing: category
   está vacía en toda la db — el fix es de código (filtro por fecha en
   perfiles), fichado para luz de día; los planes de equipos nuevos no
   lo sufren (un solo partido).
4. **CAZA DEL DÍA — hecho envenenado en el contra-plan**: al parametrizar
   el arnés (--oponente), la 1ª corrida vs Sakai heredó el H1 de KYOTO
   (predictor 75/89% — encima refutado el 07-28 como sesgo de cámara) y
   el refutador BENDIJO 3 recomendaciones apoyadas en el hecho ajeno.
   Lección de arquitectura: el contrapeso NO defiende contra hechos de
   entrada podridos — la corrección del constructor de hechos es
   responsabilidad del código. H1 removido de raíz (no se reinyecta a
   NADIE hasta el desempate de cámara opuesta).
5. **Contra-plan limpio vs Sakai**: Kimi dictaminó 5/5 DÉBIL con crítica
   estadística legítima (freeball≠recepción, n=2 ataques, 1 partido).
   El sistema DICE "los datos no dan para tácticas fuertes" en vez de
   inventar — eso es el contrapeso funcionando.
6. **Estreno del PANEL (idea de Isaac, estilo Fusion): disparó a la
   primera** — R3 EN DISPUTA: ambos ven la misma falla (freeball no mide
   recepción) pero Kimi la gradúa DÉBIL y MiMo REFUTADA. La frontera de
   severidad es la zona gris que escala al humano. n=1 plan; el
   protocolo sigue (3-4 planes antes de veredicto del panel).
7. **8 planes Minerva** generados (Sakai/Tigres/Durango/Hiroshima/
   Panteras/Osaka/Orli/Kyoto) — deterministas, HTML, $0.

Costo de la escala completa: ~$0.13 (2 corridas contra-plan Kimi) + $0.


## La tarde de los descuentos: el narrador VE, Ring refuta casi gratis, y el primer OpenAI de la vara (2026-07-29)

Dos links de Isaac (colección de descuentos de OpenRouter + página de
inclusionAI) produjeron cuatro mediciones por ~$0.20 total:

1. **mimo-v2.5 en R2 de VISIÓN: 17/22 — empata el 2° lugar** con el
   MEJOR JUEGO jamás medido (10/11, supera al titular 8/11), chatarra
   7/11, $0 por API nativa. El narrador titular de LUCIA resultó tener
   los mejores ojos para toques del establo — 3ª aplicación de la regla
   de las Chispas en una semana. A 1 punto del trono (= ruido con n=22):
   RETADOR formal; pendientes R5-visión y careo en video nativo. Como
   mínimo hereda el puesto de descubridor de toques suaves (3.1 queda
   solo de maratonista).
2. **ring-2.6-1t (thinking 1T de inclusionAI) en la trampa dura del
   refutador: cobertura PERFECTA ×3 corridas** (6/6 plantadas + 3
   verdades-caducas, 0% flip, 26-32s) a 1/20 del costo de Kimi. RETADOR
   formal al puesto de refutador para LOTES; falta careo cabeza-a-cabeza
   con trampa fresca (la comparación directa quedó contaminada: Ring
   auditó contra el bundle regenerado — y de paso descubrió el BUG del
   arnés: la clave de verdad de la trampa no estaba versionada con el
   bundle; fix fichado).
3. **minimax-m3: 16/22** (JUEGO 10/11, chatarra tragona) — banca
   sensible con entrada de VIDEO barata.
4. **gpt-5.6-luna: 16/22** (5/11 JUEGO + 11/11 CHATARRA) — primer
   OpenAI medido en la vara: perfil calcado a qwen3.8 a 5× el precio.
   Honroso, sin silla.

Moraleja repetida hasta ser ley: el claim de marketing dice dónde
apuntar la báscula; la báscula decide. Y los mejores fichajes de la
semana llegaron de Isaac scrolleando — el scouting de modelos también
tiene su tribuna.


## Plan touch_machine v3, primera noche: Fase A entregada + dos negativos que enseñan (2026-07-29)

Plan aprobado con DOS revisiones línea-por-línea de Isaac (candados de
persistencia de flags, controls>=10 del gate de fusión, matching en
segundos, esquema loud-fail — todas trampas reales cazadas antes de
tocar código).

**Fase A (ENTREGADA)**: umbrales del detector como flags CLI
(--accel-pct/--min-prominence/--min-spacing-s, default None = camino
numérico EXACTO), --debug-detect, persistencia con VALOR en
touch_machine_flags + bloque touch_machine_detector (solo con
overrides), _flags_de_enriched y flags_actuales reconstruyen overrides
+ --attribution + --max-add (A-h1: sin esto un re-run de fusión perdía
rescates en silencio). Candado byte-idéntico MEDIDO: A/A fresco sha256
idéntico en p1 real + touches/touch_rallies calcados al enriched
canónico del código viejo. Suite 76/76 — incluyendo la resurrección de
2 fixtures de test_touch_gate rotos EN SILENCIO desde la regla dura del
bloque run (2026-07-12): llevaban 2 semanas sin correr de verdad.

**Fase D (sondas a escala en p1) — negativo instructivo doble**:
1. Con --probe-scope in-rally p1 solo tiene 5 sondas elegibles (pedimos
   20): el filtro de fronteras + separación es estricto. 15 clips, no 30.
2. El juez confirmó 3/5 sondas (f9775 y f15710 = las ventanas-JUEGO de
   la verdad humana ✓✓, f6405 = discrepancia con Isaac que va a review)
   PERO la fusión se negó fail-closed: sensitivity_low (controles 6/10
   = 60% < umbral del gate). Las confirmaciones quedan en findings como
   evidencia; ningún toque entró solo. El triple candado funcionando.

**Fase C (audio-recover en p1) — NEGATIVO VÁLIDO**: 139 hits de audio
pero offset audio-video no fiable (peak_z 1.85 — la correlación
onset↔toque visual no ancla). La fusión se negó limpiamente
(offset_unreliable). Documentado como diseño: sin offset confiable no
se inventan toques.

Lectura: la maquinaria de recuperación existente es MUY conservadora
por diseño — en p1 ninguna de las dos vías automáticas pasó sus propios
candados. El recall de las 4 ventanas-juego queda apostado a la Fase B
(calibración de umbrales con las etiquetas del maestro, ~10k ventanas,
ejecuta al cerrar la ola). Costo de la noche: 15 clips de juez.


## La mañana de los flagships: MiMo Pro hereda el talón familiar y Maverick completa el par de sujetalibros (2026-07-30)

Pregunta de Isaac ("¿probamos MiMo Pro? es 1T"). Primero se pagó la
deuda Maverick: **batería del examen CONGELADA** en
scratchpad/bateria_v3_congelada.json (22 ventanas inmutables) y el arnés
lee de ahí por default (CAREO_FINDINGS la sobreescribe) — el findings
vivo muta con cada corrida del juez y contaminó un examen (regla v4.1
número 2 mordiendo en vivo).

- **mimo-v2.5-pro (1T, agentes/código)**: solo-TEXTO en todas partes (la
  ficha de imagen en la página de descuentos era errónea) → su liga es
  refutador. Trampa dura: cobertura 9/9 al primer intento (6 plantadas +
  3 verdades-caducas, como Ring)... y **R5 lo reprueba con la firma
  EXACTA de su hermano**: al barajar pierde L1/L2 (composiciones
  cruzadas) y cambia flags. La fragilidad al orden es rasgo de FAMILIA
  MiMo — ni 1T la cura. Encima el más lento (110-123s). Liga de
  refutadores sin cambios: Kimi titular, Ring retador consistente.
- **llama-4-maverick, examen limpio**: 11/11 JUEGO + 0/11 CHATARRA =
  11/22 = **apostador-SÍ puro** (contact=true a las 22). Gemelo espejo
  exacto de glm-5.2 (apostador-NO). El par de sujetalibros del examen:
  los dos extremos del prior perfectamente balanceados por la batería.
  Ficha: sin silla; la sobre-corrección de Meta (de tímido Llama-2 a
  yes-man Llama-4) queda medida.
- **Descubrimiento colateral de ORO**: el catálogo nativo de Xiaomi
  trae mimo-v2.5-asr y mimo-v2.5-tts(-voiceclone/-voicedesign) — el
  stack de VOZ completo para el agente de LUCIA (STT+TTS) en los
  créditos ya pagados de Isaac. Fichado en el plan de voz.

Costo de la mañana: ~$0.11. El examen sigue barato y las fichas siguen
sorprendiendo.


## La jornada OMNI: oídos medidos, un alucinador cachado y el sordo que empató el trono (2026-07-30)

Arco completo nacido de tres preguntas casuales de Isaac ("¿mimo tiene
omni?", "¿y qwen omni?", "¿y qwen?") + un video suyo de cancha única:

1. **mimo-v2.5 ES omni** (texto+imagen+video+audio). Primer juez con
   oídos de la historia de la casa... y su examen con audio de
   POLIFORUM colapsó 17→6/22: el mic capta las 38 canchas y el modelo
   atribuye cada golpe ambiental a la jugada visible (+mea culpa: el
   prompt sesgaba a confiar en el audio). Con el video de CANCHA ÚNICA
   de Isaac (gimnasio madera ISSSTE) y prompt neutro: transcripción
   acústica GRADO SCOUT con timestamps (reverb+pisadas → thwack 0:02 →
   voces). El problema era el ambiente, no los oídos.
2. **Árbitro acústico determinista estrenado**: audio_events (DSP)
   dictamina qué sonidos EXISTEN por ventana — cachó a
   nemotron-nano-omni (:free) ALUCINANDO un silbato (0 silbatos reales)
   y validó el golpe real (t=4.66s). Patrón clave para el examen R2-O
   (tarea #15): cada ventana llevará acta DSP como clave de oídos.
3. **Los qwen del Token Plan son SORDOS pero con talento escondido**:
   su API reveló soporte de VIDEO NATIVO jamás usado. Examen inmediato:
   **qwen3.8-max en video = 18/22 (9+9, el perfil más balanceado
   jamás medido) — EMPATE con el titular**; R5: 17/22 segunda corrida,
   flip 1/22 (5%) = consistente. El handicap temporal de frames era
   real (+1 neto, +3 de JUEGO). No destrona (empate retiene al rey)
   pero el ensamble gana un co-campeón a $0 con modo video.
4. **Pregunta abierta de oro**: el titular juzga clips mp4 CON pista de
   audio — ¿Gemini ha estado oyendo sin que lo supiéramos? Control
   fichado para R2-O: batería con clips mudos vs sonoros.

Piezas nuevas: careo_mimo_omni.py (generalizado OMNI_*),
careo_qwen_video.py (dialecto video_url data-URI validado), sondas
limpias. Material: video de Isaac (3.9GB, 10min, cancha única) = la
condición "audio limpio" del examen; pidió más y HAY más. Costo total
de la jornada: ~$0.15. Las mejores mediciones siguen naciendo de la
tribuna de Isaac.

## 2026-07-31 — Fase B del plan touch_machine v3: mapa + barrido (CERRADO)

- **Mapa de huecos** (6,583 etiquetas usables, 2,126 play; poor 281 y
  NEG-borde 78 excluidas): recall 0.93-1.00 en 17/19 outs, 57 huecos
  totales. Enfermo claro: kh_seg1 (P=0.15 R=0.67). Vista `detras` la
  peor (F1 0.36 vs 0.49-0.55 laterales).
- **Barrido 5×4: NEGATIVO** — F1 plano (0.4827-0.4828 en TODA la
  malla; prominencia sin efecto). VEREDICTO: quedarse en 92/3.0. Los
  flags de Fase A quedan como perillas de emergencia, no como receta.
- **Descomposición de huecos: 57/57 pico_dormido, 0 balón-ausente**
  (detecciones crudas presentes a ±0.5s de TODO hueco). Refuta la
  hipótesis "recall del detector río arriba" para el corpus SportCam —
  gate de la escalera del detector (#17): NO subir a WASB/YOLO por
  recall de toques. (Los videos de cel/León quedan fuera de esta
  conclusión — régimen distinto, medir aparte si entran al corpus.)
- **La mina es PRECISIÓN (0.32 global)**: ~70% de ventanas disparadas
  no son juego → el filtro play/junk/none (la tarea EXACTA que la ola
  le enseña a Alba) es la mejora de producción, no más umbrales.
- Fase E del plan: NO procede (sin receta nueva que aplicar) — el plan
  v3 cierra con A ✓, B ✓ (negativo documentado), C ✓ (negativo por
  offset_unreliable), D ✓ (negativo instructivo), E n/a.

## 2026-07-31 — Lecciones de la fábrica nocturna

- **MiMo asfixiado a 300 max_tokens** (razonador: 399 parse-err) →
  AULA_MAXTOK por aula; a 2500 rinde 85%. Los errores NO reintentan
  solos (ids con error cuentan como hechas) → purga_errores_todas.py
  + repesca al cierre.
- **Créditos Gemini: 500 pesos quemados en una noche** (~5,600
  etiquetas ×12 imágenes + exámenes + 3 aulas de cierre). 2ª vez.
  Relevo qwen en octavos para el remanente. El juez de producción
  queda BLOQUEADO hasta recarga.
- **Cosecha paralela por video: 5 slots** ≈ 4-5× throughput en 6
  núcleos; cosecha real 7,502/8,041 (539 ventanas incosechables en
  bordes de video).
- **PS 5.1 + em-dash sin BOM = parse error silencioso** (flota que
  "corrió" sin correr): scripts ops en ASCII puro.
- **Acuerdo inter-maestro** (100 semillas × 3): gem-qwen 92% en
  contact/y; MiMo atípico (66-68%); acción 28-50% = barro (ventana
  ±1.5s puede contener 2 toques → acción sub-determinada por diseño).
  Verdad de y = consenso gem+qwen; acción exige consenso 2-de-3 o
  re-etiquetado burst-céntrico antes de entrenar.

## 2026-07-31 — Rival geométrico v0: NEGATIVO que refuerza el gate

LightGBM sobre 1,992 toques matcheados (features de trayectoria ±0.5s +
posición plegada por simetría), GroupKFold 5 por sesión, 5 clases:
**28-30% accuracy ≈ azar** (mayoritaria sola = 32%); block 0.00.
Dos causas apiladas, ninguna es "la física no sirve":
1. **Verdad de acción = barro** (acuerdo inter-maestro 28-50%): ningún
   clasificador —geométrico o VLM— puede medirse contra eso.
2. **Mismatch ventana↔toque**: la ventana ±1.5s admite 2 toques; el
   matcheado no siempre es el descrito por la etiqueta.
Decisiones: (a) Empleo B (acciones) BLOQUEADO confirmado — primero
reconstruir verdad (consenso 2-de-3 / bursts centrados); (b) el sanity
de alumnas se REDIRIGE a Empleo A (play/junk/none, verdad 92%); (c) no
iterar features contra ruido (timebox respetado, 2 asaltos).

## 2026-07-31 — Sanity Empleo A: qwen3-vl-8b-UD local (COMPLETO)

93 ventanas de consenso gem-qwen (25 play / 68 none; junk no sobrevive
al consenso), packs 640×12, PROMPT_V3, LM Studio local (~215s/ventana):
- **79/93 (85%)** vs vara siempre-none 73% → +12 pts de habilidad.
- **Precisión de play PERFECTA: 11/11** (cero falsas alarmas en 68
  nones). Recall de play: 11/25 (44%).
- Perfil: JUEZA CONSERVADORA — jamás inventa toques, se traga las
  jugadas no-obvias (mismo síndrome 640px de las Gemmas API).
- Implicación fine-tune: una sola chamba medible — despertar recall de
  play sin romper precisión. El "antes" queda nítido.
Pendiente de la noche: gemma-12B-UD mismo examen + batería 22 @1056.

## 2026-08-01 — Sanity Empleo A completo: las alumnas son espejos

93/92 ventanas de consenso, packs 640×12, local (Vulkan de Isaac:
gemma-12B a 176-186s/ventana, MÁS RÁPIDA que la 8B):

| | qwen3-vl-8B-UD | gemma-4-12B-QAT-UD |
|---|---|---|
| global | 79/93 (85%) | 54/92 (59%) |
| recall play | 11/25 (44%) | **24/25 (96%)** |
| precision play | **11/11 (100%)** | 24/61 (39%) |
| falsas alarmas | 0/68 | 37/67 |

Perfiles opuestos exactos: la conservadora (jamás inventa, se traga
jugadas no-obvias) vs la lanzada (caza todo, grita play de más). Cada
una con UN defecto entrenable — el "antes" ideal para el careo del
fine-tune. Fichado: cascada gemma(filtro grueso, recall 96%) →
qwen(confirmación, precisión 100%) como baseline de ensamble sin
entrenar. Caveat: verdad = consenso de maestros API (gemini+qwen
grandes); n=92-93.

## 2026-08-01 — Batería 22 @1056: la 8B local EMPATA a la MoE de 26B

qwen3-vl-8B-UD LOCAL (LM Studio, $0, ~7 min/ventana): **12/22** — mismo
marcador que gemma-4-26b-a4b (MoE 26B/4B activos) vía API, y con 8/10
fallas EN LAS MISMAS ventanas (cf4088/cf8976/cf11308/cf18102/cf25718 +
s2395/s6405 compartidas). Lectura: a 1056px el techo de esta generación
chica es ~12/22 sin importar familia/tamaño — el campeón API (flash-lite
18/22) sigue a 6 puntos. Las ventanas duras son duras para TODOS los
chicos: candidatas a análisis de qué las hace difíciles (input u
oclusión). Costo de la noche entera de exámenes locales: $0.

## 2026-08-01 — F0.1 del plan detector v3: los tres verdugos dictaminaron

Mismo día, $0, como pedía el plan. Sobre 3 videos cel del nacional
(217k frames sondeados top-5 @0.1) + ablación de 18 vuelos SportCam:

1. **Oráculo top-K: palanca DEGRADADA.** Techo de rescate 10%/11%/21%
   (cercano/lejano/mejor-encuadre): cuando el balón se pierde, el 80-90%
   de las veces NO está en el top-5 del heatmap. La selección gateada no
   es LA palanca (proxy sin GT humano — declarado; el piloto lo refina).
2. **Censo crudo: máscara de persistencia JUSTIFICADA.** 21-38% de los
   peak-1 clavados en hotspots (bancas/gradas); 72% de las rachas son
   tiempo muerto (cosméticas). Mejor encuadre = menos fantasmas.
3. **Ablación de corrupciones: EGO-MOTION es el asesino.** Jitter ±8px
   → recall CERO (wipe total, -18 pts abs). Blur/ruido/jpeg/downscale/
   squash: -1.1 a 0.0 (INOCENTES — el aplastamiento vertical, sospechoso
   #1, absuelto). Coherente con la arquitectura: detector-por-movimiento
   + cámara temblando = todo "se mueve". CAVEAT: baseline absoluto del
   harness (18%) probablemente deprimido por seek/Kalman — los DELTAS
   pareados son la señal, no el absoluto.

CONSECUENCIAS (reordenan F0.0/F1):
- El protocolo del piloto S24U manda TRÍPODE/clamp (la palanca más
  barata del plan es de captura, cero código).
- Para material handheld (nac_/celulares sueltos): pre-estabilización
  (deshake) sube de "riesgo registrado" a PALANCA PRINCIPAL de F1 —
  por encima de top-K.
- F2 (fine-tune) con augment de camera-motion queda como camino solo si
  el deshake no basta.

## 2026-08-01 (mediodía) — Ablación v2 con seek curado: veredicto de mármol

El baseline 18% de la mañana era ARTEFACTO del seek de cv2 (±1-2 frames
de desembarco; diagnostico_seek.py: 0/16 con seek vs 16/16 secuencial).
LECCIÓN PERMANENTE: para GT de posición, lectura secuencial SIEMPRE
(cv2.set solo para ventanas anchas tipo packs).

Tabla v2 (18 vuelos, 372 frames pareados, baseline real):
original 86.8% · blur -3.0 · ruido -0.3 · jpeg -0.5 · downscale -0.8 ·
squash -0.0 (ABSUELTO) · **jitter -82.8 → 4.0% (ANIQUILACIÓN)**.

VballNet es un detector de 87% que el temblor de mano vuelve de 4%. El
ego-motion no es un factor: es EL factor. Confirma el reordenamiento de
F1 (deshake palanca #1) y el protocolo del piloto (TRÍPODE innegociable).

## 2026-08-02 (noche) — RESCATE del video de mayo: dos correcciones mías

Isaac propuso que el 1.1% de balón del `20260529_195308.mp4` fuera
simplemente una CLARA vieja (procesado ~mayo; la calibración geométrica
nació el 20-jun). A/B pareado de 3 brazos con el VballNet de HOY sobre
los mismos frames (5 segmentos, 600 inferencias por brazo):

| brazo | detección |
|---|---|
| A original (sin tocar) | **405/600 = 67.5%** |
| B estabilizado | 372/600 = 62.0% (-5.5) |
| C estabilizado + recorte a cancha | 288/600 = 48.0% (-19.5) |

**1. ISAAC TENÍA RAZÓN: era el código viejo.** Mismo video, mismos
frames: 1.1% (mayo) → 67.5% (hoy). El video nunca estuvo roto — son
40 min recuperables. IMPLICACIÓN GRANDE: cualquier run viejo con
métricas malas debe re-medirse antes de descartar el material.
(Nota: `clara_version` sigue clavado en "0.8" desde entonces — esa
cadena NO sirve para fechar runs; usar el hash/fecha del artefacto.)

**2. MI HIPÓTESIS DEL ENCUADRE: REFUTADA.** Recortar a la cancha
QUITA 19.5 puntos, porque corta el aire por donde vuela el balón.
El protocolo decía lo contrario por 3 horas; ya está corregido con
esta evidencia.

**3. CAVEAT a la ablación del 08-01 (ego-motion "asesino"):** este
video tiene temblor medido de 25.7 px de mediana (segmentos de hasta
109 px) — muy por encima de los ±8 px que en la ablación tiraron el
recall a 4% — y aun así detecta al 67.5%. La ablación usó jitter
ALEATORIO cuadro a cuadro; el movimiento real es un paneo SUAVE que el
modelo tolera. Conclusión corregida: **lo letal es el ruido incoherente
de alta frecuencia, no el movimiento de cámara en sí**. El trípode
sigue siendo buena práctica, pero "deshake como palanca #1 de F1"
pierde su respaldo — de hecho estabilizar aquí RESTÓ 5.5 puntos.

## 2026-08-03 — "La gravedad como regla": escala sin homografía (v0)

Idea de Isaac: el balón cae a 9.81 m/s² SIEMPRE, así que ajustando la
parábola de cada vuelo en píxeles se puede despejar la escala
metros/píxel sin marcar un solo punto. Implementado en
`scratchpad/gravedad_como_regla.py`.

**Resultado v0** (6 outs, ~900 tramos): 28 parábolas limpias (3% de
rendimiento) → **escala mediana 0.94 cm/px** en scout_20260712_p1.
Verificación de plausibilidad: implica que el ancho del cuadro (1920px)
abarca ~18 m — el largo exacto de una cancha — y que una jugadora de
1.65 m mide ~175 px, consistente con lo que se ve en esos frames.

**Comparación contra homografía: MAL PLANTEADA (error mío).** La
homografía mapea el PLANO DEL PISO; su "metros por píxel" es distancia
horizontal de suelo, y el balón vuela por el aire. Comparar eso con una
escala de ALTURA no tiene sentido (dio razón 0.04, sin correlación).
Diagnóstico de la cal en `scratchpad/diag_homografia.py`: H mapea
píxel→cancha (error 1.7 unidades contra las marcas humanas) y las
unidades de court_px son 40 por metro (360×720 = 9×18 m).

**Lo que falta para volverlo utilizable:**
1. Validar contra una referencia VERTICAL real: red (2.24 m) o alturas
   de jugadoras en píxeles (requiere cajas por frame; `tracks` del
   scouting_data solo trae resúmenes agregados).
2. Subir el rendimiento del 3%: filtros menos estrictos y/o usar los
   vuelos ya reconstruidos por `ball_trajectory` en vez de re-segmentar.
3. Modelar la variación con la profundidad (la escala depende de la
   distancia; un solo número no basta para toda la imagen).

Estado: PROMETEDOR, NO PROBADO. Si se valida, da escala automática para
cualquier video con balón en vuelo — sin marcas, sin líneas visibles.

## 2026-08-03 (madrugada) — RESCATE por cal permisiva: el "sin homografía"
## de Isaac funciona

Pregunta de Isaac: "¿y qué pasa si lo corremos sin homografía?".
Respuesta implementada en `scratchpad/cal_permisiva.py`: una cal cuyo
polígono es el CUADRO COMPLETO. Respeta la convención real del repo
(H mapea imagen→topdown px = metros×ppm, `court_constants.canonical_corners`)
⇒ pasa el gate geométrico con **reproyección 0.00 px**.

**segA de Hormigas, antes y después:**

| | cal rota | cal permisiva |
|---|---|---|
| detección de balón | 84.3% | **97.4%** |
| jugadoras seguidas | **0** | **117** |
| rechazos fuera_roi | 39,593 | **0** |
| quality_score | 20 | 52 |
| toques | — | **605** (295 con jugadora) |
| touch_rallies | — | **40** |

Hallazgo colateral: el polígono roto **también se comía balón** (+13
puntos al quitarlo).

**Lo que SÍ se pierde**: los `rallies` del scouting colapsan a uno solo
(687 s) porque dependen de la geometría para saber cuándo el balón está
en juego. Los `touch_rallies` NO — se agrupan por tiempo entre toques y
recuperaron los 40 puntos del set.

**Regla dura**: estos runs llevan `_sin_geometria: true` y su manifiesto
va aparte (`scratchpad/manifiesto_cosecha.jsonl`). Sirven para cosechar
ventanas de entrenamiento; **NO se ingieren a LUCIA** ni se usan para
zonas/distancias. Y como la parte cara (detección+tracking) es
independiente de la geometría, se puede re-proyectar después si aparece
una cal buena, sin repetir el run.

**Diagnóstico de por qué segA/segB estaban rotos** (no era cal vieja):
sus `marked_points` no incluyen las esquinas cercanas de la cancha, así
que la homografía extrapola y manda una esquina a 500 px fuera del
cuadro. ORB confirmó que la cal SÍ está alineada con el video (1,369
inliers) y el relevo desde segE tampoco lo cura. Fix real: re-marcar con
MIRA incluyendo las dos esquinas cercanas.

### Auditoría de la cosecha: el polígono también hacía trabajo real

Chequeo visual de 3 packs al azar (doctrina "ojo antes de entregar"):
ninguno mostraba jugada. Eso solo es consistente con la tasa base del
corpus (tier C ≈ 32% de jugadas reales), así que se midió en serio.

Comparación espacial contra los runs del MISMO partido con cal buena:

| run | rango vertical del balón | área |
|---|---|---|
| segC / segE (cal buena) | y 358-1067 / 386-931 | 55% / 43% |
| cosecha segA | **y 88**-952 | 70% |
| cosecha segB | **y 148**-843 | 57% |

El rescate alcanza la franja alta donde el polígono nunca dejó pasar
nada — ahí están las CANCHAS DEL FONDO del nacional. En toques:
**20% de segA y 9% de segB caen sobre y<400**.

**Conclusión matizada**: quitar el polígono recupera muchísimo (0→117
tracks, +13 pts de balón) pero también deja entrar balón ajeno. No es
gratis. Marcado en el manifiesto como `_zona_dudosa` (umbral y<380,
tomado del p5 de los runs sanos): **733 ventanas limpias, 137 dudosas
(16%)** — se conservan, no se borran, para poder revisarlas después.

---

## CLARA `v6.1` — Baseline validado en GCP L4 Spot (congelado)

Corrida completa end-to-end en VM Spot `g2-standard-8` (NVIDIA L4 + Local SSD
NVMe), con parámetros de inferencia y tracking congelados:

- **Stack GPU**: `yolo26x-pose @ 1280` TensorRT FP16 (`Cache HIT` desde GCS
  `modelos/engines/`) + `VballNet` en `CUDAExecutionProvider` (CUDA 13
  unificado + `cuDNN 9` vía pip).
- **Velocidad medida**: **`~24.9 fps` efectivos sostenidos** (`yolo_track
  38.6 ms/f`, `vballnet 30.4 ms/f` solapados en paralelo).
- **Calidad medida**: **`quality 71/100`** (`14 rallies`, `14 saques`,
  `zonas 25/25`).
- **Control de costos operativo** (detalle en `docs/gcp_runbook.md`): imagen
  dividida en base congelada (`Dockerfile.base` → `:base-cu13`) + overlay
  rápido solo código (`Dockerfile.gcp` → `:latest`, ~25 s dentro del free tier
  de Cloud Build vía `./scripts/gcp/build_image.sh`), poda segura de digests
  sin tag (`--prune`, protegiendo `:latest` y `:base-cu13`) y L4 Spot como
  punto dulce de costo + `h264_nvenc`.
