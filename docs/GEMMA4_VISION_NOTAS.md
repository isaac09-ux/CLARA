# Gemma 4 — pipeline de visión (notas para Alba)

**Fuente:** investigación de Isaac (2026-07-31) + sondeos empíricos propios.
Referencias: ai.google.dev/gemma/docs/capabilities/vision · HF model_doc/gemma4 ·
unsloth.ai/docs/models/gemma-4/qat

## Cómo procesa imágenes

- QAT **no cambia nada** del pipeline de imagen — solo cuantiza pesos.
- Conserva aspect ratio; restricciones: área ≤ patch budget y dims
  divisibles entre **48** (patch 16 × pooling 3×3).
- Sin normalización ImageNet; el patch embedding escala a [-1,1] solo.
- Pooling 3×3 → patches = budget × 9. Posición: tabla 2D aprendida
  (10,240/eje) + 2D RoPE.
- Bounding boxes: grid normalizada 1000×1000, orden `[y1, x1, y2, x2]`.

| Budget (`max_soft_tokens`) | Patches | Área aprox. |
|---|---|---|
| 70 | 630 | ~161K px |
| 140 | 1,260 | ~323K px |
| **280 (default)** | 2,520 | **~645K px** |
| 560 | 5,040 | ~1.3M px |
| 1,120 | 10,080 | ~2.6M px |

## Sondeo empírico 2026-07-31 (sondeo_budget_gemma.py)

Endpoint OpenAI-compat de AI Studio, `gemma-4-26b-a4b-it`, frame 1080p:

| Variante | prompt_tokens |
|---|---|
| 1080p sin detail | 267 |
| 1080p `detail:high` | 267 |
| 1080p `detail:low` | 267 |
| 1056×576 (div 48) | 267 |

**Veredicto: la API ignora `detail` — budget clavado en el default.**
El budget 1120 real solo existe sirviendo LOCAL (llama.cpp/LM Studio).
Bonus del sondeo: Gemma 4 razona con `<thought>...</thought>` (con llaves
adentro) → todo parser de JSON debe extirpar pensamientos ANTES de buscar
llaves (parche en careo_grok_frames._parsear_json).

## Recetas operativas

1. **API (examen/maestro):** pre-redimensionar NOSOTROS a `1056×576`
   (lanczos; div-48, ~608K px = budget exacto) — mismo costo en tokens
   que mandar 1080p, mejor control del resampleo. `detail` no sirve.
2. **Local (Alba producción):** llama.cpp con `--image-min-tokens` =
   `--image-max-tokens` (p.ej. 1120) y `--batch-size`/`--ubatch-size`
   2048 (atención no-causal exige todos los tokens de imagen en un
   ubatch, si no `GGML_ASSERT`). **mmproj-BF16 sin cuantizar** +
   GGUF `UD-Q4_K_XL` (QAT→Q4_0 naive: 70.2% top-1; dynamic: 85.6%).
3. **ROI crops > frame completo:** el budget es POR IMAGEN — un recorte
   del área de juego (o del dorsal) a budget alto da órdenes de magnitud
   más pixeles por objeto. Candidato #1 para mover la aguja del juez.
4. **Prompt:** imagen ANTES del texto; constraints explícitos; no pedir
   conteos exactos en escenas densas.
5. **Sampling oficial:** `temp 1.0, top-p 0.95, top-k 64`. Para juez
   determinista: amarrar con structured output, NO bajar temp
   (CAREO_TEMP=1.0 en los careos de Gemma).

## Implicación para la ola/Alba (fichada, decidir en #18)

Los packs de entrenamiento v2 van a 640×360 (~230K px) = solo ⅓ del
budget default. Re-cosechar a 1056×576 triplicaría pixeles efectivos a
costo idéntico de inferencia (disco: ~14 GB → post-arca o post-limpieza
de out/). Las etiquetas de la ola TRANSFIEREN (misma ventana, misma
verdad — solo mejores pixeles para la alumna).

---

# Parte 2 — Receta de clasificación de acciones (investigación Isaac #2)

## Video nativo NO; multi-imagen SÍ

Gemma 4 procesa video a máx 1 fps / 60s — un contacto dura 1-2 frames a
30fps: a 1 fps se pierde EXACTAMENTE lo que se clasifica. Multi-imagen
no tiene límite de fps: el muestreo lo decidimos nosotros.

## Ventana temporal para ACCIONES (≠ ventana de detección)

- **9 frames, stride 3 sobre 30fps ≈ 0.9s** centrados en el contacto
  (lo da el detector por el quiebre de trayectoria).
- Approach separa colocación vs recepción; follow-through separa remate
  vs finta. El contacto solo, no alcanza.
- OJO: la ola v2 (12 @ ±1.5s, frame completo) es la ventana de
  DETECCIÓN (¿hubo toque de juego?) — validada 18/22. Son DOS vistas
  del mismo manifiesto: contexto ancho para detectar, burst recortado
  para clasificar. Las etiquetas sirven a ambas; los crops se
  regeneran de los videos cuando haga falta.

## El crop decide todo

- Frame completo a budget 280 → jugadora ≈ 50px efectivos: inútil.
- Crop = bbox del track de la jugadora expandido ~2× (brazos + balón).
- **CRÍTICO: crop FIJO para los 9 frames del burst** — si el crop sigue
  al tracking, estabiliza a la jugadora y mata la señal de movimiento.
- Budget con crop apretado: 280/frame (9×280 = 2,520 tok visuales);
  si el crop queda cerrado, probar 140 + más frames.

## Prompt de clasificación

Imágenes ANTES del texto · numerar frames con timing ("1-9, 100ms entre
cada uno" — el modelo NO asume secuencia) · taxonomía cerrada con
DEFINICIONES OPERATIVAS ("remate: contacto sobre la cabeza con brazo
extendido tras salto", no solo la etiqueta) · salida JSON: enum +
frame_de_contacto + confianza.

## Protocolo de baseline (antes del fine-tune)

1. 200-300 clips de lucia.db balanceados por clase.
2. **Matriz de confusión, no accuracy.**
3. Arrancar con 3 clases gruesas (saque / ataque / pase-defensa): si el
   base no separa esas, el fine-tune arranca desde muy abajo; si las
   separa pero confunde colocación vs recepción → ya sabemos exactamente
   qué datos etiquetar.
4. Modelo baseline: **Gemma 4 12B QAT local** (~7GB, denso, el mismo
   que se fine-tunea después sin dolor).
5. **Rival geométrico obligatorio**: clasificador tonto con trayectoria
   (dirección/velocidad/altura de contacto) + keypoints de pose en el
   frame de contacto. Los VLM base son flojos en distinciones técnicas
   finas — es posible que la geometría gane en clases finas y ahorre el
   fine-tune completo. Medirlo ANTES de invertir.

---

# Parte 3 — Del baseline al fine-tune con ~10k (investigación Isaac/Opus #3)

**Respuesta a la pregunta abierta de Opus:** las ~10k son etiquetas de
VENTANA de la ola de detección (contact + contact_type + action +
visibility, packs de 12 frames). El dataset de ACCIONES se DERIVA
filtrando `contact_type=="play"` — al corte 02:00 (67% de ola):
1,627 play → set 582 · serve 315 · attack 290 · reception 223 ·
dig 133 · block 71 · **defense 13 (fuera del enum = drift de taxonomía
EN VIVO, punto 2 de Opus demostrado — normalizar defense→dig)**.
Proyección a ola completa: ~2,400-2,600 play.

## Los 6 puntos, aterrizados a nuestro corpus

1. **Split POR PARTIDO** (frames del mismo rally ≈ duplicados): OJO — el
   83% de los play vive en las 5 sesiones del 2026-07-05. Held-out
   candidato: p1+p2 (Kyoto-Ensalada, 153) + Hormigas (48) + Tokio (9)
   ≈ 210 play de partidos/día distintos. Decidir con la ola cerrada.
2. **Auditoría de taxonomía**: drift ya demostrado (defense×13). Techo
   humano: Isaac re-etiqueta 200 al azar A CIEGAS + acuerdo
   inter-maestro (la partición aleatoria de 5 aulas es un A/B natural).
   Ese número es el techo de cualquier alumna.
3. **Rival geométrico PRIMERO**: LightGBM sobre features de trayectoria
   (dirección, velocidad in/out, altura de contacto vía cal, ángulo de
   salida) — v0 sin pose (RTMPose no confirmado en el stack); se
   entrena en minutos con las mismas etiquetas. ES el número a vencer.
4. **Estela del balón pintada en el crop** (polilínea con fade):
   convierte señal temporal en espacial — permite bajar de 9 frames a
   3-5. A/B fichado: crop-limpio vs crop+estela. CAVEAT nuestro: la
   estela sale de ball_track y los FANTASMAS (marcador/lonas) pintarían
   mentiras — solo dibujar tramos confiables (post censo de fantasmas).
5. **Config fine-tune**: vision tower CONGELADO, LoRA solo language
   (r=16, α=16, dropout=0) — "no le enseñas a ver, le enseñas tu
   taxonomía". Avisos: bug Unsloth #5039 (LoRA de visión con gradiente
   CERO en 26B-A4B — si se tocan capas de visión, verificar grads);
   loss 13-15 en E2B/E4B multimodal es NORMAL.
6. **Barridos de dataset**: vLLM + checkpoint compressed-tensors w4a16
   (carril Colab GPU / PC-fuerte). llama.cpp solo para interactivo.

## Secuencia acordada

Sanity check ~300 (12B QAT local, matriz de confusión, 3 clases
gruesas) → rival geométrico → si el VLM lo supera Y justifica costo →
fine-tune con split por partido y techo humano medido.

---

# Parte 4 — Correcciones de la ronda 4 (Opus↔Claude, 2026-07-31 ~02:00)

1. **reception vs dig es CONTEXTO, no ventana** — las separa lo que pasó
   antes (saque vs ataque rival), información que NO está en los 12
   frames: los maestros la adivinaron y el modelo la tendría
   sub-determinada. → **Colapso a 5 clases** (set, serve, attack, block,
   pase-defensivo); regla downstream asigna reception/dig desde el
   estado del rally (los enriched saben qué toque abre cada rally).
   +369 ejemplos dejan de pelearse.
2. **GroupKFold por sesión = métrica primaria** (block a 4.4% daría ~9
   casos en un held-out de 210 → ±20 pts, inservible; con KFold usa sus
   ~106 completos sin leakage). p1+p2+Hormigas+Tokio queda como prueba
   de generalización DE UN SOLO USO al final.
3. **Partición disjunta ≠ acuerdo inter-rater** (sin pares no hay
   agreement, solo drift de distribuciones). → SEMBRADO ejecutado la
   misma noche: 100 ventanas (C65/NEG25/B10, seed 20260731) × los 3
   modelos → `dataset_gemma/semillas_acuerdo.jsonl`
   (scratchpad/semillas_acuerdo.py). Pares reales: gem-qwen, gem-mimo,
   qwen-mimo + cruces contra las etiquetas de fábrica.
4. **Los 13 `defense` auditados**: TODOS de flash-lite, TODAS las
   descripciones son digs de libro (antebrazos/suelo/tras ataque) →
   drift de VOCABULARIO, no de concepto. Mapear a `dig` es seguro.
5. **Post-colapso, block es el único cuello (~106)** — y es donde la
   geometría luce (reversión en la red + altura máxima de contacto):
   el rival geométrico se queda block y serve; el VLM se mide donde la
   trayectoria es ambigua.
6. **El censo de fantasmas GATEA todo lo de trayectoria** (features del
   geométrico incluidas, no solo la estela): mismas fuentes, misma
   contaminación. PRIORIDAD SUBIDA en tarea #17.

Nota: el barrido de inferencia son ~2,500 play (no 10k) — a 5×280
tokens es una sesión corta de Colab. No sobre-ingeniar.

---

# Parte 5 — La terna de sondas + Qwen3-VL-8B entra al careo de alumnas
# (investigación #5, 2026-07-31 ~02:40; directiva de Isaac sobre 3.8)

## qwen3.8-max-preview: NO se descarta (directiva de Isaac)

La investigación externa lo saltaría por falta de model card/licencia/
spec público. NUESTRO contexto: es CO-CAMPEÓN medido en la vara propia
(qwen3.8-VIDEO 18/22, R5 5% flip, $0), segundo lector de producción y
maestro del aula Q esta misma noche. La falta de spec público se
mitiga como ya dicta la regla v4.1: batería congelada + fecha y config
registradas en cada eval + bundle versionado (el drift de un endpoint
preview se DETECTA, no se teme). Lo que sí es inapelable: sin pesos no
puede ser ALUMNA. → 3.8 conserva rol de JUEZ/maestro API; fuera solo
de la lista de fine-tune.

## Roles claros

- **JUECES/maestros (API, se miden en la vara)**: flash-lite 18/22,
  qwen3.8 18/22 video, etc. — sin cambio.
- **ALUMNAS (requieren pesos abiertos)**: Gemma 4 12B QAT vs
  **Qwen3-VL-8B (NUEVA)** — el careo de bases de #18 ahora es de dos.

## Qwen3-VL-8B (candidata de producción según investigación)

- Pesos abiertos; $0.117/M in · $0.455/M out en OpenRouter (más barato
  que flash-lite); 262K ctx.
- Arquitectura hecha para secuencias: Interleaved-MRoPE (temporal),
  DeepStack (alineación fina), texto-timestamp.
- TRAMPAS: aritmética de patch 32×32 (NO 28×28 de Qwen2.5-VL — configs
  copiadas dimensionan mal EN SILENCIO); preprocessor_config de varios
  checkpoints trae max_pixels en el TECHO arquitectónico (16,384
  patches, 12× sobre el régimen sano) → fijar explícito SIEMPRE.
  Control: size longest_edge=max_pixels; en video es el total T×H×W.

## Sondas de techo (antes del fine-tune)

1. **Flash-Lite**: `media_resolution` POR PARTE (única con esto):
   HIGH/ULTRA_HIGH (1120/2240) al frame de CONTACTO + LOW (280) a los
   de contexto — encaja con nuestro campo contact. Video lane:
   videoMetadata con fps≤24 (0.9s @ 12fps = 11 frames × 70 tok = brazo
   B barato). TTFT 7.9s → bajar thinking en barridos. Barrido completo
   ~$2-15: no optimizar costo, correr la escalera entera.
2. **qwen3.7-plus** (¡NO 3.7-max, que es text-only — trampa de
   nombres!): GA desde 2026-06-01, fps DECLARATIVO sobre lista de
   frames ({"type":"video","video":[...],"fps":10} → 0.9s declarado,
   no inferido). Gotchas: doc contradictoria sobre si fps aplica a
   3.7-plus → VERIFICAR con usage.image_tokens (fps=2 vs fps=10; si no
   se mueve, se ignora); sin System Message (todo al user); thinking ON
   por default → thinking_budget o apagar. $0.276-0.40/M in; descuento
   nocturno 60% (22:00-08:00 UTC+8); umbral 256K re-tarifica TODO el
   request. Bonus: comparte semántica de entrada con Qwen3-VL → lo
   aprendido transfiere al fine-tune.
3. La pregunta que contestan ANTES de entrenar: ¿la tarea es
   VLM-shaped sobre nuestros crops? Si flash-lite con ULTRA_HIGH en el
   contacto no separa set de attack, ningún 8-12B tuneado lo hará.

## Fichados empíricos

- Sonda fps (2 llamadas): mismo pack, fps=2 vs fps=10, comparar
  usage.image_tokens — correr también contra NUESTRO endpoint 3.8.
- media_resolution por parte en el maestro/juez: ¿sube el 18/22?

---

# Parte 6 — Acuerdo inter-maestro medido (semillas, 2026-07-31 ~03:00)

100 ventanas sembradas × 3 modelos (C65/NEG25/B10, seed 20260731):

| par | n | contact/y | acción-5 (entre play-play) |
|---|---|---|---|
| gemini-qwen | 91 | **92%** | 50% (22) |
| gemini-mimo | 85 | 66% | 28% (18) |
| mimo-qwen | 76 | 68% | 41% (17) |

Triples completos: 76 · unanimidad en y: 66%.

**Lectura 1 — MiMo es el rater atípico** (66-68% vs el 92% gem-qwen),
consistente con su play-rate 58% vs 30%: ve juego donde nadie más.
→ Verdad de contact/y = consenso gemini+qwen; MiMo queda como
señalador de recall (candidatas a hueco), NO como fijador de verdad.

**Lectura 2 — la etiqueta de ACCIÓN es barro** (50% de acuerdo hasta
en el mejor par). Causa probable además del ruido: la ventana de
DETECCIÓN (±1.5s) puede contener DOS toques (set→attack) y cada
maestro describe uno distinto — la acción está sub-determinada por el
diseño de la ventana, argumento adicional para re-etiquetar acción
sobre bursts centrados (Parte 2) antes del fine-tune. El dataset de
acciones NO se usa crudo: consenso 2-de-3 mínimo o re-etiquetado
burst-céntrico.

**Techo implicado**: una alumna medida contra etiquetas crudas de
acción no puede superar ~50-60% sin ajustar al ruido. Primero subir el
techo (consenso/bursts), luego entrenar.
