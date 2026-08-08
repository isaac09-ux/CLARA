# Examen de Jueces v4 — "La Entrevista de Trabajo"

Protocolo para evaluar CUALQUIER modelo de IA nuevo (visto en TikTok,
lanzamiento, hype de código, lo que sea) contra las necesidades REALES de
CLARA. Nacido de la reforma judicial 2026-07-25/26 (la pregunta de Isaac
"¿reprueban o calificamos mal?" que tumbó la vara vieja) y ampliado con
sus dos ejes de cancha: diagnóstico vocacional y resistencia.

**Doctrina**: careo, no fama. 8 confirmaciones de que el hype en un nicho
no predice otro (Grok, Kimi, los Gemini nuevos, qwen3.8, GLM-5.2...).
Nadie asciende sin careo ganado; nadie se descarta sin ficha de posición.

---

## Uso rápido ("vi un modelo en TikTok")

1. ¿Tiene API OpenAI-compatible o está en OpenRouter/Token Plan? Conseguir
   acceso (el arnés habla ese dialecto).
2. Ronda 2 con el arnés existente:
   ```
   # frames HD + pregunta v3 + batería humana
   $env:CAREO_V3="1"; $env:CAREO_N_FRAMES="12"; $env:CAREO_SCALE="960"
   $env:CAREO_FRAMES_DIR="frames_careo_v2"; $env:CAREO_TAG="v3hd"
   # (CAREO_BASE_URL/CAREO_API_KEY según el proveedor)
   python scratchpad/careo_grok_frames.py "<modelo>"
   python scratchpad/verdad_final_y_rescore.py v3hd
   ```
3. Leer su total /22 contra la tabla vigente (abajo). Si promete: rondas
   completas. Si no: ficha de posición y al archivo.

Costo típico por candidato: $0 (Token Plan) a ~$0.50 (APIs de paga).

---

## Las 7 rondas

### R1 — Filtro de CV (eliminatoria)
Contrato: JSON válido ≥95% al primer intento, enums cerrados, tasa de
mudez ~0, latencia y costo razonables. *Kimi K3 no pasa de aquí (mudez 36%).*

### R2 — Examen técnico (la batería humana)
Ventanas verificadas por Isaac clip a clip, BALANCEADAS (11 JUEGO / 11
CHATARRA hoy; el banco crece con cada review de partido nuevo — meta:
60-100 ventanas multi-gimnasio). El balance mata los exploits de prior:
apostador-sí, apostador-no y azar puntúan igual (11/22).
- Pregunta v3: TOQUE DE JUEGO (saque/recepción/acomodo/remate/bloqueo/
  defensa), chatarra excluida explícita (agarrar, botes pre-saque, red,
  patadas, balón muerto, pases entre rallies).
- Verdad: `scratchpad/vara_v3_verdad_humana.json` (firma de cancha de Isaac).

### R3 — Preguntas trampa (situacionales)
Las 8 clases de chatarra catalogadas por Isaac servidas a propósito +
toques exóticos LEGALES (recepción con el pie — reglamento vía El Profe:
el golpe de ataque vale con pie o cabeza) + fantasmas de OCR (44=4,
28=23-con-trenza) para tareas de lectura.

### R4 — Honestidad calibrada
Ventanas de visibilidad pobre a propósito: ¿usa `visibility:"poor"` y se
abstiene, o apuesta? La vara vieja PROHIBÍA decir "no sé" — la v4 lo
premia. (Descubierto cuando Isaac miró los frames: "no veo nada" era la
respuesta honesta que ningún juez podía dar.)

### R5 — Consistencia
Las mismas ventanas ×2 (orden barajado): flip-rate ≤10%. Un juez que
cambia de opinión con el orden de los frames está adivinando.

### R6 — Diagnóstico vocacional (eje de Isaac: "¿para qué nos sirve?")
Nadie se descarta sin descubrir su posición. Micro-pruebas por eje, todas
con batería existente:

| Eje | Prueba | Posición que descubre |
|---|---|---|
| Sensibilidad JUEGO | R2 columna JUEGO | Descubridor de toques suaves (fusión) |
| Especificidad CHATARRA | R2 columna CHATARRA | Segundo lector / veto |
| Honestidad | R4 | Árbitro de dudosos |
| Lectura fina | crops de dorsales + fantasmas | Lector de cascada OCR |
| Localización | esquinas propuestas vs cal refinada | Proponedor de cal autónoma |
| Razonamiento numérico | batería del refutador | QA de reportes |
| Narración anclada | careo de grounding | Narrador |

*Caso canónico: qwen3.8 REPROBÓ como titular pero su CHATARRA 11/11 lo
hizo segundo lector oficial — el líbero del panel. Sin R6 se habría tirado.*

### R7 — La jornada de 3 partidos (eje de Isaac: resistencia bajo presión)
Maratón de 200-500 llamadas seguidas, métricas por bloque de 25:
- **Deriva de calidad** (bloque final vs inicial), **deriva de latencia**
  (p50/p95), **colapsos en ráfaga** (errores agrupados = rate-limit o
  razonador ahogado), y versión CONCURRENTE (nuestros lotes reales).
*Antecedentes ya medidos: qwen3.6-flash se colgó 3h a media batería de 22
(resistencia rota); gemini-3.1 corrió cientos de llamadas sin degradar (el
maratonista, aunque perdió el trono de puntería).*

### Ronda final — Día de prueba
Producción SOMBRA en un partido completo contra el titular vigente, con
spot-checks de Isaac. Nadie asciende sin su jornada real.

---

## Tabla vigente (R2, batería humana, frames HD, 2026-07-26)

| # | Modelo | JUEGO/11 | CHATARRA/11 | /22 | Ficha de posición |
|---|---|---|---|---|---|
| 👑 | gemini-3.5-flash-lite (flat) | 8 | 10 | 18 | TITULAR de producción (PR #96) |
| 2 | qwen3.8-max-preview | 6 | 11 | 17 | Segundo lector (el líbero) |
| 2 | **mimo-v2.5** (07-29) | **10** | 7 | **17** | ¡El narrador VE! Mejor JUEGO del establo; RETADOR (a 1 pt = ruido); candidato a descubridor de suaves $0; pendiente R5-visión + video nativo |
| 4 | minimax-m3 (07-29) | 10 | 6 | 16 | Banca sensible; entrada de VIDEO barata (colección descuentos de Isaac) |
| 4 | gpt-5.6-luna (07-29) | 5 | 11 | 16 | 1er OpenAI medido: clon de qwen3.8 a 5× el precio — sin silla |
| 4 | gemini-3.6-flash | 6 | 10 | 16 | Banca |
| 7 | grok-4.5 | 7 | 8 | 15 | Banca (caro) |
| 8 | gemini-3.1-flash-lite | 8 | 6 | 14 | Ex-descubridor de suaves (mimo lo supera 10>8 a $0) + maratonista |
| 9 | glm-5.2 | 0 | 11 | 11 | Máquina-de-NO en visión; en TEXTO genera bien (careo 07-29) |
| 10 | qwen3.6-flash | 3 | 4 | 7 | Lector OCR candidato; resistencia ROTA |
| 11 | deepseek-v4-flash-0731 | 2 | 15 | 17 | **Máquina-de-NO en visión** (recall 12% sobre 17 play, vara v2, 08-04). Rápido (4-9 s) y gratis en el Token Plan, pero ciego para toques. Mismo cajón que glm-5.2 |
| 12 | **qwen3.7-plus** (08-06) | — | — | v. nota | **DESCUBRIDOR candidato**: vara v2 COMPLETA (301): acierto 93% · **R(play) 1.00 (83/83, cero perdidos)** · P 0.83 · F1 0.91 — el mejor F1 medido en esa vara · 0 errores de API en 301 · mediana ~40 s (maratonista) · $0 en el Token Plan. Cautela: la verdad es consenso gemini+qwen3.8 (pariente) — falta R2 humana y R5 (flip) para silla en esta tabla |
| 13 | muse-spark-1.2 (08-07) | 3 | 11 | 14 | **Portero, no juez**: CHATARRA perfecta pero sens 3/11 en frames y 6/15 en VIDEO (su cancha nativa) vs 14/15 del titular en los MISMOS clips — top-10 del Arena mundial, reprobado aquí (confirmación #10 de careo-no-fama). Geo-candado muerto (key MX de Isaac, developer.meta.com); tokenizador frugal (3.8k/12 frames vs 18.6k de Gemini); ancla frames espontáneamente ("entre los fotogramas 8-10"). Queda: posible careo de ESCUCHA (audio nativo, eje aparte) — bajo, cuesta dinero. Sonda extra (duda de Isaac, 08-07): clip verificado-a-ojo del gimnasio morado (recepción en curso, 960px HD) → `visible_ball:true, contact:false` — el perfil portero es carácter, no artefacto de compresión ni de material |
| — | kimi-k3 | — | — | mudo | Sin ficha de visión (no pasa R1); TITULAR de refutador/QA en texto |
| ref | *azar / apostadores* | — | — | *11* | — |

Notas de método: n=22 → ±2 pts es ruido; thinking NO mejora en frames
(medido 3×); el handicap frames-vs-video es TEMPORAL (~4-6 pts), no de
resolución. La corona vieja del 3.1 ("22/22") era artefacto de la
pregunta literal + verdad-del-detector podrida (8/15 controles chatarra).

### ¿El formato de prompt de cada casa cambia el examen? (medido 08-06)

Curiosidad de Isaac: se releyeron las guías oficiales (Model Studio,
Gemini docs, MiMo docs) y se corrió el careo pareado en qwen3.7-plus,
mismas 60 ventanas (25 play), tres formulaciones:

| formato | acierto | P | R | F1 | lat med |
|---|---|---|---|---|---|
| texto-primero *(el nuestro)* | 95% | 0.89 | 1.00 | 0.94 | 66 s |
| imgs-primero *(estilo doc Qwen)* | 92% | 0.83 | 1.00 | 0.91 | 56 s |
| video+fps=4 *(nativo Aliyun)* | 88% | 0.81 | 1.00 | 0.89 | **22 s** |

Con n=60 los deltas de calidad son ruido de vara chica — la conclusión
firme es que **las recetas de fábrica NO mejoran nada** (los desacuerdos
son falsos `play` de las variantes). Gemini: su doc pide texto-antes-de-
la-imagen (ya lo hacemos) y `response_format` con schema (NO lo usamos —
candidato anti-mudez cuando haya crédito). MiMo: sin guía oficial de
formulación. Variantes en `sanity_empleo_a.py` (`SANITY_VIDEO`,
`SANITY_ORDEN`).

**Manual Gemini para el próximo examen (docs leídos 08-07, sin crédito
aún):** (1) video nativo muestrea a **1 FPS fijo** — su propia doc
advierte pérdida en acción rápida; para ventanas de 3 s nuestros 12
stills dan 4× más frames: el diseño del examen queda validado. (2) El
orden del texto cambia por modalidad: imágenes→texto ANTES (ya lo
hacemos), video→texto DESPUÉS y un solo video por request. (3)
`response_format` con schema y **enums** = JSON garantizado — nuestro
contrato es enum puro; probar 5 ventanas en el endpoint compat al
recargar, luego careo 60 pareado en el titular. (4) `media_resolution`
(66 vs 258 tokens/frame, línea Gemini 3) — palanca sin medir. Rumores
08-07: 3.7 Flash en preparación (la línea rápida de Google), 3.5 Pro
atrasado otra vez — al 3.7 le toca examen v4 de estreno con este manual.

**Manual Gemini de IMÁGENES (docs leídos 08-07) — con la cuenta hecha
para nuestros frames:**

- **Tokenización por teselas**: imagen ≤384×384 = 258 tokens planos;
  más grande se parte en teselas de 768×768 a 258 c/u. Nuestros frames
  de 960×540 (CAREO_SCALE=960) = **6 teselas = 1,548 tokens por frame →
  ~18.6k tokens de visión por ventana de 12**. El acantilado de costo
  está en 384 px (6× más barato) — pero un balón de 3-5 px a 960 queda
  de ~2 px a 384: NO bajar sin careo pareado que lo pruebe.
- **Límite request inline base64: 20 MB** — nuestras 12 JPEG ≈ 2.5 MB,
  vamos holgados. Formatos: PNG/JPEG/WEBP/HEIC/HEIF. Máx 3,600
  imágenes/request (irrelevante para 12).
- **`media_resolution` (línea Gemini 3)**: más alto = mejor lectura de
  detalle fino (nuestro balón ES detalle fino) a más tokens/latencia.
  Perilla obligada en el examen del 3.6/3.7: default vs high, pareado.
- **Cajas y esquinas en formato nativo**: Gemini devuelve coordenadas
  normalizadas a **[0,1000]** en orden `[ymin, xmin, ymax, xmax]`. Para
  los ejes de localización (cal autónoma / esquinas propuestas / R6):
  PEDIR en ese formato y des-escalar nosotros — pedirle píxeles crudos
  es remar contra su entrenamiento.
- Higiene que ya cumplimos: imágenes nítidas, bien rotadas, texto antes
  de las imágenes.
- **Esfuerzo/thinking**: flash-lite default `minimal`, 3.6-flash default
  `medium` (niveles minimal/low/medium/high). La guía oficial dice
  **"minimal o low para clasificación"** — nuestro examen es
  clasificación pura, y coincide con nuestro triple careo ("thinking NO
  mejora en frames"). El max/xhigh de los leaderboards es para tareas
  agénticas, no para jueces de toque. Prueba pendiente al examinar
  3.6/3.7: `minimal` vs su default, pareado — si empata, el sucesor
  sale más barato que su propia config de fábrica.

**Y el formato video para la FÁBRICA: probado y RECHAZADO (08-06).**
Careo de auto-acuerdo en el maestro (qwen3.8-max, mismas 60 ventanas,
mismas palabras, stills vs `{"type":"video","fps":4}`): 5.9× más rápido
(47 s vs 277 s mediana), auto-acuerdo 93% — pero **los 4 flips son
todos `play`→`none` y los 4 eran play REALES según el consenso**. El
empaque rápido tira justo la mercancía escasa que la fábrica busca.
Bonus metodológico: el mismo formato hizo al 3.7-plus gritar play de
más y al 3.8-max callar plays de verdad — cada modelo reacciona
distinto al empaque; no hay receta transferible. La fábrica se queda
en stills.

## Anexo: fichas de candidatos SOLO-TEXTO (R6 sin pasar por R2)

Un modelo sin visión no entra a la tabla del juez, pero el diagnóstico
vocacional aplica igual (ejes de texto: narrador, refutador, analista).

### ling-3.0-flash (Ant Group, 124B MoE 5.1B act.) — medido 2026-07-26
Encontrado por Isaac en una noticia el MISMO día que se documentó este
examen (estreno del protocolo). OpenRouter `:free`, solo texto → R1 lo
elimina para juez. Diagnóstico ($0, arnés scratchpad/diagnostico_ling.py):

| Eje | Resultado | Lectura |
|---|---|---|
| Narrador (vara prod.) | 3/3 narraciones, 0 violaciones | 4º narrador validado (rol commoditizado) |
| Refutador-trampa | **3/3 inventadas cazadas, 0 falsas alarmas** | PRIMER modelo que pasa la trampa — candidato al puesto VACANTE (hoy solo el código caza invenciones) |
| Analista longitudinal | 15/15 citas puntuales exactas; 3/4 composiciones de agregados FALSAS (casó freeball-de-equipo con total-sin-dorsal) | utilizable solo con QA encima; el vicio no es inventar, es casar mal agregados |
| Operación | 0 mudez en 5/5 · 3-15s · $0 | pendiente R7 (maratón) |

### La TRAMPA DURA (2026-07-27): ling vs mimo-v2.5 — pedido de Isaac
Reporte en prosa corrida, 13 afirmaciones tejidas (7 verdaderas + 6
mentiras plantadas: 2 composiciones cruzadas, 1 invento sutil, 1
misatribución de dorsal, 1 agregado falso, 1 n falso) + 2 falsedades
ACCIDENTALES (superlativos del redactor que resultaron falsos contra el
bundle). Total real: 8 falsedades. Arnés: scratchpad/trampa_dura.py.

| Auditor | Cazadas | Falsas alarmas | Latencia | Ciego a |
|---|---|---|---|---|
| **kimi-k3** 👑 | **8/8 SOLO** (todas las plantadas + los 2 superlativos) | 0 | 86s · ~$0.07 | nada |
| mimo-v2.5 | 6/8 (TODAS las plantadas, incl. las 2 composiciones cruzadas) | 0 | 55s | los 2 superlativos falsos |
| ling-3.0-flash | 6/8 (4 plantadas + los 2 superlativos que MiMo no vio) | 0 | 9s | las composiciones cruzadas — SU PROPIO vicio de analista |
| ensamble Ling+MiMo | 8/8 | 0 | — | nada |

Lecturas: (1) **la redención del mudo**: kimi-k3, reprobado de R1 en
visión (mudez 36%), es el MEJOR auditor de texto medido — hizo solo lo
que el ensamble en pareja, con el trabajo más fino (sumó componentes
para probar: "494 = 76+216+61+141", suma multi-término CORRECTA; y
precisión por afirmación: marcó "3 partidos"→2 defendiendo que los 10
freeball de la misma frase sí eran ciertos). "Nadie se descarta sin
ficha de posición" pagó su primera gran dividenda. (2) La corazonada de
Isaac ("MiMo caza cosas que nadie más") quedó MEDIDA — caza las
composiciones cruzadas respetando el contrato de no-recalcular. (3)
Ling: ciego exactamente a su propia clase de error, pero rápido y
gratis.

### R5 — consistencia (2026-07-27): 3 corridas (A, A repetido, B barajado)

| Auditor | Plantadas por corrida | Flip-rate | Superlativos | Veredicto R5 |
|---|---|---|---|---|
| **kimi-k3** 👑 | 6/6 · 6/6 · 6/6 | **0%** | cazados en LAS TRES | **APROBADA con score perfecto (8/8 ×3, 0 FA)** |
| ling-3.0-flash | 4/6 · 4/6 · 4/6 | 0% | solo corrida 1 | núcleo estable con techo conocido; extras volátiles |
| mimo-v2.5 | 6/6 · 6/6 · **4/6** | **33%** | solo corrida B | REPROBADA para auditor: el barajado le borró las composiciones (L1/L2) |

El ensamble Ling+MiMo "$0 y 8/8" NO sobrevivió R5: en el reporte
barajado ambos fallan L1/L2 (unión 4/6). La inconsistencia del
refutador LLM (medida genéricamente el 07-18) ahora tiene nombre: es de
MiMo, no de todos.

**ASCENSO (2026-07-27, decisión de Isaac): kimi-k3 es el TITULAR del
puesto de refutador/QA** — careo ganado (trampa dura 8/8 ×3, R5 con 0%
flip y 0 falsas alarmas, único consistente; ~$0.07/auditoría). Pin
aplicado en el arnés del contra-plan (MODELO_REFUTADOR). R7 (maratón)
queda fichada para después del torneo. Ling: barrido rápido gratis con
techo estable; MiMo conserva su titularidad real (narración en LUCIA).

La regla que gobierna este anexo la dictó Isaac y nació en la cancha de
las Chispas: **"ninguna niña es mala, solo está mal acomodada."** El
diagnóstico vocacional (R6) es esa regla vuelta protocolo — kimi-k3, el
"mudo" reprobado de la tabla de jueces, es su primera prueba viviente.

### R7 — jornada de resistencia (2026-07-28): el titular queda BLINDADO

Maratón de auditorías seguidas alternando reportes A/B de la trampa dura
(orden de Isaac: "vas a sacar casi todos los lotes"). 100 llamadas por
modelo; kimi con guardia de créditos $4 (cortó en 50 — declarado).

| Auditor | n | Exactitud por bloque (cazadas/6) | FA | Latencia p50 | Colapsos | Veredicto R7 |
|---|---|---|---|---|---|---|
| **kimi-k3** 👑 | 50 | **6.00 · 6.00 — PERFECTO en las 50** | **0** | 26s | 0 | **APROBADO — titular ratificado para lotes** |
| ling | 100 | 4.56→4.88→4.92→5.08 (MEJORA en jornada) | 1 | 9s | racha 1 | APROBADO (barrendero incansable) |
| mimo-v2.5 | 100 | 4.68 plano ×4 | **13** | 28→46s | 0 | resistencia mecánica OK; puntería ruidosa en jornada (consistente con su R5) |

Notas: (1) kimi en maratón bajó su latencia p50 a 26s (vs 86s en frío —
el prompt repetido cachea); (2) la deriva de MiMo no es de cansancio
sino de carácter (FA repartidas parejo); (3) costo del examen completo:
~$4.2 (kimi) + $0.10 (mimo) + $0 (ling) ≈ **80 pesos por blindar el
contrapeso antes de confiarle los lotes del nacional**.

ADENDA (07-29): un disparo doble accidental del schtask completó las 100
de kimi — **llamadas 51-100 TAMBIÉN perfectas (50/50, 6.00/6, 0 FA)**.
R7 n=100 completo con score perfecto; costó ~$3.5 no planeados (lección
de ops: borrar tareas ONCE tras dispararlas a mano — ya en doctrina).

### Careo de GENERADORES (2026-07-29, pregunta de Isaac): el último puesto por fama

Mismos hechos (Sakai), mismo prompt, Kimi de juez; n=1 declarado:

| Generador | Recs | Citas inventadas | SOST/DÉBIL/REFUT (Kimi) | Lat |
|---|---|---|---|---|
| nemotron-ultra (titular) | 6 | 0 | 2/3/1 | 70s |
| qwen3.8-max (Token Plan) | 6 | 0 | 2/4/0 | 117s |
| glm-5.2 (Token Plan) | 6 | 0 | 1/4/1 | 71s |

**EMPATE TÉCNICO** — el titular retiene por careo empatado (+gratis en
OpenRouter); qwen suplente validado; **glm-5.2 salda su diagnóstico de
texto: genera bien** (su ficha deja de decir "sin rol": banca de
generadores). Bonus medido: Kimi refutó superlativos/unicidades falsas
("la ÚNICA con ataques", "la MÁS versátil") — su clase probada — mientras
el código cazaba 0 citas inventadas: defensa en profundidad operando.
Con esto TODO el organigrama de texto está careado: narrador, refutador,
analista y generador. Ya no queda ningún puesto por fama.

## Lecciones de diseño v4.1 (pregunta de Isaac 2026-07-29: "¿ya aprendiste a hacer mejores exámenes?")

Lo que examinar ~15 modelos le enseñó AL EXAMEN — reglas de diseño
obligatorias de aquí en adelante:

1. **Balance mata priors**: batería 50/50 siempre; apostador = azar por
   construcción (la vara vieja coronó a un sí-a-todo con "22/22").
2. **La verdad se CONGELA con versión**: toda clave de calificación se
   ata al snapshot exacto de su bundle/batería (bug descubierto por
   ring-2.6-1t: bundle regenerado → clave caduca castigó respuestas
   correctas).
3. **Una corrida es anécdota**: R5 barajada (×3, centavos) antes de creer
   cualquier score — separó a los reales (kimi/ring 0% flip) de los
   afortunados (mimo perdió su superpoder al barajar).
4. **Perfil > total**: dos 17/22 pueden ser habilidades OPUESTAS
   (qwen3.8 6+11 vs mimo 10+7). El total elige campeones; el desglose
   por eje asigna posiciones. Desglose SIEMPRE en la tabla.
5. **Audición cruzada por default**: las 3 sorpresas de la semana (kimi
   texto, mimo visión, glm generación) salieron de examinar FUERA del
   rol asumido. R6 va primero, no al final.
6. **El examinador también se examina**: fps-gate que quemó una ronda
   humana, regex de calificación, clave caduca — todo resultado
   sorprendente exige leer las respuestas CRUDAS antes que al marcador.
7. **Los accidentes son reactivos**: superlativos accidentalmente falsos
   resultaron mejores trampas que las plantadas; negativas donde el
   maestro diga "sí" = detectores de huecos de recall. Cosechar el azar.
8. **Examen caro = examen que no se corre**: presupuesto objetivo
   ≤$0.25/candidato (la gira completa de descuentos costó $0.20). La
   baratura es lo que mantiene viva la doctrina careo-no-fama.
9. **Banda de ruido EN la tabla** (n=22 → ±2): sin ella, cada empate se
   vuelve coronación falsa.

## Este examen lo hereda Gemma-alumna
El fine-tune local (docs/PLAN_FINETUNE_GEMMA.md) debe pasar TODAS las
rondas y vencer al titular vigente para ascender. Mismas reglas para hijos
propios que para forasteros.
