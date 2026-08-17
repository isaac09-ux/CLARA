# Examen de Jueces v4.2 — "El Draft"

Protocolo para evaluar CUALQUIER modelo de IA nuevo (visto en TikTok,
lanzamiento, hype de código, lo que sea) contra las necesidades REALES de
CLARA. Nacido de la reforma judicial 2026-07-25/26 (la pregunta de Isaac
"¿reprueban o calificamos mal?" que tumbó la vara vieja) y ampliado con
sus dos ejes de cancha: diagnóstico vocacional y resistencia.

**Doctrina**: careo, no fama. 8 confirmaciones de que el hype en un nicho
no predice otro (Grok, Kimi, los Gemini nuevos, qwen3.8, GLM-5.2...).
Nadie asciende sin careo ganado; nadie se descarta sin ficha de posición.

**v4.2 — el examen produce un DRAFT, no un veredicto** (reforma 2026-08-09,
detalle abajo en "## El marcador es un draft"): la pregunta deja de ser
"¿aprueba a juez?" y pasa a ser "¿a qué puesto entra, o con qué nicho se
archiva?". El /22 solo corona al juez titular; todo lo demás se lee por
puesto desde una **ficha de posición automática**.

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
3. El scorer emite `ficha_{modelo}.json` (posición sugerida por tier) +
   la línea /22. Leer la **ficha**, no solo el total: la posición sale del
   perfil (JUEGO/CHATARRA/costo/latencia), no del ranking. Si pinta en
   algún puesto → rondas completas; si no → "archivado con nicho" (o "sin
   nicho medido en esta batería, revisable cuando crezca").

Costo típico por candidato: $0 (Token Plan) a ~$0.50 (APIs de paga).
Embudo de 2 niveles: **criba** (R1+R2, ≤$0.25, ruteo automático por perfil)
→ **rondas completas** (R5/R7/video/multi-gimnasio) solo para candidatos a
silla. El 90% se resuelve en la criba, en centavos.

---

## El marcador es un draft (reforma v4.2, 2026-08-09)

El output primario del examen NO es "aprobado/reprobado" sino una **ficha
de posición** (`out/scout_20260712_p1/fichas_v42/ficha_{modelo}.json`,
emitida por `verdad_final_y_rescore.py`). Doctrina de cancha: *ninguna niña
es mala, solo está mal acomodada* — con el guardarraíl de abajo para que no
sea trofeo de participación.

**Con n=22 el board ordena TIERS, no puestos.** La banda de ruido es
DERIVADA, no asertada: piso binomial σ=√(n·p·q) con p=0.5 → **±2.35 en /22,
±1.66 por /11**; el IC95% de 11/22 va de ~7 a 15. El viejo "±2" subestimaba
el ruido ~2×. La banda operativa = binomial ⊕ inestabilidad de R5 (los
re-barajados). **Regla de recálculo**: cuando la batería crezca a n
ventanas, la banda por columna se recalcula como √(n/2·0.25) — nunca se
congela el ±2.

### Admisión por tier (criterios en bandas, no enteros)

| Tier / puesto | Criterio en batería humana | Modificador |
|---|---|---|
| TIER-1 juez titular | JUEGO y CHATARRA ambos claramente sobre azar (≥ 11−2σ) + careo vs titular + R5 flip ≤10% + día de prueba | — |
| TIER-2 segundo lector / veto | CHATARRA ≥ 11−2σ, JUEGO no | caro OK (veta poco) |
| TIER-2 portero barato | CHATARRA alta **y** $0 **y** p95 rápido | la cola (p95) filtra |
| TIER-2 descubridor de suaves | JUEGO ≥ 11−2σ, CHATARRA no | recall es el activo |
| R6-texto primero | ambos bajos **o** mudez alta | una sola pasada de R6 |

- **Costo/latencia = MODIFICADOR, no compuerta.** ≥alto/≥alto barato+rápido
  → portero/juez rápido; caro → track titular. Para portero importa la
  **cola (p95)**, no la mediana.
- **Flip ≤10% (R5)** aplica a todo puesto y también al par (ensamble).
- **"Archivado con nicho"** = tiene puesto medido pero no silla hoy.
  **"Sin nicho medido en esta batería, revisable cuando crezca"** = salida
  honesta cuando el diagnóstico (UNA pasada de R6, no infinitas) no
  encuentra puesto. El examen DEBE poder decir esto, o deja de discriminar.

### Contrato de la ficha (`ficha_{modelo}.json`)

Única fuente de verdad para C0/R5/board. Guarda el **vector por ventana**
(no solo agregados), **confusión cruda TP/FP/TN/FN**, **recall +
especificidad como primarias** (no dependen de prevalencia), precisión solo
**con prevalencia de calle declarada** (la calle no es 50/50 — el 50/50 es
candado de batería; ver `precision_calle`), **latencia mediana Y p95**,
**costo con procedencia + fecha** (`$0`/`:free` es contrato, no virtud), y
**firma del scorer**. El generador del board **falla ruidoso** ante una
ficha sin firma del scorer oficial (auditoría de procedencia permanente).

### Ensamble / comité (contrato; el diseño lo fija C0)

El óptimo casi nunca es un modelo: es un comité (descubridor propone → veto
filtra). **PERO el AND ingenuo hunde el recall**: la sensibilidad del veto
es la cota superior del recall del par (qwen3.8 6/11 en JUEGO → cualquier
par con él vetando cae a ≤0.55, matando la mercancía del descubridor). Por
eso:
- **Tasa de cambio declarada ANTES de ver la matriz**: en el reel de las
  niñas un **play perdido es irreparable**; la chatarra solo cuesta tiempo
  de revisión. La asimetría es fuerte → un veto que mata plays reales se
  rechaza aunque limpie mucha chatarra.
- El reporte del ensamble SIEMPRE incluye **plays reales asesinados por el
  veto**, no solo P/R/F1.
- El par pasa **R5** (flip ≤10% al par, no solo a miembros).
- C0 es **criba** (elegir el mejor par entre ~50 combos sobre n=22
  sobreajusta; el F1 del ganador sale inflado). La validación real es en
  las ventanas NUEVAS de D. C0 reporta cuántos pares empatan dentro de la
  banda (muchos empates = ganador semi-arbitrario).

### Crecer la batería (preselección por desacuerdo)

`scratchpad/preseleccion_desacuerdo.py` rankea candidatos donde ≥2 jueces
DISCREPAN (máxima información para el ojo humano; los acuerdos no enseñan) +
las **negativas donde el maestro dice "sí"** (huecos de recall, v4.1 #6).
**Difícil** = desacuerdo, máximo en split 50/50 — NO lo raro ni lo obvio.
**Candado de FPS**: siempre del scouting_data (p1 = 59.988), nunca asumido.
El tool NO escribe verdad: prepara candidatos; la firma clip-a-clip sigue
siendo de Isaac, congelada con versión. Robustez multi-gimnasio: nadie
asciende sin ganar en >1 gimnasio (la sonda morada mostró el método).

### Cuarentena de scorers zombie

`repuntuar_v3.py` (sondas hardcodeadas CHATARRA, denominador /15) y
`repuntuar_panel.py` (solo controles, /15) están en **cuarentena
fail-fast** (`sys.exit(1)`): dieron números falsos. El único scorer válido
es `verdad_final_y_rescore.py` (lee `_ronda2_fps_correcto` +
`_sondas_verdad_humana`, batería 22, balance 11/11).

**Errata deepseek-v4-flash-0731** (registrada, NO sobreescrita — la
bitácora conserva el error, es lo que esta reforma existe para atrapar):
- **Valor viejo** (tabla vigente): 2 JUEGO / **15 CHATARRA** / 17.
  Imposible con batería congelada (max 11 CHATARRA) — procedencia de
  batería ajena (vara v2 de 301 vía `sanity_empleo_a.py`, no las 22).
- **Valor "real"** (22 humanas, Token Plan $0, 2026-08-09): 0/11/11
  (recall 0.0, especificidad 1.0). Se leyó como "máquina-de-NO en visión".
- **ANULACIÓN (2026-08-09, mismo día, hallazgo de Isaac)**: esa lectura
  también estaba mal. **DeepSeek v4 no acepta imágenes en absoluto** — su
  API documenta `messages[].content` como *"Text content (string)"*, sin
  arreglo de partes ni `image_url`; flash y pro son texto-only. El
  gateway de Aliyun **acepta las partes `image_url` y las TIRA EN
  SILENCIO** (sin 400, a diferencia de qwen3.7-max, que sí 400ea con
  *"Unexpected item type in content"*). Medido con
  `scratchpad/oraculo_vision.py`: **`prompt_tokens = 59`** para una
  imagen de 640×480 + prompt — el texto solo. Y en su razonamiento el
  modelo lo dice: *"no veo ninguna imagen en la conversación"*.
- Por lo tanto **la fila no se corrige: se ANULA**. `0/11/11` no mide un
  juez ciego-para-toques, mide **un modelo que nunca recibió los
  fotogramas** y aun así devolvió JSON bien formado, sin errores y
  perfectamente puntuable. La firma delatora (recall 0 + especificidad
  1.0 + cero rotas) es la de un ciego contestando "no" — no la de un
  portero estricto. deepseek queda **sin ficha de visión**, no reprobado.
- **Candado permanente** (`careo_grok_frames.py`): cada dictamen guarda
  `prompt_tokens` y marca `CIEGO` si es < 60×N_FRAMES; el resumen final
  imprime **FICHA NULA** y ordena correr el oráculo. Ningún modelo entra
  a batería visual sin pasar `oraculo_vision.py` primero (dígito + figura
  + color: 3/3 o no juega).

### Deriva de proveedores (medida 2026-08-09 — re-examen v3hd2)

Re-corrimos a 5 modelos sobre las MISMAS 22 (mismo orden) por sus
carriles actuales. Los proveedores cambian los modelos bajo el mismo
nombre; las fichas llevan `fecha_respuestas` exactamente por esto:

| modelo | v3hd (jul/ago) | v3hd2 (08-09) | Δ | lectura |
|---|---|---|---|---|
| qwen3.8-max-preview | 6+11=17 | **10+11=21** | +4 | ~~"preview" mutó; blanco móvil~~ → **CAUSA IDENTIFICADA (ver abajo): lanzamiento GA del 2026-08-03.** No fue mutación misteriosa, fue una fecha |
| qwen3.6-flash | 3+4=7 | 9+5=14 | +7 | otro modelo entero (la "resistencia rota" era de otra época/carril) |
| mimo-v2.5 | 10+7=17 | 10+3=**13** | −4 CHAT | ~~degradó~~ **CORREGIDO con 3ª corrida (v3hd3, mismo día): 11+5=16.** CHATARRA rebotó 7→3→5 = **varianza propia**, no deriva (su R5-texto ya daba 33% flip; confirmado en visión). Su JUEGO sí es roca: 10-11/11 en las 3 corridas — descubridor élite pero especificidad de volado; el comité que lo use exige R5 del par |
| muse-spark-1.2 | 3+11=14 | 5+11=16 | +2 | dentro de banda |
| glm-5.2 | 0+11=11 | 0+11=11 | 0 | carácter idéntico (ahora habla vía Token Plan; antes vacío) |

Consecuencias: (1) el comité minimax+mimo 20/22 de C0 se midió con el
mimo de JULIO — C0-criba nos salvó de doctrina sobre un fantasma; se
revalida con respuestas frescas. (2) El podio de HOY: qwen3.8-max 21 ·
qwen3.7-plus 20 · titular 18 — retadores $0 pero lentos (p95 >100 s); el
titular sigue siendo el único rápido. (3) Fichas v3hd2 en
`fichas_v42_v3hd2/` (no pisan el canónico). Estreno de nemotron-omni
(NVIDIA NIM): 7+8=15, 2 rotas.

### Auditoría de catálogo (2026-08-09, hallazgo de Isaac)

Isaac notó que **qwen3.8-max ya no es preview**. Consultado el catálogo
del Token Plan (`GET /models`, 11 modelos), se confirma y sale más:

| id en catálogo | fecha de alta | nota |
|---|---|---|
| `qwen3.8-max` | **2026-08-03** | GA. `qwen3.8-max-preview` **ya no está listado** (sigue respondiendo = alias no documentado) |
| `qwen3.7-max` | 2026-05-21 | **texto-only** — rechaza imágenes con HTTP 400 *"Unexpected item type in content"*. No examinable en batería visual |
| `deepseek-v4-pro` / `-flash-0731` | 2026-05-19 / 07-31 | **texto-only** (ver anulación arriba) |
| `qwen3.7-plus`, `qwen3.6-flash`, `glm-5.2` | — | ya fichados |

Tres lecciones, en orden de importancia:

1. **El salto 17→21 tiene causa fechada, no misterio.** El GA salió el
   08-03; nuestro re-examen fue el 08-09. La entrada "el preview mutó /
   blanco móvil" describía el síntoma. **Y el candado se levanta**: un GA
   *sí* es blanco fijo, así que qwen3.8-max **puede** aspirar al trono —
   pero la fila válida es la del **id canónico**, no la del alias. Las
   corridas del alias quedan como A/B: si apuntan al mismo peso, sus
   vectores por ventana deben coincidir ventana a ventana.
2. **La modalidad se verifica ANTES de gastar un examen** (`oraculo_
   vision.py`). Un gateway permisivo puede convertir a un modelo ciego en
   una ficha con números — que es exactamente lo que nos pasó.
3. **Leer el catálogo es barato y delata proveedores.** `created` da la
   fecha de alta; comparar contra la fecha de nuestras corridas separa
   deriva real de varianza propia sin correr nada.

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
Las mismas ventanas ×2: flip-rate ≤10%. Un juez que cambia de opinión sin
que cambie la evidencia está adivinando.

**Corrección de método (2026-08-09): "barajar el orden" NO aplica en
visión.** En el examen por frames cada ventana es una llamada de API
**independiente** — no hay contexto entre ventanas, así que permutar el
orden no cambia un solo byte del input: sería un no-op disfrazado de
prueba. (El R5-texto de julio sí barajaba de verdad: ahí el orden dentro
de un mismo reporte era parte del input.) El análogo honesto son **dos**
pruebas distintas:

- **(a) REPETICIÓN** — mismos frames, otra corrida → varianza de muestreo.
- **(b) DESFASE** — los mismos 12 pasos corridos **medio paso** (0.125 s),
  tubería `frames_careo_v2f` de `frames_desfasados.py` → robustez a *qué
  12 fotogramas le tocaron*. Un score que no sobrevive el desfase era
  suerte de tubería, no capacidad. Verificado que el frame desfasado cae
  a medio camino entre los originales (dif 4.03 vs 10.1 del paso entero).

Herramienta: `scratchpad/r5_analisis.py` — separa los flips que **cuestan**
(cambian acierto contra la verdad) de los que empatan.

#### Resultados R5-visión (2026-08-09, Token Plan $0)

| juez | normal | repetición | desfase | flip máx | veredicto |
|---|---|---|---|---|---|
| **qwen3.8-max (GA)** | 20/22 | 21·20·20 (alias) | **21/22** | **4.5%** | **PASA** |
| qwen3.7-plus | 20/22 | 17/22 | 18/22 | **22.7%** | **REPRUEBA** |

- **qwen3.8-max es roca.** Cinco medidas del mismo día caen en 20-21/22.
  Entre repetición y desfase: **0.0% de flip** — cambiarle los fotogramas
  no le mueve un dictamen. La ÚNICA ventana que alguna vez se le mueve es
  `control_f13488`, el toque exótico con la punta del pie — la misma que
  obligó a corregir nuestra propia verdad. Que su inestabilidad esté
  concentrada justo ahí es un aval, no un defecto.
- **El alias ES el GA**: `qwen3.8-max-preview` vs `qwen3.8-max` sobre los
  mismos frames = **0/22 flips**. Confirmado que el alias enruta a GA, y
  que el 17/22 de julio era el modelo pre-GA.
- **qwen3.7-plus queda fuera de la carrera**: 13.6% / 18.2% / 22.7% de
  flip según el par, y **todos los flips cuestan**. Su 20/22 del 08-06 fue
  un buen día, no una capacidad. Confirma la doctrina: *una corrida es
  anécdota*.

#### R5 DEL TITULAR — la prueba que nunca le hicimos (2026-08-09)

Se disparó por accidente: al correr al titular sobre material **nativo**
cayó 18/22 → 15/22 con 5 ventanas cambiadas. Eso es 22.7% de flip — la
misma magnitud con la que acabábamos de reprobar a qwen3.7-plus. Había dos
lecturas y no se podían distinguir sin medir: *(a)* la resolución le hace
daño, o *(b)* siempre fue ruidoso y su 18/22 fue un buen día.

Repetición en AMBOS materiales (~$0.93 USD / 17 MXN):

| material | corridas | flip |
|---|---|---|
| viejo (640→960) | **18/22 · 15/22** | **22.7%** |
| nativo 1920 | 15/22 · 15/22 · 13/22 | 5.3-16.7% |

**Es (b).** El titular reprodujo la caída **en el mismo material viejo**,
sin cambiar un píxel. La resolución no fue la causa.

| | corridas | media | rango | flip |
|---|---|---|---|---|
| titular gemini-3.5-flash-lite | 18·15·15·15·13 | **15.2** | **5** | hasta 22.7% |
| qwen3.8-max GA | 20·21·20·20·20 | **20.2** | **1** | ≤4.5% |

**La corona descansaba en una sola corrida afortunada.** El 18/22 histórico
no era el nivel del titular: era el techo de su rango. Su nivel real es
~15/22, y la brecha contra qwen3.8-max deja de estar en banda: **5.0
puntos = 2.1σ**. La comparación de arriba ("2.4 puntos, ~1σ, dentro de
banda") se hizo contra ese 18 y por eso concluía de más — queda corregida
aquí, no borrada.

Lección que se generaliza (v4.1 #: *una corrida es anécdota*): **también
aplica al titular**. Se le exigió R5 a todos los retadores y nunca al
que ya tenía el puesto — sesgo de statu quo puro. Regla nueva: **el
titular re-valida R5 cada vez que se examina a un retador serio**; si no,
se compara una media contra un máximo.

Los 503 de las corridas nativas (1 y 3 ventanas) son caídas transitorias
del servicio con 3 procesos Gemini en paralelo, no efecto del material.

#### LA FIRMA DE ISAAC (2026-08-10) — 60 ventanas multi-gimnasio

Primera verdad humana sobre material NUEVO (3 gimnasios, 3 vistas,
resolución nativa) desde que existe la batería. Resultado que reordena
todo:

| veredicto | ventanas |
|---|---|
| **FUERA** (rally vivo, toque fuera del clip) | **33 (55%)** |
| CHATARRA | 20 (33%) |
| JUEGO | 7 (12%) |
| DUDA | 0 |

**Más de la mitad del "desacuerdo" que minamos era NUESTRA VENTANA, no
capacidad de los jueces.** La estrategia de cosechar desacuerdo estaba
cosechando, sobre todo, nuestro propio defecto.

**Sobre las 27 decidibles** (7 JUEGO / 20 CHATARRA — desbalanceado, por
eso recall y especificidad van separados y NO hay total):

| juez | recall | especificidad | nota |
|---|---|---|---|
| **nemotron-3-nano-omni** (NVIDIA, $0) | **6/7** | **19/20** | el mejor del lote |
| qwen3.8-max | 4/4 | 11/11 | perfecto pero solo cubrió 15/27 (429) |
| qwen3.6-flash | 4/7 | 16/20 | |
| muse-spark-1.2 | 2/7 | **20/20** | portero, otra vez |
| **mimo-v2.5** | 4/7 | **3/20** | dice SÍ a 17 de 20 chatarras |

**Sobre las 33 FUERA — el hallazgo de carácter.** Cuando el rally está
vivo pero el contacto NO es visible, ¿quién se lo inventa?

| juez | dice SÍ en FUERA |
|---|---|
| qwen3.8-max 71% · mimo 69% · qwen3.6 65% · nemotron 65% | infieren |
| **muse-spark-1.2** | **6%** |

Cuatro de cinco **completan mentalmente el contacto** a partir del
contexto. Muse no. Su recall bajo nunca fue ceguera: **es negarse a
inferir**, y es la misma propiedad que le da especificidad 1.0. Eso lo
convierte en el único anti-alucinación medido del establo.

**mimo queda descalificado como descubridor**: 3/20 de especificidad, y
verificada a ojo una alucinación suya (`tb_s1e_neg3`: describió "toque de
colocada" donde el mosaico muestra marcador 0-23, jugadoras en piña y el
balón rodando muerto). De las 25 ventanas con un solo SÍ, 18 son suyas.

**Ensambles: ninguno le gana a nemotron solo.** Todo veto le mata plays
sin comprar especificidad (qwen3.6 AND nemotron: 4/7 y 19/20;
nemotron AND muse: 2/7 y 20/20 matando 4 plays). Consistente con lo que
ya había medido C0.

**ERRATA de esta misma sesión**: se afirmó que "un tercio de las negativas
del detector traen un toque que los 3 jueces ven por unanimidad" (16/48).
**Falso.** Con la firma: de las 23 marcadas como hueco de recall, solo
**4 son JUEGO real**; 15 son FUERA y 4 chatarra. Los jueces no veían
toques perdidos: los **inferían** del rally vivo. El hueco de recall del
detector estaba MUY sobreestimado por consenso de modelos — exactamente
el error que la firma humana existe para atrapar.

**Guardarraíl sobre el propio resultado**: la clase JUEGO quedó en **7
ventanas**. Con esa n, el 6/7 de nemotron y el 4/7 de qwen3.6 distan dos
ventanas: dentro del ruido. **No se corona a nadie con esto.** Y la razón
de que sean 7 es que 33 se fueron a FUERA — o sea que **arreglar CLIP_S
no solo mejora el examen futuro: recupera 33 ventanas hoy inservibles** y
lleva la batería nueva de 27 a ~60 decidibles.

#### BATERÍA v4.3 FIRMADA (2026-08-11) — el cuello era el MATERIAL

Las mismas 60 ventanas re-cortadas a 5 s / 20 fotogramas / nativo, firmadas
otra vez por Isaac (desde el celular, tres lotes).

| | 3 s | **5 s** |
|---|---|---|
| decidibles | 27 | **43** |
| JUEGO | 7 | **29** |
| CHATARRA | 20 | 14 |
| FUERA (material insuficiente) | 33 | **16** |

**Los 2 segundos extra rescataron 22 de 33 FUERA, y las 22 eran JUEGO** —
toques reales que con la ventana vieja contábamos como fallos del juez.

| juez | recall | especificidad |
|---|---|---|
| **qwen3.8-max** | **28/29** | **13/14** |
| titular gemini-3.5-flash-lite | 28/29 | 12/14 |
| gemini-robotics-ER-2 | 22/29 | 12/14 |
| gemini-robotics-ER-1.6 | 21/29 | 13/14 |

**EL TITULAR RESUCITÓ.** Empata a qwen3.8-max en recall. Su 15.2 de media
del 08-10 **no era su nivel: era la ventana escondiéndole toques**. La
conclusión de ayer ("la corona descansaba en una corrida afortunada")
queda MATIZADA: era cierta sobre material de 3 s, y ese material estaba
roto para todos por igual. Se conserva el hallazgo de su varianza (flip
22.7% medido dentro del mismo material), pero **su nivel no es 15**.

**ER-1.6 y ER-2 (embodied reasoning): no rompen el techo.** 21-22 de 29
contra 28 de los otros dos. El razonamiento espacial no compra nada en
esta pregunta — resultado negativo útil: el techo no es del linaje.

##### El hallazgo que reordena las prioridades

Isaac, firmando: *"ese material que les das a la IA está difícil, fue
difícil hasta para mí; definitivamente necesitamos mejor material"*. Con
número:

| vista | decidibles | jueces (recall/espec) |
|---|---|---|
| lateral-piso-madera | **83%** | |
| lateral-elevada | 80% | |
| **detras (arena grande)** | **62%** | |
| *solo donde el material da* | | **15/16 y 5-6/7 los cuatro** |

**Quitando la arena grande, los cuatro jueces aciertan casi todo y las
diferencias entre ellos se vuelven ruido.** Lo que separaba a los modelos
en las tablas previas no era capacidad: era cuánta basura les dábamos.

Consecuencia para el gasto de esfuerzo: **el rendimiento está en la
cámara, no en el catálogo**. Espec medida para el rig del Estatal —
lateral, elevada y CERCA (única vista con 0% sin resolver en su corte);
encuadre a UNA cancha (cada cancha extra le roba píxeles a la nuestra);
60 fps si el rig lo permite. El problema NO es resolución (ya estamos en
1920 nativo): es **distancia y ángulo**.

**Las 16 FUERA quedan marcadas como MATERIAL INSUFICIENTE**, fuera del
scoring y declaradas — no como fallos de ningún juez. Ocho son de
`detras`. Pedirle a un modelo que acierte donde el ojo humano que define
la verdad tampoco puede sería fabricar una vara falsa.

#### PENDIENTE v4.3 — la ventana es corta Y el prompt castiga al preciso

Observación de Isaac (2026-08-10) firmando el pool: *"intenta enviar clips
más largos... en algunos dijeron que no pero el clip se cortaba a medio
juego"*. Verificado en las descripciones de los 680 dictámenes del pool —
7 lo dicen explícitamente, y uno lo prueba:

> **mimo** sobre `hp8_segE_neg1`: *"No se observa toque de juego en la
> mitad de la secuencia; **el remate se realiza en el penúltimo
> fotograma**."*

El juez **vio el remate** y contestó "no". No se equivocó: **obedeció**.
`PROMPT_V3` pregunta por lo que pasa *"hacia la MITAD de la secuencia"*,
así que un toque en el fotograma 11 de 12 es, correctamente, "no hay
toque en la mitad". **Lo hemos venido contando como fallo de recall
cuando era precisión.** Parte del techo de 15-21/22 del establo entero es
esto, no capacidad.

Causa descartada: el clamp del corte (`t0 = max(0, frame/fps - CLIP_S/2)`
descentra el toque cuando cae antes de 1.5 s). Medido: **1/22** en la
batería congelada (`control_f10`, toque en t=0.17 s → fotograma 1 de 12) y
**2/150** en el pool. Real pero marginal.

**Receta para v4.3** (no se aplica hacia atrás: rompería la comparabilidad
de 13 fichas):
1. `CLIP_S` 3 → 4-5 s, con `N_FRAMES` escalado para sostener los 4 fps
   (16-20 fotogramas). Cuesta tokens en proporción.
2. **Y el arreglo que no cuesta nada**: dejar de forzar el centro. Pedir
   `{"contact": bool, "frame_del_toque": int}` en vez de anclar la
   pregunta a la mitad. Así un toque en el fotograma 11 entra como
   `contact:true, frame:11` y **nosotros** decidimos si cuenta — en vez de
   obligar al juez a decir que no. El ancla al centro existía para no
   re-pagar la misma jugada (`sep_min_f`); eso se resuelve mejor con el
   número de fotograma que con una negación forzada.
3. Re-medir el establo con la ventana nueva. La sospecha a falsear: parte
   del recall perdido es artefacto de la ventana, no ceguera del modelo.

#### muse-spark-1.2 sobre material nativo — ficha #13 CONFIRMADA

La ficha lo declaró **portero, no juez**; la duda razonable era que su
recall bajo fuera artefacto del material diezmado. No lo es:

| corrida | JUEGO/11 | CHATARRA/11 | total |
|---|---|---|---|
| v3hd (640→960) | 3 | **11** | 14 |
| v3hd2 (640→960) | 5 | **11** | 16 |
| **v3real1920 (nativo)** | **5** | **11** | **16** |

**Especificidad 1.0 en las tres, invariante al material.** Su techo de
recall es carácter, no compresión. Con 16/22 le gana a ambos Gemini en
material nativo — pero por otro camino: no es mejor juez, es un portero
excelente. Sigue en el mismo puesto de la ficha #13.

#### grok-4.6 — ficha de estreno (2026-08-13): el 4.5 con otro peinado

Salió el 08-12 (visión sí, 500K ctx, `reasoning_effort` hasta xhigh; hype
de frontera: "empata a GPT-5.6 Sol"). Pedido de Isaac: probarlo en high.
Protocolo completo, embudo respetado:

- **Oráculo 3/3** (996 ms). **Sonda v4.3** (2 ventanas nativas 20 frames):
  2/2, y en el control clavó `frame_del_toque=5` — el mismo fotograma que
  firmaron los 4 jueces y el ojo humano. Prometía.
- **Privacidad**: OpenRouter rutea a xAI con `data_collection: deny` —
  examinable con caras de menores. `usage.include` reporta costo exacto.
- **Costo v4.3 medido**: $0.108/ventana (41,355 prompt tokens; el input
  domina — bajar el effort no ahorra casi nada). Batería completa ≈
  $6.30 con $3.49 de saldo → **criba de 22 nativa primero** (~$1.24).
- **Criba (batería congelada 22, material nativo, tag v3real1920, high)**:

  | | JUEGO/11 | CHAT/11 | /22 | mediana | p95 | costo |
  |---|---|---|---|---|---|---|
  | grok-4.6 high | 6 | 9 | **15** | 23.5 s | 53.9 s | $1.24/22 |
  | grok-4.5 (v3hd) | 7 | 8 | **15** | — | 31.6 s | $0.35/22 |
  | qwen3.8-max (nativo) | 9 | 11 | 20 | 55 s | 141 s | $0 |
  | titular 3.5-flash-lite (nativo) | 7 | 8 | 15 | 3.2 s | 5.3 s | $ |

- **Veredicto: 4.6 = 4.5 en nuestra cancha.** Mismo 15/22, perfil
  barajado dentro de banda (±1.66/columna). El salto de versión + el Elo
  de frontera no compran ni una ventana aquí — confirmación n+1 de
  careo-no-fama, ahora con release de AYER. Contra el campo nativo queda
  a media tabla: empata al titular en total (sin su velocidad) y qwen le
  saca 5 (≈2σ, fuera de banda) siendo $0.
- **Posición**: la ficha sugiere TIER-2 veto (espec 9/11), pero el banco
  de vetos ya tiene a qwen (11/11, $0) y a muse (anti-alucinación, $0) —
  un veto PAGADO y peor no tiene silla. **Archivado: banca (caro), mismo
  cajón que grok-4.5.** El v4.3 completo NO se gasta: la criba lo
  resolvió por $1.24 (el embudo trabajando). La sonda 2/2 queda como
  recordatorio de que 2 ventanas son anécdota.
- Saldo OpenRouter tras el examen: ~$2.26 (reservado para kimi-k3/QA).

#### Careo multimodal del 08-16 (pedido de Isaac): ministral y glm-4.6v

**ministral-14b-2512** (visión, pesos abiertos, $0.2/M): oráculo 3/3 pero
**HTTP 400 en las 22** — Mistral acepta **máximo 8 imágenes por request**
y la batería congelada es de 12. *No examinable con el protocolo actual*
(ni reprobado ni fichado); revisable si sube el tope. El candado quedó
medido: 12→400, 8→OK, 4→OK.

**glm-4.6v** ($0.3/M, el GLM de visión más nuevo y barato): la historia
en tres actos —

| corrida | JUEGO/11 | CHAT/11 | /22 | nota |
|---|---|---|---|---|
| sin thinking | 10 | **0** | 10 | máquina-de-SÍ: debajo del apostador |
| con thinking | 10 | **9** | **19** | ¡2º del establo! · 26.6 s mediana · $0.065 |
| con thinking (R5) | 9 | 6 | 15 | **flip 27% (6/22) y los 6 CUESTAN** |

**Veredicto: REPRUEBA R5** (vara ≤10%) — el mismo modo de falla que
qwen3.7-plus (22.7%, todos cuestan). Archivado: banca volátil. La casa
GLM completa su colección: 5.2 máquina-de-NO, 4.6v máquina-de-SÍ sin
pensar y volado pensando.

**⭐ Lección de método que se queda**: "thinking NO mejora en frames
(medido 3×)" era cierto en los linajes gemini/qwen — en GLM-V el
pensamiento vale **9 puntos de especificidad** (0→9). La perilla de
thinking es POR LINAJE: en todo estreno se mide PAREADA (on/off en la
misma criba), nunca se asume. Y el corolario de presupuesto: apagarla
sin careo puede fabricar una máquina-de-SÍ falsa (casi archivamos a
glm-4.6v con la etiqueta equivocada).

#### Leaderboards: hay que abrir las barras (2026-08-09, capturas de Isaac)

Del Vision Arena (145 modelos, 1.19M votos, corte 06-ago-2026):

- **qwen3.8-max es #2 mundial** (1301 ±9), solo detrás de claude-fable-5
  (1315 ±9). Corroboración externa e independiente de lo que medimos aquí.
- **Pero en el enfrentamiento directo, qwen3.8-max le GANA al #1**: la
  matriz par-a-par da **0.65** a su favor... sobre **48 peleas**. Con esa
  n el intervalo es ±13 pp: no alcanza para ordenar. **Arena tiene
  exactamente nuestro problema de resolución**, y por eso su propia
  gráfica dibuja intervalos traslapados del #2 al #11.
- **Las dos métricas de Arena se contradicen en el modelo que nos
  importa**: `gemini-3.6-flash` es #7 por Elo (1295) y **último de 19 por
  tasa de victorias** (42.69%). Nuestro careo independiente también lo
  pone abajo (15/22, recall 4/11) — coincide con el win-rate, no con Elo.

**Corrección a la doctrina de careo-no-fama**: la lección no es "la fama
miente" sino **"un número resumen de leaderboard no es una medición"**.
Elo agrega sobre oponentes desiguales; la tasa de victorias promedia sin
pesar; el head-to-head tiene n minúscula. Antes de citar un ranking hay
que abrir las barras y ver la n del par que interesa. Lo que sí sobrevive
intacto: **muse-spark-1.2 tiene MEJOR tasa de victorias que qwen3.8-max
en Arena** (52.91 vs 52.64) y en nuestra cancha uno es portero con recall
5/11 y el otro titular natural con 9/11 — para nuestra tarea el orden se
invierte.

#### gemini-3.6-flash — ficha nueva (2026-08-09)

15/22 (JUEGO 4/11, CHATARRA 11/11) sobre material nativo. Se le escapan
más de la mitad de los toques reales: **no es sucesor**. Mismo precio de
input que el 3.5-flash con output 17% más barato y ~2× más rápido — pero
eso no compra recall. Costó $1.58 USD (29 MXN) saberlo.

#### El estado real de la sucesión

| | JUEGO | CHAT | total | mediana | p95 | costo |
|---|---|---|---|---|---|---|
| titular gemini-3.5-flash-lite | 7 | 11 | **18/22** | **3.2 s** | **5.3 s** | $ |
| qwen3.8-max GA | 9-10 | 11 | **20-21/22** | 55.3 s | 141.2 s | $0 |

**2.4 puntos de ventaja con σ≈2.35 es ~1σ: dentro de la banda.** Con 22
ventanas el retador NO puede probar que es mejor — puede probar que es
*estable* (eso ya lo hizo) y que es *gratis*. Y paga 17× en mediana y 27×
en p95, que para portero es descalificante y para juez de reporte
nocturno es irrelevante.

**Por eso la batería tiene que crecer**: la decisión no está bloqueada por
falta de candidato, está bloqueada por falta de *resolución*. El pool
multi-gimnasio de 150 ventanas (`pool_bateria_nueva.py`) existe para eso.
Sin ese instrumento, coronar sería elegir por ruido.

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

<!-- BOARD_V42:START -->

## Draft board v4.2 (GENERADO desde las fichas — no editar a mano)

Fuente: `fichas_v42/ficha_*.json` · scorer `verdad_final_y_rescore.py@ronda2+sondas` · batería 22 (11/11) · banda/22 ±2.35.
Primarias **recall + especificidad** (no dependen de prevalencia); el /22 solo corona al titular. `pos` = tier.

| modelo | J/11 | C/11 | /22 | recall | espec | prec_calle | p95 ms | $ | pos |
|---|---|---|---|---|---|---|---|---|---|
| qwen37-plus | 9 | 11 | 20 | 0.818 | 1.0 | 1.0 | 122466 | $0 | ①candidato a juez titular |
| gemini-35-flash-lite | 8 | 10 | 18 | 0.727 | 0.909 | 0.585 | 5109 | 0.092 | ①candidato a juez titular |
| mimo-v25 | 10 | 7 | 17 | 0.909 | 0.636 | 0.306 | 57521 | $0 | ②descubridor de suaves |
| qwen38-max-preview | 6 | 11 | 17 | 0.545 | 1.0 | 1.0 | 105770 | $0 | ②segundo lector / veto |
| gemini-36-flash | 6 | 10 | 16 | 0.545 | 0.909 | 0.514 | 9919 | 0.353 | ②segundo lector / veto |
| gpt-56-luna | 5 | 11 | 16 | 0.455 | 1.0 | 1.0 | 13876 | 0.144 | ②segundo lector / veto |
| minimax-m3 | 10 | 6 | 16 | 0.909 | 0.545 | 0.261 | 8190 | 0.048 | ②descubridor de suaves |
| grok-45 | 7 | 8 | 15 | 0.636 | 0.727 | 0.292 | 31612 | 0.346 | ②segundo lector / veto |
| nemotron-3-nano-omni-30b-a3b-reasoning | 7 | 8 | 15 | 0.778 | 0.727 | 0.335 | 46231 | $0 | ②segundo lector / veto |
| gemini-31-flash-lite | 8 | 6 | 14 | 0.727 | 0.545 | 0.22 | 5021 | 0.075 | ②descubridor de suaves |
| muse-spark-12 | 3 | 11 | 14 | 0.273 | 1.0 | 1.0 | 16572 | $0 | ②segundo lector / veto |
| deepseek-v4-flash-0731 | 0 | 11 | 11 | 0.0 | 1.0 | None | 10654 | $0 | ②segundo lector / veto |
| glm-52 | 0 | 11 | 11 | 0.0 | 1.0 | None | 21046 | $0 | ②segundo lector / veto |
| qwen36-flash | 3 | 4 | 7 | 0.75 | 0.8 | 0.398 | 59280 | $0 | R6-texto primero; si nada: sin nicho medido en esta bateria, revisable cuando crezca |
| llama-4-maverick | 5 | 0 | 5 | 1.0 | 0.0 | 0.15 | 16404 | 0.028 | R6-texto primero; si nada: sin nicho medido en esta bateria, revisable cuando crezca |

*15 modelos · azar = 11/22 · prec_calle asume prevalencia 0.15 (la calle NO es 50/50).*
<!-- BOARD_V42:END -->

## Tabla vigente (R2, batería humana, frames HD, 2026-07-26)

> **Bitácora congelada** (hacia atrás no se toca). El board VIGENTE se
> genera desde las fichas — ver "## Draft board v4.2" arriba
> (`scratchpad/generar_board.py`). Esta tabla queda como registro
> histórico; su fila de deepseek está corregida por errata (ver "## El
> marcador es un draft").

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

**3.7 Flash salió (2026-08-13) — examen EN PAUSA por escritorio**
(pregunta de Isaac: *"¿no quieres buscar en arena antes de gastar
créditos?"* — correcto, y gratis): pitch 100% coding/agentes
(AutomationBench 2×, DeepSWE 49→65; de visión solo video largo y
gráficas); **sin datos de Vision Arena aún** (solo Agent Arena #20);
**NO hay 3.7-flash-LITE** — el tier del titular sigue teniendo al 3.5
de último modelo, este es el tier caro-rápido donde el 3.6 ya reprobó
(recall 4/11, $1.58 saberlo); precio intro $0.75/M entrada (a $1.50 en
enero). **Veneno del free tier**: la API gratis SÍ lo incluye pero
entrena con los datos → prohibido para frames de menores; solo oráculo
sintético. Disparadores para examinarlo: (a) win-rate de Vision Arena
con barras abiertas ganándole a la clase flash-lite, o (b) que salga
3.7-flash-lite. Criba nativa de 22 estimada ~$0.35 del saldo Gemini
cuando toque.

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

**Manual qwen3.8-max (banco de Roboflow, leído 2026-08-13, link de
Isaac):** corroboración externa #2 (tras Vision Arena) y con desglose por
tarea. (1) **"El mejor VLM de detección de su banco"** (80.8% mAP) y a la
vez **"de los más lentos probados"** — exactamente nuestro perfil medido:
juez de precisión para lote nocturno, jamás portero. (2) **Extracción de
datos/OCR es su HOYO**: décimo lugar, ~10 pp bajo flash, alucina valores
→ NO darle nunca la cascada OCR ni lectura de marcador (evidencia
externa; nosotros no lo teníamos medido). (3) Localización: pide cajas
**XYXY normalizado 0-1000** (Gemini es [ymin,xmin,ymax,xmax]) — para R6
de esquinas/cal, pedir en SU formato y des-escalar nosotros. (4)
**Dibujar la caja sobre la imagen le gana a darle coordenadas en texto**
— truco para careos de anclaje; ojo: una sola caja marcada la interpretó
como "detecta a las del mismo equipo", no "detecta jugadoras". (5)
Pesos abiertos: el gemelo MoE `qwen3.8-2.4t-a95b` ya está en OpenRouter
(irrelevante: max es $0 en Token Plan); el **Qwen3.8-27B denso** anunciado
para 08-12 aún no aparece en NIM ni OpenRouter — VIGILAR: candidato a
juez local / linaje futuro de Alba cuando haya carril.

**Benchmarks del 27B salieron (08-14, Reddit vía Isaac; re-checado: sigue
sin carril).** Lo real: un 27B denso abierto ≈ 3.7-Plus en visión
(RealWorldQA 85.9/86.9, OmniDoc 91.1/91.4) y >> Glimmer-30B en todo.
Las letras chicas: prompt fijo para el 27B vs "mejor de dos" para
rivales en MathVision; benchmarks de la casa; HLE juzgado por GPT-4o.
Y el ancla nuestra: 3.7-Plus, su empate de benchmark, aquí reprobó R5
(flip 22.7%) — empatar benchmarks no compra estabilidad. **Disparador
armado**: al aparecer en NIM/OpenRouter/**nube de Ollama** → oráculo +
criba de 22 nativa, $0-centavos. Si la familia 3.8 saca un 8B, ese es el
upgrade de linaje de Alba (la base actual es Qwen3-VL-8B).

#### qwen3.8-27B — EXAMINADO (2026-08-16): el descubridor abierto

Apareció en OpenRouter el 08-14 ($0.45/M in, 262K ctx, texto+imagen+video,
pesos abiertos Apache-2). Embudo completo: oráculo **3/3** → criba de 22
nativa.

**Primero, la ficha NULA que casi publicamos.** La corrida 1 dio 1/15 con
**10 de 22 ventanas "sin JSON"**. Leídas las respuestas CRUDAS (regla v4.1
#6): `finish_reason=length`, los 6,000 tokens quemados **pensando**,
`content` vacío. Ese marcador medía NUESTRO techo de tokens, no al modelo
— igual que nemotron-lightning el 08-12. Perillas medidas en la misma
ventana:

| variante | latencia | costo | resultado |
|---|---|---|---|
| `chat_template_kwargs.enable_thinking=false` | 98 s | $0.030 | sigue truncado (OpenRouter no lo pasa) |
| **`reasoning.enabled=false`** | **9.7 s** | **$0.011** | **JSON limpio y correcto** |
| `max_tokens=24000` (dejarlo pensar) | 458 s | $0.044 | correcto, 47× más lento |

**CANDADO DE TRUNCADO (nuevo en `careo_grok_frames.py`)**: hermano del de
ceguera. `finish_reason == 'length'` + `content` vacío → grita **FICHA
NULA** y nombra la perilla. Dos veces bastaron para volverlo código.

**Ficha real (22 nativa, thinking OFF — la config correcta para
clasificación según la guía Gemini y nuestro triple careo):**

| | JUEGO/11 | CHAT/11 | /22 | mediana | p95 | costo |
|---|---|---|---|---|---|---|
| qwen3.8-max (MoE 2.4T) | 9 | 11 | 20 | 55 s | 141 s | $0 |
| **qwen3.8-27B (denso, abierto)** | **10** | 7 | **17** | **10.5 s** | **13.7 s** | $0.011/ventana |
| titular 3.5-flash-lite | 7 | 8 | 15 | 3.2 s | 5.3 s | $ |

- **Recall 10/11 = el mejor del establo** (empata a mimo y minimax), con
  especificidad 7/11 (dice sí de más). Perfil de **descubridor**, no de
  juez — y **5× más rápido que su hermano MoE**.
- **R5-repetición: PASA, y con la firma del linaje.** Corrida 2 = 16/22
  (9 · 7). **Flip 1/22 = 5%**, y el único dictamen que se mueve es
  `control_f13488` — **la misma y única ventana que le flipea a
  qwen3.8-max** (el toque exótico con la punta del pie que obligó a
  corregir nuestra propia verdad). El denso abierto hereda la estabilidad
  del MoE de 2.4T: 4.5% vs 5%, concentrado en el mismo caso límite. La
  cautela que aplicaba —el perfil 10/7 es el de mimo, que reprobó R5 con
  33%— queda **descartada con medición**: mismo perfil, carácter opuesto.
  Especificidad 7/11 invariante en ambas corridas (roca); el recall es lo
  que oscila (10 → 9).
- Lo que lo hace distinto de todos los demás candidatos: **pesos
  abiertos + 27B denso**. Si rinde estable, es a la vez juez de carril
  barato Y candidato a fierro propio (hoy inviable: 18 GB vs 15.3 de RAM,
  ver abajo) — y linaje futuro de Alba si sacan un 8B.

Checado 08-14 (pregunta de Isaac): en **Ollama está pero solo LOCAL**
(12 tags, todos 27B, mínimo 18 GB — inviable en la laptop: el prefill
de visión sería de minutos por fotograma); su NUBE no lo tiene (único
qwen: 3.5). Hallazgo lateral: la nube de Ollama sí tiene a **Kimi K3**
— carril alterno potencial para el refutador (texto+dorsales, sin
caras, permitido por DATOS.md); pendiente: key + política de datos +
trampa v2 de sanidad antes de confiarle lotes.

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

### nemotron-3.5-lightning-30b-a3b (NVIDIA NIM, $0) — R6-texto de estreno (2026-08-12)

Salió el **08-11** (30B MoE, 3B activos, híbrido Mamba-2, 1M de contexto).
**Texto-only oficial** ("Input Type(s): Text") → sin ficha de visión y sin
gastar oráculo: el candado de modalidad trabajó de escritorio. Ya vive en
nuestro carril NIM ($0). Trampa dura, 1 pasada declarada:

- **Operación**: 404s transitorios el día siguiente al estreno (2 seguidos
  → 8/8 OK minutos después; el arnés ahora reintenta 404). Razonador que
  vuelca el pensamiento a `reasoning_content` y deja `content` limpio SI
  hay cancha: con `max_tokens=8000` se truncó a media razón y el marcador
  (2/6) medía el techo de tokens, no al modelo — con 32k dictaminó
  completo. Dos perillas verificadas apagan el thinking:
  `chat_template_kwargs.thinking=false` y `reasoning.effort=none`.
- **Marcador crudo del arnés**: 6/6 plantadas + "4 falsas alarmas", 77.6 s.
  **Tres de las 4 FA eran mentira del EXAMEN, no del modelo**: la trampa
  se plantó el 07-27 y el bundle se regeneró el 07-29 (ingesta del
  nacional) → T4/T5/T7 son HOY falsas de verdad, y Lightning las cazó con
  cifras exactas del bundle vigente (15 dorsales/232.6 s · 2651/2088 ·
  19 toques/351.4 s). Re-puntuado a mano contra el bundle actual:
  **6/6 plantadas (incluidas L1/L2, las composiciones cruzadas que solo
  kimi y mimo habían cazado) + 3/3 verdades caducas + 1 FA genuina**
  (auditando a la #26 citó los datos de la #20 — fila vecina: el vicio
  "casar mal" en versión lectura).
- **CLAVE CADUCA — lección v4.1 #2 violada en casa, RESUELTA al día
  siguiente**: `trampa_dura.py` y `r7_maraton_refutador.py` leen el
  bundle FRESCO de disco; toda corrida posterior al 07-29 00:10 se
  puntuó contra clave vieja. **Arreglo (2026-08-13, orden de Isaac)**:
  trampa **v2** re-plantada contra el bundle vigente (mismas 6 clases,
  cifras nuevas; dos mentiras de la v1 son ahora verdades corregidas —
  trampa extra contra el que "recuerda") + **candado de MD5 al
  importar**: si el bundle cambia, el módulo se niega a puntuar hasta
  re-plantar. Scorer auto-examinado (6/6 L · 7/7 T · cero cruces) antes
  de gastar una llamada.
- **R5 sobre la clave fresca (2026-08-13): lightning REPRUEBA, kimi se
  ratifica.**

  | auditor | A · A2 · B | flip | FA | veredicto |
  |---|---|---|---|---|
  | nemotron-lightning | 5/6 · 4/6 · 5/6 | **50%** (L1,L2,L6) | **0** | caza las composiciones por racha, no estable — el modo de falla de mimo |
  | **kimi-k3** 👑 | 6/6 en trampa que jamás vio | — | 0 | **asterisco RESUELTO**: el titular es real, no artefacto de clave caduca |

- **Posición final de lightning: archivado con nicho** — barrendero $0
  volátil (0 FA en todo lo medido, puntería 4-6/6 inestable); **ling
  conserva el puesto de barrendero estable** (4/6 ×3, 0% flip) y **kimi
  la titularidad, re-blindada**. Revisable si sale versión estable del
  linaje. Su 1M de contexto sigue fichado para analista longitudinal
  (eje distinto, sin examinar).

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
