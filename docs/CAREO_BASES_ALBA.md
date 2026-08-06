# Careo de bases para Alba — Empleo A (play / junk / none)

**Fecha**: 2026-08-03 · **Costo total**: $0.32 USD en OpenRouter
**Herramientas**: `scratchpad/sanity_empleo_a.py`, `scratchpad/tabla_bases.py`,
`scratchpad/efecto_pensamiento.py`

## Qué se midió

Verdad = las 93 semillas donde gemini-3.5-flash-lite y qwen3.8-max-preview
coinciden en la clase-y3. Todas las alumnas se puntúan sobre el **mismo**
terreno común (64 ventanas: 48 none, 16 play) — un marcador sobre 93 no se
compara con uno sobre 85.

## Resultado

| alumna | acierto | P(play) | R(play) | F1 | latencia | dónde |
|---|---|---|---|---|---|---|
| qwen3.5-9b-ud (Q4) | 89% | 0.76 | 0.81 | **0.79** | 346 s | laptop |
| gemma-4-26b-a4b-it | 83% | 0.62 | 0.81 | **0.70** | 4 s | nube |
| qwen3.5-35b-a3b | 78% | 0.53 | 1.00 | 0.70 | 4 s | nube |
| gemma-4-31b-it | 88% | 0.90 | 0.56 | 0.69 | 12 s | nube |
| qwen3-vl-8b-ud (Q4) | 88% | 1.00 | 0.50 | 0.67 | 214 s | laptop |
| **gemma-4-12b-qat-ud** *(base actual de Alba)* | 50% | 0.33 | 0.94 | **0.48** | 183 s | laptop |
| qwen3.5-9b (nube, amordazado) | 69% | 0.41 | 0.56 | 0.47 | 6 s | nube |

Latencias de laptop y de nube **no son comparables entre sí** (hardware
distinto); sí lo son entre alumnas del mismo carril.

## Los tres hallazgos

### 1. La base que elegimos para Alba es la peor de la lista

`gemma-4-12b-qat` saca F1 0.48 con P 0.33 / R 0.94: dice "play" a casi
todo. Es exactamente la enfermedad que Alba debía curar (la precisión
0.32 de touch_machine), y la base la comparte.

**Matiz que no se puede saltar**: esto es habilidad EN CRUDO, no potencial
de fine-tune. Una base que dice "sí" a todo puede afinar bien justamente
porque ya tiene el recall; lo que le falta es el umbral, que es lo que
enseña el entrenamiento. No archiva la base — la pone en duda y obliga a
correr el fine-tune contra al menos una alternativa.

### 2. Pensar vale 0.35 puntos de F1 — pero cuesta 60×

Misma alumna (qwen3.5-9b), mismas ventanas pareadas:

| | latencia | acierto |
|---|---|---|
| amordazada | 6 s | 21/33 |
| razonando | 62 s | 25/33 |

Pensar arregló 7 y rompió 3. El razonamiento es de dónde sale su
habilidad, no un adorno.

**Consecuencia dura**: a 346 s por ventana en la laptop, la campeona
tardaría **83 horas** en filtrar las 866 ventanas de la cosecha. Alba es
un FILTRO que tiene que pasar miles de ventanas — una alumna que necesita
6 minutos de pensamiento por ventana no es un filtro, es un juez, y
jueces ya tenemos. **La campeona es inservible en la configuración con
la que gana.**

### 3. La bandera de razonamiento no aplica igual a todos

Verificado pareado con `efecto_pensamiento.py`:

- **qwen3.5-9b**: la bandera funciona. 6 s → 62 s, 30% de las
  predicciones cambian.
- **gemma-4-26b-a4b**: la bandera NO hace nada. 99% de predicciones
  idénticas, misma latencia (4 s vs 4 s).

Por eso su 0.70 **no está amordazado: es su nota real, contestando
directo.** Es el único de la lista que está en el cuadrante que Alba
necesita — bueno SIN pensar.

## Lo que esto le hace al plan

El fine-tune sigue siendo la respuesta correcta, y este careo explica por
qué: entrenar mueve la habilidad del *tiempo de inferencia* (pensar caro)
al *tiempo de entrenamiento* (pagado una vez). Un modelo afinado contesta
directo y saca su acierto de haber visto 4,657 ejemplos, no de razonar 6
minutos.

Lo que sí cambia es **contra qué base**. `gemma-4-26b-a4b` (26B totales,
4B activos) entra a la lista de candidatos con el mejor perfil
bueno-y-directo, y con el argumento extra de que su costo de inferencia
es el de un modelo de 4B.

**Bloqueo de hardware**: pesa ~14 GB a Q4. La laptop tiene 16 GB totales
(15.3 visibles, 0.9 libres bajo carga) en **un solo canal** — no cabe, y
aunque cupiera correría a la mitad del ancho de banda posible. Ver la
nota de RAM en `docs/OPTIMIZACIONES.md`.

## La vara es demasiado corta — y no se puede alargar gratis

Al entrar el control razonado a la tabla, el terreno común quedó en **64
ventanas con solo 12 play**. Con ese denominador una ventana de
diferencia mueve el recall 0.08: **solo los extremos están resueltos**
(gemma-4-12b es claramente el peor; qwen3.5-9b local claramente bueno).
El orden del medio es empate dentro del ruido y no debe citarse.

### Negativo medido: no hay consenso gratis en la ola

Idea descartada: "los 7,002 de la ola deben tener miles de ventanas con
dos maestros; ahí está la vara grande". Censo real:

| | ventanas |
|---|---|
| con ≥2 maestros independientes (contrato v3) | **7** |
| de un total de | 7,002 |

La causa es de diseño: la fábrica particiona por `md5(id) % N` justo para
que las aulas **no** dupliquen trabajo. Las 93 semillas de la vara actual
salieron de una doble-etiquetada deliberada, no de la ola.

**Dos trampas en el primer censo, ambas de bulto** (corregidas en
`cerrar_cosecha.py`):

1. `etiquetas_consolidadas.jsonl` es un DERIVADO de las salidas de las
   aulas. Contarlo como maestro es hacer que gemini se dé la razón a sí
   mismo — daba "x53 de margen de crecimiento" donde no hay ninguno.
2. `etiquetas_maestro_v1_ANGOSTA.jsonl` usa el prompt **v1**. Mezclarlo
   con verdad v3 es comparar respuestas a preguntas distintas.

### Cómo sí: fabricar el consenso a costo cero

gemini ya etiquetó 5,128 ventanas con el contrato v3. El plan de Aliyun
es de **cuota fija**, así que pasar qwen3.8-max por ventanas que gemini
ya vio cuesta tiempo de máquina, no dinero.

- Muestra **aleatoria** de 400 (no estratificada) para conservar el prior
  natural de play — así la precisión medida es la de despliegue y no hay
  que corregir por sesgo de muestreo. Salieron 129 play / 271 none (32%,
  que calza con el 31% del corpus).
- Vara: 93 → ~300 de consenso · play: **12 → ~100**.
- Requirió una palanca nueva en el maestro: `AULA_GRUPO` acota qué
  archivos cuentan como "ya hecho". Sin ella el 2º lector ve la etiqueta
  de gemini y se salta justo lo que debe rehacer.

## Pendientes

- `qwen3.5-35b-a3b` razonando: no se corrió (output a $1/M × ~6k tokens
  de pensamiento = ~$0.54, no alcanzaba el crédito). Su 0.70 amordazado
  con R=1.00 sugiere que podría subir.
- El control `qwen3.5-9b` razonando en nube quedó a medias (33/85, 18%
  truncado a 12k tokens) — suficiente para probar el efecto, insuficiente
  para puntuarlo en la tabla.
- Ninguna de las alternativas se ha probado **afinada**. El careo mide
  bases, no Albas.
