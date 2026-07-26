# Plan: Gemma-alumna — fine-tune del juez local (post-León)

Objetivo: un modelo LOCAL (Gemma 12B, adaptadores QLoRA) que herede el
oficio del juez de video — dictaminar TOQUE DE JUEGO con el contrato v3 —
entrenado con la verdad de cancha de Isaac y evaluado con el examen que ya
tumbó y coronó jueces reales. Endgame de la sucesión: cero dependencia de
APIs para el careo diario.

## 1. La ruta técnica (stack mínimo)

| Pieza | Qué hace | Doc |
|---|---|---|
| Unsloth | QLoRA rápido en Colab (notebooks Gemma listos) | github.com/unslothai/unsloth |
| PEFT | Adaptadores LoRA (el corazón) | huggingface/peft |
| TRL `SFTTrainer` | Entrenamiento supervisado con nuestro JSONL | huggingface/trl |
| bitsandbytes | Cuantización 4-bit (12B cabe en Colab) | — |
| Model card Gemma | Plantilla de chat + términos | HF google/gemma |

Flujo: dataset JSONL → Colab (Unsloth+QLoRA, GPU T4/A100) → adaptadores →
merge → GGUF → LM Studio local (el QAT que ya vive en la laptop es para
INFERENCIA; el entrenamiento usa los pesos HF y se re-cuantiza al final).

NO necesitamos: DeepSpeed/FSDP (multi-GPU), full fine-tune, vLLM.

## 2. El dataset (el activo que nadie más tiene)

Formato: instrucción visual — 3-5 frames por ventana (misma tubería de los
careos) + pregunta v3 + respuesta JSON con el contrato de producción
(`contact/contact_type/action/visibility/description`). El alumno se
entrena para SER el juez, con el mismo contrato — drop-in.

Fuentes, por tier de calidad:

- **Tier A (verdad humana de Isaac)**: la batería v3 (22 ventanas, 11
  JUEGO/11 CHATARRA re-etiquetadas clip a clip), las marcas 'd' de los
  reviews, los botes pre-saque del nacional. Poco volumen, oro puro:
  se usa para EVAL (examen) y few-shot, no se quema en entrenamiento.
- **Tier B (juez-confirmado)**: dictámenes del maestro con review humano
  encima (seg1 30/30 + lo que venga del lote nuevo). Entrenamiento.
- **Tier C (máquina consistente)**: toques con gate real/suspect
  (224+111 y creciendo con pixel-rescue), rechazos del gate como
  negativos duros, cortinillas (sat<25), interludios por scoreboard.
  Entrenamiento masivo.
- **Hard negatives con firma propia**: chatarra de los 8 tipos que Isaac
  catalogó (red/agarrado/bote/patada/fantasma/balón muerto/rodando/pase
  entre rallies) + fantasmas de OCR (44=4, 28=23 con trenza) para la
  tarea de dorsales.

Maestro de etiquetado masivo: **gemini-3.5-flash-lite flat** (el campeón,
18/22 humano) con **qwen3.8 de segundo lector** (chatarra 11/11) — las
ventanas donde DISCREPAN van a revisión de Isaac (active learning barato:
sus ojos solo donde pagan).

Tareas del curriculum (multi-task, mismo formato):
1. Dictamen v3 (contacto de juego + tipo + visibility) — la principal.
2. Lectura de dorsal (crops del embudo + fantasmas como trampa).
3. Frontera rally/interludio/cortinilla.
4. Zona de caída (tercios con clamp).

Volumen estimado al cierre del nacional: ~300-500 ventanas etiquetables +
~1,500 crops de dorsal + negativos. Chico pero DENSO — QLoRA con pocos
miles de ejemplos de alta señal es el régimen correcto.

## 3. El examen de titulación (ya existe)

El alumno rinde la MISMA batería humana v3 por la MISMA tubería de frames:

- **Aprueba** si ≥ gemini-3.5-flash-lite (18/22) en la batería balanceada.
- Se le exige además: 0 mudos (el fallo Kimi), visibility honesta en
  frames pobres, y JSON válido al primer intento ≥95%.
- Ranking de referencia (2026-07-26): 3.5-lite 18 · qwen3.8 17 · 3.6 16 ·
  grok 15 · 3.1 14 · azar 11.

Regla de la casa: jamás asciende sin careo ganado. Si aprueba en frames,
sigue careo en producción sombra (shadow selector) un partido completo.

## 4. Privacidad y reglas duras

- Dorsales SÍ, nombres JAMÁS en el dataset (los nombres viven solo en
  data/rosters/ local, fuera de git y fuera de Colab).
- Dataset a Colab por el Drive privado de Isaac; borrar del Drive al
  terminar el entrenamiento.
- El bloque `run`/proveniencia acompaña cada ejemplo (de qué partido/run
  salió cada etiqueta — auditable).

## 5. Cronograma propuesto

| Fase | Cuándo | Qué |
|---|---|---|
| 0. Cierre nacional | ahora | La fábrica termina el lote (las etiquetas se acumulan solas) |
| 1. Exportador | semana post-León | Script que cosecha ventanas+crops → JSONL con tiers y proveniencia |
| 2. Etiquetado masivo | misma semana | Maestro 3.5-lite + segundo lector qwen sobre el lote completo; discrepancias a Isaac (~1h de sus ojos) |
| 3. Colab v0 | siguiente fin | Unsloth + QLoRA sobre Gemma 12B; primera pasada corta |
| 4. Examen | al salir del horno | Batería v3; iterar dataset/hiperparámetros hasta vencer al campeón |
| 5. Producción sombra | si aprueba | Juez local en shadow un partido completo; careo final |

## 6. Lo que Isaac puede ir leyendo (ruta corta)

1. PEFT: concepto LoRA (15 min).
2. Unsloth: notebook de Gemma en Colab (verlo correr, 30 min).
3. TRL SFTTrainer: formato de dataset conversacional (15 min).
4. Model card de Gemma: plantilla de chat (10 min).

Con eso entiendes cada línea del notebook que vamos a correr. El resto
(bitsandbytes, NF4, GGUF) se aprende al tocarlo.
