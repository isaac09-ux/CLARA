# Alba v1 — expediente forense del "micrófono desconectado"
**2026-08-02. Síntoma: la alumna entrenada contesta como la base cruda.**

## El síntoma

Vara sobre 300 ventanas de val (consenso gem-qwen):
`recall play 107/107 (100%) · precision 41% · falsas alarmas 154/154`
— es decir, dijo **"play" a TODO**, más **13% de salidas imparseables**.
Perfil casi idéntico al de la gemma BASE sin entrenar medida el 08-01
(recall 96% / precisión 39%).

Ocurrió con DOS checkpoints independientes (el agónico de las 23:37 y
el sano del retrain de las 05:36) ⇒ no es un guardado dañado.

## Lo que SÍ está sano (verificado sin GPU, en la lap)

| Chequeo | Herramienta | Resultado |
|---|---|---|
| Pesos LoRA entrenados | safetensors, norma de cada tensor | 328 pares; **lora_B norma media 0.507, CERO en cero** ⇒ hubo aprendizaje real |
| Adapter engancha la base | `init_empty_weights` + regex de adapter_config vs `named_modules()` | **328 módulos enganchan = 328 pares del archivo** (match exacto) |
| Dataset correcto | lectura directa del bundle | train 5,023: none 3,411 (68%) · play 1,569 (31%) · junk 43; targets JSON válidos |
| Convergencia | trainer_state.json | loss 5.02 → 0.078, epoch 1.0, 157 pasos, LR cosine agotado |

## La huella que sella el diagnóstico

Un modelo a loss 0.078 es casi determinista sobre su formato de salida.
**13% de JSON roto es entropía de modelo NO adaptado.** Sumado a que el
perfil de respuestas coincide con la base, la conclusión es:

> Los pesos de Alba existen, están bien entrenados y enganchan donde
> deben — pero **no participan en la generación**. El camino rápido de
> Unsloth en 4-bit (o `for_inference` re-parcheando el forward) lee los
> pesos base y esquiva los wrappers LoRA. Familia del bug #5039.

## La cura: FUSIONAR (no cargar como adapter)

Al fusionar, el aprendizaje deja de vivir en wrappers que se pueden
esquivar: entra en los pesos mismos. Y la fusión es VERIFICABLE
numéricamente (los pesos deben cambiar).

Receta (Colab, GPU, sin Unsloth en el camino de inferencia):

```python
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel

BASE = 'unsloth/gemma-4-12B-it-qat-q4_0-unquantized'
CKPT = '/content/drive/MyDrive/CLARA/alba_v1_ckpt/checkpoint-157'

proc = AutoProcessor.from_pretrained(BASE)
base = AutoModelForImageTextToText.from_pretrained(
    BASE, torch_dtype=torch.bfloat16, device_map='auto')

antes = base.model.language_model.layers[0].self_attn.q_proj.weight.detach().clone()
model = PeftModel.from_pretrained(base, CKPT)
model = model.merge_and_unload()
despues = model.model.language_model.layers[0].self_attn.q_proj.weight
delta = (despues - antes).abs().max().item()
print('DELTA de pesos tras fusión:', delta)   # > 0 => Alba ESTÁ dentro
assert delta > 0, 'la fusión no cambió nada: el adapter no aplicó'
model.eval()
```

Y para la vara post-fusión: **decodificación GREEDY**
(`do_sample=False`, sin temperature/top_p/top_k). Un juez debe ser
determinista; el sampling a temp 1.0 fue además parte del 13% de basura.

## Gate

Si `delta > 0` y la vara sale distinta al perfil base ⇒ Alba vive y el
modelo FUSIONADO es el artefacto de despliegue (y el que se exporta a
GGUF para LM Studio). Si `delta > 0` pero la vara sigue idéntica a la
base ⇒ el problema es el formato del prompt en inferencia vs
entrenamiento (siguiente sospechoso, ya acorralado).

## Lecciones (recetario Colab)

9. `save_steps` SIEMPRE menor que el total de pasos.
10. Montar Drive ANTES de declarar difunto un checkpoint (un glob sobre
    carpeta no montada devuelve `[]` sin error).
11. Verificar un fine-tune SIEMPRE con delta-de-pesos, no solo con loss:
    el loss mide el entrenamiento, no la tubería de inferencia.
12. Jueces con `do_sample=False`.

---

# RESULTADO — la fusión funcionó (2026-08-02)

## Corrida buena (fusión ÚNICA), corte en 100/150

|  | base cruda | **Alba fusionada** |
|---|---|---|
| dice "no-play" donde NO hay | 0 / 154 | **55 / 61** |
| precision play | 39-41% | **83%** (30/36) |
| recall play | 96-100% | 77% (30/39) |
| JSON roto | 13% | **0%** |

Diagnóstico confirmado punto por punto: los pesos existían, enganchaban
y estaban entrenados; solo no participaban en la generación. Fusionados,
la alumna hace lo que la base era incapaz de hacer — **decir que NO**.

Veredicto v1: **mejora parcial y real.** Precisión CUMPLE la meta
(83% ≥ 80%); recall queda corto (77% vs 90%). Cambió 19 puntos de
recall por 44 de precisión — que es justo la dirección que pedía la
mina (precisión 0.32 del detector).

## LECCIÓN 13 (cara): la fusión NO es idempotente

Una segunda corrida de la celda dio **100% de JSON roto** y 2.7× más
lenta. Causa: `W += B@A` aplicado dos veces = `W + 2·(B@A)` ⇒ pesos
descuadrados, modelo destruido. La lentitud es la huella (nunca cierra
el JSON, genera hasta el tope de tokens).

Cura en `scratchpad/celda_fusion_v2.py`: candado `ALBA_FUSIONADA` en
globals, recarga limpia de la base antes de fusionar, y prueba de
cordura de 5 ventanas ANTES de gastar 45 min de vara.

## Plan v1.1 (recuperar recall sin perder precisión)

El dataset es 68% "none" y eso empuja a la timidez. Palancas por orden
de costo: (1) pesos de clase / sobremuestreo de play; (2) segunda época;
(3) re-cosecha a 1056px (3× pixeles, ya fichada). Gate: recall ≥90%
CON precisión ≥80% en val, y solo entonces el test de un solo uso.

---

# Hallazgo colateral (2026-08-02 noche): el split por vista y el
# régimen de gradas

## 1. El split v1 medía la pregunta equivocada

| split | vistas |
|---|---|
| train v1 | 94% lateral-piso · 6% detrás · **0% elevada** |
| val v1 | **100% lateral-piso** (misma vista que train) |
| test v1 | **0% lateral-piso** · 63% elevada · 37% detrás |

El gate habría medido transferencia de ÁNGULO, no generalización a
partidos nuevos — y Alba jamás vio una vista elevada al entrenar.
CURA sin datos nuevos: `scratchpad/rebundle_v2.py` reparte por VIDEO
garantizando las 3 vistas en las 3 bolsas (train 4,657 · val 651 ·
test 1,392; elevada presente en las tres). Bytes: 3766961038.

## 2. La taxonomía de vistas estaba gruesa

Lo que el manifiesto llama "lateral-elevada" (Kioto p1/p2) es una
lateral con un escalón de altura, pegada a la cancha. La vista de
GRADAS real (alto, cancha completa, espectadores en primer plano) tiene
**cero ventanas etiquetadas** — y es el régimen del Estatal.

## 3. Por qué la vista de gradas rompe el detector (evidencia dura)

`20260529_195308.mp4` (40 min, gradas del gimnasio morado, CLARA 0.8):
- **ball_detection_rate 1.1%** (1,603 de 144,082) — el peor medido.
  El filtro no lo causó: 1,603 entraron y 1,603 salieron.
- `fg_outside_roi: 194,715` — el detector SÍ vio 194 mil jugadoras y
  el polígono de cancha las tiró TODAS ⇒ 0 tracks, quality_score 0.
  Fallo de CALIBRACIÓN, no de detección.

Causa del 1.1%: la cancha ocupa ~⅓ del cuadro (el resto son gradas
vacías) ⇒ balón de ~5 px, bajo el umbral de VballNet. Es la lección
del régimen chico aplicada al balón.

**Consecuencia operativa** (ya en PROTOCOLO_CAPTURA_S24U.md): encuadrar
la CANCHA, no el gimnasio. Mismo punto de grada, encuadre apretado ⇒
balón de ~12-15 px.

Pendiente: re-calibrar y re-correr ese video con CLARA actual — si las
jugadoras aparecen, son 40 min de régimen-gradas recuperados.
