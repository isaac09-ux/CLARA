# -*- coding: utf-8 -*-
"""
generar_notebook_alba_v3.py — arma clara_alba_v3.ipynb desde cero.

v3 cambia de base (gemma-4-12b -> Qwen3.5-9B) y por eso deja de hardcodear
lo que depende de la familia del modelo. Todo lo que cambia entre familias
se DETECTA y se VERIFICA en el notebook, no se copia de la documentación:

  · marcadores de turno del chat template (gemma usa <|turn>, qwen usa
    <|im_start|>): se sacan renderizando la plantilla real
  · modo de pensamiento (qwen razona por defecto; Alba debe contestar
    directo o no sirve de filtro)
  · presupuesto de píxeles por imagen (qwen usa resolución dinámica: 12
    imágenes sin tope revientan la secuencia)

El notebook se genera desde código para que las lecciones vivan en el
repo y no en un .ipynb que nadie puede revisar en un diff.
"""
import json
from pathlib import Path

SALIDA = Path(r"C:\Users\isaac\CLARA\clara_alba_v3.ipynb")


# nbformat guarda `source` como lista de líneas, y esas líneas TIENEN que
# llevar su '\n': lo que vale es que ''.join(source) reproduzca el texto.
# Con .split('\n') se pierden y el notebook se abre con cada celda
# colapsada en un renglón — no corre nada, y el error no se ve hasta
# abrirlo en Colab. splitlines(keepends=True) los conserva.
def _lineas(txt):
    return txt.strip("\n").splitlines(keepends=True)


def md(txt):
    return {"cell_type": "markdown", "metadata": {},
            "source": _lineas(txt)}


def code(txt):
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": _lineas(txt)}


PROMPT_V3 = (
    "Eres juez de voleibol. Estas 12 imágenes consecutivas (~1.5s antes y "
    "después del momento central) muestran un momento de un partido. Pregunta: ¿alguna jugadora hace un TOQUE DE "
    "JUEGO al balón (saque, recepción, acomodo/colocación, remate, bloqueo "
    "o defensa)? NO cuentan: agarrar/cargar el balón, botes antes del "
    "saque, balón tocando la red, patear el balón fuera de jugada, balón "
    "muerto o rodando, pases entre rallies. Golpe con el pie DENTRO de "
    "jugada SÍ es legal. Responde SOLO JSON: "
    '{"contact": true/false, "contact_type": "play"|"junk"|"none", '
    '"action": "serve"|"reception"|"set"|"attack"|"block"|"dig"|null, '
    '"visibility": "clear"|"partial"|"poor", '
    '"description": "una frase"}'
)

celdas = []

# ─────────────────────────────────────────────────────── portada
celdas.append(md(r"""
# Alba v3 — taller de entrenamiento y evaluación

Filtro **play / junk / none** para CLARA (Empleo A).
Base: **Qwen3-VL-8B-Instruct**. Reescrito el 2026-08-04.

## Por qué esta base

Careo sobre la vara grande — **272 ventanas comunes, 74 play**, todas las
alumnas puntuadas sobre las mismas:

| alumna | acierto | P(play) | R(play) | F1 |
|---|---|---|---|---|
| gemma-4-26b-a4b | 87% | 0.71 | 0.91 | 0.79 |
| qwen3.5-35b-a3b | 82% | 0.62 | 0.89 | 0.73 |
| **qwen3-vl-8b** | **88%** | **0.95** | 0.57 | 0.71 |
| qwen3.5-9b | 70% | 0.48 | 0.64 | 0.55 |
| gemma-4-12b-qat *(base de v1)* | 50% | 0.26 | 0.92 | 0.41 |

Se eligió **qwen3-vl-8b** y no el de mejor F1, por tres razones:

1. **Su defecto es el que el entrenamiento cura.** Recall 0.57 con
   precisión 0.95: no grita lobo nunca, pero se le va la mitad. Enseñarle
   a ser más valiente con 4,657 ejemplos y sobremuestreo de play es
   directo. El defecto contrario — gemma-4-12b con P 0.26, que dice sí a
   todo — es mucho más difícil: quitar audacia sin quitar cobertura.
2. **Cabe.** 5.9 GB en Q4, en una laptop de 16 GB. gemma-4-26b-a4b pesa
   14 GB: mejor F1, pero hoy no se puede desplegar.
3. **Está mejor soportado.** Tiene repo `-unsloth-bnb-4bit`
   pre-cuantizado, que Qwen3.5-9B no tiene.

**Aviso de método:** en una vara de 64 ventanas con 12 play, qwen3.5-9b
parecía la mejor (F1 0.79) y qwen3-vl la penúltima. Con 74 play se
invirtió. Ninguna diferencia de estas se cree sin la vara grande.

## Mapa

| Sección | Cuándo |
|---|---|
| **0. Arranque** | siempre, al abrir sesión nueva |
| **1. Config y datos** | siempre |
| **A. Entrenar** | solo para producir un checkpoint nuevo |
| **B. Evaluar** | siempre que quieras medir |
| **C. Gate final** | una sola vez en la vida |
| **D. Exportar** | cuando la vara convenció |

## Reglas de oro (cada una costó horas)

1. Tras `pip install --upgrade`, **REINICIAR SESIÓN**.
2. `max_seq_length` **al cargar el modelo**, no después.
3. `save_steps` **menor** que el total de pasos, o no hay red.
4. `batch` y `accumulation` se cambian **juntos** (el LR está calibrado
   para el producto).
5. **Entrenar** usa Unsloth+4bit. **Evaluar** usa transformers bf16 +
   fusión. Nunca mezclar: el camino rápido de Unsloth esquiva la LoRA y
   el modelo responde como base.
6. La fusión **NO es idempotente**: dos veces destruye los pesos.
7. Verificar el fine-tune con **delta de pesos**, no con el loss.
8. Jueces con `do_sample=False` (greedy).
9. Montar Drive **antes** de dar por muerto un checkpoint.
10. `test.jsonl` es de **UN SOLO USO**.
11. **`train_on_responses_only=True`.** Viene en `False`. Sin esto la
    pérdida corre sobre el prompt y el modelo aprende a REPETIRLO —
    Alba v1 devuelve PROMPT_V3 palabra por palabra cuando le preguntas
    otra cosa. Y el prompt son ~200 tokens contra ~60 del JSON: tres
    cuartas partes del gradiente al texto equivocado.
12. **Nada específico de la familia se copia de la documentación.** Los
    marcadores de turno de gemma-4 (`<|turn>`) no son los de gemma-3
    (`<start_of_turn>`) ni los de qwen (`<|im_start|>`). Se DETECTAN
    renderizando la plantilla real y se verifican contando máscaras.
13. **Verificar que el repo existe antes de usarlo.** Nombres de modelo
    inventados nos costaron una sesión.
"""))

# ─────────────────────────────────────────────────────── 0. arranque
celdas.append(md("## 0. Arranque"))

celdas.append(code(r"""
%%capture
# 0.1 — instalación. Después de esta celda: REINICIAR SESIÓN.
!pip install --upgrade unsloth unsloth_zoo transformers peft trl
"""))

celdas.append(md(r"""
> ### ⚠️ REINICIA LA SESIÓN AQUÍ
> `Entorno de ejecución → Reiniciar sesión`. Luego sigue en 0.2.
> **No vuelvas a correr 0.1** (los paquetes ya están en disco).
"""))

celdas.append(code(r"""
# 0.2 — ¿dónde estoy? (GPU, versiones, memoria)
import subprocess, torch, transformers
print('GPU         :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'SIN GPU')
print('VRAM        : %.0f GB' % (torch.cuda.get_device_properties(0).total_memory/1e9
                                 if torch.cuda.is_available() else 0))
print('torch       :', torch.__version__)
print('transformers:', transformers.__version__)
print(subprocess.run(['free','-g'], capture_output=True, text=True).stdout)
print(subprocess.run(['df','-h','/content'], capture_output=True, text=True).stdout)
"""))

# ─────────────────────────────────────────────────────── 1. config
celdas.append(md("## 1. Configuración y datos"))

celdas.append(code(r"""
# 1.1 — CONFIGURACIÓN (lo único que sueles tocar)
BASE   = 'unsloth/Qwen3-VL-8B-Instruct'
SALIDA = '/content/drive/MyDrive/CLARA/alba_v3_ckpt'
CKPT   = ''            # ruta a un checkpoint ya entrenado, para SOLO evaluar

# bundle v4 (2026-08-06) = v2 + cosecha segA/segB: 805 ventanas detras a
# TRAIN (su video ya era de train; val/test byte-idénticos a v2).
BUNDLE_BYTES = 4428751122
TUNEL_URL    = ''      # túnel de la laptop; vacío si el zip de Drive está sano

# Perillas de entrenamiento
BALANCEAR_PLAY = True   # el dataset es 68% none; sin esto sale tímida
EPOCAS         = 1
BATCH, ACUM    = 2, 8   # efectivo 16. Qwen-VL con 12 imágenes pesa más que gemma.
N_VARA         = 150

# Presupuesto de píxeles POR IMAGEN. Qwen usa resolución dinámica: sin
# tope, 12 imágenes se comen la secuencia entera y revienta por OOM o
# por truncado silencioso (que es peor, porque no avisa).
MAX_PIXELES_IMG = 256 * 28 * 28     # ~200k px ≈ 256 tokens visuales
MAX_SEQ         = 8192              # 12 img x ~256 tok + prompt + holgura

PROMPT_V3 = (
""" + "\n".join(f"    {json.dumps(l, ensure_ascii=False)}" for l in
                [PROMPT_V3[i:i + 78] for i in range(0, len(PROMPT_V3), 78)]) + r"""
)
print('config lista ·', BASE)
"""))

celdas.append(code(r"""
# 1.2 — ¿existe el repo? (lección 13: nombres inventados nos costaron
# una sesión entera). Y de paso, qué tan grande es lo que vamos a bajar.
from huggingface_hub import model_info
try:
    info = model_info(BASE)
    gb = sum(getattr(s, 'size', 0) or 0 for s in (info.siblings or [])) / 1e9
    print(f'✅ {BASE} existe')
    print(f'   pipeline : {info.pipeline_tag}')
    print(f'   archivos : {len(info.siblings or [])}' +
          (f' · ~{gb:.1f} GB' if gb else ''))
    assert 'image' in (info.pipeline_tag or ''), \
        f'⛔ {BASE} no es de visión (pipeline={info.pipeline_tag}) — Alba ve 12 imágenes'
except Exception as e:
    raise SystemExit(f'⛔ {BASE} no se pudo verificar: {e}')
"""))

celdas.append(code(r"""
# 1.3 — bundle: Drive (verificado por bytes) -> túnel
import json, os
from google.colab import drive
drive.mount('/content/drive')          # SIEMPRE montar antes de buscar

def _desempacar(zip_path):
    !unzip -q -o "{zip_path}" -d /content/alba

if not os.path.exists('/content/alba/META.json'):
    dz = '/content/drive/MyDrive/CLARA/alba_v4_bundle.zip'
    if os.path.exists(dz) and os.path.getsize(dz) == BUNDLE_BYTES:
        print('bundle de Drive OK, desempacando...')
        _desempacar(dz)
    elif TUNEL_URL:
        print('bajando del túnel...')
        !wget -q --show-progress -O /content/alba_bundle.zip "{TUNEL_URL}"
        real = os.path.getsize('/content/alba_bundle.zip')
        assert real == BUNDLE_BYTES, f'INCOMPLETO: {real} vs {BUNDLE_BYTES}'
        _desempacar('/content/alba_bundle.zip')
    else:
        raise SystemExit('sin bundle: pon TUNEL_URL o repara el zip de Drive')

META = json.load(open('/content/alba/META.json'))
carga = lambda s: [json.loads(x) for x in open(f'/content/alba/{s}.jsonl') if x.strip()]
train_rows, val_rows = carga('train'), carga('val')
print('splits:', META['splits'], '| train:', len(train_rows), '| val:', len(val_rows))
"""))

# ─────────────────────────────────────────────────────── A. entrenar
celdas.append(md(r"""
---
# CAMINO A — Entrenar
Solo si vas a producir un checkpoint nuevo. Para medir o usar a Alba,
salta al **CAMINO B**.
"""))

celdas.append(code(r"""
# A.1 — base 4bit + LoRA (Unsloth)
from unsloth import FastVisionModel
model, tokenizer = FastVisionModel.from_pretrained(
    BASE, load_in_4bit=True, max_seq_length=MAX_SEQ,
    use_gradient_checkpointing='unsloth')

# Tope de píxeles: si el procesador lo soporta, se fija AQUÍ y no en cada
# llamada, para que entrenamiento y evaluación usen la misma resolución.
# Entrenar a una resolución y evaluar a otra es un sesgo invisible.
for _attr in ('image_processor',):
    _ip = getattr(tokenizer, _attr, None)
    if _ip is not None and hasattr(_ip, 'max_pixels'):
        _ip.max_pixels = MAX_PIXELES_IMG
        print(f'max_pixels = {MAX_PIXELES_IMG:,} por imagen')

model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=False,      # los ojos NO se tocan
    finetune_language_layers=True,     # se enseña la taxonomía
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=16, lora_alpha=16, lora_dropout=0.0,
    bias='none', random_state=20260803)
print('base + LoRA listos')
"""))

celdas.append(code(r"""
# A.2 — MARCADORES DE TURNO: se detectan, no se copian (lección 12)
#
# gemma-4 usa '<|turn>user', gemma-3 '<start_of_turn>user', qwen
# '<|im_start|>user'. Copiar el equivocado enmascara en el lugar
# equivocado: el entrenamiento "funciona", el assert de máscara pasa, y
# el modelo sale roto sin que nada avise. Así que se renderiza la
# plantilla REAL de ESTE tokenizer y se leen los marcadores de ahí.
_muestra = tokenizer.apply_chat_template(
    [{'role': 'user', 'content': [{'type': 'text', 'text': '@@USER@@'}]},
     {'role': 'assistant', 'content': [{'type': 'text', 'text': '@@ASSIST@@'}]}],
    tokenize=False)
print('--- plantilla renderizada ---')
print(_muestra.replace('\n', '\\n')[:600])

INSTR_PART  = _muestra[:_muestra.index('@@USER@@')].split('@@')[-1]
_tras_user  = _muestra[_muestra.index('@@USER@@') + len('@@USER@@'):]
RESP_PART   = _tras_user[:_tras_user.index('@@ASSIST@@')]
# el marcador de respuesta es la ÚLTIMA etiqueta antes del texto del
# asistente; se recorta a partir del último '<' para no arrastrar el
# cierre del turno del usuario
if '<' in RESP_PART:
    RESP_PART = RESP_PART[RESP_PART.rindex('<'):]
if '<' in INSTR_PART:
    INSTR_PART = INSTR_PART[INSTR_PART.rindex('<'):]

print(f'\ninstruction_part = {INSTR_PART!r}')
print(f'response_part    = {RESP_PART!r}')
assert INSTR_PART and RESP_PART, '⛔ no pude detectar los marcadores'

# ¿Esta familia piensa por defecto? Alba debe contestar DIRECTO: si el
# entrenamiento mete <think> en los targets, aprende a razonar y vuelve
# a tardar minutos por ventana, que es justo lo que queremos matar.
PIENSA = any(t in _muestra.lower() for t in ('<think>', '<|think|>', 'thinking'))
print(f'\n¿la plantilla mete pensamiento? {"SÍ — se apaga abajo" if PIENSA else "no"}')
"""))

celdas.append(code(r"""
# A.3 — dataset (imágenes ANTES del texto) + balanceo opcional
from collections import Counter
from PIL import Image

def a_conversacion(fila, con_respuesta=True):
    contenido = [{'type': 'image',
                  'image': Image.open(f"/content/alba/frames/{fila['id']}/f{i}.jpg")}
                 for i in range(12)]
    contenido.append({'type': 'text', 'text': PROMPT_V3})
    msgs = [{'role': 'user', 'content': contenido}]
    if con_respuesta:
        msgs.append({'role': 'assistant', 'content': [
            {'type': 'text',
             'text': json.dumps(fila['target'], ensure_ascii=False)}]})
    return {'messages': msgs}

filas = list(train_rows)
if BALANCEAR_PLAY:
    # el 68% de none volvía tímida a la alumna (recall 77% en v1)
    plays = [f for f in filas if f['target'].get('contact_type') == 'play']
    otros = [f for f in filas if f['target'].get('contact_type') != 'play']
    veces = max(1, round(len(otros) / max(len(plays), 1)))
    filas = otros + plays * veces
    print(f'balanceo: play ×{veces} -> {len(plays)*veces} play / {len(otros)} otros')

print('distribución final:',
      Counter(f['target'].get('contact_type') for f in filas))
train_ds = [a_conversacion(f) for f in filas]
print('ejemplos de entrenamiento:', len(train_ds))
"""))

celdas.append(code(r"""
# A.4 — entrenar, con las dos verificaciones que costaron caro
from unsloth import is_bf16_supported
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig

pasos_totales = (len(train_ds) * EPOCAS) // (BATCH * ACUM)
save_steps = max(10, pasos_totales // 6)     # lección 3: SIEMPRE menor
print(f'pasos totales ≈ {pasos_totales} · checkpoint cada {save_steps}')

FastVisionModel.for_training(model)
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer,
    # LECCIÓN 11: sin esto la pérdida corre sobre el prompt y el modelo
    # aprende a repetirlo. Los marcadores vienen DETECTADOS de A.2.
    data_collator=UnslothVisionDataCollator(
        model, tokenizer,
        train_on_responses_only=True,
        instruction_part=INSTR_PART,
        response_part=RESP_PART),
    train_dataset=train_ds,
    args=SFTConfig(
        per_device_train_batch_size=BATCH,
        gradient_accumulation_steps=ACUM,
        warmup_steps=30, num_train_epochs=EPOCAS,
        learning_rate=2e-4, lr_scheduler_type='cosine',
        logging_steps=10, save_steps=save_steps, save_total_limit=3,
        output_dir=SALIDA, optim='adamw_8bit', weight_decay=0.01,
        bf16=is_bf16_supported(), fp16=not is_bf16_supported(),
        remove_unused_columns=False, dataset_text_field='',
        dataset_kwargs={'skip_prepare_dataset': True},
        max_seq_length=MAX_SEQ, report_to='none', seed=20260803))

# ── verificación 1: ¿de verdad se enmascaró el prompt? ────────────────
# Los tokens con etiqueta -100 son los que NO entrenan. Si el prompt no
# quedó enmascarado esto sale cerca de 0. Cuesta un segundo y evita
# tirar 45 min de GPU (y no enterarse hasta servir el modelo).
_lote = trainer.data_collator([train_ds[0]])
_lab = _lote['labels']
_msk = (_lab == -100).sum().item(); _tot = _lab.numel()
print(f'\nenmascarados {_msk}/{_tot} ({_msk/_tot:.0%}) · '
      f'entrenan {_tot-_msk} tokens')
assert _msk / _tot > 0.5, (
    '⛔ el prompt NO está enmascarado. Revisa INSTR_PART/RESP_PART de A.2 '
    'contra la plantilla renderizada.')

# ── verificación 2: ¿la secuencia cabe? ──────────────────────────────
# Truncar es silencioso: si las 12 imágenes no caben, el modelo entrena
# con menos de las que verá en producción y nadie se entera.
_largo = _lote['input_ids'].shape[-1]
print(f'secuencia: {_largo} tokens (tope {MAX_SEQ})')
assert _largo < MAX_SEQ * 0.95, (
    f'⛔ {_largo} tokens roza el tope: baja MAX_PIXELES_IMG o sube MAX_SEQ, '
    'o las 12 imágenes se truncan en silencio')
print('✅ máscara y longitud OK — a entrenar')

stats = trainer.train()
print(stats)
trainer.save_model(f'{SALIDA}/final')   # el checkpoint automático puede morir con la VM
print('guardado en', f'{SALIDA}/final')
"""))

# ─────────────────────────────────────────────────────── B. evaluar
celdas.append(md(r"""
---
# CAMINO B — Evaluar
Camino **transformers bf16 + fusión**, sin Unsloth: es el único que
aplica de verdad los pesos aprendidos (lección 5).

> Si vienes del CAMINO A en la misma sesión: **reinicia la sesión** antes
> de seguir. Y pon `CKPT` en 1.1 apuntando al checkpoint a evaluar.
"""))

celdas.append(code(r"""
# B.1 — base limpia + FUSIÓN ÚNICA (con candado y verificación por delta)
import torch, json
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoProcessor

if globals().get('ALBA_FUSIONADA'):
    raise SystemExit('⛔ ya fusionado en esta sesión — reinicia para repetir')
RUTA = CKPT or f'{SALIDA}/final'
print('fusionando desde:', RUTA)

proc = AutoProcessor.from_pretrained(BASE)
if hasattr(getattr(proc, 'image_processor', None), 'max_pixels'):
    proc.image_processor.max_pixels = MAX_PIXELES_IMG   # MISMA resolución que A.1
model = AutoModelForImageTextToText.from_pretrained(
    BASE, dtype=torch.bfloat16, device_map='auto')
model.eval()

cfg = json.load(open(f'{RUTA}/adapter_config.json'))
escala = cfg['lora_alpha'] / cfg['r']
assert not cfg.get('use_rslora'), 'use_rslora cambia la escala — ajusta la fórmula'
sd = load_file(f'{RUTA}/adapter_model.safetensors')

pares = {}
for k, v in sd.items():
    ruta = k.replace('base_model.model.', '')
    if ruta.endswith('.lora_A.weight'):
        pares.setdefault(ruta[:-14], {})['A'] = v
    elif ruta.endswith('.lora_B.weight'):
        pares.setdefault(ruta[:-14], {})['B'] = v

_primero = next(iter(pares))
w0 = model.get_submodule(_primero).weight.detach().clone()
n_ok = 0
with torch.no_grad():
    for ruta, ab in pares.items():
        mod = model.get_submodule(ruta)
        A = ab['A'].to(mod.weight.device, torch.float32)
        B = ab['B'].to(mod.weight.device, torch.float32)
        mod.weight.add_(((B @ A) * escala).to(mod.weight.dtype))
        n_ok += 1

delta = (model.get_submodule(_primero).weight - w0).abs().max().item()
print(f'fusionados {n_ok}/{len(pares)} · DELTA {delta:.6f}')
assert delta > 0 and n_ok == len(pares), '⛔ FUSIÓN INCOMPLETA'
ALBA_FUSIONADA = True
print('✅ Alba dentro de los pesos')
"""))

celdas.append(code(r"""
# B.2 — juzgar() + cordura + ORÁCULO DE LORO
import random, re
from PIL import Image

def juzgar(fila, prompt=None, max_tok=180):
    c = [{'type': 'image',
          'image': Image.open(f"/content/alba/frames/{fila['id']}/f{i}.jpg")}
         for i in range(12)]
    c.append({'type': 'text', 'text': prompt or PROMPT_V3})
    kw = {}
    if globals().get('PIENSA'):
        # Alba debe contestar directo: si la plantilla mete pensamiento,
        # se apaga. Un filtro que razona 6 min por ventana no es filtro.
        kw['chat_template_kwargs'] = {'enable_thinking': False}
    inp = proc.apply_chat_template(
        [{'role': 'user', 'content': c}], add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors='pt', **kw
        ).to(model.device)
    with torch.no_grad():
        o = model.generate(**inp, max_new_tokens=max_tok, do_sample=False)
    return proc.decode(o[0][inp['input_ids'].shape[1]:], skip_special_tokens=True)

random.seed(7)
muestra = random.sample(val_rows, 5)
rotos = 0
for f in muestra:
    t = juzgar(f)
    ok = bool(re.search(r'\{.*\}', t, re.DOTALL))
    rotos += 0 if ok else 1
    print(f"verdad={f['target']['contact_type']:5s} json={'OK' if ok else 'ROTO'} -> {t[:90]}")
assert rotos <= 1, '⛔ salidas rotas: NO sigas (¿doble fusión?)'
print('✅ salidas sanas')

# ── ORÁCULO DE LORO (lección 11) ─────────────────────────────────────
# Alba v1 aprendió a REPRODUCIR el prompt. Se caza en un segundo: se le
# pregunta otra cosa y se mira si devuelve PROMPT_V3.
_otra = 'Responde solo con un numero: ¿cuantas jugadoras ves?'
_r = juzgar(muestra[0], _otra, max_tok=60)
_loro = PROMPT_V3[:60].lower() in _r.lower()
print(f'\n[oráculo de loro] {_otra}\n  -> {_r[:140]}')
assert not _loro, '⛔ LORO: repite el prompt en vez de contestar — revisa A.4'
print('  ✅ contesta, no repite')
"""))

celdas.append(code(r"""
# B.3 — LA VARA sobre val (aquí se elige el checkpoint; nunca en test)
import time
from collections import Counter, defaultdict

y3 = lambda t: 'play' if (t.get('contact') and t.get('contact_type') == 'play') else 'no-play'

def vara(filas, etiqueta):
    cm = defaultdict(Counter); t0 = time.time()
    for k, fila in enumerate(filas, 1):
        texto = juzgar(fila)
        m = re.search(r'\{.*\}', texto, re.DOTALL)
        try:
            pred = y3(json.loads(m.group(0))) if m else '?'
        except Exception:
            pred = '?'
        cm[y3(fila['target'])][pred] += 1
        if k % 25 == 0:
            print(f'  {k}/{len(filas)} ({(time.time()-t0)/60:.0f} min) {dict(cm)}', flush=True)
    tp, fn, rp = cm['play']['play'], cm['play']['no-play'], cm['play']['?']
    fp, tn, rn = cm['no-play']['play'], cm['no-play']['no-play'], cm['no-play']['?']
    seg = (time.time()-t0)/max(len(filas),1)
    print('\n' + '='*58)
    print(f'{etiqueta} — {len(filas)} ventanas, greedy, {seg:.1f}s/ventana')
    print(f'  recall play    : {tp}/{tp+fn+rp} ({tp/max(tp+fn+rp,1):.0%})')
    print(f'  precision play : {tp}/{tp+fp} ({tp/max(tp+fp,1):.0%})')
    print(f'  falsas alarmas : {fp}/{fp+tn+rn}')
    print(f'  JSON roto      : {rp+rn} ({(rp+rn)/len(filas):.0%})')
    print('  ── referencias medidas ──')
    print('  gemma-4-26b-a4b   : recall 91% · precision 71% (mejor F1, no cabe local)')
    print('  ALBA v1 (gemma)   : recall 77% · precision 83% · roto 0%')
    print('  qwen3-vl-8b crudo : recall 57% · precision 95%  <- el punto de partida')
    print('  META              : recall >=90% CONSERVANDO precision >=85%')
    print('='*58)
    return cm

random.seed(20260803)
cm_val = vara(random.sample(val_rows, min(N_VARA, len(val_rows))), 'VAL')
"""))

celdas.append(md(r"""
## ⛔ C — GATE FINAL (test.jsonl, UN SOLO USO)

Correr **una sola vez en la vida del experimento**, cuando val ya
convenció y el checkpoint está elegido. Mide generalización a partidos y
días nunca vistos. Si se corre dos veces, deja de ser test.
"""))

celdas.append(code(r"""
# C.1 — descomenta SOLO cuando sea el momento
# test_rows = carga('test')
# cm_test = vara(test_rows, 'TEST (un solo uso)')
"""))

celdas.append(md("---\n# D — Exportar a GGUF (solo si la vara convenció)"))

celdas.append(code(r"""
# D.1 — Alba a GGUF para LM Studio (hornear el LoRA, no aplicarlo al vuelo)
#
# Medido 2026-08-03 sirviendo Alba v1 en la laptop: llama-server SÍ acepta
# base + `--lora` en caliente y funciona, pero avisa `cannot use buft
# CPU_REPACK, fallback to CPU` — aplicar el adaptador en tiempo de
# ejecución tira esas capas al camino lento. Y LM Studio no expone
# `--lora`: para que Alba salga en su lista tiene que ser UN GGUF ya
# fusionado. Fusionar en la laptop es imposible (export-lora desempaqueta
# a F16: ~24 GB de salida). Aquí sí hay disco.

EXPORTAR = False
NOMBRE   = 'alba_v3'
CUANT    = 'q4_0'

if EXPORTAR:
    import os, shutil
    assert globals().get('ALBA_FUSIONADA'), '⛔ corre B.1 primero'
    DEST = '/content/drive/MyDrive/CLARA'; os.makedirs(DEST, exist_ok=True)

    print('1/5 guardando modelo fusionado...', flush=True)
    model.save_pretrained('/content/alba_merged', safe_serialization=True)
    proc.save_pretrained('/content/alba_merged')

    print('2/5 clonando llama.cpp (ggml-org, NO ggerganov)...', flush=True)
    if not os.path.exists('/content/llama.cpp'):
        !git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp
    !pip install -q -r /content/llama.cpp/requirements.txt

    print('3/5 HF -> GGUF F16 + mmproj...', flush=True)
    # el mmproj (torre de visión) es OBLIGATORIO: sin él LM Studio carga
    # el modelo pero se queda CIEGO
    !python /content/llama.cpp/convert_hf_to_gguf.py /content/alba_merged \
        --outfile /content/{NOMBRE}-F16.gguf --outtype f16
    !python /content/llama.cpp/convert_hf_to_gguf.py /content/alba_merged \
        --outfile {DEST}/mmproj-{NOMBRE}-F16.gguf --outtype f16 --mmproj
    shutil.rmtree('/content/alba_merged', ignore_errors=True)

    print(f'4/5 compilando llama-quantize y cuantizando a {CUANT}...', flush=True)
    !cmake -S /content/llama.cpp -B /content/llama.cpp/build -DLLAMA_CURL=OFF > /dev/null
    !cmake --build /content/llama.cpp/build --target llama-quantize -j 4 > /dev/null
    !/content/llama.cpp/build/bin/llama-quantize \
        /content/{NOMBRE}-F16.gguf {DEST}/{NOMBRE}-{CUANT.upper()}.gguf {CUANT}
    os.remove(f'/content/{NOMBRE}-F16.gguf')

    print('5/5 listo:')
    for f in sorted(os.listdir(DEST)):
        if NOMBRE in f:
            print(f'   {f}  ({os.path.getsize(f"{DEST}/{f}")/1e9:.1f} GB)')
    print(f'''
Instalación en LM Studio — los DOS archivos en la MISMA carpeta:
   ~/.lmstudio/models/clara/{NOMBRE}/{NOMBRE}-{CUANT.upper()}.gguf
   ~/.lmstudio/models/clara/{NOMBRE}/mmproj-{NOMBRE}-F16.gguf''')
else:
    print('EXPORTAR=False — correcto hasta que la vara convenza.')
"""))

nb = {"cells": celdas, "metadata": {
    "accelerator": "GPU",
    "colab": {"provenance": [], "gpuType": "A100"},
    "kernelspec": {"display_name": "Python 3", "name": "python3"},
    "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 0}

SALIDA.write_text(json.dumps(nb, ensure_ascii=False, indent=1),
                  encoding="utf-8")
print(f"{SALIDA.name}: {len(celdas)} celdas "
      f"({sum(1 for c in celdas if c['cell_type']=='code')} de código)")
