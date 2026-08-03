# -*- coding: utf-8 -*-
"""Genera clara_alba_v2.ipynb — el notebook limpio de Alba con las 13
lecciones del 2026-08-01/02 incorporadas."""
import json
from pathlib import Path

celdas = []


def md(texto):
    celdas.append({"cell_type": "markdown", "metadata": {},
                   "source": texto.strip("\n")})


def code(texto):
    celdas.append({"cell_type": "code", "execution_count": None,
                   "metadata": {}, "outputs": [],
                   "source": texto.strip("\n")})


md("""
# Alba — taller de entrenamiento y evaluación (v2)

Filtro **play / junk / none** para CLARA (Empleo A). Base: Gemma 4 12B
IT QAT. Notebook reescrito el 2026-08-02 con las lecciones pagadas.

## Mapa

| Sección | Cuándo |
|---|---|
| **0. Arranque** | siempre, al abrir sesión nueva |
| **1. Datos** | siempre |
| **A. Entrenar** | solo si vas a producir un checkpoint nuevo |
| **B. Evaluar / servir** | siempre que quieras medir o usar a Alba |
| **C. Exportar** | solo cuando la vara convenció |

## Reglas de oro (cada una costó horas)

1. Tras `pip install --upgrade`, **REINICIAR SESIÓN** — si no, el
   paquete viejo sigue en memoria.
2. `max_seq_length=4096` **al cargar el modelo**: el config del QAT
   declara 2048 y trunca las 12 imágenes (rompe el conteo de tokens).
3. `save_steps` **menor** que el total de pasos, o no hay red de
   seguridad.
4. `batch` y `accumulation` se cambian **juntos** (el producto es el
   batch efectivo; el LR está calibrado para 16).
5. **Entrenar** usa Unsloth+4bit. **Evaluar** usa transformers bf16 +
   fusión. Nunca mezclar: el camino rápido de Unsloth esquiva la LoRA
   y el modelo responde como base.
6. La fusión **NO es idempotente**: correrla dos veces destruye los
   pesos. Hay candado.
7. Verificar el fine-tune con **delta de pesos**, no con el loss.
8. Jueces con `do_sample=False` (greedy).
9. Montar Drive **antes** de dar por muerto un checkpoint.
10. `test.jsonl` es de **UN SOLO USO**.
""")

md("## 0. Arranque")

code("""
%%capture
# 0.1 — instalación. Después de esta celda: REINICIAR SESIÓN.
!pip install --upgrade unsloth unsloth_zoo transformers peft trl
""")

md("""
> ### ⚠️ REINICIA LA SESIÓN AQUÍ
> `Entorno de ejecución → Reiniciar sesión`. Luego sigue en 0.2.
> **No vuelvas a correr 0.1** (los paquetes ya están en disco).
""")

code("""
# 0.2 — ¿dónde estoy? (GPU, versiones, memoria)
import subprocess, torch, transformers
print('GPU      :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'SIN GPU')
print('VRAM     : %.0f GB' % (torch.cuda.get_device_properties(0).total_memory/1e9
                              if torch.cuda.is_available() else 0))
print('torch    :', torch.__version__)
print('transformers:', transformers.__version__, '(necesita >=5.14 para gemma4)')
print(subprocess.run(['free','-g'], capture_output=True, text=True).stdout)
""")

md("## 1. Datos")

code("""
# 1.1 — CONFIGURACIÓN (lo único que sueles tocar)
BASE   = 'unsloth/gemma-4-12B-it-qat-q4_0-unquantized'
CKPT   = '/content/drive/MyDrive/CLARA/alba_v1_ckpt/checkpoint-157'
SALIDA = '/content/drive/MyDrive/CLARA/alba_v2_ckpt'

# Túnel de la laptop (Claude lo regenera y te pasa la URL nueva).
# Déjalo vacío si el zip de Drive está sano.
TUNEL_URL   = ''
BUNDLE_NOMBRE = 'alba_v2_bundle.zip'   # v2 = split estratificado por vista
BUNDLE_BYTES  = 3766961038

# Perillas de entrenamiento
BALANCEAR_PLAY = True    # v1.1: sobremuestrea 'play' (dataset es 68% none)
EPOCAS         = 1
BATCH, ACUM    = 4, 4    # efectivo 16 (A100). Si OOM: 2 y 8.
N_VARA         = 150

PROMPT_V3 = (
    'Eres juez de voleibol. Estas 12 imágenes consecutivas (~1.5s antes y '
    'después del momento central) muestran un momento de un partido. Pregunta: ¿alguna jugadora hace un TOQUE DE '
    'JUEGO al balón (saque, recepción, acomodo/colocación, remate, bloqueo '
    'o defensa)? NO cuentan: agarrar/cargar el balón, botes antes del '
    'saque, balón tocando la red, patear el balón fuera de jugada, balón '
    'muerto o rodando, pases entre rallies. Golpe con el pie DENTRO de '
    'jugada SÍ es legal. Responde SOLO JSON: '
    '{"contact": true/false, "contact_type": "play"|"junk"|"none", '
    '"action": "serve"|"reception"|"set"|"attack"|"block"|"dig"|null, '
    '"visibility": "clear"|"partial"|"poor", '
    '"description": "una frase"}')
print('config lista')
""")

code("""
# 1.2 — bundle: /content -> Drive (verificado) -> túnel
import json, os
from google.colab import drive
drive.mount('/content/drive')          # SIEMPRE montar antes de buscar

def _desempacar(zip_path):
    !unzip -q -o "{zip_path}" -d /content/alba

if not os.path.exists('/content/alba/META.json'):
    dz = f'/content/drive/MyDrive/CLARA/{BUNDLE_NOMBRE}'
    local = f'/content/{BUNDLE_NOMBRE}'
    if os.path.exists(dz) and os.path.getsize(dz) == BUNDLE_BYTES:
        print('bundle de Drive OK, desempacando...')
        _desempacar(dz)
    elif TUNEL_URL:
        print('bajando del túnel...')
        !wget -q --show-progress -O "{local}" "{TUNEL_URL}"
        real = os.path.getsize(local)
        assert real == BUNDLE_BYTES, f'INCOMPLETO: {real} vs {BUNDLE_BYTES}'
        _desempacar(local)
        # copia sana a Drive para jubilar el túnel (flush obligatorio)
        !mkdir -p /content/drive/MyDrive/CLARA
        !cp "{local}" /content/drive/MyDrive/CLARA/
        drive.flush_and_unmount(); drive.mount('/content/drive')
        print('copia en Drive OK:', os.path.getsize(dz) == BUNDLE_BYTES)
    else:
        raise SystemExit('sin bundle: pon TUNEL_URL o repara el zip de Drive')

META = json.load(open('/content/alba/META.json'))
carga = lambda s: [json.loads(x) for x in open(f'/content/alba/{s}.jsonl') if x.strip()]
train_rows, val_rows = carga('train'), carga('val')
print('splits:', META['splits'], '| train:', len(train_rows), '| val:', len(val_rows))
""")

md("""
---
# CAMINO A — Entrenar
Solo si vas a producir un checkpoint nuevo. Si únicamente quieres medir
o usar a Alba, **salta al CAMINO B**.
""")

code("""
# A.1 — base 4bit + LoRA (Unsloth). max_seq_length OBLIGATORIO.
from unsloth import FastVisionModel
model, tokenizer = FastVisionModel.from_pretrained(
    BASE, load_in_4bit=True, max_seq_length=4096,
    use_gradient_checkpointing='unsloth')
model = FastVisionModel.get_peft_model(
    model,
    finetune_vision_layers=False,      # los ojos NO se tocan
    finetune_language_layers=True,     # se enseña la taxonomía
    finetune_attention_modules=True,
    finetune_mlp_modules=True,
    r=16, lora_alpha=16, lora_dropout=0.0,
    bias='none', random_state=20260801)
print('base + LoRA listos')
""")

code("""
# A.2 — dataset (imágenes ANTES del texto) + balanceo opcional
from collections import Counter
from PIL import Image

def a_conversacion(fila):
    contenido = [{'type': 'image',
                  'image': Image.open(f"/content/alba/frames/{fila['id']}/f{i}.jpg")}
                 for i in range(12)]
    contenido.append({'type': 'text', 'text': PROMPT_V3})
    return {'messages': [
        {'role': 'user', 'content': contenido},
        {'role': 'assistant', 'content': [{'type': 'text',
         'text': json.dumps(fila['target'], ensure_ascii=False)}]}]}

filas = list(train_rows)
if BALANCEAR_PLAY:
    # v1.1: el 68% de none volvía tímida a la alumna (recall 77%).
    plays = [f for f in filas if f['target'].get('contact_type') == 'play']
    otros = [f for f in filas if f['target'].get('contact_type') != 'play']
    veces = max(1, round(len(otros) / max(len(plays), 1)))
    filas = otros + plays * veces
    print(f'balanceo: play ×{veces} -> {len(plays)*veces} play / {len(otros)} otros')

print('distribución final:',
      Counter(f['target'].get('contact_type') for f in filas))
train_ds = [a_conversacion(f) for f in filas]
print('ejemplos de entrenamiento:', len(train_ds))
""")

code("""
# A.3 — entrenar. save_steps SIEMPRE < total de pasos.
from unsloth import is_bf16_supported
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig

pasos_totales = (len(train_ds) * EPOCAS) // (BATCH * ACUM)
save_steps = max(10, pasos_totales // 6)
print(f'pasos totales ≈ {pasos_totales} · checkpoint cada {save_steps}')

FastVisionModel.for_training(model)
trainer = SFTTrainer(
    model=model, tokenizer=tokenizer,
    data_collator=UnslothVisionDataCollator(model, tokenizer),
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
        max_seq_length=4096, report_to='none', seed=20260801))
stats = trainer.train()
print(stats)

# guardado inmediato (el checkpoint automático puede morir con la VM)
trainer.save_model(f'{SALIDA}/final')
print('guardado en', f'{SALIDA}/final')
""")

md("""
---
# CAMINO B — Evaluar / servir
Camino **transformers bf16 + fusión**, sin Unsloth. Es el único que
aplica de verdad los pesos aprendidos.

> Si vienes del CAMINO A en la misma sesión: **reinicia la sesión**
> antes de seguir (la memoria trae el modelo de entrenamiento).
""")

code("""
# B.1 — base limpia + FUSIÓN ÚNICA (con candado y verificación)
import torch
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoProcessor

if globals().get('ALBA_FUSIONADA'):
    raise SystemExit('⛔ ya fusionado en esta sesión — reinicia para repetir')

proc = AutoProcessor.from_pretrained(BASE)
model = AutoModelForImageTextToText.from_pretrained(
    BASE, dtype=torch.bfloat16, device_map='auto')
model.eval()

cfg = json.load(open(f'{CKPT}/adapter_config.json'))
escala = cfg['lora_alpha'] / cfg['r']
sd = load_file(f'{CKPT}/adapter_model.safetensors')
w0 = model.model.language_model.layers[0].self_attn.q_proj.weight.detach().clone()

pares = {}
for k, v in sd.items():
    ruta = k.replace('base_model.model.', '')
    if ruta.endswith('.lora_A.weight'):
        pares.setdefault(ruta[:-14], {})['A'] = v
    elif ruta.endswith('.lora_B.weight'):
        pares.setdefault(ruta[:-14], {})['B'] = v

n_ok = 0
with torch.no_grad():
    for ruta, ab in pares.items():
        mod = model.get_submodule(ruta)
        A = ab['A'].to(mod.weight.device, torch.float32)
        B = ab['B'].to(mod.weight.device, torch.float32)
        mod.weight.add_(((B @ A) * escala).to(mod.weight.dtype))
        n_ok += 1

delta = (model.model.language_model.layers[0].self_attn.q_proj.weight - w0).abs().max().item()
print(f'fusionados {n_ok}/{len(pares)} · DELTA {delta:.6f}')
assert delta > 0 and n_ok == len(pares), 'FUSIÓN INCOMPLETA'
ALBA_FUSIONADA = True
print('✅ Alba dentro de los pesos')
""")

code("""
# B.2 — juzgar() + prueba de cordura (5 ventanas, antes de gastar 45 min)
import random, re
from PIL import Image

def juzgar(fila):
    c = [{'type': 'image',
          'image': Image.open(f"/content/alba/frames/{fila['id']}/f{i}.jpg")}
         for i in range(12)]
    c.append({'type': 'text', 'text': PROMPT_V3})
    inp = proc.apply_chat_template(
        [{'role': 'user', 'content': c}], add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors='pt').to(model.device)
    with torch.no_grad():
        o = model.generate(**inp, max_new_tokens=180, do_sample=False)
    return proc.decode(o[0][inp['input_ids'].shape[1]:], skip_special_tokens=True)

random.seed(7)
rotos = 0
for f in random.sample(val_rows, 5):
    t = juzgar(f)
    ok = bool(re.search(r'\\{.*\\}', t, re.DOTALL))
    rotos += 0 if ok else 1
    print(f"verdad={f['target']['contact_type']:5s} json={'OK' if ok else 'ROTO'} -> {t[:90]}")
assert rotos <= 1, '⛔ salidas rotas: NO sigas (¿doble fusión?)'
print('✅ salidas sanas')
""")

code("""
# B.3 — LA VARA sobre val (aquí se elige el checkpoint; nunca en test)
import time
from collections import Counter, defaultdict

y3 = lambda t: 'play' if (t.get('contact') and t.get('contact_type') == 'play') else 'no-play'

def vara(filas, etiqueta):
    cm = defaultdict(Counter); t0 = time.time()
    for k, fila in enumerate(filas, 1):
        texto = juzgar(fila)
        m = re.search(r'\\{.*\\}', texto, re.DOTALL)
        try:
            pred = y3(json.loads(m.group(0))) if m else '?'
        except Exception:
            pred = '?'
        cm[y3(fila['target'])][pred] += 1
        if k % 25 == 0:
            print(f'  {k}/{len(filas)} ({(time.time()-t0)/60:.0f} min) {dict(cm)}', flush=True)
    tp, fn, rp = cm['play']['play'], cm['play']['no-play'], cm['play']['?']
    fp, tn, rn = cm['no-play']['play'], cm['no-play']['no-play'], cm['no-play']['?']
    print('\\n' + '='*54)
    print(f'{etiqueta} — {len(filas)} ventanas, greedy')
    print(f'  recall play    : {tp}/{tp+fn+rp} ({tp/max(tp+fn+rp,1):.0%})')
    print(f'  precision play : {tp}/{tp+fp} ({tp/max(tp+fp,1):.0%})')
    print(f'  falsas alarmas : {fp}/{fp+tn+rn}')
    print(f'  JSON roto      : {rp+rn} ({(rp+rn)/len(filas):.0%})')
    print(f'  BASE cruda     : recall 96% · precision 39% · roto 13%')
    print(f'  ALBA v1        : recall 77% · precision 83% · roto 0%')
    print(f'  META           : recall >=90% CON precision >=80%')
    print('='*54)
    return cm

random.seed(20260801)
cm_val = vara(random.sample(val_rows, min(N_VARA, len(val_rows))), 'VAL')
""")

md("""
## ⛔ B.4 — GATE FINAL (test.jsonl, UN SOLO USO)

Correr **una sola vez en la vida del experimento**, cuando val ya
convenció y el checkpoint está elegido. Mide generalización a partidos
y días nunca vistos (p1+p2+Hormigas+Tokio). Si se corre dos veces,
deja de ser test.
""")

code("""
# B.4 — descomenta SOLO cuando sea el momento
# test_rows = carga('test')
# cm_test = vara(test_rows, 'TEST (un solo uso)')
""")

md("---\n# C — Exportar (solo si la vara convenció)")

code("""
# C.1 — modelo fusionado a disco (para GGUF / despliegue)
# model.save_pretrained('/content/alba_merged')
# proc.save_pretrained('/content/alba_merged')

# C.2 — GGUF para LM Studio (tarda; el mmproj sale del modelo base)
# !git clone https://github.com/ggerganov/llama.cpp /content/llama.cpp
# !pip install -q -r /content/llama.cpp/requirements.txt
# !python /content/llama.cpp/convert_hf_to_gguf.py /content/alba_merged \\
#     --outfile /content/drive/MyDrive/CLARA/alba_v1_Q4_K_M.gguf --outtype q8_0
""")

nb = {
    "cells": celdas,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"gpuType": "A100", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4, "nbformat_minor": 0,
}
dst = Path(r"C:\Users\isaac\CLARA\clara_alba_v2.ipynb")
dst.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"generado: {dst} ({len(celdas)} celdas)")
json.loads(dst.read_text(encoding="utf-8"))
print("JSON válido ✓")
