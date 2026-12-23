# ================================================================
# ALBA — RECARGA LIMPIA + FUSIÓN ÚNICA (con candado anti-doble)
# El modelo actual quedó DOBLE-FUSIONADO: hay que recargar la base.
# ================================================================
import json, random, re, time
from collections import Counter, defaultdict

import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, AutoProcessor

BASE = 'unsloth/gemma-4-12B-it-qat-q4_0-unquantized'
CKPT = '/content/drive/MyDrive/CLARA/alba_v1_ckpt/checkpoint-157'
N_VARA = 150

# ---------- candado ----------
if globals().get('ALBA_FUSIONADA'):
    raise SystemExit('⛔ YA FUSIONADO en esta sesión. Para repetir, '
                     'reinicia la sesión (la fusión NO es idempotente).')

# ---------- recarga limpia ----------
print('[1/4] recargando base limpia...', flush=True)
t0 = time.time()
# Datos de la celda anterior. Verificar antes de modificar pesos.
_requeridos = ('PROMPT_V3', 'val_rows')
_faltan = [k for k in _requeridos if k not in globals()]
if _faltan:
    raise RuntimeError("Ejecuta primero la celda de preparación. Faltan " + ", ".join(_faltan))
PROMPT_V3, val_rows = (globals()[k] for k in _requeridos)

globals().pop("model", None)
torch.cuda.empty_cache()
proc = AutoProcessor.from_pretrained(BASE)
model = AutoModelForImageTextToText.from_pretrained(
    BASE, dtype=torch.bfloat16, device_map='auto')
model.eval()
print(f'[1/4] base limpia en {(time.time()-t0)/60:.1f} min', flush=True)

# ---------- fusión ÚNICA ----------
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

w1 = model.model.language_model.layers[0].self_attn.q_proj.weight
delta = (w1 - w0).abs().max().item()
print(f'[2/4] fusionados {n_ok}/{len(pares)} · DELTA {delta:.6f}', flush=True)
assert delta > 0 and n_ok == len(pares), 'FUSIÓN INCOMPLETA'
ALBA_FUSIONADA = True          # candado armado
print('[2/4] ✅ Alba dentro de los pesos (candado puesto)', flush=True)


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
    return proc.decode(o[0][inp['input_ids'].shape[1]:],
                       skip_special_tokens=True)


# ---------- prueba de cordura antes de gastar 45 min ----------
print('\n[3/4] cordura sobre 5 ventanas:', flush=True)
random.seed(7)
rotos = 0
for f in random.sample(val_rows, 5):
    t = juzgar(f)
    ok = bool(re.search(r'\{.*\}', t, re.DOTALL))
    rotos += 0 if ok else 1
    print(f"  verdad={f['target']['contact_type']:5s} json={'OK' if ok else 'ROTO'}"
          f" -> {t[:90]}", flush=True)
assert rotos <= 1, '⛔ SALIDAS ROTAS: el modelo no está sano, no sigas'
print('[3/4] ✅ salidas sanas', flush=True)


def y3(t):
    return 'play' if (t.get('contact') and t.get('contact_type') == 'play') \
        else 'no-play'


# ---------- la vara ----------
print(f'\n[4/4] vara sobre {N_VARA} ventanas...', flush=True)
random.seed(20260801)
muestra = random.sample(val_rows, min(N_VARA, len(val_rows)))
cm = defaultdict(Counter)
t0 = time.time()
for k, fila in enumerate(muestra, 1):
    texto = juzgar(fila)
    m = re.search(r'\{.*\}', texto, re.DOTALL)
    try:
        pred = y3(json.loads(m.group(0))) if m else '?'
    except Exception:
        pred = '?'
    cm[y3(fila['target'])][pred] += 1
    if k % 25 == 0:
        print(f'  {k}/{len(muestra)} ({(time.time()-t0)/60:.0f} min) '
              f'{dict(cm)}', flush=True)

tp, fn, rp = cm['play']['play'], cm['play']['no-play'], cm['play']['?']
fp, tn, rn = cm['no-play']['play'], cm['no-play']['no-play'], cm['no-play']['?']
print('\n' + '=' * 54)
print(f'ALBA v1 — {len(muestra)} ventanas, greedy')
print(f'  recall play    : {tp}/{tp+fn+rp} ({tp/max(tp+fn+rp,1):.0%})')
print(f'  precision play : {tp}/{tp+fp} ({tp/max(tp+fp,1):.0%})')
print(f'  falsas alarmas : {fp}/{fp+tn+rn}')
print(f'  JSON roto      : {rp+rn} ({(rp+rn)/len(muestra):.0%})')
print(f'  ANTES (base)   : recall 96% · precision 39% · roto 13%')
print(f'  META v1        : recall >=90% CON precision >=80%')
print('=' * 54)
