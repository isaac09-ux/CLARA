# ================================================================
# FUSIÓN MANUAL DE ALBA (sin PEFT, sin torchao) — CONTINÚA la sesión
# Pegar como celda NUEVA. Usa el `model`, `proc`, `juzgar`, `trio`,
# `antes_txt` y `val_rows` que ya viven en la sesión.
# ================================================================
import json, random, re, time
from collections import Counter, defaultdict

import torch
from safetensors.torch import load_file

# Datos de la celda anterior. Verificar antes de modificar pesos.
_requeridos = ('model', 'trio', 'antes_txt', 'juzgar', 'val_rows')
_faltan = [k for k in _requeridos if k not in globals()]
if _faltan:
    raise RuntimeError("Ejecuta primero la celda de preparación. Faltan " + ", ".join(_faltan))
model, trio, antes_txt, juzgar, val_rows = (globals()[k] for k in _requeridos)

CKPT = '/content/drive/MyDrive/CLARA/alba_v1_ckpt/checkpoint-157'
N_VARA = 150

cfg = json.load(open(f'{CKPT}/adapter_config.json'))
escala = cfg['lora_alpha'] / cfg['r']          # 1.0 (use_rslora=False)
sd = load_file(f'{CKPT}/adapter_model.safetensors')
print(f'tensores del adapter: {len(sd)} · escala: {escala}', flush=True)

# --- foto del peso testigo ANTES ---
w0 = model.model.language_model.layers[0].self_attn.q_proj.weight.detach().clone()

# --- emparejar A/B por módulo ---
pares = {}
for k, v in sd.items():
    ruta = k.replace('base_model.model.', '')
    if ruta.endswith('.lora_A.weight'):
        pares.setdefault(ruta[:-len('.lora_A.weight')], {})['A'] = v
    elif ruta.endswith('.lora_B.weight'):
        pares.setdefault(ruta[:-len('.lora_B.weight')], {})['B'] = v
print(f'módulos a fusionar: {len(pares)}', flush=True)

# --- W += (B @ A) * escala ---
n_ok, fallos = 0, []
with torch.no_grad():
    for ruta, ab in pares.items():
        if 'A' not in ab or 'B' not in ab:
            fallos.append(f'{ruta}: par incompleto'); continue
        try:
            mod = model.get_submodule(ruta)
            A = ab['A'].to(mod.weight.device, torch.float32)
            B = ab['B'].to(mod.weight.device, torch.float32)
            d = (B @ A) * escala
            if d.shape != mod.weight.shape:
                fallos.append(f'{ruta}: {tuple(d.shape)} vs {tuple(mod.weight.shape)}')
                continue
            mod.weight.add_(d.to(mod.weight.dtype))
            n_ok += 1
        except Exception as e:
            fallos.append(f'{ruta}: {type(e).__name__}')
print(f'fusionados OK: {n_ok}/{len(pares)}', flush=True)
if fallos:
    print('FALLOS:', fallos[:5], flush=True)

w1 = model.model.language_model.layers[0].self_attn.q_proj.weight
delta = (w1 - w0).abs().max().item()
print(f'\nDELTA DE PESOS: {delta:.6f}', flush=True)
assert delta > 0 and n_ok == len(pares), 'FUSIÓN INCOMPLETA'
print('✅ ALBA ESTÁ DENTRO DE LOS PESOS\n', flush=True)
model.eval()

# --- A/B: las MISMAS 3 ventanas del control ---
print('=== MISMAS 3 VENTANAS, ahora CON Alba ===', flush=True)
for f, ant in zip(trio, antes_txt):
    t = juzgar(f, model)
    print(f"  verdad={f['target']['contact_type']:5s} -> {t[:110]}", flush=True)
    print(f"     cambió: {'SÍ' if t.strip() != ant.strip() else 'NO'}",
          flush=True)


def y3(t):
    return 'play' if (t.get('contact') and t.get('contact_type') == 'play') \
        else 'no-play'


# --- LA VARA (greedy) ---
print(f'\n=== VARA sobre {N_VARA} ventanas ===', flush=True)
random.seed(20260801)
muestra = random.sample(val_rows, min(N_VARA, len(val_rows)))
cm = defaultdict(Counter)
t0 = time.time()
for k, fila in enumerate(muestra, 1):
    texto = juzgar(fila, model)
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
print(f'ALBA v1 FUSIONADA — {len(muestra)} ventanas, greedy')
print(f'  recall play    : {tp}/{tp+fn+rp} ({tp/max(tp+fn+rp,1):.0%})')
print(f'  precision play : {tp}/{tp+fp} ({tp/max(tp+fp,1):.0%})')
print(f'  falsas alarmas : {fp}/{fp+tn+rn}')
print(f'  JSON roto      : {rp+rn} ({(rp+rn)/len(muestra):.0%})')
print(f'  ANTES (base)   : recall 96% · precision 39% · roto 13%')
print(f'  META v1        : recall >=90% CON precision >=80%')
print('=' * 54)
