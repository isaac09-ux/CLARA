# ============================================================
# CIRUGÍA DE ALBA v1 — una sola celda, ~45 min desatendida
# Pegar en Colab (A100). Requiere: pip upgrade + RESTART ya hechos.
# ============================================================
import json, os, random, re, time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from peft import PeftModel

BASE = 'unsloth/gemma-4-12B-it-qat-q4_0-unquantized'
CKPT = '/content/drive/MyDrive/CLARA/alba_v1_ckpt/checkpoint-157'
URL = ('https://cab-trinity-index-yacht.trycloudflare.com/'
       'alba_1e6e40ab63d9e43cac93c4e89a9e3b52.zip')
ESPERADO = 3766964576
N_VARA = 150            # sube a 300 si sobra tiempo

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

# ---------- 1. Drive + bundle ----------
from google.colab import drive
drive.mount('/content/drive')

if not os.path.exists('/content/alba/META.json'):
    print('[1/5] bajando bundle por el túnel...', flush=True)
    os.system(f'wget -q --show-progress -O /content/alba_v1_bundle.zip "{URL}"')
    real = os.path.getsize('/content/alba_v1_bundle.zip')
    assert real == ESPERADO, f'INCOMPLETO: {real} vs {ESPERADO}'
    os.system('unzip -q -o /content/alba_v1_bundle.zip -d /content/alba')
META = json.load(open('/content/alba/META.json'))
val_rows = [json.loads(x) for x in open('/content/alba/val.jsonl') if x.strip()]
print('[1/5] bundle OK · val:', len(val_rows), '· splits:', META['splits'],
      flush=True)

# ---------- 2. base en bf16 (SIN Unsloth, SIN 4bit) ----------
print('[2/5] cargando base bf16...', flush=True)
t0 = time.time()
proc = AutoProcessor.from_pretrained(BASE)
model = AutoModelForImageTextToText.from_pretrained(
    BASE, dtype=torch.bfloat16, device_map='auto')
model.eval()
print(f'[2/5] base lista ({(time.time()-t0)/60:.1f} min)', flush=True)


def juzgar(fila, m):
    c = [{'type': 'image',
          'image': Image.open(f"/content/alba/frames/{fila['id']}/f{i}.jpg")}
         for i in range(12)]
    c.append({'type': 'text', 'text': PROMPT_V3})
    inp = proc.apply_chat_template(
        [{'role': 'user', 'content': c}], add_generation_prompt=True,
        tokenize=True, return_dict=True, return_tensors='pt').to(m.device)
    with torch.no_grad():
        o = m.generate(**inp, max_new_tokens=180, do_sample=False)
    return proc.decode(o[0][inp['input_ids'].shape[1]:],
                       skip_special_tokens=True)


# ---------- 3. control: 3 ventanas ANTES de fusionar ----------
random.seed(20260802)
trio = random.sample(val_rows, 3)
antes_txt = []
print('\n[3/5] === CONTROL: base SIN Alba ===', flush=True)
for f in trio:
    t = juzgar(f, model)
    antes_txt.append(t)
    print(f"  verdad={f['target']['contact_type']:5s} -> {t[:110]}", flush=True)

# ---------- 4. FUSIÓN verificada ----------
print('\n[4/5] fusionando adapter...', flush=True)
w0 = model.model.language_model.layers[0].self_attn.q_proj.weight.detach().clone()
model = PeftModel.from_pretrained(model, CKPT)
model = model.merge_and_unload()
model.eval()
w1 = model.model.language_model.layers[0].self_attn.q_proj.weight
delta = (w1 - w0).abs().max().item()
print(f'[4/5] DELTA de pesos: {delta:.6f}', flush=True)
assert delta > 0, 'FUSIÓN NULA: el adapter no aplicó'
print('[4/5] ✅ ALBA ESTÁ DENTRO DE LOS PESOS', flush=True)

print('\n=== MISMAS 3 VENTANAS, ahora CON Alba ===', flush=True)
for f, ant in zip(trio, antes_txt):
    t = juzgar(f, model)
    print(f"  verdad={f['target']['contact_type']:5s} -> {t[:110]}", flush=True)
    print(f"     (cambió: {'SÍ' if t.strip() != ant.strip() else 'NO'})",
          flush=True)

# ---------- 5. LA VARA ----------
def y3(t):
    return 'play' if (t.get('contact') and t.get('contact_type') == 'play') \
        else 'no-play'


print(f'\n[5/5] vara sobre {N_VARA} ventanas (greedy)...', flush=True)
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

tp, fn = cm['play']['play'], cm['play']['no-play']
fp, tn = cm['no-play']['play'], cm['no-play']['no-play']
rotos = cm['play']['?'] + cm['no-play']['?']
print('\n' + '=' * 52)
print(f"ALBA v1 FUSIONADA — vara sobre {len(muestra)} ventanas")
print(f"  recall play    : {tp}/{tp+fn+cm['play']['?']} "
      f"({tp/max(tp+fn+cm['play']['?'],1):.0%})")
print(f"  precision play : {tp}/{tp+fp} ({tp/max(tp+fp,1):.0%})")
print(f"  falsas alarmas : {fp}/{fp+tn+cm['no-play']['?']}")
print(f"  JSON roto      : {rotos} ({rotos/len(muestra):.0%})")
print(f"  ANTES (base)   : recall 96% / precision 39% / roto 13%")
print(f"  META Alba v1   : recall >=90% CON precision >=80%")
print('=' * 52)

# guardar el modelo fusionado para GGUF/despliegue (opcional, ~24 GB)
# model.save_pretrained('/content/alba_v1_merged')
# proc.save_pretrained('/content/alba_v1_merged')
