# -*- coding: utf-8 -*-
"""
sonda_adapter_local.py — la prueba de los mil años (Isaac, 2026-08-02):
¿el adapter de Alba CAMBIA la conducta cuando se aplica por la vía PEFT
estándar (sin Unsloth, sin 4bit, sin fast-path)?

CPU + offload a disco. Prompt de texto (sin imágenes): no mide voleibol,
mide el MECANISMO — si con-adapter ≠ sin-adapter, la alumna habla cuando
se le conecta bien el micrófono, y el bug queda 100% acorralado en el
fast-path de Unsloth.
"""
import sys
import time
from pathlib import Path

import torch
from transformers import AutoProcessor, AutoModelForImageTextToText
from peft import PeftModel

sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
BASE = RAIZ / "modelos" / "gemma-4-12b-base-bf16"
CKPT = RAIZ / "modelos" / "alba_v1_ckpt157"
OFF = RAIZ / "scratchpad" / "offload_sonda"
OFF.mkdir(exist_ok=True)

PROMPT = (
    "Eres juez de voleibol. Una jugadora salta junto a la red y golpea "
    "el balón hacia abajo con fuerza hacia la cancha rival. Responde "
    'SOLO JSON: {"contact": true/false, "contact_type": '
    '"play"|"junk"|"none", "action": '
    '"serve"|"reception"|"set"|"attack"|"block"|"dig"|null, '
    '"visibility": "clear"|"partial"|"poor", '
    '"description": "una frase"}')


def generar(model, proc, etiqueta):
    msgs = [{"role": "user", "content": [{"type": "text", "text": PROMPT}]}]
    inputs = proc.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_dict=True, return_tensors="pt")
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=60,
                             do_sample=False)
    texto = proc.decode(out[0][inputs["input_ids"].shape[1]:],
                        skip_special_tokens=True)
    print(f"\n[{etiqueta}] ({(time.time() - t0) / 60:.1f} min):")
    print(texto[:400], flush=True)
    return texto


def main():
    print("cargando procesador...", flush=True)
    proc = AutoProcessor.from_pretrained(BASE)
    print("cargando base 12B bf16 con offload (paciencia)...", flush=True)
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        BASE, torch_dtype=torch.bfloat16, device_map="auto",
        max_memory={"cpu": "10GiB"}, offload_folder=str(OFF),
        low_cpu_mem_usage=True)
    model.eval()
    print(f"base cargada en {(time.time() - t0) / 60:.1f} min", flush=True)

    base_txt = generar(model, proc, "BASE (sin adapter)")

    print("\naplicando adapter de Alba (PEFT estándar)...", flush=True)
    model = PeftModel.from_pretrained(model, CKPT)
    model.eval()
    alba_txt = generar(model, proc, "ALBA (con adapter)")

    print("\n=== VEREDICTO ===")
    if base_txt.strip() == alba_txt.strip():
        print("IDÉNTICAS — el adapter tampoco muerde por vía estándar "
              "(el problema sería más profundo)")
    else:
        print("DIFERENTES — el adapter SÍ aplica por PEFT estándar: "
              "bug 100% acorralado en el fast-path de Unsloth/4bit. "
              "La cirugía de fusión en Colab es LA cura.")


if __name__ == "__main__":
    main()
