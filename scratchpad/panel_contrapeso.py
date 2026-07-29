# -*- coding: utf-8 -*-
"""
panel_contrapeso.py — Experimento de Isaac (estilo Fusion, 2026-07-28):
¿el PANEL de refutadores (Kimi titular + MiMo segunda firma) cambia algún
veredicto que importe vs Kimi solo?

Protocolo: el crudo del contra-plan ya trae el dictamen de Kimi; aquí MiMo
refuta el MISMO plan con el MISMO prompt, se extraen veredictos por R y se
comparan. Regla de discrepancia: acuerdo => pasa; desacuerdo => la R se
marca EN DISPUTA y escala a Isaac. Si en 3-4 planes la disputa nunca
dispara, el panel se archiva con números (Kimi solo basta).
"""
import json
import sys

sys.path.insert(0, r"C:\Users\isaac\CLARA\scratchpad")
_argv = list(sys.argv)
sys.argv = [sys.argv[0]]
import contraplan_adversarial as ca  # noqa: E402
import trampa_dura as td             # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
CRUDO = _argv[1] if len(_argv) > 1 else \
    r"C:\Users\isaac\CLARA\scratchpad\contraplan_sakai_aba_crudo.json"

d = json.load(open(CRUDO, encoding="utf-8"))
hechos, plan = d["hechos"], d["plan"]

# veredictos del titular (Kimi), del crudo
v_kimi = ca.extraer_veredictos(d["dictamen"])

# MiMo refuta el mismo plan (API nativa, mismas instrucciones)
mimo = [m for m in td.MODELOS if m["nombre"] == "mimo-v2.5"][0]
if not mimo["key"]:
    sys.exit("sin LUCIA_LLM_API_KEY")
msgs = ca.prompt_refutador(hechos, plan)   # ya es lista system+user
r = td.llamar(mimo["base"], mimo["model"], mimo["key"], msgs,
              max_tokens=6000)
texto = td.THINK_RE.sub("", r["text"] or "").strip()
v_mimo = ca.extraer_veredictos(texto)

print(f"MiMo: {r['latency_s']}s\n")
print(f"{'R':3s} {'KIMI (titular)':16s} {'MIMO (2a firma)':16s} disputa")
disputas = []
for n in sorted(set(v_kimi) | set(v_mimo)):
    vk = (v_kimi.get(n) or ("SIN VEREDICTO", ""))[0]
    vm = (v_mimo.get(n) or ("SIN VEREDICTO", ""))[0]
    dis = vk.upper() != vm.upper()
    if dis:
        disputas.append(n)
    print(f"R{n:<2d} {vk:16s} {vm:16s} {'<< EN DISPUTA' if dis else 'acuerdo'}")
print(f"\ndisputas: {len(disputas)} de {len(set(v_kimi) | set(v_mimo))}")
salida = CRUDO.replace("_crudo.json", "_panel.json")
json.dump({"kimi": {str(k): v for k, v in v_kimi.items()},
           "mimo": {str(k): v for k, v in v_mimo.items()},
           "mimo_texto": texto, "disputas": disputas,
           "latencia_mimo_s": r["latency_s"]},
          open(salida, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"guardado: {salida}")
