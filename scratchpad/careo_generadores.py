# -*- coding: utf-8 -*-
"""
careo_generadores.py — El puesto sin careo (pregunta de Isaac 2026-07-29):
¿nemotron-ultra (titular por gratis) le gana a los de Alibaba generando
contra-planes? Candidatos: nemotron-3-ultra:free (OpenRouter) vs
qwen3.8-max-preview (Token Plan, $0) vs glm-5.2 (Token Plan, $0 — le debe
a la casa su diagnóstico de texto tras el 11/22 de visión).

Vara (mismos hechos de Sakai del crudo, mismo prompt de producción):
  1. FORMATO: ¿emite R1..R4-6 parseables con Base?
  2. CÓDIGO (verificar_citas): dorsales/n inventados => rechazo (la
     métrica que importa: la invención es el pecado del generador).
  3. KIMI refuta cada plan (mismo titular): SOSTENIDA>DEBIL>REFUTADA.
  4. Latencia y mudez.
n=1 corrida por candidato (declarado; la invención de nemotron ya se
sabe no-determinista 1/2 — este careo mide un día de cancha, no la
historia completa).
"""
import json
import sys

sys.path.insert(0, r"C:\Users\isaac\CLARA\scratchpad")
_argv = list(sys.argv)
sys.argv = [sys.argv[0], "--oponente", "Sakai ABA"]
import contraplan_adversarial as ca  # noqa: E402
import trampa_dura as td             # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")

TOKEN_PLAN = "https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1"
KEY_QWEN = td.api_key("QWEN_API_KEY") or td.api_key("DASHSCOPE_API_KEY")
KEY_OR = td.api_key("OPENROUTER_API_KEY")

CANDIDATOS = [
    {"nombre": "nemotron-ultra (titular)", "base": "https://openrouter.ai/api/v1",
     "model": "nvidia/nemotron-3-ultra-550b-a55b:free", "key": KEY_OR},
    {"nombre": "qwen3.8-max (alibaba)", "base": TOKEN_PLAN,
     "model": "qwen3.8-max-preview", "key": KEY_QWEN},
    {"nombre": "glm-5.2 (alibaba)", "base": TOKEN_PLAN,
     "model": "glm-5.2", "key": KEY_QWEN},
]
KIMI = {"base": "https://openrouter.ai/api/v1", "model": "moonshotai/kimi-k3",
        "key": KEY_OR}

crudo = json.load(open(r"C:\Users\isaac\CLARA\scratchpad\contraplan_sakai_aba_crudo.json",
                       encoding="utf-8"))
hechos = crudo["hechos"]
msgs_gen = ca.prompt_generador(hechos)

resultados = []
for c in CANDIDATOS:
    if not c["key"]:
        print(f"{c['nombre']}: SIN KEY — saltado", flush=True)
        continue
    print(f"→ genera {c['nombre']} ...", flush=True)
    r = td.llamar(c["base"], c["model"], c["key"], msgs_gen, max_tokens=6000)
    plan = td.THINK_RE.sub("", r["text"] or "").strip()
    fila = {"candidato": c["nombre"], "lat_gen_s": r["latency_s"],
            "error": r["error"], "plan": plan}
    if not plan:
        fila.update({"mudo": True})
        resultados.append(fila)
        print(f"   MUDO ({r['error']})", flush=True)
        continue
    recs = ca.partir_recomendaciones(plan)
    citas = ca.verificar_citas(recs, hechos)
    rechazadas = [n for n, v in citas.items() if v["rechazada"]]
    print(f"   {len(recs)} recomendaciones · rechazadas por código: "
          f"{rechazadas or 'ninguna'} · {r['latency_s']}s", flush=True)
    print(f"→ refuta kimi ...", flush=True)
    rk = td.llamar(KIMI["base"], KIMI["model"], KIMI["key"],
                   ca.prompt_refutador(hechos, plan), max_tokens=6000)
    dictamen = td.THINK_RE.sub("", rk["text"] or "").strip()
    verds = ca.extraer_veredictos(dictamen)
    conteo = {"SOSTENIDA": 0, "DEBIL": 0, "REFUTADA": 0}
    for n, (v, _) in verds.items():
        v = v.upper()
        if v in conteo:
            conteo[v] += 1
    fila.update({"n_recs": len(recs), "rechazadas_codigo": rechazadas,
                 "veredictos_kimi": conteo, "dictamen": dictamen,
                 "lat_kimi_s": rk["latency_s"]})
    resultados.append(fila)
    print(f"   kimi: {conteo}", flush=True)

print("\n=== TABLA DEL CAREO DE GENERADORES (hechos Sakai, n=1) ===")
print(f"{'candidato':26s} {'recs':4s} {'inventos':9s} {'SOST':5s} {'DEBIL':6s} {'REFUT':6s} {'lat':5s}")
for f in resultados:
    if f.get("mudo"):
        print(f"{f['candidato']:26s} MUDO ({str(f['error'])[:40]})")
        continue
    v = f["veredictos_kimi"]
    print(f"{f['candidato']:26s} {f['n_recs']:<4d} {len(f['rechazadas_codigo']):<9d} "
          f"{v['SOSTENIDA']:<5d} {v['DEBIL']:<6d} {v['REFUTADA']:<6d} {f['lat_gen_s']}s")

json.dump(resultados, open(r"C:\Users\isaac\CLARA\scratchpad\careo_generadores.json",
                           "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("\nguardado: scratchpad/careo_generadores.json")
