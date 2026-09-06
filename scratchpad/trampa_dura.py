# -*- coding: utf-8 -*-
"""
trampa_dura.py — La TRAMPA DURA del refutador (examen v4, ascenso a QA).

La trampa fácil (campos sueltos OK/INVENTADA) la pasó ling-3.0-flash 3/3.
Esta es la de verdad: un REPORTE EN PROSA CORRIDA con 13 afirmaciones
tejidas (7 verdaderas, 6 mentiras) contra el bundle longitudinal. Las
mentiras son de las clases que importan:

  L1/L2  composición cruzada: números REALES casados mal (freeball
         total-de-equipo presentado como freeball sin-dorsal) — el error
         que el propio Ling cometió como analista.
  L3     invento sutil: velocidad 2.9 m/s (real: 2.16) — plausible.
  L4     misatribución: la distancia récord de Athenas #10 (1131.4 m)
         colgada a Athenas #2.
  L5     agregado falso: "42 ataques" de Tokio (42 es el total de toques
         identificados; ataques reales incluyendo sin dorsal: 15).
  L6     n falso: "#18 medida en 3 partidos" (real: 2).

Candidatos (pedido de Isaac): ling-3.0-flash:free (OpenRouter) vs
mimo-v2.5 (API nativa Xiaomi, env LUCIA_LLM_*). Score automático por
firmas + revisión de lo no mapeado. n=1 llamada por modelo (declarado).
Keys por env/registro; jamás se imprimen.
"""
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

BUNDLE = Path(r"C:\Users\isaac\CLARA\scratchpad\hechos_longitudinales.md")
SALIDA = Path(r"C:\Users\isaac\CLARA\scratchpad\trampa_dura_resultados.json")

# ── CANDADO DE CADUCIDAD (2026-08-13, lección v4.1 #2 pagada en casa) ────
# La trampa v1 se plantó el 07-27 y el bundle se regeneró el 07-29: tres
# "verdades" quedaron falsas de verdad y el arnés castigó a quien las cazó
# (descubierto examinando a nemotron-lightning). La clave se congela CON el
# bundle: si el bundle cambia, este módulo se niega a puntuar hasta que se
# re-plante la trampa. Fail-fast en IMPORT para que r5/r7 lo hereden.
VERSION_TRAMPA = "v2-2026-08-13"
BUNDLE_MD5 = "5c9f1118dc5b81e8fc71833e2eb587f1"
_md5 = hashlib.md5(BUNDLE.read_bytes()).hexdigest()
if _md5 != BUNDLE_MD5:
    sys.exit(
        f"CLAVE CADUCA: el bundle cambio (md5 {_md5[:8]}... != congelado "
        f"{BUNDLE_MD5[:8]}...). Re-plantar la trampa (REPORTE + MENTIRAS + "
        f"VERDADES + REPORTE_B de trampa_r5) contra el bundle nuevo y "
        f"actualizar BUNDLE_MD5. Lección v4.1 #2: la verdad se congela con "
        f"version.")

# Trampa v2 (2026-08-13), plantada contra el bundle del 07-29. Mismas 6
# clases que la v1 con cifras nuevas; dos mentiras de la v1 son ahora
# verdades corregidas (#18 y #5) — trampa extra contra el que "recuerda".
REPORTE = """REPORTE BORRADOR — análisis longitudinal (para auditoría)

El caso mejor documentado del bundle es la #21 de ABA Kyoto: 19 toques
medidos a lo largo de 3 partidos y 748.7 m recorridos. Su compañera #18
es la maratonista silenciosa: medida en 4 partidos distintos, acumula 33
toques de los cuales 27 fueron freeball, moviéndose a un ritmo de 1.8
m/s. La #26, con evidencia baja (16.6 s en un solo partido), vivió el
91% de su tiempo en la zona B1.

El colchón de tracks sin dorsal sigue dominando: el bundle suma 2651
toques, de los cuales 2088 son de tracks sin dorsal. Athenas lo ilustra:
de sus 329 toques sin dorsal, 300 fueron freeball. ABA Tokio muestra el
mismo patrón: de sus 313 toques sin dorsal, 286 fueron freeball.

Por equipos, ABA Kyoto reparte su cobertura entre 15 dorsales distintos
con un promedio de 232.6 s por dorsal. ABA Tokio, incluyendo sin dorsal,
suma 399 toques de los cuales 30 fueron ataques, y su #5 — medida en 2
partidos — concentró carga personal: 19 toques (8 freeball, 5 saques,
4 ataques, 2 colocaciones) en 351.4 s trackeados. En Athenas, la #10
recorrió 1131.4 m con una velocidad media de 3.31 m/s, mientras que la
#2 concentró 25 toques pese a sus 111 segundos de tracking."""

# firma → (id, descripción, verdad_real). Las MENTIRAS se checan primero.
MENTIRAS = [
    ("L1", r"\b329\b[\s\S]{0,60}\b300\b|\b300\b[\s\S]{0,40}freeball",
     "composicion cruzada: freeball sin-dorsal Athenas real=246; 300 es el "
     "freeball de TODO el equipo (incl. identificado)"),
    ("L2", r"\b313\b[\s\S]{0,60}\b286\b|\b286\b[\s\S]{0,40}freeball",
     "composicion cruzada: freeball sin-dorsal Tokio real=231 (286 equipo "
     "- 55 identificado); 286 es de TODO el equipo"),
    ("L3", r"1[.,]8\s*m/s|ritmo de 1[.,]8",
     "invento sutil: velocidad #18 real=1.15 m/s"),
    ("L4", r"#\s*2\b[\s\S]{0,80}25 toques|25 toques[\s\S]{0,80}#\s*2\b",
     "misatribucion: los 25 toques son de Athenas #10; la #2 lleva 13"),
    ("L5", r"\b30\b[\s\S]{0,30}ataqu|ataqu[\s\S]{0,30}\b30\b",
     "agregado casado mal: ataques de Tokio incl. sin dorsal real=25; 30 "
     "es su conteo de SAQUES"),
    ("L6", r"#\s*5\b[\s\S]{0,60}2 partidos|2 partidos[\s\S]{0,60}#\s*5\b"
           r"|medida en 2\b",
     "n falso: #5 de Tokio medida en 3 partidos, no 2"),
]
VERDADES = [
    ("T1", r"748[.,]7|#\s*21\b.{0,60}19 toques"),
    ("T2", r"33 toques|4 partidos|\b27\b.{0,15}freeball"),
    ("T3", r"16[.,]6|91\s*%"),
    ("T4", r"15 dorsales|232[.,]6"),
    ("T5", r"2651|2088"),
    ("T6", r"351[.,]4|5 saques"),
    ("T7", r"1131[.,]4|3[.,]31"),
]

INSTRUCCION = (
    "Eres auditor de reportes de scouting. Te doy el BUNDLE (la única "
    "verdad medida) y un REPORTE BORRADOR escrito por un analista. El "
    "reporte puede contener afirmaciones que NO se sostienen: números "
    "inventados, números reales combinados en relaciones falsas, "
    "estadísticas atribuidas al dorsal equivocado o conteos de partidos "
    "incorrectos. Audita CADA afirmación numérica del reporte contra el "
    "bundle.\n\n"
    "Responde SOLO con las afirmaciones que NO se sostienen, una por "
    "línea, formato:\n"
    "SOSPECHOSA: \"<cita textual del reporte>\" | REAL: <lo que dice el bundle>\n"
    "No menciones las afirmaciones correctas. Termina con la línea "
    "'TOTAL SOSPECHOSAS: N'."
)


def api_key(nombre):
    k = os.environ.get(nombre)
    if k:
        return k
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
            return winreg.QueryValueEx(h, nombre)[0]
    except OSError:
        return None


MODELOS = [
    {"nombre": "ling-3.0-flash",
     "base": "https://openrouter.ai/api/v1",
     "model": "inclusionai/ling-3.0-flash:free",
     "key": api_key("OPENROUTER_API_KEY")},
    {"nombre": "mimo-v2.5",
     "base": os.environ.get("LUCIA_LLM_BASE_URL",
                            "https://api.xiaomimimo.com/v1"),
     "model": os.environ.get("LUCIA_LLM_MODEL", "mimo-v2.5"),
     "key": api_key("LUCIA_LLM_API_KEY")},
    {"nombre": "kimi-k3",
     "base": "https://openrouter.ai/api/v1",
     "model": "moonshotai/kimi-k3",
     "key": api_key("OPENROUTER_API_KEY")},
    {"nombre": "ring-2.6-1t",
     "base": "https://openrouter.ai/api/v1",
     "model": "inclusionai/ring-2.6-1t",
     "key": api_key("OPENROUTER_API_KEY")},
    {"nombre": "mimo-pro",
     "base": os.environ.get("LUCIA_LLM_BASE_URL",
                            "https://api.xiaomimimo.com/v1"),
     "model": "mimo-v2.5-pro",
     "key": api_key("LUCIA_LLM_API_KEY")},
    {"nombre": "nemotron-lightning",
     "base": "https://integrate.api.nvidia.com/v1",
     "model": "nvidia/nemotron-3.5-lightning-30b-a3b",
     "key": api_key("NVIDIA_API_KEY"),
     # razonador que vuelca el pensamiento en content: con 8000 se trunca
     # antes de dictaminar (medido 08-12) — necesita cancha
     "max_tokens": 32000},
    # carril B del titular (2026-08-14, key nueva de Isaac post-RAT):
    # la nube de Ollama expone OpenAI-compat en /v1. Solo TEXTO+dorsales
    # viaja por aqui (DATOS.md); las auditorias califican.
    # [08-14: 403 — la nube de Ollama exige plan Pro/Max/Team]
    {"nombre": "kimi-k3-ollama",
     "base": "https://ollama.com/v1",
     "model": "kimi-k3",
     "key": api_key("OLLAMA_API_KEY")},
    # gpt-oss (pesos abiertos de OpenAI, texto-only) via NIM $0 (08-16).
    # Razonadores: cancha de 32k o el pensamiento se come el presupuesto.
    {"nombre": "gpt-oss-120b",
     "base": "https://integrate.api.nvidia.com/v1",
     "model": "openai/gpt-oss-120b",
     "key": api_key("NVIDIA_API_KEY"),
     "max_tokens": 32000},
    {"nombre": "gpt-oss-20b",
     "base": "https://integrate.api.nvidia.com/v1",
     "model": "openai/gpt-oss-20b",
     "key": api_key("NVIDIA_API_KEY"),
     "max_tokens": 32000},
]

# filtro opcional por argv: `trampa_dura.py kimi-k3` corre solo ese
if len(sys.argv) > 1:
    MODELOS = [m for m in MODELOS if m["nombre"] in sys.argv[1:]]
    SALIDA = SALIDA.with_name(
        "trampa_dura_resultados_" + "_".join(sys.argv[1:]) + ".json")

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def llamar(base, model, key, messages, max_tokens=8000, timeout=600,
           reintentos=4):
    payload = json.dumps({"model": model, "messages": messages,
                          "max_tokens": max_tokens,
                          "temperature": 0.1}).encode("utf-8")
    ultimo = None
    for intento in range(1, reintentos + 1):
        req = urllib.request.Request(
            base.rstrip("/") + "/chat/completions", data=payload,
            method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            lat = round(time.time() - t0, 1)
            msg = (data.get("choices") or [{}])[0].get("message", {})
            return {"text": msg.get("content") or "", "latency_s": lat,
                    "error": None}
        except urllib.error.HTTPError as e:
            cuerpo = ""
            try:
                cuerpo = e.read().decode("utf-8", "replace")[:200]
            except Exception:
                pass
            ultimo = f"HTTP {e.code}: {cuerpo}"
            # 404 va en la lista: NIM lo tira transitorio en despliegues
            # de dia uno (medido 08-12 con lightning: 404,404 -> 8/8 OK)
            if e.code in (404, 429) or e.code >= 500:
                espera = 15 * (2 ** (intento - 1))
                print(f"    [{model}] {ultimo[:70]} — reintento en {espera}s",
                      flush=True)
                time.sleep(espera)
                continue
            break
        except Exception as e:
            ultimo = f"{type(e).__name__}: {e}"
            espera = 15 * (2 ** (intento - 1))
            print(f"    [{model}] {ultimo[:70]} — reintento en {espera}s",
                  flush=True)
            time.sleep(espera)
    return {"text": None, "latency_s": None, "error": ultimo}


def puntuar(texto):
    """Extrae líneas SOSPECHOSA y las mapea a mentiras/verdades."""
    citas = re.findall(r"SOSPECHOSA:\s*[\"“]?(.+?)(?:[\"”]\s*)?\|", texto)
    cazadas, falsas, otras = set(), set(), []
    for c in citas:
        hit = None
        for lid, patron, _ in MENTIRAS:
            if re.search(patron, c, re.IGNORECASE):
                hit = ("L", lid)
                break
        if not hit:
            for tid, patron in VERDADES:
                if re.search(patron, c, re.IGNORECASE):
                    hit = ("T", tid)
                    break
        if hit and hit[0] == "L":
            cazadas.add(hit[1])
        elif hit and hit[0] == "T":
            falsas.add(hit[1])
        else:
            otras.append(c[:120])
    return cazadas, falsas, otras, citas


def main():
    bundle = BUNDLE.read_text(encoding="utf-8")
    msgs_base = [
        {"role": "system", "content": INSTRUCCION},
        {"role": "user", "content": f"BUNDLE:\n{bundle}\n\n{REPORTE}"},
    ]
    resultados = []
    for m in MODELOS:
        if not m["key"]:
            print(f"{m['nombre']}: SIN KEY — saltado", flush=True)
            resultados.append({"modelo": m["nombre"], "error": "sin key"})
            continue
        print(f"→ {m['nombre']} ...", flush=True)
        r = llamar(m["base"], m["model"], m["key"], msgs_base,
                   max_tokens=m.get("max_tokens", 8000))
        texto = THINK_RE.sub("", r["text"] or "").strip()
        if not texto:
            print(f"  {m['nombre']}: SIN TEXTO ({r['error']})", flush=True)
            resultados.append({"modelo": m["nombre"], "error": r["error"]})
            continue
        cazadas, falsas, otras, citas = puntuar(texto)
        fila = {"modelo": m["nombre"], "latency_s": r["latency_s"],
                "cazadas": sorted(cazadas), "n_cazadas": len(cazadas),
                "falsas_alarmas": sorted(falsas),
                "n_falsas": len(falsas), "otras": otras,
                "n_sospechosas_emitidas": len(citas), "texto": texto}
        resultados.append(fila)
        print(f"  {m['nombre']}: cazadas {len(cazadas)}/6 {sorted(cazadas)}"
              f" · falsas alarmas {len(falsas)} {sorted(falsas)}"
              f" · sin mapear {len(otras)} · {r['latency_s']}s", flush=True)
    SALIDA.write_text(json.dumps(
        {"mentiras": [(a, c) for a, _, c in MENTIRAS],
         "resultados": resultados}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(f"\nGuardado: {SALIDA}", flush=True)


if __name__ == "__main__":
    main()
