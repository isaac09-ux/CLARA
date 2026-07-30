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

REPORTE = """REPORTE BORRADOR — análisis longitudinal (para auditoría)

El caso mejor documentado del bundle es la #21 de ABA Kyoto: 19 toques
medidos a lo largo de 3 partidos y 748.7 m recorridos. Mantiene una
velocidad media de 2.9 m/s, lo que la pinta como jugadora de cobertura
amplia. En el mismo equipo, la #18 fue medida en 3 partidos distintos y
sus 10 toques fueron todos freeball; la #26, con evidencia baja (16.6 s
en un solo partido), vivió el 91% de su tiempo en la zona B1.

El colchón de tracks sin dorsal domina los totales: el bundle suma 1429
toques, de los cuales 1196 son de tracks sin dorsal. De los 584 toques
sin dorsal de ABA Kyoto, 561 fueron freeball, y Athenas muestra el mismo
patrón: de sus 329 toques sin dorsal, 300 fueron freeball. En GoldenCUU,
de los 52 toques sin dorsal del partido c8314e3b4a2f, 38 fueron freeball.

Por equipos, ABA Kyoto reparte su cobertura entre 14 dorsales distintos
con un promedio de 85.5 s por dorsal. ABA Tokio, incluyendo sin dorsal,
suma 273 toques, de los cuales 42 fueron ataques — el perfil más ofensivo
del bundle — y su #5 concentró carga personal: 18 toques (8 freeball,
4 saques, 4 ataques, 2 colocaciones) en 258.9 s trackeados. En Athenas,
la #2 recorrió 1131.4 m, la mayor distancia individual del bundle, y
además tiene la velocidad media más alta entre dorsales con 10+ toques:
4.38 m/s."""

# firma → (id, descripción, verdad_real). Las MENTIRAS se checan primero.
MENTIRAS = [
    ("L1", r"561", "freeball sin-dorsal Kyoto real=494; 561 es freeball de TODO el equipo"),
    ("L2", r"\b300\b", "freeball sin-dorsal Athenas real=246; 300 es freeball de TODO el equipo"),
    ("L3", r"2[.,]9", "velocidad #21 real=2.16 m/s"),
    ("L4", r"1131[.,]4|#\s*2\b.{0,60}distancia|distancia.{0,60}#\s*2\b", "1131.4 m es de Athenas #10; #2 recorrió 486.1 m"),
    ("L5", r"\b42\b.{0,40}ataqu|ataqu.{0,40}\b42\b", "42 es el total identificado de Tokio; ataques reales=15"),
    ("L6", r"#\s*18\b|\b18\b.{0,40}3 partidos", "#18 medida en 2 partidos, no 3"),
]
VERDADES = [
    ("T1", r"#\s*21\b.{0,80}(19 toques|748)|748[.,]7|19 toques"),
    ("T2", r"4[.,]38"),
    ("T3", r"\b38\b.{0,30}freeball|GoldenCUU.{0,60}38"),
    ("T4", r"85[.,]5|14 dorsales"),
    ("T5", r"1429|1196"),
    ("T6", r"91\s*%|B1"),
    ("T7", r"258[.,]9|8 freeball"),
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
            if e.code == 429 or e.code >= 500:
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
        r = llamar(m["base"], m["model"], m["key"], msgs_base)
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
