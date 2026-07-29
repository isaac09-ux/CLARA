# -*- coding: utf-8 -*-
"""
CONTRA-PLAN TÁCTICO ADVERSARIAL (Ultra genera, Super refuta).

Pregunta que responde este experimento:
    ¿Puede un par adversarial de LLMs gratis (nemotron ultra genera / nemotron
    super refuta) producir un contra-plan táctico contra ABA Kyoto que cite
    SOLO hechos medidos (con su n), sin inventar cifras — y detectar/tachar
    las recomendaciones que no se sostienen?

Doctrina:
  - Los LLM narran/proponen sobre hechos calculados; JAMÁS calculan cifras.
  - Solo agregados anónimos de RIVALES (dorsales, tendencias) van a la nube.
    Ningún nombre, ninguna menor local.
  - Todo con n declarado; negativos se reportan completos.

Flujo:
  1) Extrae hechos medidos de lucia.db (rival_jerseys / rival_player_history
     para ABA Kyoto: dorsales, partidos vistos, touch_counts, zona dominante)
     + el hallazgo del predictor v0 (sesgo de acomodos al tercio derecho).
  2) nvidia/nemotron-3-ultra-550b-a55b:free (OpenRouter) genera contra-plan
     de 4-6 recomendaciones, cada una citando hecho + n, prohibido inventar.
  3) nvidia/nemotron-3-super-120b-a12b:free actúa de REFUTADOR: dictamina
     sostenida/débil/refutada por recomendación, con razón.
  4) Emite scratchpad/contraplan_kyoto_demo.md (refutadas tachadas, visibles).
  4b) VERIFICADOR DETERMINISTA DE CITAS (v2): el CÓDIGO extrae todo dorsal
      citado (#N, "dorsal N", "la N") y todo n citado (n=X) en cada
      recomendación y los compara contra los hechos reales. Cita inventada =>
      la recomendación queda RECHAZADA POR CÓDIGO (tachada, con la razón
      exacta), por encima de lo que diga el refutador. Este nivel existe
      porque en la corrida v1 el generador inventó dorsales #9 y #12 y el
      refutador NO lo cachó — solo la auditoría de código lo vio.
  5) Auditoría de cifras: números que aparecen en las salidas y NO están en
     los hechos de entrada => posible invención (se reporta, no se oculta).

Salida por stdout: JSON con métricas (latencias, reintentos, veredictos,
cifras sospechosas) — datos para el orquestador.
"""
import json
import os
import re
import sqlite3
import sys
import time
import urllib.request
import urllib.error

sys.path.insert(0, r"C:\Users\isaac\LUCIA")
from lucia.store import rival_jerseys, rival_player_history  # noqa: E402

DB_PATH = r"C:\Users\isaac\LUCIA\lucia.db"
SALIDA_MD = r"C:\Users\isaac\CLARA\scratchpad\contraplan_kyoto_demo.md"
OPONENTE = "ABA Kyoto"
# parametrizable (2026-07-29, estreno del lote nacional): --oponente "X"
if "--oponente" in sys.argv:
    OPONENTE = sys.argv[sys.argv.index("--oponente") + 1]
    _slug = re.sub(r"[^a-z0-9]+", "_", OPONENTE.lower()).strip("_")
    SALIDA_MD = rf"C:\Users\isaac\CLARA\scratchpad\contraplan_{_slug}.md"

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
def _key_registro(nombre):
    """Key por env con fallback al registro HKCU (jamás hardcodeada —
    lección del barrido gitleaks 2026-07-29)."""
    v = os.environ.get(nombre)
    if v:
        return v
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as h:
            return winreg.QueryValueEx(h, nombre)[0]
    except OSError:
        return None


OPENROUTER_KEY = _key_registro("OPENROUTER_API_KEY")
MODELO_GENERADOR = "nvidia/nemotron-3-ultra-550b-a55b:free"
# TITULAR desde 2026-07-27 (decisión de Isaac): careo ganado en la trampa
# dura (8/8 en las 3 corridas de R5, 0% flip, 0 falsas alarmas — único
# consistente; ~$0.07/llamada). R7 (maratón) queda fichada post-León.
# La regla de las Chispas aplicada a modelos: ninguna niña es mala,
# solo está mal acomodada — el "mudo" de visión era el orfebre de texto.
MODELO_REFUTADOR = "moonshotai/kimi-k3"
MAX_TOKENS = 6000  # los razonadores gastan 1000-2000 tokens pensando
MAX_REINTENTOS = 6


# ----------------------------------------------------------------------------
# 1) HECHOS MEDIDOS (esto es lo ÚNICO que los modelos pueden citar)
# ----------------------------------------------------------------------------

def extraer_hechos():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    jerseys = rival_jerseys(con, OPONENTE)

    hechos = []
    # Hallazgo del predictor v0 — SOLO aplica a Kyoto, y desde 2026-07-28
    # está REFUTADO como señal de equipo (0/6 al tercio derecho en el
    # partido no visto 14qm; el patrón viajó pegado a la cancha, no al
    # equipo → sospecha fuerte de sesgo de cámara). NO se inyecta a
    # ningún contra-plan hasta desempatar con cámara del lado opuesto.
    idx = 2
    for j in jerseys:
        hist = rival_player_history(con, OPONENTE, j["jersey"])
        # agrega touch_counts entre partidos
        agg = {}
        seg_total = 0.0
        zonas = []
        for h in hist:
            tcs = h["touch_counts"]
            if isinstance(tcs, str):
                tcs = json.loads(tcs) if tcs else {}
            for k, v in (tcs or {}).items():
                agg[k] = agg.get(k, 0) + v
            seg_total += float(h["seconds_tracked"] or 0)
            if h["dominant_zone"]:
                zonas.append(h["dominant_zone"])
        total_t = sum(agg.values())
        if total_t == 0 and seg_total < 30:
            continue  # dorsal casi sin exposición: no genera hecho útil
        partes = ", ".join(f"{v} {k}" for k, v in sorted(agg.items(), key=lambda kv: -kv[1]))
        hechos.append(
            f"H{idx}. Dorsal #{j['jersey']}: vista en {j['n_matches']} partido(s), "
            f"{seg_total:.0f} s de seguimiento total, {total_t} toques detectados "
            f"(n={total_t}: {partes if partes else 'ninguno'}). "
            f"Zona dominante por partido: {', '.join(zonas) if zonas else 'sin dato'}."
        )
        idx += 1
    con.close()
    hechos.append(
        f"H{idx}. Cobertura: los toques por dorsal son SOLO los detectados por "
        "el pipeline (detector con sensibilidad ~93% en careo humano); los n "
        "son pequeños. Zonas: A1-A3 fila delantera, A4-A6 fila trasera del "
        "lado seguido; 'freeball' = balón fácil pasado sin ataque."
    )
    return hechos


# ----------------------------------------------------------------------------
# 2) Llamada OpenRouter con backoff para 429
# ----------------------------------------------------------------------------

def llamar(modelo, mensajes, metricas):
    cuerpo = json.dumps({
        "model": modelo,
        "messages": mensajes,
        "max_tokens": MAX_TOKENS,
        "temperature": 0.4,
    }).encode("utf-8")
    espera = 5
    for intento in range(1, MAX_REINTENTOS + 1):
        req = urllib.request.Request(
            OPENROUTER_URL, data=cuerpo, method="POST",
            headers={
                "Authorization": f"Bearer {OPENROUTER_KEY}",
                "Content-Type": "application/json",
            })
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                data = json.loads(r.read().decode("utf-8"))
            dt = time.time() - t0
            contenido = data["choices"][0]["message"].get("content") or ""
            uso = data.get("usage", {})
            metricas.append({
                "modelo": modelo, "intento": intento, "latencia_s": round(dt, 1),
                "tokens_prompt": uso.get("prompt_tokens"),
                "tokens_salida": uso.get("completion_tokens"),
                "costo_usd": uso.get("cost", 0),
            })
            if not contenido.strip():
                # razonador que gastó todo pensando o respuesta vacía
                if intento < MAX_REINTENTOS:
                    time.sleep(espera)
                    espera *= 2
                    continue
                raise RuntimeError(f"{modelo}: content vacío tras {intento} intentos")
            return contenido
        except urllib.error.HTTPError as e:
            dt = time.time() - t0
            metricas.append({"modelo": modelo, "intento": intento,
                             "latencia_s": round(dt, 1), "error_http": e.code})
            if e.code == 429 and intento < MAX_REINTENTOS:
                print(f"[429] {modelo} intento {intento}, espero {espera}s",
                      file=sys.stderr)
                time.sleep(espera)
                espera *= 2
                continue
            raise
        except (urllib.error.URLError, TimeoutError) as e:
            metricas.append({"modelo": modelo, "intento": intento, "error": str(e)})
            if intento < MAX_REINTENTOS:
                time.sleep(espera)
                espera *= 2
                continue
            raise
    raise RuntimeError(f"{modelo}: agotados {MAX_REINTENTOS} reintentos")


# ----------------------------------------------------------------------------
# 3) Prompts
# ----------------------------------------------------------------------------

def prompt_generador(hechos):
    return [
        {"role": "system", "content": (
            "Eres analista táctico de voleibol juvenil. REGLAS ESTRICTAS: "
            "(1) SOLO puedes usar los HECHOS numerados que te doy; "
            "(2) cada recomendación DEBE citar el hecho (Hx) y su n textual; "
            "(3) PROHIBIDO inventar cifras, porcentajes o estadísticas que no "
            "estén en los hechos — si un dato no existe, di 'sin dato'; "
            "(4) responde en español."
        )},
        {"role": "user", "content": (
            "HECHOS MEDIDOS del equipo rival ABA Kyoto (agregados anónimos, "
            "identidad = dorsal):\n\n" + "\n".join(hechos) +
            "\n\nGenera un CONTRA-PLAN de entre 4 y 6 recomendaciones tácticas "
            f"para jugar contra {OPONENTE}. Formato EXACTO por recomendación:\n"
            "R1. [recomendación] — Base: [Hx, cita textual del hecho con su n]\n"
            "R2. ...\n"
            "Nada más que la lista de recomendaciones."
        )},
    ]


def prompt_refutador(hechos, plan):
    return [
        {"role": "system", "content": (
            "Eres un REFUTADOR escéptico. Tu trabajo es atacar un contra-plan "
            "táctico comparándolo SOLO contra los hechos medidos. REGLAS: "
            "(1) por cada recomendación Rx dictamina exactamente uno de: "
            "SOSTENIDA (el hecho citado existe, el n lo aguanta y la lógica es "
            "válida), DEBIL (el hecho existe pero el n es chico o la inferencia "
            "estira el dato), REFUTADA (cita mal el hecho, inventa cifras o el "
            "dato la contradice); (2) da la razón en 1-3 frases citando Hx y n; "
            "(3) si la recomendación menciona una cifra que NO está en los "
            "hechos, es REFUTADA automáticamente; (4) español. Formato:\n"
            "R1: VEREDICTO — razón\nR2: ..."
        )},
        {"role": "user", "content": (
            "HECHOS MEDIDOS:\n\n" + "\n".join(hechos) +
            "\n\nCONTRA-PLAN A REFUTAR:\n\n" + plan +
            "\n\nDictamina cada recomendación."
        )},
    ]


# ----------------------------------------------------------------------------
# 4) Auditoría de cifras inventadas
# ----------------------------------------------------------------------------

def numeros_de(texto):
    """Extrae los números (enteros/decimales) de un texto, normalizados."""
    crudos = re.findall(r"\d+(?:[.,]\d+)?", texto)
    out = set()
    for c in crudos:
        c = c.replace(",", ".")
        v = float(c)
        out.add(round(v, 2))
    return out


def auditar_cifras(hechos, *salidas):
    permitidos = numeros_de("\n".join(hechos))
    # números de estructura (R1..R9, H1..H30) no son cifras estadísticas
    permitidos |= set(range(0, 31))
    # dorsales reales presentes en los hechos ("Dorsal #N")
    dorsales_reales = set(int(d) for d in re.findall(r"Dorsal #(\d+)", "\n".join(hechos)))
    sospechosos = {}
    for nombre, texto in salidas:
        extras = sorted(n for n in numeros_de(texto) if n not in permitidos)
        # la lista blanca 0-30 tapa números chicos: los dorsales citados (#N)
        # se auditan aparte contra el conjunto real
        dorsales_citados = set(int(d) for d in re.findall(r"#(\d+)", texto))
        inventados = sorted(dorsales_citados - dorsales_reales)
        item = {}
        if extras:
            item["numeros_fuera_de_hechos"] = extras
        if inventados:
            item["dorsales_inexistentes"] = inventados
        if item:
            sospechosos[nombre] = item
    return sospechosos


# ----------------------------------------------------------------------------
# 4b) Verificador determinista de citas (v2) — el CÓDIGO manda
# ----------------------------------------------------------------------------

RE_DORSAL_CITADO = re.compile(
    r"#(\d+)"                       # "#21", "#9"
    r"|[Dd]orsal(?:es)?\s+#?(\d+)"  # "dorsal 21", "dorsales 9"
    r"|\bla\s+(\d+)\b"              # "la 21" (forma coloquial)
)
RE_N_CITADO = re.compile(r"\bn\s*=\s*(\d+)", re.IGNORECASE)


def dorsales_citados_en(texto):
    """Todo dorsal citado en un texto, por cualquiera de las 3 formas."""
    out = set()
    for m in RE_DORSAL_CITADO.finditer(texto):
        g = m.group(1) or m.group(2) or m.group(3)
        out.add(int(g))
    return out


def verificar_citas(recomendaciones, hechos):
    """Verificación DETERMINISTA (sin LLM) de las citas de cada recomendación.

    (a) dorsales citados (#N / "dorsal N" / "la N") vs dorsales reales de los
        hechos => dorsal inexistente = CITA INVENTADA;
    (b) n citados (n=X) vs n presentes en los hechos de entrada;
    (c) toda recomendación con cita inventada => RECHAZADA POR CÓDIGO,
        por encima de lo que diga el refutador.

    Devuelve {num_R: {"dorsales_citados", "dorsales_inventados",
                      "ns_citados", "ns_inexistentes", "rechazada", "razon"}}.
    """
    texto_hechos = "\n".join(hechos)
    dorsales_reales = set(int(d) for d in re.findall(r"Dorsal #(\d+)", texto_hechos))
    ns_reales = set(int(x) for x in RE_N_CITADO.findall(texto_hechos))

    resultado = {}
    for r in recomendaciones:
        m = re.match(r"^R(\d+)", r)
        num = int(m.group(1)) if m else -1
        citados = dorsales_citados_en(r)
        inventados = sorted(citados - dorsales_reales)
        ns_citados = sorted(set(int(x) for x in RE_N_CITADO.findall(r)))
        ns_malos = sorted(set(ns_citados) - ns_reales)
        razones = []
        if inventados:
            razones.append(
                f"cita dorsal(es) inexistente(s) {inventados}; dorsales reales "
                f"de ABA Kyoto en los hechos: {sorted(dorsales_reales)}")
        if ns_malos:
            razones.append(
                f"cita n={ns_malos} que NO aparece(n) en los hechos de entrada "
                f"(n reales: {sorted(ns_reales)})")
        resultado[num] = {
            "dorsales_citados": sorted(citados),
            "dorsales_inventados": inventados,
            "ns_citados": ns_citados,
            "ns_inexistentes": ns_malos,
            "rechazada": bool(razones),
            "razon": "CITA INVENTADA: " + "; ".join(razones) if razones else "",
        }
    return resultado


# ----------------------------------------------------------------------------
# 5) Parseo de veredictos y emisión del markdown
# ----------------------------------------------------------------------------

def partir_recomendaciones(plan):
    """Divide el plan en bloques R1..Rn."""
    trozos = re.split(r"(?m)^(?=R\d+[.:])", plan.strip())
    return [t.strip() for t in trozos if re.match(r"^R\d+[.:]", t.strip())]

def extraer_veredictos(texto_refutador):
    """{num: (veredicto, razon)} a partir de líneas 'Rx: VEREDICTO — razón'."""
    veredictos = {}
    patron = re.compile(
        r"(?m)^\**R(\d+)\**\s*[:.\-–]\s*\**\s*(SOSTENIDA|D[EÉ]BIL|REFUTADA)\**\s*[—\-–:]?\s*(.*)")
    for m in patron.finditer(texto_refutador):
        num = int(m.group(1))
        ver = m.group(2).upper().replace("É", "E")
        # la razón puede seguir en líneas siguientes hasta el próximo Rx
        fin = texto_refutador.find("\nR", m.end())
        razon = (m.group(3) + " " +
                 texto_refutador[m.end():fin if fin > 0 else len(texto_refutador)]
                 ).strip()
        veredictos[num] = (ver, " ".join(razon.split()))
    return veredictos


def emitir_md(hechos, recomendaciones, veredictos, verificacion, sospechosos,
              metricas):
    lineas = [
        f"# Contra-plan táctico vs {OPONENTE} — par adversarial (v2)",
        "",
        f"Generador: `{MODELO_GENERADOR}` | Refutador: `{MODELO_REFUTADOR}` | "
        "Verificador de citas: CÓDIGO determinista (sin LLM)",
        "",
        "Doctrina: los modelos NO calcularon nada; proponen y refutan sobre "
        "hechos medidos por el pipeline. Solo agregados anónimos de rival "
        "(dorsales) salieron a la nube. Tres niveles de veredicto: "
        "SOSTENIDA / DEBIL (refutador LLM) / RECHAZADA POR CÓDIGO (el "
        "verificador determinista cachó una cita inventada — manda por encima "
        "del refutador). Las rechazadas quedan TACHADAS pero visibles — los "
        "negativos se reportan igual que los positivos.",
        "",
        "## Hechos medidos (entrada de ambos modelos)",
        "",
    ]
    for h in hechos:
        lineas.append(f"- {h}")
    lineas += ["", "## Recomendaciones y veredicto (refutador LLM + código)", ""]
    for r in recomendaciones:
        m = re.match(r"^R(\d+)", r)
        num = int(m.group(1)) if m else -1
        ver, razon = veredictos.get(num, ("SIN VEREDICTO", "el refutador no dictaminó esta R"))
        chequeo = verificacion.get(num, {})
        texto = " ".join(r.split())
        if chequeo.get("rechazada"):
            lineas.append(f"- ~~{texto}~~")
            lineas.append(
                f"  - **Veredicto: RECHAZADA POR CÓDIGO** — {chequeo['razon']}.")
            lineas.append(
                f"  - (El refutador LLM había dicho: {ver} — {razon})")
        elif ver == "REFUTADA":
            lineas.append(f"- ~~{texto}~~")
            lineas.append(f"  - **Veredicto: {ver}** — {razon}")
        else:
            lineas.append(f"- {texto}")
            lineas.append(f"  - **Veredicto: {ver}** — {razon}")
        lineas.append("")
    lineas += ["## Verificación determinista de citas (código, v2)", ""]
    algun_rechazo = False
    for num in sorted(verificacion):
        c = verificacion[num]
        if c["rechazada"]:
            algun_rechazo = True
            lineas.append(f"- R{num}: RECHAZADA — {c['razon']}.")
        else:
            lineas.append(
                f"- R{num}: citas OK (dorsales citados: "
                f"{c['dorsales_citados'] or 'ninguno'}; n citados: "
                f"{c['ns_citados'] or 'ninguno'} — todos existen en los hechos).")
    if not algun_rechazo:
        lineas.append(
            "- El checador NO encontró citas inventadas en esta corrida "
            "(0 rechazos). Eso también es dato.")
    lineas.append("")
    lineas += ["## Auditoría de cifras", ""]
    if sospechosos:
        for nombre, item in sospechosos.items():
            if item.get("numeros_fuera_de_hechos"):
                lineas.append(
                    f"- {nombre}: números que NO están en los hechos de entrada: "
                    f"{item['numeros_fuera_de_hechos']} (posible invención o "
                    f"aritmética propia — revisar).")
            if item.get("dorsales_inexistentes"):
                lineas.append(
                    f"- {nombre}: citó dorsales que NO existen en los hechos: "
                    f"{item['dorsales_inexistentes']} — INVENCIÓN confirmada "
                    f"(probable confusión de índices Hx con dorsales).")
    else:
        lineas.append("- Ningún modelo emitió cifras fuera de los hechos de entrada.")
    lineas += ["", "## Métricas de ejecución", ""]
    for m in metricas:
        lineas.append(f"- {json.dumps(m, ensure_ascii=False)}")
    with open(SALIDA_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lineas) + "\n")


# ----------------------------------------------------------------------------

def main():
    metricas = []
    desde_crudo = "--desde-crudo" in sys.argv
    if desde_crudo:
        # reprocesa (parseo/auditoría/markdown) las salidas ya guardadas,
        # sin volver a llamar a los modelos — útil para refinar la auditoría
        crudo_path = SALIDA_MD.replace(".md", "_crudo.json")
        with open(crudo_path, encoding="utf-8") as f:
            crudo = json.load(f)
        hechos, plan, dictamen = crudo["hechos"], crudo["plan"], crudo["dictamen"]
        metricas = crudo.get("metricas", [])
        print("[desde-crudo] reprocesando salidas guardadas", file=sys.stderr)
    else:
        hechos = extraer_hechos()
        print(f"[hechos] {len(hechos)} hechos extraídos", file=sys.stderr)

        plan = llamar(MODELO_GENERADOR, prompt_generador(hechos), metricas)
        print("[generador] plan recibido", file=sys.stderr)

        dictamen = llamar(MODELO_REFUTADOR, prompt_refutador(hechos, plan), metricas)
        print("[refutador] dictamen recibido", file=sys.stderr)

    recomendaciones = partir_recomendaciones(plan)
    veredictos = extraer_veredictos(dictamen)
    verificacion = verificar_citas(recomendaciones, hechos)
    sospechosos = auditar_cifras(
        hechos, ("generador(ultra)", plan), ("refutador(super)", dictamen))

    emitir_md(hechos, recomendaciones, veredictos, verificacion, sospechosos,
              metricas)

    conteo = {"SOSTENIDA": 0, "DEBIL": 0, "REFUTADA": 0, "SIN VEREDICTO": 0}
    for r in recomendaciones:
        m = re.match(r"^R(\d+)", r)
        ver = veredictos.get(int(m.group(1)) if m else -1, ("SIN VEREDICTO", ""))[0]
        conteo[ver if ver in conteo else "SIN VEREDICTO"] += 1

    rechazadas = sorted(n for n, c in verificacion.items() if c["rechazada"])
    resumen = {
        "n_hechos": len(hechos),
        "n_recomendaciones": len(recomendaciones),
        "veredictos_refutador": conteo,
        "rechazadas_por_codigo": rechazadas,
        "n_citas_inventadas_cachadas": sum(
            len(c["dorsales_inventados"]) + len(c["ns_inexistentes"])
            for c in verificacion.values()),
        "verificacion_citas": verificacion,
        "cifras_sospechosas": sospechosos,
        "metricas_llamadas": metricas,
        "salida_md": SALIDA_MD,
    }
    print(json.dumps(resumen, ensure_ascii=False, indent=2))
    # también volcamos las salidas crudas para inspección
    if not desde_crudo:
        crudo = SALIDA_MD.replace(".md", "_crudo.json")
        with open(crudo, "w", encoding="utf-8") as f:
            json.dump({"hechos": hechos, "plan": plan, "dictamen": dictamen,
                       "metricas": metricas}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
