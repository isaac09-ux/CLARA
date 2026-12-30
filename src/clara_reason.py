"""
clara_reason.py — Capa de RAZONAMIENTO de CLARA (LM Studio u Ollama).

POR QUÉ EXISTE
--------------
CLARA-CV mide con precisión (tracks, zonas, trayectoria del balón, rallies,
equipos A/B, dorsales si --identify) y vuelca todo a `scouting_data.json`. Eso
es PERCEPCIÓN: números fríos. Falta el paso de RAZONAMIENTO: convertir esos
números en scouting táctico accionable para el coach.

CLARA-VLM (rama Gemini) hacía ese razonamiento "mirando el video" — caro y
temporal. Este módulo hace el razonamiento sobre lo que CLARA YA midió, con un
LLM local (o cloud):

  - LM STUDIO (--lmstudio, NUESTRO CAMINO): API OpenAI-style en localhost:1234.
    Sin --model usa el modelo que YA está cargado en el server (qwen3.5,
    gemma-4-12b-qat...).
  - OLLAMA local (--local) u OLLAMA cloud (clave de API): la API original de
    este módulo, se conserva por compatibilidad.

NO usa Gemini. NO necesita el video: razona sobre el JSON métrico. Por eso es
rápido aunque corra en CPU (un LLM de texto vuela comparado con un VLM-video).

DISEÑO
------
1) Resumimos `scouting_data.json` a las señales que importan (zonas por equipo,
   tempo/rallies del balón, tracks con lado/equipo/zona/dorsal, caveats de
   calidad) — comprimir baja tokens y evita que el modelo se ahogue en ruido.
2) Mandamos eso + un prompt de scout a Ollama con `format=json` (salida JSON
   forzada) y temperatura baja.
3) Devolvemos el MISMO esquema que CLARA-VLM (source="CLARA-REASON") para que
   LUCÍA fusione ambas ramas igual.

HÍBRIDO (opcional): con `--keyframes N` y un MODELO DE VISIÓN (qwen2.5-vl,
llama3.2-vision...) además adjunta N frames del video → el modelo funda la
narrativa en métricas + imágenes. Un mismo VLM cubre texto e imágenes en una
sola llamada.

CONFIG (variables de entorno, para no pegar la clave en el comando):
  LMSTUDIO_HOST   default http://localhost:1234 (server local de LM Studio)
  OLLAMA_HOST     default https://ollama.com (cloud). Local: http://localhost:11434
  OLLAMA_API_KEY  clave de Ollama Cloud (no hace falta en local ni en LM Studio)

Uso:
  # LM Studio (nuestro caso): usa el MODELO YA CARGADO en el server si no se
  # pasa --model (p.ej. qwen3.5 / gemma-4-12b-qat):
  python src/clara_reason.py out/full_run/scouting_data.json --lmstudio
  # Ollama local:
  python src/clara_reason.py out/full_run/scouting_data.json --local --model qwen2.5
  # Ollama cloud (export OLLAMA_API_KEY=...):
  python src/clara_reason.py out/full_run/scouting_data.json --model glm-4.6:cloud
"""
import argparse
import json
import os
import sys
import urllib.request
import urllib.error
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_CLOUD_HOST = "https://ollama.com"
DEFAULT_LOCAL_HOST = "http://localhost:11434"
DEFAULT_LMSTUDIO_HOST = "http://localhost:1234"
DEFAULT_MODEL = "glm-4.6:cloud"

SYSTEM = (
    "Eres un scout profesional de voleibol con ojo tactico de alto nivel. "
    "Recibes MEDICIONES de un sistema de vision por computadora (CLARA), no el "
    "video crudo. Tu trabajo es razonar sobre esas mediciones para producir "
    "scouting tactico accionable contra el equipo observado."
)

# Esquema de salida: el MISMO que CLARA-VLM, para fusion en LUCIA.
PROMPT_TMPL = """A continuacion van las MEDICIONES de CLARA-CV sobre un clip
(no es el video; son metricas ya calculadas). Razona SOLO sobre estos datos.

REGLAS:
- Distingue lo que los datos SOPORTAN de lo que es INFERENCIA tuya; si un dato
  no esta, pon "no observable". No inventes dorsales ni jugadas que no esten.
- Las zonas son las zonas FIVB 1-6 por lado (A y B son los dos lados de la red).
  zone_visits = cuanto tiempo paso gente en cada zona (densidad de ocupacion).
- "id" identifica una trayectoria y "player_id" una jugadora del video. Los
  toques usan "player_id" cuando existe el registro. Solo "dorsal" o "#N"
  indican numeros de camiseta. No confundas rivales con el mismo dorsal.
- "toques_por_jugadora"/"secuencias_rally" (si estan) salen de la maquina de
  toques: quien toco el balon y en que orden por rally. "toques_sin_atribuir"
  son contactos sin jugadora cercana confiable — no los repartas.
- "pose" por jugadora (si esta): torso = inclinacion media del tronco en grados
  (alto ~ postura baja de defensa/recepcion), rodilla = flexion media.
- Respeta los caveats de calidad: si la calidad es baja o faltan dorsales, baja
  tu "confianza" y dilo en "limitaciones".
- Se concreto y accionable. Cada bloque lleva "confianza": "alta"|"media"|"baja".
  Un solo clip medido casi nunca da confianza alta.

MEDICIONES (JSON):
{metrics}

Responde UNICAMENTE con un objeto JSON valido con esta estructura EXACTA:
{{
  "resumen_general": "lectura global a partir de las metricas: estilo, ritmo, que lado domina",
  "ocupacion_cancha": "que zonas concentran actividad por equipo y que sugiere tacticamente",
  "balon": {{"tempo": "rapido/lento/variado segun rallies y trayectoria", "tendencias": "hacia donde va el balon, lados", "confianza": "media"}},
  "ataque": {{"zonas_preferidas": "desde que zonas hay mas actividad ofensiva", "jugadoras_clave": [{{"dorsal": "...", "observacion": "...", "confianza": "media"}}], "confianza": "media"}},
  "defensa_campo": {{"cobertura": "que se infiere de la ocupacion defensiva", "zonas_vulnerables": "zonas con poca presencia", "confianza": "baja"}},
  "jugadoras_a_neutralizar": [{{"dorsal": "...", "razon": "por que es peligrosa segun metricas (mas distancia/velocidad/zona caliente)", "como": "como anularla"}}],
  "jugadoras_a_atacar": [{{"dorsal": "...", "razon": "eslabon debil a explotar"}}],
  "recomendaciones_tacticas": ["acciones concretas basadas en los datos"],
  "limitaciones": "que NO se puede concluir de estas metricas y advertencias de confianza"
}}"""


# ── Modo DESTILACIÓN: contrastar el análisis previo de Gemini con las métricas ──
# Para videos YA analizados por CLARA-VLM (Gemini): en vez de re-gastar cuota
# de Gemini, Ollama recibe (1) las métricas de CLARA-CV y (2) el scouting que
# Gemini produjo mirando el video, y DESTILA: confirma/refuta cada afirmación
# del scout visual contra los datos duros, fusionando en el MISMO esquema de
# salida (LUCÍA no nota la diferencia: source sigue siendo CLARA-REASON).
PROMPT_DESTILACION_TMPL = """A continuacion tienes DOS fuentes sobre el MISMO clip de un equipo rival:
(1) MEDICIONES de CLARA-CV (metricas frias calculadas por vision por
    computadora; NO es el video).
(2) ANALISIS PREVIO de un scout visual (Gemini) que SI miro el video completo.
    Puede acertar o equivocarse: tu trabajo es CONTRASTARLO contra las
    mediciones y producir la version DESTILADA y verificada.

REGLAS:
- Para cada afirmacion relevante del analisis previo decide si las MEDICIONES
  la CONFIRMAN, la REFUTAN o NO_PERMITEN_EVALUARLA, citando el dato que usaste,
  y LISTALA en el bloque "cruce_metrico" (confirmadas / refutadas / no_evaluables).
  NO escribas conteos numericos: el sistema los calcula contando las listas.
- Si las metricas contradicen al scout visual, gana el dato medido (y dilo).
  Lo no evaluable con metricas se conserva como inferencia de confianza baja,
  no se borra.
- Si el analisis previo trae bloques que tu esquema NO tiene (saque, recepcion,
  armado, bloqueo, rotaciones), integra su contenido en el bloque mas cercano
  de tu esquema citando la fuente; NO inventes bloques nuevos.
- Los ids de jugadora de las mediciones son IDs de SEGUIMIENTO, NO dorsales,
  salvo que el campo se llame "dorsal" o venga etiquetado "#N". El analisis
  previo SI usa dorsales (los leyo del video) — al cruzar fuentes, di
  explicitamente cuando un cruce id<->dorsal es inferencia tuya.
- Cada bloque lleva "confianza": "alta"|"media"|"baja". La confianza SUBE
  cuando ambas fuentes coinciden y BAJA cuando se contradicen.

=== (1) MEDICIONES DE CLARA-CV (JSON) ===
{metrics}

=== (2) ANALISIS PREVIO DEL SCOUT VISUAL — Gemini (JSON) ===
{vlm_analysis}
{keyframes_nota}
Responde UNICAMENTE con un objeto JSON valido con esta estructura EXACTA:
{{
  "resumen_general": "lectura global DESTILADA: que sostienen ambas fuentes sobre estilo, ritmo y dominio",
  "ocupacion_cancha": "que zonas concentran actividad por equipo y que sugiere tacticamente",
  "balon": {{"tempo": "rapido/lento/variado segun rallies y trayectoria", "tendencias": "hacia donde va el balon, lados", "confianza": "media"}},
  "ataque": {{"zonas_preferidas": "desde que zonas hay mas actividad ofensiva", "jugadoras_clave": [{{"dorsal": "...", "observacion": "...", "confianza": "media"}}], "confianza": "media"}},
  "defensa_campo": {{"cobertura": "que se infiere de la ocupacion defensiva", "zonas_vulnerables": "zonas con poca presencia", "confianza": "baja"}},
  "jugadoras_a_neutralizar": [{{"dorsal": "...", "razon": "por que es peligrosa segun ambas fuentes", "como": "como anularla"}}],
  "jugadoras_a_atacar": [{{"dorsal": "...", "razon": "eslabon debil a explotar"}}],
  "recomendaciones_tacticas": ["acciones concretas basadas en los datos"],
  "limitaciones": "que NO se puede concluir de estas metricas y advertencias de confianza",
  "cruce_metrico": {{
    "confirmadas": ["afirmacion del scout visual que las metricas CONFIRMAN (cita el dato)"],
    "refutadas": ["afirmacion que las metricas REFUTAN (cita el dato)"],
    "no_evaluables": ["afirmacion que las metricas NO permiten evaluar con los datos"]
  }}
}}"""


def resumir_toques(d, max_rallies=8):
    """Comprime touches/touch_rallies (del JSON ENRIQUECIDO de touch_machine).

    Devuelve None si el JSON no trae datos de toques (JSON base de clara: el
    resumen degrada sin romperse). Claves de jugadora normalizadas a str —
    touch_rallies usa claves str y touches usa ints; mezclarlas partiría los
    conteos en dos cubetas.
    """
    touches = d.get("touches") or []
    t_rallies = d.get("touch_rallies") or []
    if not touches and not t_rallies:
        return None
    registered = "player_registry" in d
    confirmed = {p["player_id"] for p in (d.get("player_registry") or {}).get("players", [])
                 if p["status"] == "confirmed"}
    por_jugadora = {}
    sin_atribuir = 0
    for t in touches:
        tid = t.get("player_id" if registered else "track_id")
        if tid is None or (registered and tid not in confirmed):
            sin_atribuir += 1
        else:
            k = str(tid)
            por_jugadora[k] = por_jugadora.get(k, 0) + 1
    top = dict(sorted(por_jugadora.items(), key=lambda kv: -kv[1])[:12])
    secuencias = [{
        "id": r.get("id"),
        "dur_s": r.get("duration_s"),
        "n": r.get("n_touches"),
        "por_jugadora": {str(k): v
                         for k, v in (r.get("touches_by_player") or {}).items()
                         if not registered or k in confirmed},
    } for r in t_rallies[:max_rallies]]
    return {
        "toques_por_jugadora": top,
        "toques_sin_atribuir": sin_atribuir,
        "secuencias_rally": secuencias,
    }


def resumir_metricas(d, *, max_tracks=14, max_rallies=8, roster=None):
    """Comprime scouting_data(.enriched).json a las señales para el LLM.

    Pasar el JSON entero quema tokens y mete ruido (embeddings, samples crudos).
    Extraemos: contexto, zonas por lado, balon/rallies, resumen por track
    (lado/equipo/zona/dorsal/fiabilidad + tiempo seguido, perfil de zonas,
    posición media y pose), y — si el JSON viene ENRIQUECIDO por touch_machine —
    toques por jugadora y secuencias por rally. Presupuesto objetivo ≤ ~2.5k
    tokens (de ahí los topes). Sobre un JSON base (sin toques/pose) degrada
    omitiendo bloques, sin romperse.

    roster: dict {dorsal:int → nombre} opcional para etiquetar los toques.
    """
    def top_zonas(zv, lado):
        items = [(z, n) for z, n in (zv or {}).items() if z.startswith(lado)]
        items.sort(key=lambda x: -x[1])
        return {z: n for z, n in items[:6]}

    zv = d.get("zone_visits_total", {})
    tracks = []
    for t in d.get("tracks", []):
        ident = t.get("identity") or {}
        row = {
            "id": t.get("id"),
            "lado": t.get("side"),
            "equipo": t.get("team"),
            "zona_dominante": t.get("dominant_zone"),
            "dorsal": ident.get("number"),
            "fiabilidad": t.get("reliability"),
            "distancia_m": t.get("distance_m"),
            "vel_media_mps": t.get("avg_speed_m_per_s"),
        }
        if "player_registry" in d:
            if t.get("player_status") == "confirmed":
                row["player_id"] = t.get("player_id")
            else:
                row["dorsal"] = None
        # Señales extra (solo si existen — JSON viejo las omite):
        if t.get("seconds_tracked") is not None:
            row["seg_seguido"] = t["seconds_tracked"]
        prof = t.get("zone_profile_pct") or {}
        if prof:
            # ya viene ordenado desc por clara.py; top-3 basta para leer rol
            row["zonas_pct"] = dict(list(prof.items())[:3])
        pos = t.get("avg_court_pos_m")
        if pos:
            row["pos_m"] = [round(float(pos[0]), 1), round(float(pos[1]), 1)]
        ps = t.get("pose_stats") or {}
        pose = {alias: ps.get(k) for k, alias in (
            ("torso_lean_deg_avg", "torso"),
            ("torso_lean_deg_max", "torso_max"),
            ("knee_flexion_deg_avg", "rodilla"),
            ("stance_width_px_avg", "stance"),
        ) if ps.get(k) is not None}
        if pose:
            row["pose"] = pose
        tracks.append(row)
    # las mas relevantes primero (mas recorrido), tope para acotar tokens
    tracks.sort(key=lambda x: -(x.get("distancia_m") or 0))

    out = {
        "contexto": {
            "duracion_s": d.get("duration_s"),
            "cancha_m": d.get("court_size_m"),
            "media_cancha": d.get("half_court"),
            "calidad_score": d.get("quality_score"),
            "calidad_detalle": d.get("quality_breakdown"),
            "deteccion_balon_pct": round(d.get("ball_detection_rate", 0) * 100, 1),
        },
        "zonas_lado_A": top_zonas(zv, "A"),
        "zonas_lado_B": top_zonas(zv, "B"),
        "balon": {
            "rallies": d.get("play_summary", {}),
            "puntos_trayectoria": len(d.get("ball_trajectory", [])),
        },
        "roster_detectado": d.get("roster_detected"),
        "tracks": tracks[:max_tracks],
        "n_tracks": len(d.get("tracks", [])),
    }

    toques = resumir_toques(d, max_rallies=max_rallies)
    if toques:
        # Etiquetar ids con dorsal/nombre cuando el track se identificó
        # (--identify). Sin identidad las claves quedan como id de tracking —
        # el prompt ya aclara que NO son dorsales.
        # Keep registered IDs distinct even if opponents share a number.
        etiquetas = {}
        for t in ([] if "player_registry" in d else d.get("tracks", [])):
            num = (t.get("identity") or {}).get("number")
            if num is None:
                continue
            nombre = None
            if roster:
                nombre = roster.get(num) or roster.get(str(num))
            etiquetas[str(t.get("id"))] = (f"#{num} {nombre}" if nombre
                                           else f"#{num}")
        if etiquetas:
            toques["toques_por_jugadora"] = {
                etiquetas.get(k, k): v
                for k, v in toques["toques_por_jugadora"].items()}
            for sec in toques["secuencias_rally"]:
                sec["por_jugadora"] = {
                    etiquetas.get(k, k): v
                    for k, v in sec["por_jugadora"].items()}
        out["toques"] = toques
    return out


def cargar_scouting(path):
    """Carga el scouting JSON, prefiriendo el *_enriched.json HERMANO.

    touch_machine escribe scouting_data_enriched.json junto al scouting_data
    de clara; el enriquecido es un superconjunto (añade touches/touch_rallies),
    así que si existe siempre conviene. Si la ruta dada YA es el enriquecido,
    se usa tal cual (sin doble resolución). Devuelve (data, ruta_usada).
    """
    p = Path(path)
    if not p.stem.endswith("_enriched"):
        enriquecido = p.with_name(p.stem + "_enriched" + p.suffix)
        if enriquecido.exists():
            print(f"[clara_reason] Usando el JSON ENRIQUECIDO hermano: "
                  f"{enriquecido.name} (toques incluidos)")
            p = enriquecido
    return json.loads(p.read_text(encoding="utf-8")), p


def cargar_roster(path):
    """roster.json {"players": {num: nombre}} → {int: nombre}.

    Mismo formato que usan jersey_id/jump_index; tolera también un dict plano
    {num: nombre} sin el sobre "players".
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    players = data.get("players", data) if isinstance(data, dict) else {}
    out = {}
    for num, name in players.items():
        try:
            out[int(num)] = str(name)
        except (ValueError, TypeError):
            continue
    return out


def cargar_vlm_previo(path):
    """Carga el análisis previo de CLARA-VLM (Gemini) para la DESTILACIÓN.

    clara_vlm escribe <video>_scouting.json con el sobre
    {source: "CLARA-VLM", clip_id, metadata, scouting}. Se valida por
    CONTENIDO, no por nombre de archivo, y tolera drift: acepta el sobre
    completo o un scouting pelado; un source distinto solo avisa.
    Devuelve {"clip_id", "scouting", "model"}.
    """
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise SystemExit(f"[clara_reason] ✗ No pude leer --vlm-json {path}: {e}")
    if not isinstance(data, dict):
        raise SystemExit(
            f"[clara_reason] ✗ --vlm-json {path}: no es un objeto JSON.")
    src_field = data.get("source")
    if src_field is not None and src_field != "CLARA-VLM":
        print(f"[clara_reason] ⚠ --vlm-json viene de source={src_field!r} "
              "(esperaba CLARA-VLM) — lo uso igual.", file=sys.stderr)
    scouting = (data.get("scouting")
                if isinstance(data.get("scouting"), dict) else data)
    return {
        "clip_id": data.get("clip_id"),
        "scouting": scouting,
        "model": (data.get("metadata") or {}).get("model"),
    }


def _mismo_clip(a, b):
    """Compara identificadores de clip ignorando la extensión.

    clara_vlm escribe clip_id como el STEM del video ('clip_30s') mientras
    clara.py guarda el NOMBRE con extensión ('clip_30s.mp4') — comparar crudo
    disparaba el warning de clips distintos SIEMPRE con archivos reales.
    """
    if not a or not b:
        return False
    return Path(str(a)).stem == Path(str(b)).stem


def validar_modelo_vision(model, keyframes, model_explicit):
    """Gate del modo híbrido: keyframes exigen un modelo de VISIÓN explícito.

    El default ({DEFAULT_MODEL}) es de TEXTO: mandarle imágenes falla o las
    ignora en silencio según el servidor — peor que abortar claro.
    """
    if not keyframes:
        return
    if not model_explicit:
        raise SystemExit(
            "[clara_reason] ✗ --keyframes requiere un MODELO DE VISIÓN "
            f"explícito (--model ...). El default {DEFAULT_MODEL} es de texto "
            "y no puede mirar imágenes. Ejemplos de visión en Ollama: "
            "qwen2.5-vl, llama3.2-vision (verifica cuáles ofrece tu host).")
    print(f"[clara_reason] ⚠ Modo híbrido: asegúrate de que '{model}' sea un "
          "modelo de VISIÓN — uno de texto fallará o ignorará las imágenes.",
          file=sys.stderr)


def ollama_chat(host, api_key, model, messages, images=None, schema=None,
                is_local=False, temperature=0.3, timeout=300):
    """Llama a {host}/api/chat de Ollama (local o cloud).

    Sin dependencias externas: HTTP plano por urllib. images = lista de rutas a
    imagenes (base64) si el modelo es de vision (modo hibrido).

    schema: JSON-Schema (dict) para structured outputs. SOLO se envía a un host
    LOCAL (`is_local`): Ollama Cloud rechaza `format`=schema. En cloud / sin schema
    se cae a `format="json"` (JSON mode laxo, comportamiento previo).
    """
    if images:
        import base64
        b64 = []
        for p in images:
            with open(p, "rb") as f:
                b64.append(base64.b64encode(f.read()).decode())
        messages = [dict(m) for m in messages]
        messages[-1]["images"] = b64

    fmt = schema if (schema is not None and is_local) else "json"
    body = json.dumps({
        "model": model,
        "messages": messages,
        "stream": False,
        "format": fmt,
        "options": {"temperature": temperature},
    }).encode()

    req = urllib.request.Request(
        host.rstrip("/") + "/api/chat", data=body,
        headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)

    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            payload = json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:300]
        raise SystemExit(f"[clara_reason] Ollama HTTP {e.code}: {detail}")
    except urllib.error.URLError as e:
        raise SystemExit(
            f"[clara_reason] No pude conectar a Ollama en {host} ({e.reason}). "
            "¿Levantaste el server local, o falta OLLAMA_API_KEY para cloud?")
    if "message" not in payload:
        # HTTP 200 con sobre inesperado (p.ej. {"error": ...} de un proxy):
        # antes esto devolvía "" en silencio y moría después con un
        # JSONDecodeError inservible para depurar.
        raise SystemExit(
            "[clara_reason] Respuesta de Ollama sin 'message' — payload: "
            f"{json.dumps(payload, ensure_ascii=False)[:400]}")
    return payload.get("message", {}).get("content", "")


def lmstudio_modelo_cargado(host):
    """Devuelve (id, tipo) del modelo YA CARGADO en LM Studio, o (None, None).

    Consulta /api/v0/models (REST nativo de LM Studio, trae "state" y "type")
    y toma el primer LLM/VLM con state=loaded. /v1/models NO sirve para esto:
    lista todo lo descargado sin distinguir qué está en memoria. El tipo
    ("vlm" = acepta imágenes) alimenta el gate de --keyframes con dato real.
    """
    try:
        with urllib.request.urlopen(
                host.rstrip("/") + "/api/v0/models", timeout=10) as r:
            data = json.loads(r.read())
    except (urllib.error.URLError, json.JSONDecodeError, OSError):
        return None, None
    for m in data.get("data", []):
        # "loading" también vale: LM Studio encola el chat hasta que termine.
        if (m.get("state") in ("loaded", "loading")
                and m.get("type") in ("llm", "vlm")):
            return m.get("id"), m.get("type")
    return None, None


def lmstudio_chat(host, api_key, model, messages, images=None, schema=None,
                  is_local=True, temperature=0.3, timeout=300):
    """Llama a {host}/v1/chat/completions (API OpenAI-style de LM Studio).

    Misma firma que ollama_chat para que chat_json despache indistinto.
    Diferencias de dialecto:
      - imágenes: content multiparte con data-URIs (no campo "images")
      - salida estructurada: response_format {"type":"json_schema", ...}
        (LM Studio local siempre la acepta; is_local se ignora)
      - respuesta: choices[0].message.content
    """
    if images:
        import base64
        partes = [{"type": "text", "text": messages[-1]["content"]}]
        for p in images:
            with open(p, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            partes.append({"type": "image_url",
                           "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        messages = [dict(m) for m in messages]
        messages[-1]["content"] = partes

    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "temperature": temperature,
    }
    if schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "clara_reason", "schema": schema},
        }

    req = urllib.request.Request(
        host.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)

    # LM Studio devuelve 400 "Model reloaded." / 503 transitorios si el chat
    # llega mientras el modelo (re)carga — se reintenta en vez de abortar.
    import time
    for intento in (1, 2, 3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                resp = json.loads(r.read())
            break
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            dl = detail.lower()
            transitorio = e.code == 503 or (
                e.code == 400 and any(s in dl for s in (
                    "reload", "unload", "loading", "no model")))
            if transitorio and intento < 3:
                print(f"[clara_reason] ⚠ LM Studio {e.code} transitorio "
                      f"({detail.strip()}); reintento {intento}/2 en 10s...",
                      file=sys.stderr)
                time.sleep(10)
                continue
            raise SystemExit(f"[clara_reason] LM Studio HTTP {e.code}: {detail}")
        except (urllib.error.URLError, OSError) as e:
            # URLError = no conecta; OSError cubre RemoteDisconnected y demás
            # cortes a media petición (server caído/reiniciado).
            razon = getattr(e, "reason", e)
            raise SystemExit(
                f"[clara_reason] Se perdió la conexión con LM Studio en "
                f"{host} ({razon}). ¿Está corriendo el server (Developer → "
                "Start Server) y con un modelo cargado?")
    choices = resp.get("choices") or []
    if not choices or "message" not in choices[0]:
        raise SystemExit(
            "[clara_reason] Respuesta de LM Studio sin 'choices' — payload: "
            f"{json.dumps(resp, ensure_ascii=False)[:400]}")
    return choices[0]["message"].get("content", "")


ENGINES = {"ollama": ollama_chat, "lmstudio": lmstudio_chat}


def _strip_think(raw):
    """Quita el bloque <think>...</think> que emiten los modelos razonadores
    (Qwen 3.5 con thinking ON). Sin cierre, corta todo hasta el final."""
    if not isinstance(raw, str) or "<think>" not in raw:
        return raw
    ini = raw.find("<think>")
    fin = raw.find("</think>")
    resto = raw[fin + len("</think>"):] if fin != -1 else ""
    return (raw[:ini] + resto).strip()


def _try_parse_json(raw):
    """Parsea JSON tolerando envoltura ```json y <think> de razonadores.
    Devuelve dict o None."""
    raw = _strip_think(raw)
    cands = [raw]
    try:
        cands.append(raw.strip().removeprefix("```json").removeprefix("```")
                     .removesuffix("```").strip())
    except AttributeError:
        return None
    for c in cands:
        try:
            obj = json.loads(c)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    return None


def chat_json(host, api_key, model, messages, images=None, schema=None,
              is_local=False, retries=2, engine="ollama", timeout=300):
    """chat del engine + parse robusto con reintentos. Devuelve (dict, raw).

    1er intento determinista (temperature 0 si hay schema). Si el parse falla,
    REINTENTA re-enviando los mismos mensajes MÁS la respuesta mala + un pedido de
    'devuelve SOLO JSON válido' (los keyframes ya viajaron en el 1er intento).
    Antes un solo parse fallido hacía SystemExit TRAS minutos de cómputo; ahora
    solo aborta tras agotar los reintentos.
    """
    temp = 0.0 if schema is not None else 0.3
    chat = ENGINES[engine]
    msgs = list(messages)
    last_raw = ""
    for intento in range(retries + 1):
        raw = chat(host, api_key, model, msgs, images=images,
                   schema=schema, is_local=is_local, temperature=temp,
                   timeout=timeout)
        last_raw = raw
        obj = _try_parse_json(raw)
        if obj is not None:
            return obj, raw
        if intento < retries:
            # El snippet crudo va al warning: diagnosticar SIN re-correr minutos
            # de inferencia (una respuesta vacía delata p.ej. un razonador que
            # gastó todo en reasoning_content).
            print(f"[clara_reason] ⚠ respuesta no-JSON (intento {intento + 1}/"
                  f"{retries + 1}): {(raw or '<vacía>')[:200]!r}\n"
                  "  reintento pidiendo JSON válido...",
                  file=sys.stderr)
            msgs = list(messages) + [
                {"role": "assistant", "content": (raw or "")[:2000]},
                {"role": "user", "content":
                 "Tu respuesta anterior no fue JSON válido. Devuelve ÚNICAMENTE "
                 "el objeto JSON pedido, sin markdown ni texto adicional."}]
            images = None  # ya se enviaron en el primer intento
    raise SystemExit(
        f"[clara_reason] ✗ El modelo no devolvió JSON válido tras "
        f"{retries + 1} intentos.\nRespuesta cruda (primeros 500 chars):\n"
        f"{last_raw[:500]}")


def _reason_schema():
    """JSON-Schema (laxo) que espeja PROMPT_TMPL para structured outputs de Ollama
    LOCAL — solo el modo MÉTRICAS base (destilación/híbrido usan otra forma). Todo
    opcional → no rechaza un clip incompleto; fija la FORMA y el enum de confianza.
    """
    conf = {"type": "string", "enum": ["alta", "media", "baja"]}
    jug = {"type": "object", "properties": {
        "dorsal": {"type": "string"}, "observacion": {"type": "string"},
        "confianza": conf}}
    return {
        "type": "object",
        "properties": {
            "resumen_general": {"type": "string"},
            "ocupacion_cancha": {"type": "string"},
            "balon": {"type": "object", "properties": {
                "tempo": {"type": "string"}, "tendencias": {"type": "string"},
                "confianza": conf}},
            "ataque": {"type": "object", "properties": {
                "zonas_preferidas": {"type": "string"},
                "jugadoras_clave": {"type": "array", "items": jug},
                "confianza": conf}},
            "defensa_campo": {"type": "object", "properties": {
                "cobertura": {"type": "string"},
                "zonas_vulnerables": {"type": "string"}, "confianza": conf}},
            "jugadoras_a_neutralizar": {"type": "array", "items": {
                "type": "object", "properties": {
                    "dorsal": {"type": "string"}, "razon": {"type": "string"},
                    "como": {"type": "string"}}}},
            "jugadoras_a_atacar": {"type": "array", "items": {
                "type": "object", "properties": {
                    "dorsal": {"type": "string"}, "razon": {"type": "string"}}}},
            "recomendaciones_tacticas": {"type": "array", "items": {"type": "string"}},
            "limitaciones": {"type": "string"},
        },
    }


# ── Confianza determinista, anclada en métricas medidas (no la verbaliza el LLM) ──
_CONF_RANK = {"baja": 0, "media": 1, "alta": 2}
_CONF_BY_RANK = {0: "baja", 1: "media", 2: "alta"}


def _cap_global(data):
    """Techo de confianza global (0=baja,1=media,2=alta) por señales MEDIDAS.
    Umbrales FIJOS y conservadores — NO tunear sobre touch_gt (2 toques GT)."""
    ball_pct = float(data.get("ball_detection_rate", 0) or 0) * 100.0
    q = data.get("quality_score")
    q = float(q) if q is not None else None
    if ball_pct < 40 or (q is not None and q < 40):
        return 0
    if ball_pct < 60 or (q is not None and q < 65):
        return 1
    return 2


def _corroborated_dorsals(data):
    """Dorsales que la VISIÓN sí soporta: identity.number de los tracks +
    roster_detected. En scouting 720p suele quedar VACÍO (OCR 0/44) → entonces
    toda afirmación con dorsal se baja a 'baja' (el resultado honesto)."""
    nums = set()
    for t in data.get("tracks", []):
        n = (t.get("identity") or {}).get("number")
        if n is not None:
            nums.add(str(n))
    rd = data.get("roster_detected")
    if isinstance(rd, dict):
        nums.update(str(k) for k in rd)
        nums.update(str(v) for v in rd.values() if isinstance(v, (int, str)))
    elif isinstance(rd, list):
        nums.update(str(x) for x in rd)
    return nums


def regrabar_confianza(data, scouting):
    """Re-escribe 'confianza' de forma DETERMINISTA. Solo BAJA, nunca SUBE lo que
    dijo el modelo. (a) techo global por ball_detection_rate/quality; (b) cualquier
    objeto con un 'dorsal' NO corroborado por CV se fuerza a 'baja'. Camina el dict
    recursivamente → sirve para el esquema base y el de destilación. Devuelve
    (scouting, dorsales_no_corroborados)."""
    if not isinstance(scouting, dict):
        return scouting, []
    cap = _cap_global(data)
    ok = _corroborated_dorsals(data)
    notas = []

    def _down(conf, ceil):
        cur = _CONF_RANK.get(str(conf).lower())
        return _CONF_BY_RANK[min(cur, ceil)] if cur is not None else "baja"

    def walk(node):
        if isinstance(node, dict):
            dorsal = node.get("dorsal")
            ceil = cap
            if (dorsal not in (None, "", "...", "no observable")
                    and str(dorsal) not in ok):
                ceil = 0
                notas.append(str(dorsal))
            if "confianza" in node:
                node["confianza"] = _down(node["confianza"], ceil)
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(scouting)
    return scouting, sorted(set(notas))


def main():
    ap = argparse.ArgumentParser(
        description="CLARA-REASON: razona sobre las metricas de CLARA-CV con "
                    "un LLM local (LM Studio u Ollama), sin Gemini.")
    ap.add_argument("scouting_json",
                    help="scouting_data.json de CLARA-CV (si existe el "
                         "*_enriched.json hermano de touch_machine, se usa "
                         "ese automáticamente)")
    ap.add_argument("--model", default=None,
                    help=f"modelo Ollama (default {DEFAULT_MODEL}). Cloud: "
                         "glm-4.6:cloud, gpt-oss:120b; local: qwen2.5, llama3.1. "
                         "Con --keyframes DEBE ser un modelo de VISIÓN explícito.")
    ap.add_argument("--local", action="store_true",
                    help="usa el server local de OLLAMA (localhost:11434)")
    ap.add_argument("--lmstudio", action="store_true",
                    help="usa LM STUDIO (localhost:1234, API OpenAI-style). "
                         "Sin --model toma el modelo YA CARGADO en el server.")
    ap.add_argument("--host", default=None,
                    help="override del host (si no: $LMSTUDIO_HOST con "
                         "--lmstudio, $OLLAMA_HOST en el resto)")
    ap.add_argument("--keyframes", type=int, default=0, metavar="N",
                    help="HIBRIDO: adjunta N frames del video (requiere --video "
                         "y un MODELO DE VISION explícito en --model)")
    ap.add_argument("--video", default=None,
                    help="video para extraer keyframes (modo hibrido)")
    ap.add_argument("--vlm-json", default=None, metavar="RUTA",
                    help="DESTILACIÓN: el *_scouting.json que produjo "
                         "clara_vlm.py (Gemini) sobre este MISMO clip. Ollama "
                         "contrasta ese análisis contra las métricas de "
                         "CLARA-CV sin re-gastar cuota de Gemini.")
    ap.add_argument("--roster", default=None, metavar="RUTA",
                    help="roster.json {players:{num:nombre}} para etiquetar "
                         "los toques con dorsal/nombre (requiere que la "
                         "corrida de clara haya usado --identify)")
    ap.add_argument("--timeout", type=int, default=300, metavar="S",
                    help="segundos de espera por respuesta del LLM (default "
                         "300; súbelo para razonadores lentos con thinking ON)")
    ap.add_argument("--out", default=None, help="ruta de salida del JSON")
    args = ap.parse_args()

    model_explicit = args.model is not None

    if args.lmstudio:
        engine = "lmstudio"
        host = (args.host or os.environ.get("LMSTUDIO_HOST")
                or DEFAULT_LMSTUDIO_HOST)
        api_key = None  # LM Studio local no pide clave
        model, tipo = (args.model, None) if model_explicit \
            else lmstudio_modelo_cargado(host)
        if model is None:
            raise SystemExit(
                f"[clara_reason] ✗ LM Studio en {host} no reporta ningún "
                "modelo CARGADO. Carga uno en el server (o pásalo con "
                "--model para que LM Studio lo cargue al vuelo).")
        if not model_explicit:
            print(f"[clara_reason] LM Studio: usando el modelo cargado "
                  f"'{model}' (tipo={tipo})")
            if args.keyframes and tipo != "vlm":
                raise SystemExit(
                    f"[clara_reason] ✗ --keyframes: el modelo cargado "
                    f"'{model}' es de TEXTO según LM Studio (type={tipo}); "
                    "no puede mirar imágenes. Carga un modelo de visión "
                    "(p.ej. gemma-4-12b) o pásalo con --model.")
            # Detectado y validado contra el server: cuenta como explícito
            # para el gate genérico de visión.
            model_explicit = True
    else:
        engine = "ollama"
        model = args.model or DEFAULT_MODEL
        host = (args.host or os.environ.get("OLLAMA_HOST")
                or (DEFAULT_LOCAL_HOST if args.local else DEFAULT_CLOUD_HOST))
        api_key = None if args.local else os.environ.get("OLLAMA_API_KEY")
        if not args.local and not api_key and "localhost" not in host:
            # Antes solo avisaba y seguía hacia un 401 críptico de la API.
            raise SystemExit(
                "[clara_reason] ✗ Host cloud sin OLLAMA_API_KEY. Exporta la "
                "clave (setx OLLAMA_API_KEY ... / export OLLAMA_API_KEY=...), "
                "corre con --local contra tu Ollama, o usa --lmstudio "
                "contra LM Studio.")
    if args.keyframes and not args.video:
        raise SystemExit(
            "[clara_reason] ✗ --keyframes necesita --video (de dónde sacar "
            "los frames).")
    validar_modelo_vision(model, args.keyframes, model_explicit)

    data, src = cargar_scouting(args.scouting_json)
    roster = cargar_roster(args.roster) if args.roster else None
    metrics = resumir_metricas(data, roster=roster)
    metrics_json = json.dumps(metrics, ensure_ascii=False, indent=1)

    vlm = cargar_vlm_previo(args.vlm_json) if args.vlm_json else None
    if vlm is not None:
        clip_cv = data.get("video", src.stem)
        if vlm.get("clip_id") and not _mismo_clip(vlm["clip_id"], clip_cv) \
                and not _mismo_clip(vlm["clip_id"], src.stem):
            print(f"[clara_reason] ⚠ clip_id del análisis previo "
                  f"({vlm['clip_id']!r}) no coincide con el del scouting "
                  f"({clip_cv!r}) — ¿son el mismo clip?", file=sys.stderr)

    images = []
    if args.keyframes and args.video:
        images = extraer_keyframes(args.video, args.keyframes, data)

    if vlm is not None:
        keyframes_nota = (
            f"\n(Se adjuntan {len(images)} keyframes del clip como apoyo "
            "visual.)\n" if images else "\n")
        prompt = PROMPT_DESTILACION_TMPL.format(
            metrics=metrics_json,
            vlm_analysis=json.dumps(vlm["scouting"], ensure_ascii=False,
                                    indent=1),
            keyframes_nota=keyframes_nota)
        modo = "destilacion+hibrido" if images else "destilacion"
    else:
        prompt = PROMPT_TMPL.format(metrics=metrics_json)
        modo = "hibrido" if images else "metricas"

    print(f"[clara_reason] Razonando con {model} en {host} "
          f"(engine={engine}, modo={modo})...")
    # Structured outputs (schema) SOLO para host local en el modo MÉTRICAS base
    # (Ollama Cloud rechaza format=schema; destilación/híbrido usan otra forma).
    is_local = (bool(args.local) or args.lmstudio
                or "localhost" in host or "127.0.0.1" in host)
    schema = _reason_schema() if (is_local and vlm is None and not images) else None
    try:
        scouting, raw = chat_json(
            host, api_key, model,
            [{"role": "system", "content": SYSTEM},
             {"role": "user", "content": prompt}],
            images=images or None, schema=schema, is_local=is_local,
            engine=engine, timeout=args.timeout)
    finally:
        # Los keyframes son temporales (se escriben junto al video); sin esto
        # se acumulaban _kf_*.jpg en cada corrida con --keyframes.
        for p in images:
            try:
                Path(p).unlink()
            except OSError:
                pass

    # Confianza determinista: ancla 'confianza' en métricas MEDIDAS
    # (ball_detection_rate / quality / dorsales corroborados). Solo BAJA.
    scouting, dorsales_no_corrob = regrabar_confianza(data, scouting)

    # Tally del cruce métrico (modo destilación): los CONTEOS los deriva Python
    # con len() — NO se confía en los enteros que escriba el LLM.
    cruce = None
    if vlm is not None and isinstance(scouting, dict):
        cm = scouting.get("cruce_metrico")
        if isinstance(cm, dict):
            def _n(k):
                v = cm.get(k)
                return len(v) if isinstance(v, list) else 0
            cf, rf, ne = _n("confirmadas"), _n("refutadas"), _n("no_evaluables")
            tot = cf + rf + ne
            cruce = {"confirmadas": cf, "refutadas": rf, "no_evaluables": ne,
                     "total": tot,
                     "resumen": (f"{cf} de {tot} afirmaciones del análisis previo "
                                 f"sobreviven el cruce métrico ({rf} refutadas, "
                                 f"{ne} no evaluables)" if tot
                                 else "sin afirmaciones cruzables")}
            print(f"[clara_reason] cruce métrico: {cruce['resumen']}")

    out = {
        # source FIJO en CLARA-REASON en todos los modos: LUCÍA solo conoce
        # CLARA-VLM y CLARA-REASON; la destilación se distingue por metadata.
        "source": "CLARA-REASON",
        "clip_id": data.get("video", src.stem),
        "metadata": {
            "engine": engine,
            "model": model,
            "host": host,
            "modo": modo,
            "generado": datetime.now(timezone.utc).isoformat(),
            "basado_en_calidad": data.get("quality_score"),
            "metricas_de": src.name,
            "confianza_regrabada": True,
            "dorsales_no_corroborados": dorsales_no_corrob,
            "cruce_metrico": cruce,
        },
        "scouting": scouting,
    }
    if vlm is not None:
        out["metadata"]["vlm_source"] = {
            "clip_id": vlm.get("clip_id"),
            "model": vlm.get("model"),
        }
    out_path = Path(args.out) if args.out else src.with_name(src.stem + "_reason.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[clara_reason] ✓ {out_path}")
    print(json.dumps(scouting, ensure_ascii=False, indent=2)[:1200])


def extraer_keyframes(video, n, data):
    """Muestrea N frames del video, preferentemente en momentos de rally."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    rallies = data.get("rallies", [])
    if rallies:
        frames = [int((r["start_frame"] + r["end_frame"]) / 2) for r in rallies][:n]
    else:
        frames = [int(total * (i + 1) / (n + 1)) for i in range(n)]
    out = []
    tmp = Path(video).parent
    for i, f in enumerate(frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if ok:
            p = tmp / f"_kf_{i}.jpg"
            cv2.imwrite(str(p), img)
            out.append(str(p))
    cap.release()
    return out


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    main()
