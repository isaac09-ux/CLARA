"""
clara_reason.py — Capa de RAZONAMIENTO de CLARA, vía Ollama (local o cloud).

POR QUÉ EXISTE
--------------
CLARA-CV mide con precisión (tracks, zonas, trayectoria del balón, rallies,
equipos A/B, dorsales si --identify) y vuelca todo a `scouting_data.json`. Eso
es PERCEPCIÓN: números fríos. Falta el paso de RAZONAMIENTO: convertir esos
números en scouting táctico accionable para el coach.

CLARA-VLM (rama Gemini) hacía ese razonamiento "mirando el video" — caro y
temporal. Este módulo hace el razonamiento sobre lo que CLARA YA midió, con un
LLM de **Ollama**:

  - LOCAL  (gratis): un modelo de texto en tu CPU/iGPU (llama3.1, qwen2.5...).
  - CLOUD  (clave de API): un modelo grande sin cargar tu máquina
           (glm-4.6:cloud, gpt-oss:120b...), misma API.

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
  OLLAMA_HOST     default https://ollama.com (cloud). Local: http://localhost:11434
  OLLAMA_API_KEY  clave de Ollama Cloud (no hace falta en local)

Uso:
  # local (servidor en localhost, sin clave):
  python src/clara_reason.py out/full_run/scouting_data.json --local --model qwen2.5
  # cloud (export OLLAMA_API_KEY=...):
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
- Los ids de jugadora (campo "id" y las claves de toques) son IDs de SEGUIMIENTO
  del tracker, NO numeros de camiseta, salvo que el campo se llame "dorsal" o
  venga etiquetado "#N". No los presentes como dorsales.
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
  la CONFIRMAN, la REFUTAN o NO_PERMITEN_EVALUARLA, citando el dato que usaste.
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
  "limitaciones": "que NO se puede concluir + lista de afirmaciones del analisis previo CONFIRMADAS / REFUTADAS / NO EVALUABLES por las metricas"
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
    por_jugadora = {}
    sin_atribuir = 0
    for t in touches:
        tid = t.get("track_id")
        if tid is None:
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
                         for k, v in (r.get("touches_by_player") or {}).items()},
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
        etiquetas = {}
        for t in d.get("tracks", []):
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


def ollama_chat(host, api_key, model, messages, images=None):
    """Llama a {host}/api/chat de Ollama (local o cloud) con format=json.

    Sin dependencias externas: HTTP plano por urllib. images = lista de rutas a
    imagenes (base64) si el modelo es de vision (modo hibrido).
    """
    if images:
        import base64
        b64 = []
        for p in images:
            with open(p, "rb") as f:
                b64.append(base64.b64encode(f.read()).decode())
        messages = [dict(m) for m in messages]
        messages[-1]["images"] = b64

    body = json.dumps({
        "model": model,
        "messages": messages,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.3},
    }).encode()

    req = urllib.request.Request(
        host.rstrip("/") + "/api/chat", data=body,
        headers={"Content-Type": "application/json"})
    if api_key:
        req.add_header("Authorization", "Bearer " + api_key)

    try:
        with urllib.request.urlopen(req, timeout=300) as r:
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


def main():
    ap = argparse.ArgumentParser(
        description="CLARA-REASON: razona sobre las metricas de CLARA-CV con "
                    "Ollama (local/cloud), sin Gemini.")
    ap.add_argument("scouting_json",
                    help="scouting_data.json de CLARA-CV (si existe el "
                         "*_enriched.json hermano de touch_machine, se usa "
                         "ese automáticamente)")
    ap.add_argument("--model", default=None,
                    help=f"modelo Ollama (default {DEFAULT_MODEL}). Cloud: "
                         "glm-4.6:cloud, gpt-oss:120b; local: qwen2.5, llama3.1. "
                         "Con --keyframes DEBE ser un modelo de VISIÓN explícito.")
    ap.add_argument("--local", action="store_true",
                    help="usa el server local (localhost:11434) sin API key")
    ap.add_argument("--host", default=None,
                    help="override del host de Ollama (si no, $OLLAMA_HOST)")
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
    ap.add_argument("--out", default=None, help="ruta de salida del JSON")
    args = ap.parse_args()

    model_explicit = args.model is not None
    model = args.model or DEFAULT_MODEL

    host = (args.host or os.environ.get("OLLAMA_HOST")
            or (DEFAULT_LOCAL_HOST if args.local else DEFAULT_CLOUD_HOST))
    api_key = None if args.local else os.environ.get("OLLAMA_API_KEY")
    if not args.local and not api_key and "localhost" not in host:
        # Antes solo avisaba y seguía hacia un 401 críptico de la API.
        raise SystemExit(
            "[clara_reason] ✗ Host cloud sin OLLAMA_API_KEY. Exporta la clave "
            "(setx OLLAMA_API_KEY ... / export OLLAMA_API_KEY=...) o corre "
            "con --local contra tu servidor de Ollama.")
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

    print(f"[clara_reason] Razonando con {model} en {host} (modo={modo})...")
    try:
        raw = ollama_chat(host, api_key, model,
                          [{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": prompt}],
                          images=images or None)
    finally:
        # Los keyframes son temporales (se escriben junto al video); sin esto
        # se acumulaban _kf_*.jpg en cada corrida con --keyframes.
        for p in images:
            try:
                Path(p).unlink()
            except OSError:
                pass

    try:
        scouting = json.loads(raw)
    except json.JSONDecodeError:
        # cinturon: el modelo a veces envuelve en ```json
        t = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        try:
            scouting = json.loads(t)
        except json.JSONDecodeError as e:
            # El modelo no devolvió JSON ni con el cinturón: mostrar QUÉ
            # devolvió en vez de morir con un traceback críptico.
            raise SystemExit(
                f"[clara_reason] ✗ El modelo no devolvió JSON válido ({e}).\n"
                f"Respuesta cruda (primeros 500 chars):\n{raw[:500]}")

    out = {
        # source FIJO en CLARA-REASON en todos los modos: LUCÍA solo conoce
        # CLARA-VLM y CLARA-REASON; la destilación se distingue por metadata.
        "source": "CLARA-REASON",
        "clip_id": data.get("video", src.stem),
        "metadata": {
            "engine": "ollama",
            "model": model,
            "host": host,
            "modo": modo,
            "generado": datetime.now(timezone.utc).isoformat(),
            "basado_en_calidad": data.get("quality_score"),
            "metricas_de": src.name,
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
