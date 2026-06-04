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


def resumir_metricas(d):
    """Comprime scouting_data.json a las señales relevantes para el LLM.

    Pasar el JSON entero quema tokens y mete ruido (embeddings, samples crudos).
    Extraemos: contexto, zonas por lado, balon/rallies, y un resumen por track
    (lado, equipo, zona dominante, dorsal si se identifico, fiabilidad).
    """
    def top_zonas(zv, lado):
        items = [(z, n) for z, n in (zv or {}).items() if z.startswith(lado)]
        items.sort(key=lambda x: -x[1])
        return {z: n for z, n in items[:6]}

    zv = d.get("zone_visits_total", {})
    tracks = []
    for t in d.get("tracks", []):
        ident = t.get("identity") or {}
        tracks.append({
            "id": t.get("id"),
            "lado": t.get("side"),
            "equipo": t.get("team"),
            "zona_dominante": t.get("dominant_zone"),
            "dorsal": ident.get("number"),
            "fiabilidad": t.get("reliability"),
            "distancia_m": t.get("distance_m"),
            "vel_media_mps": t.get("avg_speed_m_per_s"),
        })
    # las mas relevantes primero (mas muestras), tope 16 para acotar tokens
    tracks.sort(key=lambda x: -(x.get("distancia_m") or 0))
    return {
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
        "tracks": tracks[:16],
        "n_tracks": len(d.get("tracks", [])),
    }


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
    return payload.get("message", {}).get("content", "")


def main():
    ap = argparse.ArgumentParser(
        description="CLARA-REASON: razona sobre las metricas de CLARA-CV con "
                    "Ollama (local/cloud), sin Gemini.")
    ap.add_argument("scouting_json", help="scouting_data.json de CLARA-CV")
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"modelo Ollama (default {DEFAULT_MODEL}). Cloud: "
                         "glm-4.6:cloud, gpt-oss:120b; local: qwen2.5, llama3.1")
    ap.add_argument("--local", action="store_true",
                    help="usa el server local (localhost:11434) sin API key")
    ap.add_argument("--host", default=None,
                    help="override del host de Ollama (si no, $OLLAMA_HOST)")
    ap.add_argument("--keyframes", type=int, default=0, metavar="N",
                    help="HIBRIDO: adjunta N frames del video (requiere --video "
                         "y un MODELO DE VISION)")
    ap.add_argument("--video", default=None,
                    help="video para extraer keyframes (modo hibrido)")
    ap.add_argument("--out", default=None, help="ruta de salida del JSON")
    args = ap.parse_args()

    host = (args.host or os.environ.get("OLLAMA_HOST")
            or (DEFAULT_LOCAL_HOST if args.local else DEFAULT_CLOUD_HOST))
    api_key = None if args.local else os.environ.get("OLLAMA_API_KEY")
    if not args.local and not api_key and "localhost" not in host:
        print("[clara_reason] ⚠ Sin OLLAMA_API_KEY y host cloud — exporta la "
              "clave (export OLLAMA_API_KEY=...) o usa --local.", file=sys.stderr)

    src = Path(args.scouting_json)
    data = json.loads(src.read_text(encoding="utf-8"))
    metrics = resumir_metricas(data)
    prompt = PROMPT_TMPL.format(metrics=json.dumps(metrics, ensure_ascii=False, indent=1))

    images = []
    if args.keyframes and args.video:
        images = extraer_keyframes(args.video, args.keyframes, data)

    print(f"[clara_reason] Razonando con {args.model} en {host} "
          f"({'hibrido +imgs' if images else 'solo metricas'})...")
    try:
        raw = ollama_chat(host, api_key, args.model,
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
        "source": "CLARA-REASON",
        "clip_id": data.get("video", src.stem),
        "metadata": {
            "engine": "ollama",
            "model": args.model,
            "host": host,
            "modo": "hibrido" if images else "metricas",
            "generado": datetime.now(timezone.utc).isoformat(),
            "basado_en_calidad": data.get("quality_score"),
        },
        "scouting": scouting,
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
