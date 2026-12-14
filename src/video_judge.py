#!/usr/bin/env python3
"""video_judge.py — auditor post-run quirúrgico: Python elige ventanas, el juez
(Gemini flash-lite sobre clips de 3 s) dictamina, el humano verifica muestras.

Productiza scratchpad/careo_juez_video.py (careo 2026-07-14: 93% sensibilidad,
7/7 sondas con contacto real) con lo que el scratchpad tiraba a la basura y la
fusión necesita (docs/touch_video_fusion.md):

  - audited_run_id + audited_enriched_sha256 + model + prompt_version + params
    estampados en el findings (candado run_mismatch de touch_video_fusion).
  - candidatos espaciales por ventana: la sonda se eligió porque el balón
    estaba a <=RADIO_M de una jugadora TRACKEADA — ese track_id/dist es
    evidencia y ahora se propaga (vjudge_nearest_* aguas abajo).
  - window_id robusto '{tipo}_f{frame}' (dedupe/checkpoint; el frame solo
    colisiona entre control y sonda).
  - subcomando --review: verificación humana interactiva de muestra (abre
    clips, pregunta s/n/d, estampa el bloque human_verification). Sin este
    bloque la fusión se NIEGA a actuar (sample_not_verified) — el código
    procesa, Isaac decide.

Dos límites fichados que este módulo NO resuelve (v0.2):
  - el dictamen no localiza el contacto dentro del clip → el frame del
    hallazgo es centro de ventana ±1.5s (frame_precision en la fusión).
  - las sondas exigen coincidencia frame-exacto entre ball_track y
    track_samples (ralo): la auditoría es parcial y sesgada hacia frames con
    muestras — no es un barrido exhaustivo y no debe narrarse como tal.

Uso (post-run, costo centavos, ~3.2 s/clip):
    python src/video_judge.py out/scout_X --probes 15 --controls 15
    python src/video_judge.py out/scout_X --review
"""
import argparse
import base64
import bisect
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

from rally_intervals import (construir_intervalos_auditables,
                             dentro_de_intervalo)

VERSION = "0.2"
# Pineado explícito (lección 2026-07-19: alias = deriva; flash-lite-latest se
# movió 14/15→13/15 entre corridas). El titular ratificado y su config viven
# en la receta: gemini-3.1-flash-lite --thinking high.
# CAMBIO DE TRONO (2026-07-26, reforma judicial): 3.5-flash-lite ganó el
# careo en AMBAS modalidades contra la batería HUMANA de Isaac (22 ventanas
# 11 JUEGO/11 CHATARRA, prompt v3): video+thinking 18/22 vs 10/22 (6 rotas)
# del 3.1; frames flat 18/22 vs 14/22. El 3.1 quedó como máquina-de-sí
# (CHATARRA 1/11) — su corona 22/22 era artefacto de la pregunta literal.
# Regla de la casa cumplida: jamás migrar sin careo ganado.
MODELO_DEFAULT = "gemini-3.5-flash-lite"

# Criterio v2 del careo (la exclusión IGUALA al clip; la v1 con ±0.5s fugaba
# toques vecinos al clip y se corrigió — OPTIMIZACIONES 2026-07-14). Las
# ventanas se derivan del fps REAL del video: en frames fijos el invariante
# 'la exclusión iguala al clip' solo se cumplía a 60fps (revisión 2026-07-15).
RADIO_M = 1.5          # cercanía balón-jugadora (el criterio de la aduana)
SEP_MIN_S = 4.0        # sondas separadas >=4s (no re-pagar la misma jugada)
# CLIP_S 3 -> 5 (2026-08-10, hallazgo de Isaac firmando el pool): con 3 s los
# jueces contestaban "no" con la jugada cortada — uno lo dijo explícito ("el
# remate se realiza en el penúltimo fotograma"). La exclusión es
# ceil(CLIP_S/2 * fps), así que subirla también separa más las sondas: es
# coherente, no un parche. Cuesta ~67% más tokens por ventana y se paga.
CLIP_S = 5             # la exclusión es ceil(CLIP_S/2 * fps): >= al clip siempre

# RESOLUCIÓN REAL (2026-08-09) — antes: `scale=640:-2 -crf 30`, dos pérdidas
# encimadas. Un fuente 1920×1080 llegaba al juez a 640×360 y de ahí el examen
# lo UPSCALEABA a 960 ("v3hd"), o sea píxeles interpolados sobre información
# ya tirada. Medido: detalle-por-píxel 5.73 (upscale) vs 7.97 (960 real) a
# los MISMOS píxeles; y a ojo, el marcador pasa de mancha ilegible a legible
# y el número de playera aparece. Peor: una jugadora mediana de p1 mide
# ~206 px en el fuente → ~69 px reales en el clip de 640, por debajo del
# umbral muerto de 73 px del bracket de León.
# Regla: NUNCA se sube de escala y NUNCA se recorta por debajo del fuente
# sin decirlo. CLIP_ALTO_MAX=0 significa "resolución nativa".
CLIP_ALTO_MAX = 0      # 0 = nativa; >0 = techo de altura (solo baja, nunca sube)
CLIP_CRF = 20          # 30 era compresión agresiva sobre material ya diezmado

# PROMPT v3 (reforma judicial 2026-07-26, batería humana de Isaac): la
# pregunta v2 era LITERAL ("¿hace contacto?") — agarrar el balón, botes
# pre-saque y toques de red contaban como acierto; la vara vieja premiaba
# el sesgo al sí (8/15 controles eran chatarra). v3 pregunta por TOQUE DE
# JUEGO con la chatarra excluida explícita + visibility (la honestidad de
# "no distingo" antes estaba prohibida por el contrato).
# PROMPT v4 (2026-08-11, batería v4.3 firmada por Isaac). Dos defectos del
# v3, medidos, no supuestos:
#   1. Decía "3 segundos" a secas — quedó mentira al subir CLIP_S a 5.
#   2. Anclaba la pregunta a "hacia la MITAD del clip" y con eso CASTIGABA
#      AL JUEZ PRECISO: mimo contestó "no" explicando que "el remate se
#      realiza en el penúltimo fotograma". Vio el toque y OBEDECIÓ; nosotros
#      lo contamos como fallo de recall. Con clips más largos el ancla
#      empeora: más lugar donde el toque puede caer fuera del centro.
# El v4 pregunta por CUALQUIER momento y pide dónde ocurrió, para que la
# decisión de si cuenta sea NUESTRA y no una negación forzada del juez.
# Evidencia del cambio: al re-cortar a 5 s, 22 de 33 ventanas que Isaac
# había marcado "toque fuera de la ventana" resultaron JUEGO real.
PROMPT_VERSION = "v4"
PROMPT = (
    f"Clip de voleibol de {CLIP_S} segundos. Pregunta: ¿en ALGÚN momento "
    "del clip alguna jugadora ejecuta un TOQUE DE JUEGO del rally (saque, "
    "recepción, acomodo/colocada, remate, bloqueo o defensa)? NO cuentan "
    "como toque de juego: agarrar o cargar el balón, botes pre-saque, "
    "balón tocando la red, patear un balón muerto, balón rodando, "
    "festejos, o pasarse el balón entre rallies. Si el rally está vivo "
    "pero NINGÚN contacto es visible en el clip, responde contact=false y "
    "rally_vivo=true. Responde SOLO este JSON: "
    '{"contact": bool, "segundo_del_toque": number, "rally_vivo": bool, '
    '"contact_type": "hard|soft|none", '
    '"action": "serve|reception|set|attack|block|dig|none", '
    '"visibility": "clear|partial|poor", "description": "una frase"}. '
    "segundo_del_toque es el segundo del clip donde ocurre el contacto "
    "(0 si no hay). visibility describe la CALIDAD DE IMAGEN y siempre es "
    "clear, partial o poor — nunca 'none', aunque no haya contacto.")
VISIBILITIES = {"clear", "partial", "poor"}

# Política de la muestra humana: TODOS los hallazgos soft (los candidatos a
# colocada — el hueco que motivó todo; son pocos) + hard muestreados, tope 8
# clips (~2-4 min de trabajo). Solo se valida la parte FIABLE del juez
# (¿hubo contacto?), no la etiqueta de acción (declarada aproximada).
MAX_REVIEW = 8
N_HARD_REVIEW = 3
REVIEW_POLICY_VERSION = "v2"

# ─── Contrato del dictamen (P0.1, plan 2026-07-21) ───────────────────────
# El juez devuelve JSON libre; sin este contrato, {"contact": "false"} (string
# truthy) contaría como contacto. Nada se normaliza en silencio: dictamen
# inválido = juez.error reintentable (el checkpoint no conserva errores).
CONTACT_TYPES = {"hard", "soft", "none"}
ACTIONS = {"serve", "reception", "set", "attack", "block", "dig", "none"}
HTTP_REINTENTABLES = {429, 500, 502, 503, 504}


def validar_dictamen(value):
    """→ (dictamen, None) si cumple el contrato; (None, razón) si no."""
    if not isinstance(value, dict):
        return None, "dictamen_no_es_objeto"
    if type(value.get("contact")) is not bool:
        return None, "contact_no_booleano"
    if value.get("contact_type") not in CONTACT_TYPES:
        return None, "contact_type_invalido"
    if value.get("action") not in ACTIONS:
        return None, "action_invalida"
    if not isinstance(value.get("description"), str):
        return None, "description_invalida"
    # visibility (prompt v3): OPCIONAL para compatibilidad con findings v2
    # replays, pero si viene debe ser del enum — nada se normaliza en
    # silencio (mismo espíritu que el resto del contrato).
    if "visibility" in value and value["visibility"] not in VISIBILITIES:
        return None, "visibility_invalida"
    # Campos del prompt v4: OPCIONALES (los findings v2/v3 no los traen),
    # pero si vienen se validan — nada se normaliza en silencio.
    if "rally_vivo" in value and type(value["rally_vivo"]) is not bool:
        return None, "rally_vivo_no_booleano"
    if "segundo_del_toque" in value:
        s = value["segundo_del_toque"]
        if not isinstance(s, (int, float)) or isinstance(s, bool):
            return None, "segundo_del_toque_no_numerico"
        if not (0 <= s <= CLIP_S):
            return None, "segundo_del_toque_fuera_del_clip"
    if not value["contact"] and (value["contact_type"] != "none"
                                 or value["action"] != "none"):
        return None, "dictamen_inconsistente_sin_contacto"
    return value, None


def _extraer_json_de_respuesta(d):
    """Primer JSON parseable en TODAS las parts textuales (no solo parts[0]:
    con thinking, la primera part puede ser razonamiento sin JSON)."""
    candidatos = d.get("candidates") or [{}]
    partes = ((candidatos[0].get("content") or {}).get("parts")) or []
    for p in partes:
        texto = p.get("text") or ""
        j = texto[texto.find("{"):texto.rfind("}") + 1]
        if not j:
            continue
        try:
            return json.loads(j)
        except json.JSONDecodeError:
            continue
    return None


# ─── Selección de ventanas (Python elige; el juez solo dictamina) ────────
def seleccionar_ventanas(enriched, n_controls, n_probes, fps,
                         probe_scope="legacy", intervalos=None):
    """[windows] con window_id, tipo, frame y — en sondas — el sustrato medido
    que el scratchpad descartaba: ball_court_x/y y candidates (track_id+dist
    de toda jugadora a <=RADIO_M en ese frame, la más cercana primero).

    Los CONTROLES salen solo de toques MEDIDOS por el detector (filtro
    afirmativo de source, convención del repo): un control sobre una fila
    video_recovered sería el juez validándose a sí mismo — circularidad en el
    candado de sensibilidad. La exclusión de sondas sí usa TODOS los toques
    (un contacto ya recuperado no se re-sondea).

    probe_scope (P1, plan 2026-07-21; el hallazgo: 11/11 sondas de seg1 eran
    botes ENTRE rallies):
      - "legacy": selector histórico, byte-idéntico (determinismo con lo ya
        auditado).
      - "shadow": selección IGUAL a legacy (lo pagado no cambia) + anotación
        shadow_in_rally por sonda y contadores en params.probe_diag.
      - "in-rally": solo sondas dentro de `intervalos` (rally_intervals);
        el predicado de rally va ANTES de la separación temporal (P1.4) y
        `ultimo` solo avanza con sondas aceptadas."""
    ventana_f = math.ceil((CLIP_S / 2) * fps)
    sep_min_f = max(1, int(round(SEP_MIN_S * fps)))
    touches = sorted(enriched.get("touches") or [], key=lambda t: t["frame"])
    t_frames = [t["frame"] for t in touches]
    medidos = [t for t in touches if t.get("source") in (None, "visual")]

    windows = []
    if n_controls and medidos:
        paso = max(1, len(medidos) // n_controls)
        for t in medidos[::paso][:n_controls]:
            windows.append({"window_id": f"control_f{t['frame']}",
                            "tipo": "control", "frame": t["frame"],
                            "seq": t.get("seq_in_rally")})

    jugadoras = {}          # frame -> [(track_id, court_x, court_y)]
    for tr in enriched.get("track_samples") or []:
        tid = tr.get("id")
        for s in tr.get("samples") or []:
            if s.get("court_x") is not None:
                jugadoras.setdefault(s["frame"], []).append(
                    (tid, s["court_x"], s["court_y"]))

    ivs = intervalos or []
    diag = {"n_ball_frames_seen": 0, "n_outside_rally": 0,
            "n_rejected_outside_rally": 0, "n_rejected_near_touch": 0,
            "n_rejected_without_candidate": 0, "n_probes_selected": 0,
            "n_shadow_selected_outside": 0}

    n_sondas, ultimo = 0, -10 ** 9
    for b in enriched.get("ball_track") or []:
        if n_sondas >= n_probes:
            break
        f, bx, by = b.get("frame"), b.get("court_x"), b.get("court_y")
        if f is None or bx is None:
            continue
        diag["n_ball_frames_seen"] += 1
        en_rally = dentro_de_intervalo(f, ivs) if ivs else None
        if en_rally is False:
            diag["n_outside_rally"] += 1
        if probe_scope == "in-rally" and not en_rally:
            diag["n_rejected_outside_rally"] += 1
            continue                       # P1.4: antes de la separación
        if f - ultimo < sep_min_f:
            continue
        i = bisect.bisect_left(t_frames, f - ventana_f)
        if i < len(t_frames) and t_frames[i] <= f + ventana_f:
            diag["n_rejected_near_touch"] += 1
            continue                       # hay toque detectado en la ventana
        cand = []
        for tid, px, py in jugadoras.get(f, []):
            d2 = (bx - px) ** 2 + (by - py) ** 2
            if d2 <= RADIO_M ** 2:
                cand.append({"track_id": tid, "dist_m": round(d2 ** 0.5, 2)})
        if not cand:
            diag["n_rejected_without_candidate"] += 1
            continue
        cand.sort(key=lambda c: c["dist_m"])
        w = {"window_id": f"sonda_f{f}", "tipo": "sonda", "frame": f,
             "ball_court_x": round(float(bx), 2),
             "ball_court_y": round(float(by), 2),
             "candidates": cand}
        if probe_scope == "shadow":
            w["shadow_in_rally"] = en_rally
            if en_rally is False:
                diag["n_shadow_selected_outside"] += 1
        windows.append(w)
        n_sondas += 1
        ultimo = f
    diag["n_probes_selected"] = n_sondas
    # los valores EFECTIVOS (derivados del fps) se estampan en el findings:
    # la fusión deriva su anti-doble-conteo de ventana_f, y el humano ve qué
    # se usó de verdad. probe_diag es aditivo (P1.5).
    return windows, {"radio_m": RADIO_M, "ventana_f": ventana_f,
                     "sep_min_f": sep_min_f, "fps": fps, "clip_s": CLIP_S,
                     "probe_scope": probe_scope, "probe_diag": diag}


# ─── Clips + juez (idénticos al careo, con checkpoint por window_id) ─────
def cortar_clip(video, frame, fps, destino, ffmpeg="ffmpeg"):
    """(ok, err) — err trae la cola del stderr cuando el corte falla (antes se
    descartaba y 30 ventanas quedaban en 'corte falló' sin diagnóstico)."""
    if destino.exists():
        return True, None
    t0 = max(0.0, frame / fps - CLIP_S / 2)
    # `-2` mantiene el aspecto y `min(ih,N)` garantiza que NUNCA se upscalee
    # un fuente más chico que el techo (ver CLIP_ALTO_MAX arriba).
    vf = ([] if not CLIP_ALTO_MAX
          else ["-vf", f"scale=-2:'min(ih,{CLIP_ALTO_MAX})'"])
    r = subprocess.run(
        [ffmpeg, "-y", "-ss", f"{t0:.2f}", "-t", str(CLIP_S), "-i",
         str(video), *vf, "-c:v", "libx264", "-crf", str(CLIP_CRF),
         "-an", str(destino)], capture_output=True)
    if r.returncode == 0 and destino.exists():
        return True, None
    return False, (r.stderr or b"").decode(errors="replace")[-200:]


def juzgar_clip(ruta, modelo, api_key, reintentos=5, thinking="off"):
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{modelo}:generateContent")
    b64 = base64.b64encode(ruta.read_bytes()).decode()
    # thinking "high" = thinkingLevel high (config del careo 2026-07-17 que
    # dio 15/15+7/7 con gemini-3.1-flash-lite).
    # DERIVA DEL PROVEEDOR (2026-08-11): `thinkingBudget: 0` empezó a dar
    # HTTP 400 "invalid argument" en gemini-3.5-flash-lite. Aislado a mano:
    # el mismo request con prompt y video idénticos pasa sin ese campo y
    # falla con él. Google migró a `thinkingLevel`; el sustituto medido es
    # "minimal" (2.1 s vs 3.1 s del default y 5.2 s de high, misma tarea).
    # Se descubrió al correr producción de punta a punta por primera vez
    # desde el cambio de ventana — la corrida completa NO era ceremonia.
    # DEFAULT medium (Isaac, 2026-08-11). El 'off' histórico ya no existe en
    # la API; y el careo del 07-19 midió que el pensamiento MAXIMIZA al que
    # percibe bien (3.1-flash-lite 14/15 → 15/15+7/7 con high) aunque no
    # arregle al débil (3.5-flash 8→9). Apagarlo por default era regalar
    # techo en el modelo que hoy da 28/29 de recall.
    t_cfg = {"thinkingLevel": {"off": "minimal"}.get(thinking, thinking)}
    # responseMimeType JSON (P0.1): pide formato a la API pero la validación
    # local manda — la sensibilidad por partido re-mide cualquier deriva.
    body = {"contents": [{"parts": [
        {"inline_data": {"mime_type": "video/mp4", "data": b64}},
        {"text": PROMPT}]}],
        "generationConfig": {"temperature": 0.2,
                             "responseMimeType": "application/json",
                             "thinkingConfig": t_cfg}}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 method="POST",
                                 headers={"Content-Type": "application/json",
                                          "x-goog-api-key": api_key})
    for i in range(reintentos):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
        except urllib.error.HTTPError as e:
            # backoff exponencial con jitter para los transitorios (P0.1);
            # el 503 de 2026-07-20 moría a la primera con el retry 429-only.
            if e.code in HTTP_REINTENTABLES and i < reintentos - 1:
                time.sleep(min(60, 5 * (2 ** i)) + random.uniform(0, 3))
                continue
            return {"error": f"HTTP {e.code}"}
        except Exception as ex:
            return {"error": str(ex)[:100]}
        crudo = _extraer_json_de_respuesta(d)
        if crudo is None:
            return {"error": "sin_json_en_respuesta"}
        dictamen, razon = validar_dictamen(crudo)
        if dictamen is None:
            return {"error": f"dictamen_invalido:{razon}"}
        return {**dictamen, "ms": int((time.time() - t0) * 1000)}
    return {"error": "reintentos agotados"}


def _escribir(findings, salida):
    tmp = salida.with_suffix(salida.suffix + ".tmp")
    tmp.write_text(json.dumps(findings, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, salida)


# ─── Auditoría ───────────────────────────────────────────────────────────
FINGERPRINT_VERSION = "sampled-v2"


def _video_fingerprint(video, bloque=1 << 20):
    """Identidad por CONTENIDO muestreado (P0.4): tamaño + sha256 de bloque
    inicial/central/final. Liga los clips cacheados al video del que salieron.
    v2: mover el archivo NO invalida clips (la ruta es diagnóstico, no
    identidad); reemplazar su contenido SÍ. El prefijo 'sv2-' garantiza que
    findings v1 (8 hex de path+size+mtime) jamás casen con v2."""
    p = Path(video)
    st = p.stat()
    h = hashlib.sha256(f"{st.st_size}|".encode())
    with open(p, "rb") as f:
        h.update(f.read(bloque))
        if st.st_size > 2 * bloque:
            f.seek(st.st_size // 2 - bloque // 2)
            h.update(f.read(bloque))
        if st.st_size > bloque:
            f.seek(max(0, st.st_size - bloque))
            h.update(f.read(bloque))
    return "sv2-" + h.hexdigest()[:12]


def auditar(out_dir, video, modelo, n_controls, n_probes, salida,
            thinking="off", probe_scope="shadow", pad_serve_s=3.0,
            allow_legacy_probes=False):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("falta GEMINI_API_KEY")
    from audio_events import _ffmpeg_bin   # PATH + winget/choco (patrón del repo)
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        sys.exit("ffmpeg no está en PATH ni en winget/choco — instálalo "
                 "(winget install Gyan.FFmpeg) y reinicia la shell")
    enriched_path = out_dir / "scouting_data_enriched.json"
    if not enriched_path.exists():
        sys.exit(f"no existe {enriched_path} (corre touch_machine primero)")
    raw = enriched_path.read_bytes()
    enriched = json.loads(raw)
    run = enriched.get("run") or {}
    run_id = run.get("run_id")
    if not run_id:
        sys.exit("el enriched no trae run.run_id — me niego a auditar un "
                 "régimen sin firma (misma regla dura de touch_machine)")
    fps = enriched.get("fps")
    if not fps:
        sys.exit("el enriched no trae fps")
    if video is None:
        video = run.get("source_video_path")
    if not video or not Path(video).exists():
        sys.exit(f"video no encontrado ({video}); pásalo con --video")
    video = Path(video)
    fingerprint = _video_fingerprint(video)

    # P1: fronteras de rally para el scope de sondas. Sin fuente confiable:
    # jamás fallback silencioso — in-rally degrada a CERO sondas declarado
    # (controles siguen), salvo --allow-legacy-probes deliberado.
    fronteras = construir_intervalos_auditables(enriched,
                                                pad_serve_s=pad_serve_s)
    scope = probe_scope
    unavailable = (probe_scope != "legacy" and fronteras["source"] == "none")
    if unavailable:
        if allow_legacy_probes:
            print("[probe-scope] sin fronteras confiables — LEGACY deliberado "
                  "(--allow-legacy-probes)", flush=True)
            scope = "legacy"
        elif probe_scope == "in-rally":
            print("[probe-scope] probe_scope_unavailable: sin fronteras "
                  "confiables — controles sí, CERO sondas", flush=True)
            n_probes = 0
    print(f"[probe-scope] {scope} · fronteras: {fronteras['source']} "
          f"({len(fronteras['intervalos'])} intervalos)", flush=True)

    windows, params = seleccionar_ventanas(enriched, n_controls, n_probes, fps,
                                           probe_scope=scope,
                                           intervalos=fronteras["intervalos"])
    params["rally_boundary_source"] = fronteras["source"]
    params["rally_boundary_version"] = fronteras["version"]
    params["rally_boundary_diag"] = fronteras["diagnostics"]
    params["probe_scope_unavailable"] = unavailable and not allow_legacy_probes
    if not windows:
        sys.exit("0 ventanas seleccionadas (¿enriched sin touches/ball_track?)")

    # clips segregados por identidad (run + video): el early-return del corte
    # solo puede acertar al clip CORRECTO (reusar un clip de otro video hacía
    # dictaminar sobre el instante equivocado — revisión 2026-07-15).
    clips_dirname = f"clips_judge/{run_id[:8]}_{fingerprint}"
    findings = {"video_judge_version": VERSION, "model": modelo,
                "prompt_version": PROMPT_VERSION,
                "generation": {"thinking": thinking,
                               "response_mime": "application/json"},
                "audited_run_id": run_id,
                "audited_enriched_sha256": hashlib.sha256(raw).hexdigest(),
                "video_path": str(video), "video_fingerprint": fingerprint,
                "video_fingerprint_version": FINGERPRINT_VERSION,
                "clips_dir": clips_dirname,
                "params": dict(params, max_probes=n_probes,
                               n_controls=n_controls),
                "windows": windows}

    # checkpoint: lo pagado queda en disco (lección del A/B de OCR). Se
    # conserva TAMBIÉN la marca review de Isaac — perderla en un resume
    # re-metería a la fusión ventanas que él marcó dudosas. Los dictámenes
    # con error NO se conservan: no son trabajo pagado, y checkpointearlos
    # como definitivos dejaba la auditoría en sensitivity_low para siempre
    # (revisión adversarial 2026-07-15). El fingerprint del video también se
    # compara: dictámenes emitidos sobre clips de otro video no se heredan.
    if salida.exists():
        previo = json.loads(salida.read_text(encoding="utf-8"))
        if previo.get("audited_run_id") == run_id \
                and previo.get("video_fingerprint") in (None, fingerprint):
            juzgadas = {w["window_id"]: w for w in previo.get("windows", [])
                        if isinstance(w.get("juez"), dict)
                        and "error" not in w["juez"]}
            errores = sum(1 for w in previo.get("windows", [])
                          if isinstance(w.get("juez"), dict)
                          and "error" in w["juez"])
            for w in windows:
                if w["window_id"] in juzgadas:
                    w["juez"] = juzgadas[w["window_id"]]["juez"]
                    if "review" in juzgadas[w["window_id"]]:
                        w["review"] = juzgadas[w["window_id"]]["review"]
            print(f"[resume] {sum(1 for w in windows if 'juez' in w)}"
                  f"/{len(windows)} ya juzgadas"
                  + (f" · {errores} con error se re-intentan" if errores
                     else ""), flush=True)
            if previo.get("human_verification"):
                findings["human_verification"] = previo["human_verification"]
        else:
            print(f"[!] findings previo audita otro run/video "
                  f"({previo.get('audited_run_id')}"
                  f"/{previo.get('video_fingerprint')}); se re-empieza",
                  flush=True)

    clips = out_dir / clips_dirname
    clips.mkdir(parents=True, exist_ok=True)
    n_ctrl = sum(1 for w in windows if w["tipo"] == "control")
    print(f"{len(windows)} ventanas ({n_ctrl} controles + "
          f"{len(windows) - n_ctrl} sondas) -> {modelo} · run {run_id}",
          flush=True)
    n_nuevas = 0
    for i, w in enumerate(windows):
        if "juez" in w:
            continue
        clip = clips / f"{w['window_id']}.mp4"
        ok, err = cortar_clip(video, w["frame"], fps, clip, ffmpeg=ffmpeg)
        if not ok:
            w["juez"] = {"error": f"corte falló: {err}"}
        else:
            w["juez"] = juzgar_clip(clip, modelo, api_key,
                                    thinking=thinking)
        n_nuevas += 1
        # El LOTE cambió: una verificación humana previa ya no lo cubre — el
        # gate de la fusión valida el lote entero, no ventanas sueltas.
        if n_nuevas == 1 and findings.pop("human_verification", None):
            print("[!] había human_verification previa y el lote creció: se "
                  "invalida — re-corre --review", flush=True)
        _escribir(findings, salida)
        j = w["juez"]
        print(f"  [{i + 1}/{len(windows)}] {w['window_id']}: "
              f"contact={j.get('contact')} {j.get('contact_type')} "
              f"{j.get('action')} {j.get('error', '')}", flush=True)

    ctrl = [w for w in windows if w["tipo"] == "control"
            and "error" not in w["juez"]]
    snd = [w for w in windows if w["tipo"] == "sonda"
           and "error" not in w["juez"]]
    conf = sum(1 for w in ctrl if w["juez"].get("contact"))
    hall = [w for w in snd if w["juez"].get("contact")]
    suaves = [w for w in hall if w["juez"].get("contact_type") == "soft"]
    print(f"\nCONTROLES confirmados: {conf}/{len(ctrl)} (sensibilidad)")
    print(f"SONDAS con contacto: {len(hall)}/{len(snd)} — suaves: {len(suaves)}")
    print(f"✓ {salida}")
    print(f"\nSiguiente paso (Isaac): python src/video_judge.py {out_dir} --review")


# ─── Verificación humana de muestra ──────────────────────────────────────
def seleccionar_muestra_review(hallazgos, max_review=MAX_REVIEW,
                               n_hard_review=N_HARD_REVIEW):
    """IDs OBLIGATORIOS de review (P0.2): todos los soft + n_hard_review hard
    muestreados uniformemente, tope max_review. Determinista sobre el LOTE,
    no sobre el estado de review — la muestra requerida no se encoge porque
    alguien haya contestado a medias."""
    soft = [w for w in hallazgos if w["juez"].get("contact_type") == "soft"]
    hard = [w for w in hallazgos if w not in soft]
    paso = max(1, len(hard) // n_hard_review) if hard else 1
    muestra = (soft + hard[::paso][:n_hard_review])[:max_review]
    return [w["window_id"] for w in muestra]


def revisar(out_dir, salida, max_review, reviewer, marcas=None):
    """Verificación humana de muestra. Interactiva por default; con `marcas`
    ({window_id: 's'|'n'|'d'}) aplica veredictos en batch — para cuando Isaac
    vio los clips por otro canal (chat, teléfono) y dicta: la marca sigue
    entrando POR LA HERRAMIENTA con reviewer/fecha, nunca editando el JSON.
    P0.2: el veredicto SOLO se estampa con la muestra obligatoria completa
    (review_policy v2 persistida); el avance parcial es checkpoint declarado,
    nunca un lote aprobado."""
    if not salida.exists():
        sys.exit(f"no existe {salida} (corre la auditoría primero)")
    findings = json.loads(salida.read_text(encoding="utf-8"))
    hallazgos = [w for w in findings.get("windows", [])
                 if w.get("tipo") == "sonda"
                 and isinstance(w.get("juez"), dict)
                 and "error" not in w["juez"] and w["juez"].get("contact")]
    if not hallazgos:
        sys.exit("0 hallazgos que revisar (ninguna sonda con contacto)")

    requeridas = seleccionar_muestra_review(hallazgos, max_review)
    findings["review_policy"] = {
        "version": REVIEW_POLICY_VERSION, "max_review": max_review,
        "n_hard_review": N_HARD_REVIEW,
        "required_window_ids": requeridas}
    _escribir(findings, salida)

    if marcas:
        por_id = {w["window_id"]: w for w in hallazgos}
        desconocidas = sorted(set(marcas) - set(por_id))
        if desconocidas:
            sys.exit(f"ventanas desconocidas o sin hallazgo: {desconocidas}")
        malas = {k: v for k, v in marcas.items() if v not in ("s", "n", "d")}
        if malas:
            sys.exit(f"veredictos inválidos (usa s/n/d): {malas}")
        for wid, v in marcas.items():
            por_id[wid]["review"] = v
        _escribir(findings, salida)
        _cerrar_o_reportar(findings, hallazgos, requeridas, salida,
                           reviewer, out_dir)
        return

    # Interactivo: se preguntan las OBLIGATORIAS sin marca. Las ventanas que
    # YA traen marca (sesión interrumpida, re-review tras crecer el lote) no
    # se re-preguntan: su marca cuenta en el veredicto — un 'n' previo sigue
    # tumbando el lote aunque quede fuera de la muestra nueva (revisión
    # adversarial 2026-07-15).
    con_marca = {w["window_id"] for w in hallazgos if "review" in w}
    muestra = [w for w in hallazgos
               if w["window_id"] in requeridas
               and w["window_id"] not in con_marca]
    n_soft = sum(1 for w in hallazgos
                 if w["juez"].get("contact_type") == "soft")
    if con_marca:
        print(f"{len(con_marca)} marcas previas se conservan y cuentan en el "
              "veredicto", flush=True)

    clips = out_dir / findings.get("clips_dir", "clips_judge")
    print(f"{len(muestra)} clips a revisar ({n_soft} soft de {len(hallazgos)}"
          f" hallazgos). Solo se pregunta si HUBO CONTACTO (la parte fiable);"
          f" la etiqueta de acción ya está declarada aproximada.", flush=True)
    for i, w in enumerate(muestra):
        clip = clips / f"{w['window_id']}.mp4"
        print(f"\n[{i + 1}/{len(muestra)}] {w['window_id']} — el juez dice: "
              f"{w['juez'].get('contact_type')} {w['juez'].get('action')} · "
              f"\"{w['juez'].get('description', '')[:90]}\"")
        if clip.exists():
            try:
                os.startfile(clip)          # Windows: reproductor por defecto
            except Exception:
                print(f"  (abre a mano: {clip})")
        else:
            print(f"  (clip no encontrado: {clip})")
        try:
            while True:
                r = input("  ¿hubo contacto real? [s/n/d(udoso)] ").strip().lower()
                if r in ("s", "n", "d"):
                    break
        except (KeyboardInterrupt, EOFError):
            # lo respondido ya quedó en disco (checkpoint por respuesta);
            # el bloque human_verification se estampa solo al COMPLETAR.
            print("\n[!] review interrumpido — lo respondido quedó guardado; "
                  "re-corre --review para continuar donde ibas")
            sys.exit(1)
        w["review"] = r
        _escribir(findings, salida)         # checkpoint: una respuesta pagada
                                            # (en atención) no se re-pide

    _cerrar_o_reportar(findings, hallazgos, requeridas, salida, reviewer,
                       out_dir)


def _cerrar_o_reportar(findings, hallazgos, requeridas, salida, reviewer,
                       out_dir):
    """P0.2: estampa el veredicto SOLO si la muestra obligatoria está
    completa; si no, declara el avance y el lote queda NO verificable (una
    sola marca 's' ya no puede producir sample_pass)."""
    con_review = {w["window_id"] for w in hallazgos if "review" in w}
    faltan = [wid for wid in requeridas if wid not in con_review]
    if faltan:
        if findings.pop("human_verification", None):
            print("[!] había un veredicto previo y la muestra requerida ya "
                  "no está cubierta: se invalida", flush=True)
        _escribir(findings, salida)
        print(f"\n{len(requeridas) - len(faltan)}/{len(requeridas)} ventanas "
              f"obligatorias marcadas · checkpoint guardado · lote todavía "
              f"NO verificable")
        print("faltan: " + ", ".join(faltan))
        return
    _veredicto_lote(findings, hallazgos, salida, reviewer, out_dir)


def _veredicto_lote(findings, hallazgos, salida, reviewer, out_dir):
    """Estampa human_verification con TODAS las marcas (muestra nueva +
    previas conservadas). Criterio de paso: n_fail == 0 — el juez viene de
    7/7 y 14/15; UN falso positivo confirmado señala que este partido/
    gimnasio se sale del régimen validado y tumba el LOTE. Un 'dudoso' no
    tumba: solo excluye ESA ventana de la inserción (la fusión lo respeta).
    Solo se llama con la muestra obligatoria completa (_cerrar_o_reportar)."""
    marcas = [(w["window_id"], w["review"]) for w in hallazgos
              if "review" in w]
    n_ok = sum(1 for _, r in marcas if r == "s")
    n_fail = sum(1 for _, r in marcas if r == "n")
    n_dudoso = sum(1 for _, r in marcas if r == "d")
    findings["human_verification"] = {
        "review_policy_version": REVIEW_POLICY_VERSION,
        "reviewed_window_ids": [wid for wid, _ in marcas],
        "n_ok": n_ok, "n_fail": n_fail,
        "n_dudoso": n_dudoso, "sample_complete": True,
        "sample_pass": n_fail == 0,
        "reviewer": reviewer, "date": date.today().isoformat()}
    _escribir(findings, salida)
    veredicto = "PASA" if n_fail == 0 else "FALLA (0 filas entrarán)"
    print(f"\nveredicto del lote: {n_ok} sí · {n_fail} no · {n_dudoso} "
          f"dudosos → {veredicto}")
    print(f"✓ {salida}")
    if n_fail == 0:
        print("\nSiguiente paso: python src/touch_machine.py "
              f"{out_dir / 'scouting_data.json'} --video-fusion {salida}")
    else:
        print("\nDocumenta el negativo en docs/OPTIMIZACIONES.md (como el "
              "offset_unreliable del audio).")


def _parsear_marcas(texto):
    """Parser estricto de --marcar (P0.2): 'id=v,id=v'. Rechaza pares sin
    '=', IDs duplicados y valores fuera de {s,n,d} — el dict() anterior
    deduplicaba en silencio y un typo se tragaba una marca."""
    marcas = {}
    for par in texto.replace(" ", "").split(","):
        if not par:
            continue
        if "=" not in par:
            sys.exit(f"--marcar: par sin '=': {par!r} (formato id=s,id=n)")
        wid, _, v = par.partition("=")
        if not wid:
            sys.exit(f"--marcar: par sin id: {par!r}")
        if v not in ("s", "n", "d"):
            sys.exit(f"--marcar: veredicto inválido {v!r} en {par!r} "
                     "(usa s/n/d)")
        if wid in marcas:
            sys.exit(f"--marcar: id duplicado {wid!r}")
        marcas[wid] = v
    if not marcas:
        sys.exit("--marcar vacío")
    return marcas


def main():
    p = argparse.ArgumentParser(description=f"video_judge v{VERSION}")
    p.add_argument("out_dir", help="carpeta del run (p.ej. out/scout_20260712_p1)")
    p.add_argument("--probes", type=int, default=15,
                   help="máx. sondas por partido (costo API acotado)")
    p.add_argument("--controls", type=int, default=15,
                   help="controles para la sensibilidad por partido (el gate "
                        "de la fusión exige >=10)")
    p.add_argument("--video", default=None,
                   help="video a recortar (default: run.source_video_path)")
    p.add_argument("--model", default=MODELO_DEFAULT)
    p.add_argument("--thinking",
                   choices=["off", "minimal", "medium", "high"],
                   default="medium",
                   help="thinkingLevel del juez. Default 'medium' (2026-08-11). "
                        "'high' es la config del careo 15/15+7/7; 'off' es "
                        "alias histórico de 'minimal' — el thinkingBudget 0 "
                        "de antes ya da HTTP 400 en 3.5-flash-lite")
    p.add_argument("--probe-scope", choices=["legacy", "shadow", "in-rally"],
                   default="shadow",
                   help="P1: 'shadow' (default) selecciona como siempre pero "
                        "anota qué sondas caen fuera de rally; 'in-rally' "
                        "solo sondea durante juego; 'legacy' = histórico.")
    p.add_argument("--pad-serve-s", type=float, default=3.0,
                   help="pad pre-saque (s) al usar touch_rallies como "
                        "frontera (el saque no detectado vive 1-3s antes).")
    p.add_argument("--allow-legacy-probes", action="store_true",
                   help="con in-rally sin fronteras confiables: corre legacy "
                        "DELIBERADO en vez de 0 sondas.")
    p.add_argument("--review", action="store_true",
                   help="verificación humana de muestra (abre clips, s/n/d)")
    p.add_argument("--marcar", default=None, metavar="ID=V,ID=V",
                   help="con --review: veredictos en batch cuando los clips "
                        "se vieron por otro canal, p.ej. "
                        "'sonda_f9775=s,sonda_f2395=d'")
    p.add_argument("--max-review", type=int, default=MAX_REVIEW)
    p.add_argument(
        "--reviewer",
        default=os.environ.get("USER") or os.environ.get("USERNAME") or "isaac",
    )
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    salida = out_dir / "video_judge_findings.json"
    if args.review:
        marcas = _parsear_marcas(args.marcar) if args.marcar else None
        revisar(out_dir, salida, args.max_review, args.reviewer,
                marcas=marcas)
    else:
        auditar(out_dir, args.video, args.model, args.controls, args.probes,
                salida, thinking=args.thinking, probe_scope=args.probe_scope,
                pad_serve_s=args.pad_serve_s,
                allow_legacy_probes=args.allow_legacy_probes)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
