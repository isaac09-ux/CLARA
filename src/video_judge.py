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
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

VERSION = "0.1"
MODELO_DEFAULT = "gemini-flash-lite-latest"

# Criterio v2 del careo (la exclusión IGUALA al clip; la v1 con ±0.5s fugaba
# toques vecinos al clip y se corrigió — OPTIMIZACIONES 2026-07-14).
RADIO_M = 1.5          # cercanía balón-jugadora (el criterio de la aduana)
VENTANA_F = 90         # ±1.5s a 60fps nominal: sin toque detectado en la ventana
SEP_MIN_F = 240        # sondas separadas >=4s (no re-pagar la misma jugada)
CLIP_S = 3

PROMPT_VERSION = "v2"
PROMPT = (
    "Clip de voleibol de 3 segundos. Hacia la MITAD del clip, ¿alguna "
    "jugadora hace contacto con el balón? Responde SOLO este JSON: "
    '{"contact": bool, "contact_type": "hard|soft|none", '
    '"action": "serve|reception|set|attack|block|dig|none", '
    '"description": "una frase"}')

# Política de la muestra humana: TODOS los hallazgos soft (los candidatos a
# colocada — el hueco que motivó todo; son pocos) + hard muestreados, tope 8
# clips (~2-4 min de trabajo). Solo se valida la parte FIABLE del juez
# (¿hubo contacto?), no la etiqueta de acción (declarada aproximada).
MAX_REVIEW = 8
N_HARD_REVIEW = 3


# ─── Selección de ventanas (Python elige; el juez solo dictamina) ────────
def seleccionar_ventanas(enriched, n_controls, n_probes):
    """[windows] con window_id, tipo, frame y — en sondas — el sustrato medido
    que el scratchpad descartaba: ball_court_x/y y candidates (track_id+dist
    de toda jugadora a <=RADIO_M en ese frame, la más cercana primero)."""
    touches = sorted(enriched.get("touches") or [], key=lambda t: t["frame"])
    t_frames = [t["frame"] for t in touches]

    windows = []
    if n_controls and touches:
        paso = max(1, len(touches) // n_controls)
        for t in touches[::paso][:n_controls]:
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

    n_sondas, ultimo = 0, -10 ** 9
    for b in enriched.get("ball_track") or []:
        if n_sondas >= n_probes:
            break
        f, bx, by = b.get("frame"), b.get("court_x"), b.get("court_y")
        if f is None or bx is None or f - ultimo < SEP_MIN_F:
            continue
        i = bisect.bisect_left(t_frames, f - VENTANA_F)
        if i < len(t_frames) and t_frames[i] <= f + VENTANA_F:
            continue                       # hay toque detectado en la ventana
        cand = []
        for tid, px, py in jugadoras.get(f, []):
            d2 = (bx - px) ** 2 + (by - py) ** 2
            if d2 <= RADIO_M ** 2:
                cand.append({"track_id": tid, "dist_m": round(d2 ** 0.5, 2)})
        if not cand:
            continue
        cand.sort(key=lambda c: c["dist_m"])
        windows.append({"window_id": f"sonda_f{f}", "tipo": "sonda", "frame": f,
                        "ball_court_x": round(float(bx), 2),
                        "ball_court_y": round(float(by), 2),
                        "candidates": cand})
        n_sondas += 1
        ultimo = f
    return windows


# ─── Clips + juez (idénticos al careo, con checkpoint por window_id) ─────
def cortar_clip(video, frame, fps, destino):
    if destino.exists():
        return True
    t0 = max(0.0, frame / fps - CLIP_S / 2)
    r = subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{t0:.2f}", "-t", str(CLIP_S), "-i",
         str(video), "-vf", "scale=640:-2", "-c:v", "libx264", "-crf", "30",
         "-an", str(destino)], capture_output=True)
    return r.returncode == 0 and destino.exists()


def juzgar_clip(ruta, modelo, api_key, reintentos=5):
    url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
           f"{modelo}:generateContent")
    b64 = base64.b64encode(ruta.read_bytes()).decode()
    body = {"contents": [{"parts": [
        {"inline_data": {"mime_type": "video/mp4", "data": b64}},
        {"text": PROMPT}]}],
        "generationConfig": {"temperature": 0.2,
                             "thinkingConfig": {"thinkingBudget": 0}}}
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 method="POST",
                                 headers={"Content-Type": "application/json",
                                          "x-goog-api-key": api_key})
    for i in range(reintentos):
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.loads(r.read())
            texto = d["candidates"][0]["content"]["parts"][0]["text"]
            ms = int((time.time() - t0) * 1000)
            j = texto[texto.find("{"):texto.rfind("}") + 1]
            return {**json.loads(j), "ms": ms}
        except urllib.error.HTTPError as e:
            if e.code == 429 and i < reintentos - 1:
                time.sleep(15 * (i + 1))
                continue
            return {"error": f"HTTP {e.code}"}
        except Exception as ex:
            return {"error": str(ex)[:100]}
    return {"error": "reintentos agotados"}


def _escribir(findings, salida):
    tmp = salida.with_suffix(salida.suffix + ".tmp")
    tmp.write_text(json.dumps(findings, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    os.replace(tmp, salida)


# ─── Auditoría ───────────────────────────────────────────────────────────
def auditar(out_dir, video, modelo, n_controls, n_probes, salida):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit("falta GEMINI_API_KEY")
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
            sys.exit(f"video del run no encontrado ({video}); pásalo con --video")
    video = Path(video)

    windows = seleccionar_ventanas(enriched, n_controls, n_probes)
    if not windows:
        sys.exit("0 ventanas seleccionadas (¿enriched sin touches/ball_track?)")

    findings = {"video_judge_version": VERSION, "model": modelo,
                "prompt_version": PROMPT_VERSION,
                "audited_run_id": run_id,
                "audited_enriched_sha256": hashlib.sha256(raw).hexdigest(),
                "params": {"radio_m": RADIO_M, "ventana_f": VENTANA_F,
                           "sep_min_f": SEP_MIN_F, "max_probes": n_probes,
                           "n_controls": n_controls, "clip_s": CLIP_S},
                "windows": windows}

    # checkpoint: lo pagado queda en disco (lección del A/B de OCR). Se
    # conserva TAMBIÉN la marca review de Isaac — perderla en un resume
    # re-metería a la fusión ventanas que él marcó dudosas.
    if salida.exists():
        previo = json.loads(salida.read_text(encoding="utf-8"))
        if previo.get("audited_run_id") == run_id:
            juzgadas = {w["window_id"]: w for w in previo.get("windows", [])
                        if "juez" in w}
            for w in windows:
                if w["window_id"] in juzgadas:
                    w["juez"] = juzgadas[w["window_id"]]["juez"]
                    if "review" in juzgadas[w["window_id"]]:
                        w["review"] = juzgadas[w["window_id"]]["review"]
            if previo.get("human_verification"):
                findings["human_verification"] = previo["human_verification"]
            print(f"[resume] {sum(1 for w in windows if 'juez' in w)}"
                  f"/{len(windows)} ya juzgadas", flush=True)
        else:
            print(f"[!] findings previo audita otro run_id "
                  f"({previo.get('audited_run_id')}); se re-empieza", flush=True)

    clips = out_dir / "clips_judge"
    clips.mkdir(exist_ok=True)
    n_ctrl = sum(1 for w in windows if w["tipo"] == "control")
    print(f"{len(windows)} ventanas ({n_ctrl} controles + "
          f"{len(windows) - n_ctrl} sondas) -> {modelo} · run {run_id}",
          flush=True)
    n_nuevas = 0
    for i, w in enumerate(windows):
        if "juez" in w:
            continue
        clip = clips / f"{w['window_id']}.mp4"
        if not cortar_clip(video, w["frame"], fps, clip):
            w["juez"] = {"error": "corte falló"}
        else:
            w["juez"] = juzgar_clip(clip, modelo, api_key)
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
def revisar(out_dir, salida, max_review, reviewer):
    if not salida.exists():
        sys.exit(f"no existe {salida} (corre la auditoría primero)")
    findings = json.loads(salida.read_text(encoding="utf-8"))
    hallazgos = [w for w in findings.get("windows", [])
                 if w.get("tipo") == "sonda"
                 and isinstance(w.get("juez"), dict)
                 and "error" not in w["juez"] and w["juez"].get("contact")]
    if not hallazgos:
        sys.exit("0 hallazgos que revisar (ninguna sonda con contacto)")

    # todos los soft + N_HARD_REVIEW hard muestreados uniformemente, tope.
    soft = [w for w in hallazgos if w["juez"].get("contact_type") == "soft"]
    hard = [w for w in hallazgos if w not in soft]
    paso = max(1, len(hard) // N_HARD_REVIEW) if hard else 1
    muestra = (soft + hard[::paso][:N_HARD_REVIEW])[:max_review]

    clips = out_dir / "clips_judge"
    print(f"{len(muestra)} clips a revisar ({len(soft)} soft de {len(hallazgos)}"
          f" hallazgos). Solo se pregunta si HUBO CONTACTO (la parte fiable);"
          f" la etiqueta de acción ya está declarada aproximada.", flush=True)
    n_ok = n_fail = n_dudoso = 0
    revisadas = []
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
        while True:
            r = input("  ¿hubo contacto real? [s/n/d(udoso)] ").strip().lower()
            if r in ("s", "n", "d"):
                break
        w["review"] = r
        revisadas.append(w["window_id"])
        if r == "s":
            n_ok += 1
        elif r == "n":
            n_fail += 1
        else:
            n_dudoso += 1

    # Criterio de paso: n_fail == 0. El juez viene de 7/7 y 14/15 — UN falso
    # positivo confirmado en muestra chica señala que este partido/gimnasio se
    # sale del régimen validado y tumba el LOTE. Un 'dudoso' no tumba: solo
    # excluye ESA ventana de la inserción (la fusión lo respeta).
    findings["human_verification"] = {
        "reviewed_window_ids": revisadas, "n_ok": n_ok, "n_fail": n_fail,
        "n_dudoso": n_dudoso, "sample_pass": n_fail == 0,
        "reviewer": reviewer, "date": date.today().isoformat()}
    _escribir(findings, salida)
    veredicto = "PASA" if n_fail == 0 else "FALLA (0 filas entrarán)"
    print(f"\nmuestra: {n_ok} sí · {n_fail} no · {n_dudoso} dudosos → {veredicto}")
    print(f"✓ {salida}")
    if n_fail == 0:
        print("\nSiguiente paso: python src/touch_machine.py "
              f"{out_dir / 'scouting_data.json'} --video-fusion {salida}")
    else:
        print("\nDocumenta el negativo en docs/OPTIMIZACIONES.md (como el "
              "offset_unreliable del audio).")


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
    p.add_argument("--review", action="store_true",
                   help="verificación humana de muestra (abre clips, s/n/d)")
    p.add_argument("--max-review", type=int, default=MAX_REVIEW)
    p.add_argument("--reviewer", default=os.environ.get("USERNAME", "isaac"))
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    salida = out_dir / "video_judge_findings.json"
    if args.review:
        revisar(out_dir, salida, args.max_review, args.reviewer)
    else:
        auditar(out_dir, args.video, args.model, args.controls, args.probes,
                salida)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
