"""RE-PUNTUACION del panel de jueces contra la VERDAD HUMANA de Isaac
(vara v3): controles JUEGO -> contact=true; CHATARRA -> contact=false.
Sondas se mantienen (verdad humana previa 5/5: sin contacto de juego).
Lee todos los careo_frames_*.json + el dictamen del titular en video
(video_judge_findings.json)."""
import json
import sys
from collections import OrderedDict
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
BASE = RAIZ / "out/scout_20260712_p1"
sys.stdout.reconfigure(encoding="utf-8")

# ── CUARENTENA (reforma v4.2, 2026-08-09) ─────────────────────────────
# SCORER OBSOLETO: solo lee _ronda2_fps_correcto (15 controles, /15) e
# ignora _sondas_verdad_humana — predatalos la re-auditoria de sondas.
# Usa verdad_final_y_rescore.py (bateria completa 22, balance 11/11).
sys.stderr.write(
    "\n[X] SCORER OBSOLETO (repuntuar_panel.py): solo controles (/15), "
    "ignora sondas. Usa scratchpad/verdad_final_y_rescore.py.\n")
sys.exit(1)

verdad = json.loads((RAIZ / "scratchpad/vara_v3_verdad_humana.json")
                    .read_text(encoding="utf-8"))["_ronda2_fps_correcto"]
JUEGO = {k for k, v in verdad.items() if v["clase"] == "JUEGO"}
CHATARRA = {k for k, v in verdad.items() if v["clase"] == "CHATARRA"}

FUENTES = OrderedDict([
    ("titular-3.1 VIDEO", ("findings", BASE / "video_judge_findings.json")),
    ("titular-3.1 frames640", ("careo", BASE / "careo_frames_gemini-31-flash-lite.json")),
    ("titular-3.1 framesHD", ("careo", BASE / "careo_frames_gemini-31-flash-lite_hd.json")),
    ("gemini-3.5-lite framesHD", ("careo", BASE / "careo_frames_gemini-35-flash-lite_hd.json")),
    ("gemini-3.6-flash framesHD", ("careo", BASE / "careo_frames_gemini-36-flash_hd.json")),
    ("grok-4.5 frames640", ("careo", BASE / "careo_grok_frames.json")),
    ("qwen3.8 frames640", ("careo", BASE / "careo_frames_qwen38-max-preview.json")),
    ("qwen3.8 framesHD", ("careo", BASE / "careo_frames_qwen38-max-preview_hd.json")),
    ("kimi-k3 frames640", ("careo", BASE / "careo_frames_kimi-k3.json")),
])


def respuestas_de(tipo, ruta):
    if not ruta.exists():
        return None
    d = json.loads(ruta.read_text(encoding="utf-8"))
    out = {}
    if tipo == "careo":
        for wid, r in d.get("casos", {}).items():
            if isinstance(r, dict) and isinstance(r.get("contact"), bool):
                out[wid] = r["contact"]
    else:
        for v in d.get("ventanas", []):
            wid = v.get("id") or v.get("wid")
            dic = v.get("dictamen") or {}
            if wid and isinstance(dic.get("contact"), bool):
                out[wid] = dic["contact"]
    return out


print(f"verdad humana: {len(JUEGO)} JUEGO, {len(CHATARRA)} CHATARRA\n")
print(f"{'juez':<28}{'JUEGO ok':>9}{'CHAT ok':>9}{'total/15':>9}"
      f"{'vs vara vieja':>14}")
print("-" * 69)
filas = []
for nombre, (tipo, ruta) in FUENTES.items():
    resp = respuestas_de(tipo, ruta)
    if resp is None:
        print(f"{nombre:<28} (sin archivo)")
        continue
    jok = sum(1 for w in JUEGO if resp.get(w) is True)
    cok = sum(1 for w in CHATARRA if resp.get(w) is False)
    n_resp = sum(1 for w in list(JUEGO) + list(CHATARRA) if w in resp)
    vieja = sum(1 for w in list(JUEGO) + list(CHATARRA)
                if resp.get(w) is True)      # la vara vieja premiaba TRUE en todo control
    filas.append((nombre, jok, cok, jok + cok, n_resp, vieja))
    print(f"{nombre:<28}{jok:>6}/7  {cok:>6}/8  {jok + cok:>6}/15"
          f"{vieja:>11}/15")
print("-" * 69)
print("(apostador 'siempre si': 7/15 con la vara nueva — antes 15/15)")
(RAIZ / "scratchpad/repuntuacion_panel.json").write_text(json.dumps(
    [{"juez": f[0], "juego_ok": f[1], "chatarra_ok": f[2],
      "total_15": f[3], "respondidas": f[4], "vara_vieja": f[5]}
     for f in filas], ensure_ascii=False, indent=1), encoding="utf-8")
