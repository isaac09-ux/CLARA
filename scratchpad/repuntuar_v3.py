"""Re-puntuacion del EXAMEN V3 contra la verdad humana: JUEGO(7)->true,
CHATARRA(8)->false, sondas(7)->false. Lee careo_*_v3hd.json (y v3think)."""
import json
import sys
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
BASE = RAIZ / "out/scout_20260712_p1"
sys.stdout.reconfigure(encoding="utf-8")

# ── CUARENTENA (reforma v4.2, 2026-08-09) ─────────────────────────────
# SCORER OBSOLETO: hardcodea las 7 sondas como CHATARRA (denominador
# zombie /15) — contradice el balance congelado 11/11 y produjo la fila
# fantasma de deepseek en la tabla. Usa verdad_final_y_rescore.py, que
# lee _ronda2_fps_correcto + _sondas_verdad_humana (verdad humana real).
sys.stderr.write(
    "\n[X] SCORER OBSOLETO (repuntuar_v3.py): sondas hardcodeadas CHATARRA "
    "(/15). Usa scratchpad/verdad_final_y_rescore.py.\n")
sys.exit(1)

verdad = json.loads((RAIZ / "scratchpad/vara_v3_verdad_humana.json")
                    .read_text(encoding="utf-8"))["_ronda2_fps_correcto"]
JUEGO = {k for k, v in verdad.items() if v["clase"] == "JUEGO"}
CHATARRA = {k for k, v in verdad.items() if v["clase"] == "CHATARRA"}
SONDAS = {"sonda_f2395", "sonda_f6010", "sonda_f6405", "sonda_f7305",
          "sonda_f8310", "sonda_f9775", "sonda_f15710"}

sufijo = sys.argv[1] if len(sys.argv) > 1 else "v3hd"
print(f"{'juez (' + sufijo + ')':<34}{'JUEGO':>7}{'CHAT':>7}{'SOND':>7}"
      f"{'TOTAL/22':>10}")
print("-" * 65)
for f in sorted(BASE.glob(f"careo_*_{sufijo}.json")):
    d = json.loads(f.read_text(encoding="utf-8"))
    resp = {w: r.get("contact") for w, r in d.get("casos", {}).items()
            if isinstance(r, dict) and isinstance(r.get("contact"), bool)}
    if not resp:
        continue
    jok = sum(1 for w in JUEGO if resp.get(w) is True)
    cok = sum(1 for w in CHATARRA if resp.get(w) is False)
    sok = sum(1 for w in SONDAS if resp.get(w) is False)
    nombre = f.stem.replace("careo_frames_", "").replace("careo_", "")
    nombre = nombre.replace(f"_{sufijo}", "")
    print(f"{nombre:<34}{jok:>4}/7 {cok:>4}/8 {sok:>4}/7"
          f"{jok + cok + sok:>7}/22")
print("-" * 65)
print("apostador-si: 7/22 | apostador-no: 15/22 | azar: ~11/22")
