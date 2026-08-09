"""Verdad humana COMPLETA (15 controles + 7 sondas) y re-puntuacion
definitiva del examen v3. Balance final: 11 ventanas JUEGO / 11 CHATARRA."""
import json
import sys
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
BASE = RAIZ / "out/scout_20260712_p1"
sys.stdout.reconfigure(encoding="utf-8")

p = RAIZ / "scratchpad/vara_v3_verdad_humana.json"
d = json.loads(p.read_text(encoding="utf-8"))
d["_sondas_verdad_humana"] = {
    "sonda_f2395": {"clase": "CHATARRA", "veredicto_isaac": "nada"},
    "sonda_f6010": {"clase": "CHATARRA", "veredicto_isaac":
                    "avientan el balon, recibe, agarra y lanza al contrario (balon muerto)"},
    "sonda_f6405": {"clase": "CHATARRA", "veredicto_isaac": "nada"},
    "sonda_f7305": {"clase": "JUEGO", "veredicto_isaac":
                    "acomodo, remate ligero, recepcion, pase y acomodo contrario"},
    "sonda_f8310": {"clase": "JUEGO", "veredicto_isaac":
                    "toque, acomodo y remate"},
    "sonda_f9775": {"clase": "JUEGO", "veredicto_isaac":
                    "saque, recepcion y acomodo"},
    "sonda_f15710": {"clase": "JUEGO", "veredicto_isaac":
                     "pase, pase, acomodo por libero bajo y remate fuera"},
}
d["_hallazgo_sondas"] = ("4/7 sondas contienen TOQUES DE JUEGO reales que "
                         "touch_machine nunca midio (el hueco de recall del "
                         "detector, cuantificado con verdad humana) — el "
                         "'veredicto humano 5/5' del careo original era "
                         "erroneo o de otro alcance. Balance final de la "
                         "bateria: 11 JUEGO / 11 CHATARRA de 22.")
p.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")

VERDAD = {}
for k, v in d["_ronda2_fps_correcto"].items():
    VERDAD[k] = v["clase"] == "JUEGO"
for k, v in d["_sondas_verdad_humana"].items():
    VERDAD[k] = v["clase"] == "JUEGO"
JUEGO = {k for k, x in VERDAD.items() if x}
CHAT = {k for k, x in VERDAD.items() if not x}
print(f"VERDAD FINAL: {len(JUEGO)} JUEGO / {len(CHAT)} CHATARRA\n")

sufijo = sys.argv[1] if len(sys.argv) > 1 else "v3hd"
filas = []
for f in sorted(BASE.glob(f"careo_*_{sufijo}.json")):
    dd = json.loads(f.read_text(encoding="utf-8"))
    resp = {w: r.get("contact") for w, r in dd.get("casos", {}).items()
            if isinstance(r, dict) and isinstance(r.get("contact"), bool)}
    if not resp:
        continue
    jok = sum(1 for w in JUEGO if resp.get(w) is True)
    cok = sum(1 for w in CHAT if resp.get(w) is False)
    nombre = f.stem.replace("careo_frames_", "").replace(f"_{sufijo}", "")
    filas.append((jok + cok, nombre, jok, cok))
filas.sort(reverse=True)
print(f"{'juez':<28}{'JUEGO/11':>9}{'CHAT/11':>9}{'TOTAL/22':>10}")
print("-" * 58)
for tot, nombre, jok, cok in filas:
    print(f"{nombre:<28}{jok:>6}/11 {cok:>6}/11 {tot:>7}/22")
print("-" * 58)
print("apostador-si: 11/22 | apostador-no: 11/22 | azar: 11/22")
print("(la bateria balanceada 11/11 mata TODOS los exploits de prior)")

# ── Emisor de ficha_{modelo}.json (reforma v4.2, 2026-08-09) ──────────
# NO toca la linea /22 de arriba (hay parsers por posicion aguas abajo).
# La ficha es la UNICA fuente de verdad para C0/R5/board(A2): guarda el
# VECTOR por ventana, no solo agregados, y la confusion CRUDA.
import os as _os
import datetime as _dt
import statistics as _st

# Un directorio de fichas POR SUFIJO: el canónico (v3hd) alimenta el
# board; otros sufijos (v3hd2 = re-runs de deriva) no lo pisan.
FICHAS = BASE / ("fichas_v42" if sufijo == "v3hd" else f"fichas_v42_{sufijo}")
FICHAS.mkdir(exist_ok=True)
# Firma del scorer oficial: el generador del board (A2) EXIGE esta firma
# o falla ruidoso — la auditoria de procedencia es defensa permanente.
SCORER_SIG = "verdad_final_y_rescore.py@ronda2+sondas"
# Banda de ruido BINOMIAL (piso; R5 la ensancha cuando existan barajados).
# sigma = sqrt(n*p*(1-p)), p=0.5, n=11 por columna -> ~1.66 en /11.
BANDA_11 = round((11 * 0.5 * 0.5) ** 0.5, 2)   # 1.66
# Prevalencia de JUEGO en la calle (NO 50/50): declarada, no asumida en
# silencio. La bateria es 50/50 por candado; produccion no. Se documenta
# para que la precision no herede optimismo que no existe en cancha.
PREVALENCIA_CALLE = 0.15   # ~ toques reales por ventana candidata (touch_machine P~0.10-0.32)


def _pos_sugerida(jok, cok, ms_p95, costo_reportado):
    """Tier, no puesto (n=22 -> el board ordena tiers). 'Claramente sobre
    azar' en /11 = >= 11 - 2*banda (~7.7)."""
    alto = 11 - 2 * BANDA_11
    j, c = jok >= alto, cok >= alto
    barato = not costo_reportado          # $0/Token Plan no reporta costo
    rapido = ms_p95 is not None and ms_p95 <= 5000
    if j and c:
        return "TIER-1 candidato a juez titular (requiere careo vs titular + R5 + dia de prueba)"
    if c and not j:
        if barato and rapido:
            return "TIER-2 portero barato (CHATARRA alta, $0, rapido)"
        return "TIER-2 segundo lector / veto"
    if j and not c:
        return "TIER-2 descubridor de suaves (recall alto)"
    return "R6-texto primero; si nada: sin nicho medido en esta bateria, revisable cuando crezca"


for f in sorted(BASE.glob(f"careo_*_{sufijo}.json")):
    dd = json.loads(f.read_text(encoding="utf-8"))
    casos = dd.get("casos", {})
    vec, lats, costos = [], [], []
    tp = fp = tn = fn = 0
    for w in sorted(VERDAD):
        r = casos.get(w)
        if not (isinstance(r, dict) and isinstance(r.get("contact"), bool)):
            continue
        verdad_juego = VERDAD[w]
        pred_juego = r["contact"]
        vec.append({
            "ventana": w,
            "clase_verdad": "JUEGO" if verdad_juego else "CHATARRA",
            "clase_predicha": "JUEGO" if pred_juego else "CHATARRA",
            "ms": r.get("ms"),
            "costo": r.get("cost"),
        })
        if r.get("ms") is not None:
            lats.append(r["ms"])
        if r.get("cost") is not None:
            costos.append(r["cost"])
        if verdad_juego and pred_juego:
            tp += 1
        elif verdad_juego and not pred_juego:
            fn += 1
        elif not verdad_juego and not pred_juego:
            tn += 1
        else:
            fp += 1
    if not vec:
        continue
    recall = tp / (tp + fn) if (tp + fn) else None            # no depende de prevalencia
    espec = tn / (tn + fp) if (tn + fp) else None             # no depende de prevalencia
    prec_bateria = tp / (tp + fp) if (tp + fp) else None      # precision en 50/50 (batería)
    # precision proyectada a la calle (prevalencia declarada): TPR*prev vs
    # TPR*prev + FPR*(1-prev). Deja ver el optimismo del 50/50.
    fpr = 1 - espec if espec is not None else None
    prec_calle = None
    if recall is not None and fpr is not None:
        num = recall * PREVALENCIA_CALLE
        den = num + fpr * (1 - PREVALENCIA_CALLE)
        prec_calle = round(num / den, 3) if den else None
    ms_med = round(_st.median(lats)) if lats else None
    ms_p95 = round(sorted(lats)[max(0, int(len(lats) * 0.95) - 1)]) if lats else None
    modelo = f.stem.replace("careo_frames_", "").replace(f"_{sufijo}", "")
    ficha = {
        "modelo": modelo,
        "bateria": "p1_ronda2+sondas (22, 11/11)",
        "scorer": SCORER_SIG,
        "fecha_respuestas": _dt.datetime.fromtimestamp(
            _os.path.getmtime(f)).strftime("%Y-%m-%d"),
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "primarias": {"recall": round(recall, 3) if recall is not None else None,
                      "especificidad": round(espec, 3) if espec is not None else None},
        "jok_juego_11": tp, "cok_chat_11": tn, "total_22": tp + tn,
        "precision_bateria_50_50": round(prec_bateria, 3) if prec_bateria is not None else None,
        "precision_calle": prec_calle,
        "prevalencia_calle_asumida": PREVALENCIA_CALLE,
        "latencia_ms_mediana": ms_med,
        "latencia_ms_p95": ms_p95,
        "costo_total": round(sum(costos), 4) if costos else 0.0,
        "costo_reportado": bool(costos),
        "costo_procedencia": "API reporto cost" if costos else "no reportado ($0/Token Plan asumido)",
        "banda_ruido_11": BANDA_11,
        "posicion_sugerida": _pos_sugerida(tp, tn, ms_p95, bool(costos)),
        "vector": vec,
    }
    (FICHAS / f"ficha_{modelo}.json").write_text(
        json.dumps(ficha, ensure_ascii=False, indent=1), encoding="utf-8")

print(f"\nfichas v4.2 escritas en {FICHAS} "
      f"({len(list(FICHAS.glob('ficha_*.json')))} modelos) · banda/11 ±{BANDA_11}")
