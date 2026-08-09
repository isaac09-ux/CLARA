# -*- coding: utf-8 -*-
"""ensamble_series.py — comité proponer→vetar sobre la batería de 22
(reforma v4.2). Lee los VECTORES de las fichas (fuente única de verdad),
NO re-consulta modelos.

C0 (CRIBA, $0): para cada par (descubridor, veto) computa la serie AND y
reporta lo que decide el diseño — sobre todo **plays reales asesinados por
el veto** (asimetría del reel: un play perdido es irreparable; la chatarra
solo cuesta revisión). Elegir el mejor par entre ~50 combos sobre n=22
SOBREAJUSTA (F1 del ganador inflado) → esto es criba, no veredicto; la
validación real es en las ventanas nuevas de D. Se reporta cuántos pares
empatan dentro de la banda.

Serie: play_final(w) = descubridor.play(w) AND veto.play(w). El veto solo
QUITA (nunca agrega un play que el descubridor no vio).

Uso: ensamble_series.py [--desc M] [--veto M]   (default: barrido de pares)
"""
import json
import sys
from itertools import permutations
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
FICHAS = RAIZ / "out/scout_20260712_p1/fichas_v42"
sys.stdout.reconfigure(encoding="utf-8")
BANDA_22 = round((22 * 0.5 * 0.5) ** 0.5, 2)   # ±2.35 en /22
TITULAR = "gemini-35-flash-lite"

_a = sys.argv[1:]
DESC = _a[_a.index("--desc") + 1] if "--desc" in _a else None
VETO = _a[_a.index("--veto") + 1] if "--veto" in _a else None


def cargar():
    """model -> {window: (pred_juego, verdad_juego)} desde los vectores."""
    M = {}
    for f in sorted(FICHAS.glob("ficha_*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if not d.get("vector"):
            continue
        M[d["modelo"]] = {
            v["ventana"]: (v["clase_predicha"] == "JUEGO",
                           v["clase_verdad"] == "JUEGO")
            for v in d["vector"]}
    return M


def serie(desc, veto):
    """Devuelve métricas del par sobre ventanas comunes."""
    comun = set(desc) & set(veto)
    tp = fp = tn = fn = 0
    plays_killed = chatarra_cleaned = 0
    for w in comun:
        dp, verdad = desc[w]
        vp, _ = veto[w]
        final = dp and vp          # AND: el veto solo quita
        if verdad and final:
            tp += 1
        elif verdad and not final:
            fn += 1
            if dp and not vp:      # el descubridor SÍ lo vio, el veto lo mató
                plays_killed += 1
        elif not verdad and not final:
            tn += 1
            if dp and not vp:      # el veto limpió un FP del descubridor
                chatarra_cleaned += 1
        else:
            fp += 1
    nj = sum(1 for w in comun if desc[w][1])
    nc = len(comun) - nj
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": round(tp / nj, 3) if nj else None,
        "especificidad": round(tn / nc, 3) if nc else None,
        "total_22": tp + tn,
        "plays_asesinados_por_veto": plays_killed,
        "chatarra_limpiada_por_veto": chatarra_cleaned,
        "n": len(comun),
    }


def solo(m):
    tp = sum(1 for w in m if m[w][0] and m[w][1])
    tn = sum(1 for w in m if not m[w][0] and not m[w][1])
    return tp, tn, tp + tn


def main():
    M = cargar()
    print(f"fichas cargadas: {len(M)} · banda/22 ±{BANDA_22}")
    print(f"titular ({TITULAR}) solo: {solo(M[TITULAR])[2]}/22\n" if TITULAR in M else "")

    if DESC and VETO:
        r = serie(M[DESC], M[VETO])
        print(f"PAR {DESC} → veto {VETO}:")
        print(f"  {json.dumps(r, ensure_ascii=False)}")
        return

    # Barrido de todos los pares ordenados (descubridor, veto)
    filas = []
    for d, v in permutations(M, 2):
        r = serie(M[d], M[v])
        filas.append((r["total_22"], d, v, r))
    filas.sort(reverse=True)
    tope = filas[0][0]
    empates = sum(1 for t, *_ in filas if t >= tope - 2 * BANDA_22)
    tit = solo(M[TITULAR])[2] if TITULAR in M else None

    print("=== C0: barrido de pares (CRIBA — F1 del ganador inflado por "
          "comparaciones múltiples; validar en ventanas nuevas de D) ===")
    print(f"{'descubridor':22}{'veto':22}{'tot':>4}{'recall':>8}{'espec':>7}"
          f"{'plays†':>8}{'chat✓':>7}")
    print("-" * 78)
    for tot, d, v, r in filas[:12]:
        print(f"{d:22}{v:22}{r['total_22']:>4}{str(r['recall']):>8}"
              f"{str(r['especificidad']):>7}{r['plays_asesinados_por_veto']:>8}"
              f"{r['chatarra_limpiada_por_veto']:>7}")
    print("-" * 78)
    print(f"† plays reales ASESINADOS por el veto (irreparables en el reel) · "
          f"✓ chatarra limpiada (solo cuesta revisión)")
    print(f"pares dentro de la banda del tope ({tope}±{2*BANDA_22:.1f}): "
          f"{empates}  (muchos empates = 'ganador' semi-arbitrario)")
    if tit is not None:
        print(f"referencia titular solo: {tit}/22")
    # Caso canónico declarado en el plan
    if "mimo-v25" in M and "qwen38-max-preview" in M:
        r = serie(M["mimo-v25"], M["qwen38-max-preview"])
        print(f"\nCASO CANÓNICO mimo→veto qwen3.8: recall {r['recall']} "
              f"(cae de ~0.91 del mimo solo), plays asesinados "
              f"{r['plays_asesinados_por_veto']}, chatarra limpiada "
              f"{r['chatarra_limpiada_por_veto']} — el AND hunde el recall.")


if __name__ == "__main__":
    main()
