# -*- coding: utf-8 -*-
"""generar_board.py — el DRAFT BOARD del examen, GENERADO desde las fichas
(reforma v4.2, A2). Nunca a mano: una sola fuente de verdad (las fichas).

INVARIANTE: falla ruidoso si alguna ficha carece de la firma del scorer
oficial — la auditoría de procedencia es defensa permanente, no un chequeo
único. Así una fila zombie (deepseek 15/11) no puede volver a colarse.

Inserta la tabla entre marcadores en docs/EXAMEN_JUECES_V4.md; si no los
encuentra, escribe board_v42.md suelto.
"""
import json
import sys
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
FICHAS = RAIZ / "out/scout_20260712_p1/fichas_v42"
DOC = RAIZ / "docs/EXAMEN_JUECES_V4.md"
SUELTO = RAIZ / "scratchpad/board_v42.md"
SCORER_OFICIAL = "verdad_final_y_rescore.py@ronda2+sondas"
INI, FIN = "<!-- BOARD_V42:START -->", "<!-- BOARD_V42:END -->"
sys.stdout.reconfigure(encoding="utf-8")


def tier_corto(pos):
    return pos.split(" (")[0].replace("TIER-1 ", "①").replace("TIER-2 ", "②")


def main():
    fichas = sorted(FICHAS.glob("ficha_*.json"))
    if not fichas:
        sys.exit("no hay fichas — corre verdad_final_y_rescore.py primero")
    filas, sin_firma = [], []
    for f in fichas:
        d = json.loads(f.read_text(encoding="utf-8"))
        if d.get("scorer") != SCORER_OFICIAL:
            sin_firma.append((d.get("modelo", f.stem), d.get("scorer")))
            continue
        filas.append(d)
    # INVARIANTE: firma o muerte
    if sin_firma:
        for m, s in sin_firma:
            sys.stderr.write(f"[X] ficha SIN firma oficial: {m} (scorer={s})\n")
        sys.exit(f"BOARD ABORTADO: {len(sin_firma)} ficha(s) sin firma del "
                 f"scorer oficial. La procedencia es candado, no sugerencia.")

    filas.sort(key=lambda d: -d["total_22"])
    L = []
    L.append(INI)
    L.append("")
    L.append("## Draft board v4.2 (GENERADO desde las fichas — no editar a mano)")
    L.append("")
    L.append(f"Fuente: `{FICHAS.name}/ficha_*.json` · scorer "
             f"`{SCORER_OFICIAL}` · batería 22 (11/11) · banda/22 ±2.35.")
    L.append("Primarias **recall + especificidad** (no dependen de "
             "prevalencia); el /22 solo corona al titular. `pos` = tier.")
    L.append("")
    L.append("| modelo | J/11 | C/11 | /22 | recall | espec | prec_calle | p95 ms | $ | pos |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for d in filas:
        pr = d["primarias"]
        L.append(
            f"| {d['modelo']} | {d['jok_juego_11']} | {d['cok_chat_11']} | "
            f"{d['total_22']} | {pr['recall']} | {pr['especificidad']} | "
            f"{d.get('precision_calle')} | {d.get('latencia_ms_p95')} | "
            f"{'$0' if not d['costo_reportado'] else round(d['costo_total'],3)} | "
            f"{tier_corto(d['posicion_sugerida'])} |")
    L.append("")
    L.append(f"*{len(filas)} modelos · azar = 11/22 · prec_calle asume "
             f"prevalencia {filas[0].get('prevalencia_calle_asumida')} "
             f"(la calle NO es 50/50).*")
    L.append(FIN)
    bloque = "\n".join(L)

    txt = DOC.read_text(encoding="utf-8")
    if INI in txt and FIN in txt:
        pre = txt[:txt.index(INI)]
        post = txt[txt.index(FIN) + len(FIN):]
        DOC.write_text(pre + bloque + post, encoding="utf-8")
        print(f"board insertado en {DOC.name} ({len(filas)} modelos)")
    else:
        SUELTO.write_text(bloque, encoding="utf-8")
        print(f"marcadores ausentes en el doc → board suelto en {SUELTO.name}")


if __name__ == "__main__":
    main()
