# -*- coding: utf-8 -*-
"""preseleccion_desacuerdo.py — prepara candidatos para CRECER la batería
del examen sin quemar el ojo de Isaac en ventanas obvias (reforma v4.2).

Doctrina (v4.1 #6, "cosechar el azar"): el ojo humano vale oro donde los
modelos DISCREPAN; los acuerdos ya no enseñan. Este tool NO escribe verdad
— solo rankea candidatos; la firma clip-a-clip sigue siendo de Isaac, que
se congela con versión aparte.

CRITERIO DE "DIFÍCIL" (escrito, para no sesgar ni a lo raro ni a lo obvio):
  dificultad = desacuerdo entre jueces, MÁXIMO en el split 50/50.
    split = 1 - |2*p_toque - 1|   (p_toque = fracción de jueces que ven toque)
  + BONO recall-hole: el detector marcó NEGATIVO (neg / gate a apagado)
    pero ≥1 juez ve toque → hueco de recall del detector (oro medido).
  Se DESCARTAN los unánimes (todos igual): no informan.
  Balance objetivo ~50/50 por el voto mayoritario, para que el review no
  quede sesgado a una clase.

CANDADO FPS: se toma SIEMPRE de la fuente por ventana (manifiesto de la
ola o scouting_data de p1), NUNCA se asume 30 (p1 es 59.988; asumir 30 ya
anuló una ronda entera del examen).

HALLAZGO (2026-08-09): las etiquetas paralelas de la ola PARTICIONAN el
corpus (md5(id) % N_PART disjunto) → 0 co-labels, 0 desacuerdo. El
desacuerdo exige jueces sobre las MISMAS ventanas. Fuentes válidas:
  (a) careo_*_v3hd.json — 12 jueces × 22 ventanas p1 (dominio examen)
  (b) un archivo jsonl con campo 'alias' por línea (varios jueces/archivo)
Para CRECER con material nuevo: corre ≥2 jueces sobre el pool nuevo y
pásalos aquí; el mecanismo es idéntico.

Uso: preseleccion_desacuerdo.py [--n 50] [--careo SUFIJO | --label f1 f2 ...]
     default: --careo v3hd (los 12 jueces sobre las 22 de p1).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

RAIZ = Path(r"C:\Users\isaac\CLARA")
DG = RAIZ / "dataset_gemma"
BASE_P1 = RAIZ / "out/scout_20260712_p1"
MANIF = RAIZ / "scratchpad/manifiesto_ventanas.jsonl"
OUT = RAIZ / "scratchpad/candidatos_bateria"
OUT.mkdir(exist_ok=True)
sys.stdout.reconfigure(encoding="utf-8")

N_OBJ = 50
MODO = "careo"
SUFIJO = "v3hd"
LABELS = []
_a = sys.argv[1:]
if "--n" in _a:
    N_OBJ = int(_a[_a.index("--n") + 1])
if "--careo" in _a:
    MODO, SUFIJO = "careo", _a[_a.index("--careo") + 1]
if "--label" in _a:
    MODO = "label"
    LABELS = [Path(x) for x in _a[_a.index("--label") + 1:] if not x.startswith("--")]


# JUEGO por dominio: el careo (examen p1) usa contact_type hard|soft|none
# y el scorer oficial mira SOLO `contact`; la ola (Alba) usa play|junk|none.
def es_juego_careo(r):
    return bool(r.get("contact"))


def es_juego_ola(j):
    return bool(j.get("contact")) and j.get("contact_type") == "play"


def cargar_matriz():
    """ventana -> {juez: es_juego}. Dos fuentes: careo_*.json (1 juez por
    archivo, casos dict) o jsonl con 'alias'/'modelo' por línea."""
    matriz = defaultdict(dict)
    jueces = []
    if MODO == "careo":
        for f in sorted(BASE_P1.glob(f"careo_*_{SUFIJO}.json")):
            juez = f.stem.replace("careo_frames_", "").replace(f"_{SUFIJO}", "")
            n = 0
            for w, r in json.loads(f.read_text(encoding="utf-8")).get("casos", {}).items():
                if isinstance(r, dict) and isinstance(r.get("contact"), bool):
                    matriz[w][juez] = es_juego_careo(r)
                    n += 1
            if n:
                jueces.append(juez)
    else:
        for f in LABELS:
            if not f.exists():
                print(f"  ! falta {f.name} — saltado"); continue
            for x in f.read_text(encoding="utf-8").splitlines():
                if not x.strip():
                    continue
                j = json.loads(x)
                if j.get("error"):
                    continue
                juez = j.get("alias") or j.get("modelo") or f.stem
                matriz[j["id"]][juez] = es_juego_ola(j)
                if juez not in jueces:
                    jueces.append(juez)
    return matriz, jueces


def main():
    matriz, jueces = cargar_matriz()
    print(f"modo: {MODO} · jueces ({len(jueces)}): {jueces}")
    print(f"ventanas con ≥1 etiqueta: {len(matriz)}")

    # manifiesto de la ola (FPS/video/frame). Para p1, fps del scouting_data.
    man = {}
    if MANIF.exists():
        for x in MANIF.read_text(encoding="utf-8").splitlines():
            if x.strip():
                m = json.loads(x)
                man[m["id"].replace(":", "_")] = m
    # POOL multi-gimnasio (2026-08-09): sus ventanas llevan prefijo 'n_' y no
    # calzan con las claves de la ola, así que el candado de FPS fallaba en
    # silencio y todas salían "sin fps". El pool ya trae su propio origen
    # (video/frame/fps/vista/tier) por ventana — se lee de ahí, que además es
    # la fuente correcta: cada video tiene su fps (59.912 / 30.0 / ...).
    POOL = RAIZ / "scratchpad/bateria_nueva_pool.json"
    if POOL.exists():
        for w in json.loads(POOL.read_text(encoding="utf-8"))["windows"]:
            man[w["window_id"]] = dict(w.get("origen", {}))
    _fps_p1 = None
    _sd = BASE_P1 / "scouting_data_enriched.json"
    if _sd.exists():
        _fps_p1 = json.loads(_sd.read_text(encoding="utf-8")).get("fps")
    for w in matriz:                       # candado FPS para ventanas p1
        if w not in man and (w.startswith("control_") or w.startswith("sonda_")):
            man[w] = {"fps": _fps_p1, "video": "20260712_p1", "frame": None}

    # 3. dificultad por ventana
    cands = []
    for wid, votos in matriz.items():
        if len(votos) < 2:            # necesito ≥2 jueces para "desacuerdo"
            continue
        vs = list(votos.values())
        p = sum(vs) / len(vs)
        if p in (0.0, 1.0):           # unánime → no informa, se descarta
            continue
        split = 1 - abs(2 * p - 1)    # máx en 50/50
        m = man.get(wid, {})
        # recall-hole: el detector lo dio NEGATIVO pero un juez ve toque.
        # El pool trae `tier` explícito (NEG) — se prefiere sobre la
        # heurística del nombre, que sigue como respaldo para la ola.
        det_negativo = (m.get("tier") == "NEG"
                        or ("neg" in wid) or (m.get("gate") in (0, False, "off")))
        recall_hole = det_negativo and any(vs)
        dificultad = round(split + (0.5 if recall_hole else 0.0), 3)
        fps = m.get("fps")            # NUNCA asumir 30
        cands.append({
            "id": wid,
            "fps": fps,
            "video": m.get("video"),
            "frame": m.get("frame"),
            "vista": m.get("vista"),
            "votos": votos,
            "p_toque": round(p, 3),
            "voto_mayoria": "JUEGO" if p >= 0.5 else "CHATARRA",
            "dificultad": dificultad,
            "recall_hole": recall_hole,
            "_nota": "CANDIDATO — sin verdad; requiere firma clip-a-clip de Isaac",
        })

    # 4. balance ~50/50 por voto mayoritario, tomando los más difíciles.
    #
    # PROBLEMA MEDIDO (2026-08-09): los desacuerdos NO salen balanceados —
    # en el pool multi-gimnasio vienen ~2:1 hacia JUEGO. Una batería armada
    # SOLO con ventanas difíciles queda sesgada, y el balance 50/50 es
    # justamente el candado que mata a los apostadores (con 11/11 el
    # "siempre sí" y el "siempre no" sacan 11/22 y no pueden explotar el
    # prior). Solución: las difíciles primero (informan), y si falta una
    # clase se RELLENA con unánimes de esa clase (no informan, pero
    # sostienen el candado anti-exploit). Se declara cuántas son de relleno.
    cands.sort(key=lambda c: -c["dificultad"])
    juego = [c for c in cands if c["voto_mayoria"] == "JUEGO"]
    chat = [c for c in cands if c["voto_mayoria"] == "CHATARRA"]
    mitad = N_OBJ // 2
    sel = juego[:mitad] + chat[:N_OBJ - mitad]

    faltan = {"JUEGO": mitad - len(juego[:mitad]),
              "CHATARRA": (N_OBJ - mitad) - len(chat[:N_OBJ - mitad])}
    relleno = 0
    if any(v > 0 for v in faltan.values()):
        ya = {c["id"] for c in sel}
        for clase, n in faltan.items():
            if n <= 0:
                continue
            quiere = (clase == "JUEGO")
            unan = [w for w, votos in matriz.items()
                    if w not in ya and len(votos) >= 2
                    and all(v is quiere for v in votos.values())]
            unan.sort()                       # determinista, sin azar
            for w in unan[:n]:
                m = man.get(w, {})
                sel.append({
                    "id": w, "fps": m.get("fps"), "video": m.get("video"),
                    "frame": m.get("frame"), "vista": m.get("vista"),
                    "votos": matriz[w], "p_toque": 1.0 if quiere else 0.0,
                    "voto_mayoria": clase, "dificultad": 0.0,
                    "recall_hole": False, "relleno_balance": True,
                    "_nota": ("RELLENO de balance (unánime, no informa) — "
                              "sostiene el candado 50/50; requiere firma igual"),
                })
                relleno += 1
    sel.sort(key=lambda c: -c["dificultad"])

    sin_fps = [c["id"] for c in sel if not c["fps"]]
    dst = OUT / "candidatos.jsonl"
    dst.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in sel) + "\n",
                   encoding="utf-8")
    print(f"\ncandidatos seleccionados: {len(sel)} "
          f"({sum(1 for c in sel if c['voto_mayoria']=='JUEGO')} JUEGO-guess / "
          f"{sum(1 for c in sel if c['voto_mayoria']=='CHATARRA')} CHATARRA-guess)")
    print(f"  por desacuerdo (informan): {len(sel) - relleno}")
    print(f"  de relleno para el balance (unánimes): {relleno}")
    print(f"  recall-holes marcados: {sum(1 for c in sel if c['recall_hole'])}")
    print(f"  con desacuerdo total (n={len(cands)} desacuerdos de {len(matriz)})")
    if sin_fps:
        print(f"  ⚠ {len(sin_fps)} sin fps en manifiesto — NO cortar clips sin "
              f"resolver fps (candado): {sin_fps[:5]}")
    print(f"  escrito en {dst} (NO es verdad; firma de Isaac pendiente)")


if __name__ == "__main__":
    main()
