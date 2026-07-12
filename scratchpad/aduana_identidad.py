"""
aduana_identidad — la doble compuerta del sustrato biomecánico (2026-07-12).

El QC de VANESA destapó que los contactos medidos mezclaban (a) CUERPOS
equivocados (stitching/proximidad) y (b) MOMENTOS muertos (falsos toques
entre jugadas). El vocabulario no puede ser más veraz que su sustrato;
esta aduana lo purifica ANTES de agregar:

  Compuerta 1 — MOMENTO: el toque debe tener al balón cerca de verdad
    (player_distance_m <= 1.5; una jugadora parada viendo el rally no toca).
  Compuerta 2 — IDENTIDAD (OSNet): la apariencia del cuerpo en el contacto
    debe RANKEAR PRIMERO contra la galería de su dorsal reclamado, comparada
    con las galerías de los demás dorsales del equipo. Test relativo, no
    umbral absoluto: nuestra medición mostró que la misma persona gana el
    ranking incluso entre compañeras de uniforme idéntico.

Salida: <scout>/identidad_contactos.json — biomecanica.py agrega SOLO los
aprobados si el archivo existe.

    python scratchpad/aduana_identidad.py out/scout_094531_v2 data/videos/20260705_094531_sdr.mp4
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from proto_reid_cruzado import cargar_osnet, embed  # noqa: E402

MAX_DIST_BALON_M = 1.5
MIN_CONF_GALERIA = 0.7    # tracks que definen la referencia de un dorsal
CROPS_GALERIA = 6
MIN_H = 90
PISO_SIM = 0.40           # debajo de esto ni el rank-1 salva (cuerpo ajeno)


def _crops(cap, muestras, n):
    idx = np.linspace(0, len(muestras) - 1, min(n, len(muestras))).astype(int)
    crops = []
    for i in idx:
        s = muestras[i]
        cap.set(cv2.CAP_PROP_POS_FRAMES, s["frame"])
        ok, img = cap.read()
        if not ok:
            continue
        x1, y1, x2, y2 = [int(v) for v in s["bbox"]]
        c = img[max(0, y1):y2, max(0, x1):x2]
        if c.size:
            crops.append(c)
    return crops


def main(scout_dir, video):
    scout = Path(scout_dir)
    d = json.loads((scout / "scouting_data_enriched.json").read_text())
    raw = json.loads((scout / "raw_tracks.json").read_text())
    pt = json.loads((scout / "pose_toques.json").read_text())
    toques = [t for t in d.get("touches", []) if t.get("track_id") is not None]
    jmap = {t["id"]: (t.get("identity") or {}).get("number")
            for t in d["tracks"]}
    conf = {t["id"]: (t.get("identity") or {}).get("confidence") or 0
            for t in d["tracks"]}

    modelo = cargar_osnet()
    cap = cv2.VideoCapture(video)

    # ── galerías de referencia por dorsal (tracks de identidad confiable) ──
    galerias = {}
    for t in d["tracks"]:
        num = jmap.get(t["id"])
        if num is None or conf[t["id"]] < MIN_CONF_GALERIA:
            continue
        ss = [s for s in raw.get(str(t["id"]), [])
              if (s["bbox"][3] - s["bbox"][1]) >= MIN_H]
        if len(ss) < 3:
            continue
        crops = _crops(cap, ss, CROPS_GALERIA)
        if len(crops) >= 3:
            e = embed(modelo, crops)
            galerias.setdefault(num, []).append(e)
    galerias = {n: np.vstack(es) for n, es in galerias.items()}
    print(f"[aduana] galerías: {sorted(galerias)} "
          f"({sum(len(v) for v in galerias.values())} crops)")
    if len(galerias) < 2:
        print("[aduana] <2 galerías confiables — el rank-test no es "
              "significativo; solo se aplica la compuerta de momento")

    # ── veredicto por contacto ──
    veredictos = {}
    aprobados = rech_momento = rech_cuerpo = sin_info = 0
    for p in pt.get("poses", []):
        centro = (p.get("muestras") or {}).get("0")
        if not centro or not centro.get("usable", True):
            continue
        t = toques[p["toque_idx"]]
        v = {"toque_idx": p["toque_idx"], "track_id": p["track_id"],
             "dorsal_reclamado": jmap.get(p["track_id"])}

        # compuerta 1: momento real
        dist = t.get("player_distance_m")
        if dist is None or dist > MAX_DIST_BALON_M:
            v["veredicto"] = "rechazado_momento"
            v["dist_balon_m"] = dist
            rech_momento += 1
            veredictos[p["toque_idx"]] = v
            continue

        # compuerta 2: identidad por apariencia (solo si hay con qué comparar)
        num = v["dorsal_reclamado"]
        if num is not None and num in galerias and len(galerias) >= 2:
            cap.set(cv2.CAP_PROP_POS_FRAMES, centro["frame"])
            ok, img = cap.read()
            if ok:
                x1, y1, x2, y2 = [int(x) for x in centro["bbox"]]
                crop = img[max(0, y1):y2, max(0, x1):x2]
                if crop.size:
                    e = embed(modelo, [crop])
                    sims = {n: float(np.max(e @ g.T))
                            for n, g in galerias.items()}
                    propio = sims.pop(num)
                    mejor_otro = max(sims.values()) if sims else 0.0
                    v.update({"sim_propio": round(propio, 3),
                              "mejor_otro": round(mejor_otro, 3)})
                    if propio < PISO_SIM or propio < mejor_otro:
                        v["veredicto"] = "rechazado_cuerpo"
                        rech_cuerpo += 1
                        veredictos[p["toque_idx"]] = v
                        continue
            v["veredicto"] = "aprobado"
            aprobados += 1
        else:
            # sin galería del dorsal (o dorsal None): pasa solo la compuerta
            # de momento, marcado como identidad-no-verificable
            v["veredicto"] = "aprobado_sin_verificar_identidad"
            sin_info += 1
        veredictos[p["toque_idx"]] = v
    cap.release()

    out = scout / "identidad_contactos.json"
    out.write_text(json.dumps({
        "version": "aduana-0.1.0", "max_dist_balon_m": MAX_DIST_BALON_M,
        "veredictos": list(veredictos.values())}, ensure_ascii=False),
        encoding="utf-8")
    print(f"[aduana] aprobados={aprobados} sin_verificar={sin_info} "
          f"rechazo_momento={rech_momento} rechazo_cuerpo={rech_cuerpo}")
    print(f"[aduana] -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
