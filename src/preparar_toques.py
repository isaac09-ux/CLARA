"""Propuestas de toque para el revisor de MIRA (scouting asistido).

python src/preparar_toques.py out/partido/scouting_data_enriched.json \
    --id copa-20261010-piloto --titulo "Copa · piloto 300-330 s" \
    --video-url /clara/copa-20261010.mp4 --video-offset-seconds 300

Convierte los toques que CLARA detectó en PROPUESTAS: el segundo del
contacto, el equipo, el dorsal y la coordenada — lo que CLARA sí sabe ver. El
fundamento y la calidad NO se proponen como hechos: los pone un humano en el
revisor de MIRA, como hace un scout de Data Volley (ver mira/lib/scouting.js).
La etiqueta heurística de CLARA viaja sólo como `sugerencia_clara`, marcada.

Deja dos archivos en mira/public/clara/ (el puente local de MIRA):
  toques-<id>.json        las propuestas
  toques-sources.json     el catálogo de partidos revisables (se actualiza)

El equipo sale del lado del track; sin track, del lado de la red con banda
muerta de ±50 cm. Es la MISMA regla del exportador .dvw de LUCIA
(lucia/dvw_map.py) — duplicada a propósito: CLARA y LUCIA sólo se hablan por
archivo, nunca se importan.
"""
import argparse
import json
from pathlib import Path

VERSION = "0.1"
LADO_LOCAL = "A"          # convención compartida con LUCIA: el lado A es el local
RED_Y_M, BANDA_RED_M = 9.0, 0.5
PUBLICO = Path(__file__).resolve().parent.parent / "mira" / "public" / "clara"


def _lado_por_coordenada(y):
    if y is None or abs(y - RED_Y_M) <= BANDA_RED_M:
        return None
    return "A" if y < RED_Y_M else "B"


def construir(scouting, id_, titulo, video_url, offset_s, fuente):
    fps = scouting.get("fps")
    if not fps:
        raise SystemExit("el scouting no trae fps: sin él no hay segundo de video")
    if scouting.get("half_court"):
        raise SystemExit("media cancha: el revisor asume la cancha completa del .dvw")
    tracks = {t.get("id"): t for t in scouting.get("tracks") or []}
    toques, claves = [], set()
    for t in sorted(scouting.get("touches") or [], key=lambda t: t.get("frame", 0)):
        frame = t.get("frame")
        if frame is None:
            continue
        tid = t.get("track_id")
        track = tracks.get(tid) or {}
        lado, fuente_equipo = track.get("side"), "track"
        if not lado:
            lado = _lado_por_coordenada(t.get("court_y"))
            fuente_equipo = "coordenada" if lado else None
        dorsal = (track.get("identity") or {}).get("number")
        clave = f"{frame}:{tid}"
        if clave in claves:
            raise SystemExit(f"clave de toque repetida {clave}: el revisor no podría distinguirlos")
        claves.add(clave)
        toques.append({
            "clave": clave,
            "frame": frame,
            "t": round(offset_s + frame / fps, 3),
            "track_id": tid,
            "equipo": None if not lado else ("*" if lado == LADO_LOCAL else "a"),
            "equipo_fuente": fuente_equipo,
            "dorsal": dorsal if isinstance(dorsal, int) and 0 <= dorsal <= 99 else None,
            "court_x": t.get("court_x"),
            "court_y": t.get("court_y"),
            "rally_id": t.get("rally_id"),
            "seq_in_rally": t.get("seq_in_rally"),
            "sugerencia_clara": t.get("label"),
        })
    return {
        "version": VERSION, "id": id_, "titulo": titulo,
        "video_url": video_url, "video_offset_s": offset_s, "fps": fps,
        "scouting": str(fuente), "equipos": {"*": "Lado A", "a": "Lado B"},
        "toques": toques,
    }


def main():
    p = argparse.ArgumentParser(description="Propuestas de toque para el revisor de MIRA.")
    p.add_argument("scouting_json")
    p.add_argument("--id", required=True, help="identificador [a-z0-9-]")
    p.add_argument("--titulo", required=True)
    p.add_argument("--video-url", required=True, help="video servido por MIRA, p. ej. /clara/partido.mp4")
    p.add_argument("--video-offset-seconds", type=float, default=0.0,
                   help="segundo del video servido donde arranca el clip del scouting")
    a = p.parse_args()
    import re
    if not re.fullmatch(r"[a-z0-9-]{1,64}", a.id):
        raise SystemExit("--id sólo admite [a-z0-9-]")
    if not re.fullmatch(r"/clara/[a-zA-Z0-9_-]+\.(mp4|webm)", a.video_url):
        raise SystemExit("--video-url debe ser /clara/<nombre>.mp4 (lo exige MIRA)")
    fuente = Path(a.scouting_json)
    with open(fuente, encoding="utf-8") as fh:
        datos = construir(json.load(fh), a.id, a.titulo, a.video_url,
                          a.video_offset_seconds, fuente)
    PUBLICO.mkdir(parents=True, exist_ok=True)
    salida = PUBLICO / f"toques-{a.id}.json"
    with open(salida, "w", encoding="utf-8") as fh:   # json.dump: el BOM mata lectores
        json.dump(datos, fh, ensure_ascii=False, indent=1)
    catalogo_ruta = PUBLICO / "toques-sources.json"
    catalogo = {"default_id": a.id, "sources": []}
    if catalogo_ruta.exists():
        with open(catalogo_ruta, encoding="utf-8") as fh:
            catalogo = json.load(fh)
    catalogo["sources"] = [s for s in catalogo.get("sources", []) if s.get("id") != a.id]
    catalogo["sources"].insert(0, {"id": a.id, "title": a.titulo,
                                   "toques_url": f"/clara/toques-{a.id}.json"})
    catalogo["default_id"] = a.id
    with open(catalogo_ruta, "w", encoding="utf-8") as fh:
        json.dump(catalogo, fh, ensure_ascii=False, indent=1)
    sin_equipo = sum(1 for t in datos["toques"] if not t["equipo"])
    print(f"{salida}  ({len(datos['toques'])} toques propuestos, {sin_equipo} sin equipo)")


if __name__ == "__main__":
    main()
