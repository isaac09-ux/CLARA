"""
biomecanica — vocabulario biomecánico v1 desde pose-en-toques (fase C-pose,
ley 3-4 de Valeria v3: "el narrador no tiene causas legales que citar —
dale causas MEDIBLES").

Deriva, POR CONTACTO, cuatro métricas defendibles con keypoints 2D (COCO-17)
de la toma lateral — cada una es geometría pura, tipada y con la confianza
de la pose que la sostiene. Lo que la vista 2D no puede medir honestamente
(profundidad real del paso) NO está aquí: vocabulario corto y cierto.

  contacto_alto    muñeca de contacto por ENCIMA del hombro (saque alto /
                   colocada / remate) vs por debajo (antebrazos).
  base_ancha       distancia entre tobillos / ancho de cadera — base de
                   sustentación relativa (proxy 2D declarado).
  peso_adelantado  desplazamiento horizontal del centro de cadera respecto
                   al punto medio de los tobillos, normalizado por la altura
                   del bbox. Signo = hacia dónde carga (proxy 2D).
  flexion_rodilla  ángulo cadera-rodilla-tobillo (media de ambas piernas),
                   180° = piernas rectas.

Agrega por jugadora (track/partido): medianas + % de contactos altos, solo
sobre poses USABLES (score >= 0.5 — los fantasmas ya murieron en la aduana
de pose_en_toques). Salida: <scout>/biomecanica_toques.json.

    python src/biomecanica.py out/scout_093011_v2 [out/...]
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

# índices COCO-17
HOMBRO_I, HOMBRO_D = 5, 6
MUNECA_I, MUNECA_D = 9, 10
CADERA_I, CADERA_D = 11, 12
RODILLA_I, RODILLA_D = 13, 14
TOBILLO_I, TOBILLO_D = 15, 16


def _angulo(a, b, c):
    """Ángulo en b del triángulo a-b-c, en grados."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1 = math.hypot(*v1)
    n2 = math.hypot(*v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return None
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos))


def metricas_de_pose(k, bbox):
    """keypoints COCO-17 (coords imagen) + bbox → métricas del contacto.
    Devuelve dict; las no computables van como None (nunca se inventa)."""
    alto_bbox = max(1.0, bbox[3] - bbox[1])
    out = {}

    # contacto_alto: alguna muñeca sobre la línea de hombros (y crece hacia abajo)
    y_hombros = (k[HOMBRO_I][1] + k[HOMBRO_D][1]) / 2
    out["contacto_alto"] = bool(min(k[MUNECA_I][1], k[MUNECA_D][1]) < y_hombros)

    # base_ancha: tobillos vs caderas (anchos horizontales)
    ancho_cadera = abs(k[CADERA_I][0] - k[CADERA_D][0])
    ancho_tobillos = abs(k[TOBILLO_I][0] - k[TOBILLO_D][0])
    out["base_ancha_ratio"] = (round(ancho_tobillos / ancho_cadera, 2)
                               if ancho_cadera > 2 else None)

    # peso_adelantado: centro de cadera vs punto medio de tobillos (x),
    # normalizado por la altura del cuerpo — proxy 2D declarado
    cx_cadera = (k[CADERA_I][0] + k[CADERA_D][0]) / 2
    cx_tobillos = (k[TOBILLO_I][0] + k[TOBILLO_D][0]) / 2
    out["peso_adelantado"] = round((cx_cadera - cx_tobillos) / alto_bbox, 3)

    # flexion_rodilla: media de ambas piernas
    angs = []
    for h, r, t in ((CADERA_I, RODILLA_I, TOBILLO_I),
                    (CADERA_D, RODILLA_D, TOBILLO_D)):
        a = _angulo(k[h], k[r], k[t])
        if a is not None:
            angs.append(a)
    out["flexion_rodilla_deg"] = round(sum(angs) / len(angs), 1) if angs else None
    return out


def _mediana(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    n = len(xs)
    return round((xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2), 3)


def procesar(scout_dir):
    scout = Path(scout_dir)
    src = scout / "pose_toques.json"
    if not src.exists():
        print(f"[biomecanica] {scout}: sin pose_toques.json — corre "
              f"pose_en_toques primero")
        return None
    datos = json.loads(src.read_text(encoding="utf-8"))

    # ADUANA (si corrió): solo contactos con momento real e identidad
    # verificada entran al vocabulario — el sustrato manda (QC de VANESA).
    aduana_path = scout / "identidad_contactos.json"
    aprobados = None
    if aduana_path.exists():
        ad = json.loads(aduana_path.read_text(encoding="utf-8"))
        aprobados = {v["toque_idx"] for v in ad.get("veredictos", [])
                     if str(v.get("veredicto", "")).startswith("aprobado")}
        print(f"[biomecanica] aduana activa: {len(aprobados)} contactos "
              f"aprobados de {len(ad.get('veredictos', []))}")

    por_contacto = []
    for p in datos.get("poses", []):
        if aprobados is not None and p["toque_idx"] not in aprobados:
            continue
        centro = (p.get("muestras") or {}).get("0") or (p.get("muestras") or {}).get(0)
        if not centro or not centro.get("usable", True):
            continue
        m = metricas_de_pose(centro["keypoints"], centro["bbox"])
        por_contacto.append({"toque_idx": p["toque_idx"],
                             "track_id": p["track_id"],
                             "frame": p["frame_contacto"],
                             "score_pose": centro["score_medio"], **m})

    # agregado por track (la identidad dorsal la pone LUCIA al ingerir)
    por_track = defaultdict(list)
    for c in por_contacto:
        por_track[c["track_id"]].append(c)
    agregados = {}
    for tid, cs in por_track.items():
        agregados[str(tid)] = {
            "n_contactos_medidos": len(cs),
            "pct_contacto_alto": round(
                100 * sum(1 for c in cs if c["contacto_alto"]) / len(cs)),
            "base_ancha_mediana": _mediana([c["base_ancha_ratio"] for c in cs]),
            "peso_adelantado_mediana": _mediana(
                [c["peso_adelantado"] for c in cs]),
            "flexion_rodilla_mediana": _mediana(
                [c["flexion_rodilla_deg"] for c in cs]),
            "confianza_media": _mediana([c["score_pose"] for c in cs]),
        }
    salida = {"version": "biomecanica-0.1.0",
              "nota": ("proxies 2D de toma lateral — declarados como tales; "
                       "solo poses usables (score>=0.5)"),
              "contactos": por_contacto, "por_track": agregados}
    out = scout / "biomecanica_toques.json"
    out.write_text(json.dumps(salida, ensure_ascii=False), encoding="utf-8")
    print(f"[biomecanica] {scout.name}: {len(por_contacto)} contactos medidos, "
          f"{len(agregados)} jugadoras-track -> {out.name}")
    return salida


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for d in sys.argv[1:]:
        procesar(d)
