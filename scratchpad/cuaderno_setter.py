# -*- coding: utf-8 -*-
"""cuaderno_setter.py — cuaderno de acomodos para una colocadora en formación.

Pedido (2026-08-16): acomodadora de 15 años aprendiendo el acomodo CON
SALTO. Descubrir y que ella sepa cómo progresar. Video enfocado en ella,
probablemente SIN cal → todo en unidades relativas a su propio cuerpo de
sesión (la línea base es su contacto parado mediano).

Flujo: video → VballNet (trayectoria del balón) → contactos robustos
(baja sostenida → sube sostenida) → intentos con métricas → cuaderno HTML
autocontenido (webp animado + arco dibujado + números por intento +
resumen de progresión). Sin pose: la forma la juzga el ojo del coach
sobre los clips; nosotros damos la física.

Uso:
  python cuaderno_setter.py VIDEO [--inicio S] [--fin S] [--salida DIR]
                                  [--titulo "..."] [--umbral 0.5]
"""
import argparse
import base64
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

RAIZ = Path(r"C:\Users\isaac\CLARA")
sys.path.insert(0, str(RAIZ / "src"))
ONNX = RAIZ / "VballNetV1_seq9_grayscale_148_h288_w512.onnx"

# ── física de contactos (calibrada sobre el humo del 08-16) ─────────────
SUAVE_N = 5          # mediana móvil sobre y
VEL_N = 3            # velocidad por diferencia central ±N frames
VY_MIN = 1.2         # px/frame: mínimo de baja y de subida sostenidas
SOSTEN_N = 4         # frames que debe sostenerse cada lado
DEDUPE_F = 12        # contactos a <12 frames = el mismo (gana el más marcado)
SUBIDA_MIN_PX = 50   # el arco debe subir al menos esto para ser intento
VUELO_MIN_F = 8      # frames mínimos de subida hasta el pico
BORDE_SUP_PX = 8     # pico a <8 px del borde superior = "pico fuera de cuadro"


try:
    import psutil
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
except Exception:
    pass


# Receta de la aduana de la casa (video_preprocessor.py): HDR10/HLG del
# teléfono decodificado como SDR sale LAVADO. La detección del balón es
# en GRIS (no le importa), así que el tonemapeo se aplica SOLO a los
# clips de entrega — centavos en vez de minutos.
TONEMAP = ("zscale=t=linear:npl=100,tonemap=hable:desat=0,"
           "zscale=p=bt709:t=bt709:m=bt709,format=yuv420p")


def ffprobe_fps(video):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=r_frame_rate,width,height,color_transfer", "-of", "json",
         str(video)],
        capture_output=True, text=True)
    st = json.loads(r.stdout)["streams"][0]
    a, b = st["r_frame_rate"].split("/")
    hdr = st.get("color_transfer") in ("smpte2084", "arib-std-b67")
    return float(a) / float(b), int(st["width"]), int(st["height"]), hdr


def trayectoria(video, umbral, stride=1):
    from ball_vballnet import detect_balls
    dets = detect_balls(str(video), str(ONNX), threshold=umbral,
                        stride=stride)
    return [(d["frame"], d["x"], d["y"]) for d in dets]


def tracklets(dets, ancho, max_gap_f=8):
    """Parte las detecciones en trayectorias CONTINUAS — MULTI-pista.

    v1 era de una sola corriente: un falso positivo intercalado no se iba
    a su propia pista, CORTABA la del balón (verdad sintética lo cazó:
    recall 64% con arcos perfectos conocidos, 08-16). Ahora cada
    detección se une a la pista abierta más cercana COMPATIBLE (salto
    posible en el tiempo transcurrido) o abre la suya; los falsos viven
    en pistas cortas que el filtro de longitud tira."""
    # Gating PREDICTIVO (v3, 08-16): la v2 aceptaba d <= max_vel*df, y con
    # df=8 eso legaliza saltos de media pantalla — el espagueti volvió
    # encadenando falsos (visto a ojo en la sesión real). Ahora una pista
    # con historia PREDICE su siguiente punto por velocidad y solo acepta
    # observaciones cerca de la predicción; el arranque en frío es
    # tolerante pero con tope duro.
    TOL_PRED = 60        # px de error alrededor de la predicción
    TOL_PRED_DF = 35     # + px por frame de hueco
    ARRANQUE_MAX = 260   # px máximos entre 2 puntos sin historia
    abiertas, cerradas = [], []
    for f, x, y in sorted(dets):
        mejor, mejor_d = None, None
        for tr in abiertas:
            f0, x0, y0 = tr[-1]
            df = f - f0
            if df <= 0 or df > max_gap_f:
                continue
            # Camino 1 — CONTINUIDAD DE POSICIÓN con tope duro: el balón en
            # un contacto invierte velocidad pero NO se teletransporta; la
            # predicción pura partía la pista en cada toque enérgico
            # (medido: pistas de 8-22 puntos, 1 intento en 228 s reales).
            d_pos = math.hypot(x - x0, y - y0)
            ok_pos = d_pos <= min(130 * df, 300)
            # Camino 2 — PREDICCIÓN por velocidad: generoso en huecos de
            # vuelo suave, y el que corta teletransportes encadenados.
            ok_pred, d_pred = False, d_pos
            if len(tr) >= 2:
                f1, x1, y1 = tr[-2]
                dt = f0 - f1
                px, py = (x0 + (x0 - x1) / dt * df,
                          y0 + (y0 - y1) / dt * df)
                d_pred = math.hypot(x - px, y - py)
                ok_pred = d_pred <= TOL_PRED + TOL_PRED_DF * df
            d = min(d_pos, d_pred)
            if (ok_pos or ok_pred) and (mejor is None or d < mejor_d):
                mejor, mejor_d = tr, d
        if mejor is not None:
            mejor.append((f, x, y))
        else:
            abiertas.append([(f, x, y)])
        vivas = []
        for tr in abiertas:
            (cerradas if f - tr[-1][0] > max_gap_f else vivas).append(tr)
        abiertas = vivas
    cerradas += abiertas
    return [p for p in cerradas if len(p) >= 8]


def _mediana_movil(vals, n):
    out = []
    for i in range(len(vals)):
        a = max(0, i - n // 2)
        out.append(float(np.median(vals[a:i + n // 2 + 1])))
    return out


def _intentos_en_pista(pista, fps, sps):
    """Contactos baja→sube con sostén + arco mínimo, DENTRO de una pista.

    Las ventanas van en TIEMPO y se convierten a muestras con sps
    (muestras/segundo = fps/stride): con ±3 muestras fijas, a 15 sps la
    ventana de velocidad cruzaba el contacto entero y mató 74 de 75
    intentos (medido 08-16)."""
    frames = [p[0] for p in pista]
    if len(frames) < 12:
        return []
    xs = [p[1] for p in pista]
    suave_n = max(3, int(round(0.10 * sps)) | 1)      # ~0.1 s, impar
    ys = _mediana_movil([p[2] for p in pista], suave_n)
    sosten_n = max(2, int(round(0.20 * sps)))          # ~0.2 s
    DESP_MIN = 10   # px netos de baja y de subida en esa ventana

    # Contacto = MÁXIMO local de y (el punto físico más bajo del balón)
    # con descenso neto antes y ascenso neto después. Desplazamiento neto
    # en vez de velocidad muestra-a-muestra: una sola muestra ruidosa ya
    # no mata al candidato (el test 'all(vy)' dejaba 2 de ~20 reales).
    candidatos = []
    for i in range(sosten_n, len(frames) - sosten_n):
        if ys[i] < max(ys[i - sosten_n:i + sosten_n + 1]) - 0.01:
            continue
        baja = ys[i] - ys[i - sosten_n]
        sube = ys[i] - ys[i + sosten_n]
        if baja > DESP_MIN and sube > DESP_MIN:
            candidatos.append((frames[i], i, baja + sube))

    # dedupe: dentro de DEDUPE_F gana el quiebre más fuerte
    contactos = []
    for f, i, fz in sorted(candidatos, key=lambda c: -c[2]):
        if all(abs(f - c[0]) > DEDUPE_F for c in contactos):
            contactos.append((f, i, fz))
    contactos.sort()

    intentos = []
    for n, (f, i, fz) in enumerate(contactos):
        fin = contactos[n + 1][1] if n + 1 < len(contactos) else len(frames)
        seg = range(i, min(fin, len(frames)))
        if not seg:
            continue
        i_apex = min(seg, key=lambda j: ys[j])
        subida = ys[i] - ys[i_apex]
        vuelo_f = frames[i_apex] - frames[i]
        if subida < SUBIDA_MIN_PX or vuelo_f < VUELO_MIN_F:
            continue
        intentos.append({
            "f_contacto": f, "t_contacto": f / fps,
            "f_apex": frames[i_apex],
            "y_contacto": round(ys[i], 1),
            "y_apex": round(ys[i_apex], 1),
            "subida_px": round(subida, 1),
            "t_subida_s": round(vuelo_f / fps, 2),
            "deriva_x_px": round(xs[i_apex] - xs[i], 1),
            "pico_fuera": ys[i_apex] < BORDE_SUP_PX,
            "arco": [(frames[j], round(xs[j], 1), round(ys[j], 1))
                     for j in range(max(0, i - int(fps * 0.4)),
                                    min(len(frames), i_apex + int(fps * 0.6)))],
        })
    return intentos


def detectar_intentos(dets, fps, ancho_img, sps):
    """Pistas continuas → contactos por pista → intentos numerados."""
    todos = []
    for pista in tracklets(dets, ancho_img):
        todos.extend(_intentos_en_pista(pista, fps, sps))
    todos.sort(key=lambda i: i["f_contacto"])
    for n, i in enumerate(todos, 1):
        i["n"] = n
    return todos


def separar_salto(intentos):
    """1D 2-medias sobre y_contacto (px, y crece hacia abajo: contacto en
    salto = y MENOR). Solo se declara si la brecha entre clusters es real."""
    if len(intentos) < 4:
        return None
    ys = sorted(i["y_contacto"] for i in intentos)
    brechas = [(ys[k + 1] - ys[k], k) for k in range(len(ys) - 1)]
    brecha, k = max(brechas)
    if brecha < 25:            # <25 px de separación: no se distingue aún
        return None
    # cluster degenerado (uno de los grupos casi vacío) = la separación
    # no describe salto-vs-parada sino un outlier — no se declara. En la
    # sesión real del 08-16 salió "106 salto / 1 parada": mentira útil
    # para nadie. La separación solo tiene sentido con una jugadora fija.
    n_chico = min(k + 1, len(ys) - k - 1)
    if n_chico < max(3, int(0.15 * len(ys))):
        return None
    corte = (ys[k] + ys[k + 1]) / 2
    for i in intentos:
        i["salto"] = i["y_contacto"] < corte
    base = float(np.median([i["y_contacto"] for i in intentos if not i["salto"]]))
    for i in intentos:
        i["gana_px"] = round(base - i["y_contacto"], 1) if i["salto"] else 0.0
    return {"corte_y": round(corte, 1), "base_parada_y": round(base, 1),
            "n_salto": sum(1 for i in intentos if i["salto"]),
            "n_parada": sum(1 for i in intentos if not i["salto"])}


def cortar_webp(video, t0, dur, destino, ancho=480, hdr=False):
    vf = (TONEMAP + "," if hdr else "") + f"fps=8,scale={ancho}:-2"
    subprocess.run(
        ["ffmpeg", "-y", "-ss", f"{max(0, t0):.3f}", "-i", str(video),
         "-t", f"{dur:.3f}", "-vf", vf,
         "-loop", "0", "-q:v", "55", str(destino)], capture_output=True)


def still_arco(video, intento, fps, destino, ancho=720, hdr=False):
    """Fotograma del contacto con el arco completo dibujado encima."""
    t = intento["t_contacto"]
    tmp = destino.with_suffix(".png")
    cmd = ["ffmpeg", "-y", "-ss", f"{t:.3f}", "-i", str(video)]
    if hdr:
        cmd += ["-vf", TONEMAP]
    subprocess.run(cmd + ["-frames:v", "1", str(tmp)], capture_output=True)
    im = Image.open(tmp).convert("RGB")
    d = ImageDraw.Draw(im)
    pts = [(x, y) for _, x, y in intento["arco"]]
    if len(pts) > 1:
        d.line(pts, fill=(80, 220, 255), width=4)
    fx, fy = next(((x, y) for f, x, y in intento["arco"]
                   if f == intento["f_contacto"]), pts[0])
    d.ellipse([fx - 9, fy - 9, fx + 9, fy + 9], outline=(255, 230, 0), width=4)
    im.thumbnail((ancho, ancho * 3))
    im.save(destino, quality=85)
    tmp.unlink(missing_ok=True)


def svg_progresion(intentos, sep):
    """Barras: altura del contacto por intento (naranja=salto, gris=parada)."""
    if not intentos:
        return ""
    W, H, M = 640, 180, 24
    ymin = min(i["y_apex"] for i in intentos)
    ymax = max(i["y_contacto"] for i in intentos)

    def sy(y):   # y de imagen (abajo=grande) -> y de svg (arriba chico)
        if ymax == ymin:
            return H - M
        return M + (y - ymin) / (ymax - ymin) * (H - 2 * M)

    bw = max(6, (W - 2 * M) // max(len(intentos), 1) - 6)
    partes = [f'<svg viewBox="0 0 {W} {H}" style="width:100%;background:#161616;border-radius:10px">']
    if sep:
        yc = sy(sep["corte_y"])
        partes.append(f'<line x1="0" y1="{yc:.0f}" x2="{W}" y2="{yc:.0f}" '
                      'stroke="#555" stroke-dasharray="6 4"/>')
    for k, i in enumerate(intentos):
        x = M + k * ((W - 2 * M) // max(len(intentos), 1))
        y1, y2 = sy(i["y_contacto"]), sy(i["y_apex"])
        color = "#ff9f43" if i.get("salto") else "#8a8a8a"
        partes.append(f'<line x1="{x + bw / 2:.0f}" y1="{y1:.0f}" '
                      f'x2="{x + bw / 2:.0f}" y2="{y2:.0f}" stroke="{color}" '
                      'stroke-width="3" opacity="0.5"/>')
        partes.append(f'<circle cx="{x + bw / 2:.0f}" cy="{y1:.0f}" r="6" fill="{color}"/>')
        partes.append(f'<circle cx="{x + bw / 2:.0f}" cy="{y2:.0f}" r="3" fill="#4cd7ff"/>')
    partes.append("</svg>")
    return "".join(partes)


PLANTILLA = """<!doctype html><html lang="es"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITULO__</title><style>
body{margin:0;background:#0d0d0d;color:#f0f0f0;font:16px/1.5 system-ui,sans-serif}
main{padding:14px;max-width:680px;margin:0 auto}
h1{font-size:20px}h2{font-size:16px;color:#ffd591;margin-top:26px}
img{width:100%;border-radius:10px;display:block;background:#000}
.chips{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0 4px;font-size:13px}
.chip{background:#1e1e1e;padding:4px 10px;border-radius:99px}
.salto{background:#5a3a00;color:#ffd591}.parada{background:#2a2a2a}
.avisa{background:#5a1a1a;color:#ffb3b3}
.tarjeta{margin:22px 0;padding-bottom:14px;border-bottom:1px solid #262626}
.nota{color:#8a8a8a;font-size:13px;margin-top:6px}
.pie{color:#8a8a8a;font-size:12.5px;margin-top:26px;border-top:1px solid #262626;padding-top:12px}
</style></head><body><main>
<h1>__TITULO__</h1>
<div class="nota">__RESUMEN__</div>
<h2>Progresión de la sesión (cada punto = un intento; naranja = con salto,
gris = parada; punto azul = pico del balón; más ARRIBA = mejor)</h2>
__SVG__
__TARJETAS__
<div class="pie">Sin calibración de cancha: todas las alturas son relativas
a la propia sesión (la línea punteada separa contactos en salto de
contactos parada). La física es del balón medida por CLARA; la forma
(manos, codos, muñecas) la juzga tu coach sobre los clips — este cuaderno
no opina de eso. Generado por cuaderno_setter.py.</div>
</main></body></html>"""

TARJETA = """<div class="tarjeta"><h2>Intento __N__ · t=__T__s</h2>
<img src="data:image/webp;base64,__WEBP__" alt="">
<div class="chips">__CHIPS__</div>
<img src="data:image/jpeg;base64,__STILL__" alt="" style="margin-top:8px">
</div>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--inicio", type=float, default=None)
    ap.add_argument("--fin", type=float, default=None)
    ap.add_argument("--salida", default=str(RAIZ / "scratchpad/cuaderno"))
    ap.add_argument("--titulo", default="Cuaderno de acomodos")
    ap.add_argument("--umbral", type=float, default=0.5)
    ap.add_argument("--fps-trabajo", type=float, default=30,
                    help="fps de la copia de detección (los clips de repaso "
                         "salen del video completo)")
    ap.add_argument("--stride", type=int, default=2,
                    help="submuestreo del detector (2 = mitad de inferencias)")
    a = ap.parse_args()

    video = Path(a.video)
    salida = Path(a.salida)
    salida.mkdir(parents=True, exist_ok=True)
    fps_orig, W, H, HDR = ffprobe_fps(video)
    print(f"video {W}x{H} @ {fps_orig:.2f} fps" +
          (" · HDR detectado (clips de entrega tonemapeados)" if HDR else ""))

    # copia para CORTES (recorte a fps completo) y copia para DETECCIÓN
    # (fps reducido: el arco de un acomodo dura ~1s, no necesita 60 fps)
    trabajo = video
    if a.inicio is not None or a.fin is not None:
        trabajo = salida / "_recorte.mp4"
        cmd = ["ffmpeg", "-y"]
        if a.inicio:
            cmd += ["-ss", str(a.inicio)]
        cmd += ["-i", str(video)]
        if a.fin:
            cmd += ["-t", str((a.fin or 0) - (a.inicio or 0))]
        cmd += ["-c:v", "libx264", "-crf", "20", "-an", str(trabajo)]
        subprocess.run(cmd, capture_output=True)
        print("recorte listo")

    fps = min(a.fps_trabajo, fps_orig)
    deteccion = salida / "_deteccion.mp4"
    subprocess.run(["ffmpeg", "-y", "-i", str(trabajo), "-vf", f"fps={fps}",
                    "-c:v", "libx264", "-crf", "24", "-an", str(deteccion)],
                   capture_output=True)
    fps_efectivo = fps / a.stride
    print(f"detección a {fps:.0f} fps · stride {a.stride} "
          f"(~{fps_efectivo:.0f} muestras/s)")

    cache = salida / "_dets.json"
    if cache.exists():
        dets = [tuple(d) for d in json.loads(cache.read_text())]
        print(f"detecciones desde caché: {len(dets)}")
    else:
        t0 = time.time()
        dets = trayectoria(deteccion, a.umbral, stride=a.stride)
        cache.write_text(json.dumps(dets))
        print(f"trayectoria: {len(dets)} detecciones en {time.time() - t0:.0f}s")

    intentos = detectar_intentos(dets, fps, W, sps=fps / a.stride)
    sep = separar_salto(intentos)
    print(f"intentos: {len(intentos)}" +
          (f" · salto {sep['n_salto']} / parada {sep['n_parada']}" if sep
           else " · salto-vs-parada: no separable aún"))

    tarjetas = []
    for i in intentos:
        wpath = salida / f"i{i['n']:02d}.webp"
        dur = (i["f_apex"] - i["f_contacto"]) / fps + 1.1
        cortar_webp(trabajo, i["t_contacto"] - 0.6, dur, wpath, hdr=HDR)
        spath = salida / f"i{i['n']:02d}_arco.jpg"
        still_arco(trabajo, i, fps, spath, hdr=HDR)
        chips = []
        if sep:
            chips.append('<span class="chip salto">CON SALTO · contacto '
                         f'+{i["gana_px"]:.0f}px</span>' if i["salto"]
                         else '<span class="chip parada">parada</span>')
        chips.append(f'<span class="chip">sube {i["subida_px"]:.0f}px '
                     f'en {i["t_subida_s"]}s</span>')
        chips.append(f'<span class="chip">deriva {i["deriva_x_px"]:+.0f}px</span>')
        if i["pico_fuera"]:
            chips.append('<span class="chip avisa">pico FUERA de cuadro</span>')
        tarjetas.append(
            TARJETA.replace("__N__", str(i["n"]))
            .replace("__T__", f"{i['t_contacto']:.1f}")
            .replace("__WEBP__", base64.b64encode(wpath.read_bytes()).decode())
            .replace("__STILL__", base64.b64encode(spath.read_bytes()).decode())
            .replace("__CHIPS__", "".join(chips)))

    resumen = (f"{len(intentos)} intentos detectados · video {W}×{H} @ "
               f"{fps:.0f} fps")
    if sep:
        resumen += (f" · {sep['n_salto']} con salto / {sep['n_parada']} "
                    "parada — la ganancia de altura del salto está en cada "
                    "tarjeta naranja")
    html = (PLANTILLA.replace("__TITULO__", a.titulo)
            .replace("__RESUMEN__", resumen)
            .replace("__SVG__", svg_progresion(intentos, sep))
            .replace("__TARJETAS__", "".join(tarjetas)))
    out = salida / "cuaderno.html"
    out.write_text(html, encoding="utf-8")
    (salida / "intentos.json").write_text(
        json.dumps({"fps": fps, "intentos": intentos, "separacion": sep},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"cuaderno: {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
