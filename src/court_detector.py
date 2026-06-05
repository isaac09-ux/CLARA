"""
court_detector.py — Esquinas de cancha por CONSENSO de 3 etapas
================================================================
SAM3 (Meta) + detección de LÍNEAS + juez QwenVL.

Tres detectores independientes que se vigilan entre sí, en vez de confiar en
uno solo (la lección del E2E: SAM solo, en un gym de madera corrida, segmenta
el piso ENTERO con toda confianza):

  Etapa 1 — SAM3 (facebook/sam3, pesos gateados; default
            C:/Users/isaac/Downloads/sam3.pt): segmenta el PISO por prompt de
            texto y ajusta un cuadrilátero. Fuerte en gimnasios multiuso donde
            las líneas pintadas de basket envenenan a los métodos por líneas.
  Etapa 2 — LÍNEAS (Hough sobre realce de líneas blancas): agrupa los
            segmentos en 2 orientaciones, toma las líneas EXTREMAS de cada
            grupo y sus intersecciones son las esquinas. Fuerte justo donde
            SAM falla: madera corrida con líneas de cancha nítidas.
  Etapa 3 — JUEZ QwenVL (qwen3-vl:235b vía Ollama Cloud — verificado
            disponible en el plan actual): cuando las etapas DISCREPAN, ve el
            frame con ambos candidatos dibujados (A=rojo SAM, B=azul líneas)
            y arbitra. Opcional: sin OLLAMA_API_KEY el consenso decide por
            score de alineación.

CONSENSO (la parte honesta):
  - Cada candidato se PUNTÚA con line_alignment (¿las líneas interiores
    proyectadas caen sobre bordes reales? — señal que NO se usó para fitear).
  - Si los candidatos COINCIDEN (distancia media de esquinas < tolerancia),
    se promedian ponderados por score: acuerdo entre métodos independientes
    es la mejor señal de acierto.
  - Si DISCREPAN: arbitra el juez (si hay); si no, gana el mayor score.
  - El resultado final debe superar min_score o se devuelve None — este
    módulo prefiere fallar claro a emitir una cal basura en silencio.

Adaptaciones deliberadas respecto a la receta original (YouTube):
  - `segment-anything` (SAM1 de Meta) → SAM3 vía ultralytics: es lo que CLARA
    ya tiene cableado y los pesos gateados ya están descargados.
  - Qwen-VL local (transformers+accelerate) → qwen3-vl:235b vía Ollama Cloud:
    esta máquina es torch-CPU; un VLM local de ese tamaño es inviable, y el
    plan de Ollama del proyecto ya incluye el modelo.

Uso:
    python src/court_detector.py video.mp4 --out cal_consensus.json --qc qc.jpg
    python src/court_detector.py video.mp4 --no-judge          # sin VLM
    python clara.py video.mp4 --calibration cal_consensus.json ...

API:
    detect_court_corners(frame, segmenter, ...) -> dict | None
    auto_calibrate_consensus(video_path, ...)   -> cal dict | None (puente CLARA)
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

# Reuso deliberado de la geometría YA validada del backend SAM:
# CourtSegmenter (SAM3), quad_from_mask, order_quad, line_alignment y la
# convención canónica. Este módulo añade la etapa de líneas y el consenso.
from sam_court_calibration import (CANONICAL_CORNERS, COURT_L, COURT_W,
                                   CourtSegmenter, line_alignment,
                                   order_quad, quad_from_mask)

# Modelo del juez/proponente, por HOST (verificado contra la API 2026-06):
#   - CLOUD (ollama.com): el ÚNICO de visión que el plan actual permite es
#     qwen3-vl:235b (qwen2.5vl NO existe en cloud — 404 en todas las
#     variantes probadas).
#   - LOCAL (localhost): gemma4:e2b — multimodal, ya descargado en esta
#     máquina y el único tamaño que corre razonable en CPU puro (Ryzen 5
#     5625U: la Vega 7 por Vulkan es 3-4× MÁS LENTA que la CPU para LLM,
#     así que el juez local va en CPU).
# Override siempre disponible con --judge-model.
DEFAULT_JUDGE_MODEL_CLOUD = "qwen3-vl:235b"
DEFAULT_JUDGE_MODEL_LOCAL = "gemma4:e2b"


def _es_host_local(host):
    """¿Este host de Ollama es la propia máquina? Reconoce las formas comunes
    de loopback — '127.0.0.1' NO contiene 'localhost' (bug medido: con
    --judge-host http://127.0.0.1:11434 el juez moría en silencio sin API key
    y, con key, mandaba el modelo CLOUD al servidor local)."""
    h = (host or "").lower()
    return any(x in h for x in ("localhost", "127.0.0.1", "::1", "0.0.0.0"))


def _resolver_modelo_juez(model, host):
    """Modelo explícito gana; si no, el default según el host activo."""
    if model:
        return model
    h = host or os.environ.get("OLLAMA_HOST") or ""
    return (DEFAULT_JUDGE_MODEL_LOCAL if _es_host_local(h)
            else DEFAULT_JUDGE_MODEL_CLOUD)
# Tolerancia de ACUERDO entre etapas: distancia media de esquinas como
# fracción del ancho del frame. 4% de 1280 px ≈ 51 px — dos métodos
# independientes a <4% están viendo la misma cancha.
ACUERDO_TOL_FRAC = 0.04
MIN_SCORE_DEFAULT = 0.45      # mismo umbral honesto que auto_calibrate_sam
# Zona GRIS del veto: el validador VLM solo puede bloquear una cal cuyo score
# esté en [min_score, VETO_SCORE_UMBRAL). Con score fuerte la GEOMETRÍA manda
# y el veto se degrada a advertencia — medido en vivo: gemma4:e2b vetó en
# falso un quad 0.787 visualmente correcto ("la imagen no contiene
# información geométrica"). El VLM desempata casos dudosos; no manda sobre
# evidencia geométrica fuerte.
VETO_SCORE_UMBRAL = 0.60


# ---------------------------------------------------------------------------
# Pesos SAM3
# ---------------------------------------------------------------------------
def resolver_pesos_sam(weights=None):
    """Encuentra sam3.pt: argumento → $CLARA_SAM3_WEIGHTS → ./sam3.pt →
    ~/Downloads/sam3.pt (donde el usuario los tiene descargados)."""
    candidatos = [weights, os.environ.get("CLARA_SAM3_WEIGHTS"),
                  "sam3.pt", str(Path.home() / "Downloads" / "sam3.pt")]
    for c in candidatos:
        if c and Path(c).exists():
            return str(c)
    raise FileNotFoundError(
        "No encontré los pesos sam3.pt (gateados, repo facebook/sam3). "
        "Pásalos con --weights o exporta CLARA_SAM3_WEIGHTS.")


# ---------------------------------------------------------------------------
# Geometría compartida
# ---------------------------------------------------------------------------
def _reordenar_por_posicion(corners):
    """[TL,TR,BR,BL] por POSICIÓN en imagen (suma/diferencia) — idéntico al
    reorden de auto_calibrate_sam, para compartir convención canónica.

    Si suma/diferencia asignan el MISMO punto a dos roles (quad muy sesgado —
    medido en vivo: trapecio de etapa_lineas con área 472k px² colapsaba a
    [P0,P2,P2,P0] con área 0 y score -1), cae al orden ANGULAR alrededor del
    centro, que siempre produce un polígono simple, rotado para que el primer
    punto sea el de menor suma (TL)."""
    c = np.asarray(corners, np.float32).reshape(4, 2)
    s = c.sum(1)
    d = c[:, 0] - c[:, 1]
    idx = [int(np.argmin(s)), int(np.argmax(d)),
           int(np.argmax(s)), int(np.argmin(d))]
    if len(set(idx)) == 4:
        return c[idx]
    ctr = c.mean(0)
    ang = np.arctan2(c[:, 1] - ctr[1], c[:, 0] - ctr[0])
    o = c[np.argsort(ang)]
    # El orden angular garantiza polígono simple, pero NO que los roles sean
    # coherentes: exigir sanidad de perspectiva (fondo ARRIBA del frente,
    # izquierda a la IZQUIERDA de derecha) en alguna rotación — si ninguna
    # la cumple, devolver el colapso clásico: score -1 y el candidato se
    # descarta (fallar claro vale más que una homografía rotada).
    for k in range(4):
        r = np.roll(o, -k, axis=0)
        if (r[0][1] < r[3][1] and r[1][1] < r[2][1]
                and r[0][0] < r[1][0] and r[3][0] < r[2][0]):
            return r
    return c[idx]


def score_esquinas(frame, corners):
    """Score de alineación [0,1] CONSCIENTE DE ESCALA. -1 si degenerada.

    Base: ¿las líneas INTERIORES de la cancha FIVB proyectadas por la
    homografía del candidato caen sobre bordes reales? (señal honesta: las
    interiores no se usaron para fitear). PERO un cuadrilátero CHICO concentra
    sus líneas en una zona densa de bordes (red, jugadoras) y puntúa alto de
    chiripa — medido en vivo: un quad angosto pegado a la RED dio 0.915. Por
    eso el score se atenúa con el área: una cancha real ocupa una fracción
    importante del frame.
    """
    h, w = frame.shape[:2]
    try:
        ordered = _reordenar_por_posicion(corners)
        H = cv2.getPerspectiveTransform(ordered,
                                        CANONICAL_CORNERS.astype(np.float32))
        if not np.all(np.isfinite(H)) or abs(np.linalg.det(H)) < 1e-9:
            return -1.0
        H_c2i = np.linalg.inv(H)
    except (cv2.error, np.linalg.LinAlgError):
        return -1.0
    interior = float(line_alignment(frame, H_c2i).get("interior", 0.0))
    area_frac = _area_quad(ordered) / float(w * h)
    factor = min(1.0, (area_frac / 0.15) ** 1.5)
    return interior * factor


def _area_quad(corners):
    c = np.asarray(corners, np.float64).reshape(4, 2)
    return 0.5 * abs(sum(c[i][0] * c[(i + 1) % 4][1]
                         - c[(i + 1) % 4][0] * c[i][1] for i in range(4)))


def _extension_plausible(corners, w, h, min_area_frac=0.05):
    """Gates compartidos de '¿esto PUEDE ser una cancha filmada?': dentro del
    frame extendido, área mínima y extensión real (una cancha cubre la mayor
    parte del ancho — el quad angosto de la RED motivó este gate). Los usan la
    etapa de líneas Y las esquinas propuestas por Qwen. (ok, motivo)."""
    c = np.asarray(corners, np.float64).reshape(4, 2)
    m = 0.35
    if not ((c[:, 0] > -m * w).all() and (c[:, 0] < (1 + m) * w).all()
            and (c[:, 1] > -m * h).all() and (c[:, 1] < (1 + m) * h).all()):
        return False, "esquinas fuera del frame extendido"
    # Quad ASTILLA (medido en vivo): dos esquinas a ~7px porque las líneas
    # "extremas" de un grupo convergen — el área shoelace pasa el gate pero
    # no hay 4 esquinas reales. Una cancha filmada tiene sus esquinas a una
    # fracción apreciable de la diagonal del frame.
    min_sep = 0.04 * float(np.hypot(w, h))
    for i in range(4):
        for j in range(i + 1, 4):
            if float(np.linalg.norm(c[i] - c[j])) < min_sep:
                return False, "esquinas casi duplicadas (quad astilla)"
    if _area_quad(c) < min_area_frac * w * h:
        return False, "area del cuadrilatero demasiado chica"
    ancho = float(c[:, 0].max() - c[:, 0].min())
    alto = float(c[:, 1].max() - c[:, 1].min())
    if ancho < 0.45 * w or alto < 0.20 * h:
        return False, (f"extension implausible para cancha "
                       f"({ancho:.0f}x{alto:.0f}px — ¿la red?)")
    # Banda DIAGONAL (medido en vivo: un trapecio sesgado sobre gradas/red
    # puntuaba 0.800 de chiripa): en una cancha FILMADA el borde del fondo se
    # solapa horizontalmente con el del frente — la perspectiva encoge el
    # fondo DENTRO del frente. Un quad cuyo borde superior no pisa el rango x
    # del inferior es una banda diagonal, no una cancha.
    r = _reordenar_por_posicion(c)
    top_lo, top_hi = sorted((float(r[0][0]), float(r[1][0])))
    bot_lo, bot_hi = sorted((float(r[3][0]), float(r[2][0])))
    solape = min(top_hi, bot_hi) - max(top_lo, bot_lo)
    if solape < 0.15 * min(top_hi - top_lo, bot_hi - bot_lo):
        return False, "bordes fondo/frente sin solape horizontal (banda diagonal)"
    return True, ""


# ---------------------------------------------------------------------------
# Etapa 1 — SAM3
# ---------------------------------------------------------------------------
def etapa_sam(frame, segmenter,
              prompts=("volleyball court", "court floor",
                       "wooden indoor sports floor", "playing court")):
    """Esquinas según SAM3 (segmentación del piso por prompt).

    Devuelve (corners, diag, mask). La MÁSCARA cruda (la "semilla" de SAM) se
    conserva porque el juez VLM la usa como evidencia: ver el área segmentada
    le permite juzgar si SAM se desbordó (piso entero) o acertó la cancha.
    """
    diag = {"etapa": "sam3"}
    # PID en el nombre: dos procesos de CLARA a la vez no se pisan el frame
    tmp = os.path.join(tempfile.gettempdir(),
                       f"clara_consensus_frame_{os.getpid()}.jpg")
    try:
        cv2.imwrite(tmp, frame)
        mask = segmenter.court_mask(tmp, prompts, image=frame)
    except Exception as e:                               # noqa: BLE001
        diag["error"] = f"{type(e).__name__}: {e}"
        return None, diag, None
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    corners, qdiag = quad_from_mask(mask)
    diag.update(qdiag or {})
    return ((None if corners is None else np.asarray(corners, np.float32)),
            diag, mask)


# ---------------------------------------------------------------------------
# Etapa 2 — Líneas
# ---------------------------------------------------------------------------
def _realzar_lineas(frame):
    """Realza las líneas CLARAS de la cancha: top-hat morfológico (líneas =
    trazos delgados más brillantes que la madera) + Canny."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k)
    blur = cv2.GaussianBlur(tophat, (5, 5), 0)
    return cv2.Canny(blur, 40, 120)


def _dos_orientaciones(lines):
    """Parte los segmentos de Hough en 2 grupos de orientación (k-means 1D
    circular sobre el ángulo mod 180°, inicializado en los 2 picos)."""
    angs = np.array([np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180.0
                     for x1, y1, x2, y2 in lines])
    # init: pico dominante y el ángulo más lejano a él (distancia circular)
    c0 = float(np.median(angs))

    def dcirc(a, b):
        d = np.abs(a - b) % 180.0
        return np.minimum(d, 180.0 - d)

    c1 = float(angs[np.argmax(dcirc(angs, c0))])
    for _ in range(8):
        g0 = dcirc(angs, c0) <= dcirc(angs, c1)
        if g0.all() or (~g0).all():
            break
        c0, c1 = float(np.median(angs[g0])), float(np.median(angs[~g0]))
    g0 = dcirc(angs, c0) <= dcirc(angs, c1)
    return [np.where(g0)[0], np.where(~g0)[0]]


def _linea_inf(x1, y1, x2, y2):
    """Recta homogénea ax+by+c=0 (normalizada y con SIGNO canónico) por dos
    puntos. El signo canónico importa: Hough entrega los extremos del segmento
    en cualquier orden y sin normalizar, la MISMA línea física sale con ±off
    y el bucketing por offset no la reconoce."""
    l = np.cross([x1, y1, 1.0], [x2, y2, 1.0])
    n = np.hypot(l[0], l[1])
    if n <= 1e-9:
        return None
    l = l / n
    if l[2] < 0 or (l[2] == 0 and (l[1] < 0 or (l[1] == 0 and l[0] < 0))):
        l = -l
    return l


def _interseccion(l1, l2):
    p = np.cross(l1, l2)
    if abs(p[2]) < 1e-9:
        return None
    return np.array([p[0] / p[2], p[1] / p[2]], np.float32)


def etapa_lineas(frame, min_area_frac=0.05):
    """Esquinas según la ESTRUCTURA DE LÍNEAS de la cancha. (corners, diag).

    Hough sobre el realce de líneas blancas → 2 grupos de orientación
    (bandas vs fondos, en perspectiva) → de cada grupo, las 2 líneas EXTREMAS
    (mayor/menor distancia firmada al centro de la imagen, ponderando largo)
    → sus 4 intersecciones son las esquinas candidatas.
    """
    h, w = frame.shape[:2]
    diag = {"etapa": "lineas"}
    edges = _realzar_lineas(frame)
    segs = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60,
                           minLineLength=int(w * 0.12), maxLineGap=25)
    if segs is None or len(segs) < 4:
        diag["error"] = f"pocas lineas ({0 if segs is None else len(segs)})"
        return None, diag
    segs = segs.reshape(-1, 4).astype(np.float64)
    diag["n_segmentos"] = int(len(segs))

    grupos = _dos_orientaciones(segs)
    if min(len(g) for g in grupos) < 2:
        diag["error"] = "un grupo de orientacion con <2 lineas"
        return None, diag

    cx, cy = w / 2.0, h / 2.0
    extremas = []   # [(linea_min, linea_max) por grupo]
    for g in grupos:
        mejores = {}
        for i in g:
            x1, y1, x2, y2 = segs[i]
            l = _linea_inf(x1, y1, x2, y2)
            if l is None:
                continue
            off = float(l[0] * cx + l[1] * cy + l[2])   # dist firmada al centro
            largo = float(np.hypot(x2 - x1, y2 - y1))
            # bucket por offset (20 px): fusiona segmentos de la MISMA línea
            # física y se queda con el más largo (el más confiable)
            b = int(round(off / 20.0))
            if b not in mejores or largo > mejores[b][1]:
                mejores[b] = (l, largo, off)
        if len(mejores) < 2:
            diag["error"] = "grupo sin 2 lineas fisicas distintas"
            return None, diag
        cand = sorted(mejores.values(), key=lambda t: t[2])
        extremas.append((cand[0][0], cand[-1][0]))

    pts = []
    for la in extremas[0]:
        for lb in extremas[1]:
            p = _interseccion(la, lb)
            if p is None:
                diag["error"] = "lineas paralelas entre grupos"
                return None, diag
            pts.append(p)
    corners = order_quad(np.array(pts, np.float64))

    ok, motivo = _extension_plausible(corners, w, h, min_area_frac)
    if not ok:
        diag["error"] = motivo
        return None, diag
    return corners.astype(np.float32), diag


# ---------------------------------------------------------------------------
# Etapa 3 — Juez QwenVL (Ollama Cloud)
# ---------------------------------------------------------------------------
def _overlay_candidatos(frame, cand_a, cand_b, final=None, scores=None,
                        propuesta=None, alpha=0.55):
    """Frame con los candidatos dibujados: A=ROJO (SAM3), B=AZUL (líneas),
    final=VERDE, propuesta VLM no adoptada=AMARILLO (guía para el asistido).
    Es lo que ve el juez y lo que se guarda como QC.

    Las LÍNEAS van semitransparentes (alpha): pintadas "sobre el piso", no
    encima de los cuerpos — feedback de la entrenadora: una línea opaca
    cruzando a las jugadoras se lee como error. Las etiquetas (texto) sí van
    opacas: son anotación, no piso."""
    out = frame.copy()
    capa = frame.copy()
    quads = [(cand_a, (0, 0, 255), "A"),
             (cand_b, (255, 80, 0), "B"),
             (propuesta, (0, 220, 230), "VLM?"),
             (final, (0, 220, 0), "FINAL")]
    for c, color, _tag in quads:
        if c is None:
            continue
        pts = _reordenar_por_posicion(c).astype(int)
        cv2.polylines(capa, [pts.reshape(-1, 1, 2)], True, color, 3)
    out = cv2.addWeighted(capa, alpha, out, 1.0 - alpha, 0)
    for c, color, tag in quads:
        if c is None:
            continue
        pts = _reordenar_por_posicion(c).astype(int)
        cv2.putText(out, tag, tuple(pts[0] + np.array([6, -8])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    if scores:
        cv2.putText(out, f"A(sam)={scores.get('A', -1):.2f}  "
                         f"B(lineas)={scores.get('B', -1):.2f}",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return out


def _overlay_cuadricula(img, paso=100):
    """Cuadrícula tenue con coordenadas en los bordes. Ancla las COORDENADAS
    que Qwen propone: un VLM apunta mucho mejor cuando ve la regla."""
    out = img.copy()
    h, w = out.shape[:2]
    gris = (170, 170, 170)
    for x in range(paso, w, paso):
        cv2.line(out, (x, 0), (x, h), gris, 1, cv2.LINE_AA)
        cv2.putText(out, str(x), (x + 3, 16), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, gris, 1)
    for y in range(paso, h, paso):
        cv2.line(out, (0, y), (w, y), gris, 1, cv2.LINE_AA)
        cv2.putText(out, str(y), (4, y - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, gris, 1)
    return out


def _overlay_semilla(frame, mask):
    """La SEMILLA de SAM como evidencia visual: el área segmentada en AMARILLO
    translúcido sobre el frame, con su contorno. Es la imagen 2 del juez."""
    out = frame.copy()
    amarillo = np.zeros_like(out)
    amarillo[:, :] = (0, 220, 230)
    m3 = (mask > 0)
    out[m3] = cv2.addWeighted(out, 0.55, amarillo, 0.45, 0)[m3]
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8),
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, (0, 220, 230), 2)
    cv2.putText(out, "SEMILLA SAM (area segmentada)", (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return out


JUEZ_PROMPT = """Eres parte del EQUIPO de deteccion de canchas de voleibol:
ademas de juzgar, APORTAS tu propia lectura. Recibes EVIDENCIA del mismo
gimnasio (la imagen mide {w}x{h} px y trae una cuadricula con coordenadas
cada 100 px para que apuntes con precision):
- Imagen 1: el frame con DOS cuadrilateros candidatos a ser el contorno EXACTO
  de la cancha de voleibol (area de juego 9x18 m):
    Candidato A en ROJO (lo propuso un segmentador del piso, SAM)
    Candidato B en AZUL (lo propuso un detector de lineas)
- Imagen 2 (si esta): la SEMILLA de SAM — en amarillo el area que el
  segmentador cree que es la cancha. Usala para juzgar si A se DESBORDO
  (piso/gimnasio entero) o acerto el area de juego.
- Imagen 3 (si esta): OTRO momento del mismo video, sin marcas — contexto de
  juego: donde se mueven las jugadoras y donde esta la red. La cancha real es
  donde ocurre el juego.
TU DOBLE TRABAJO:
1. JUEZ: decide cual candidato sigue MEJOR las lineas reales de la cancha de
   voleibol (no la cancha de basket, no el piso completo, no la red, no las
   gradas). Si NINGUNO la delimita, responde "ninguno" — un mal candidato
   contamina todo el analisis.
2. EQUIPO: da TU lectura de las 4 esquinas de la cancha en pixeles usando la
   cuadricula (orden: lejana-izquierda, lejana-derecha, cercana-derecha,
   cercana-izquierda). Si las lineas no se ven con claridad suficiente,
   pon null — una propuesta inventada es peor que ninguna. Tu propuesta se
   VERIFICARA contra las lineas reales igual que las de los demas.
Responde UNICAMENTE un objeto JSON:
{{"ganador": "A" | "B" | "empate" | "ninguno", "confianza": 0.0-1.0,
 "razon": "una frase concreta",
 "esquinas": [[x,y],[x,y],[x,y],[x,y]] | null}}"""


def juez_qwen(frame, cand_a, cand_b, scores, model=None,
              host=None, api_key=None, mask_sam=None, frame_contexto=None):
    """Le muestra la evidencia a qwen3-vl y devuelve el veredicto
    {'ganador','confianza','razon'} o None si el juez no está disponible
    (sin key, error de red, JSON ilegible) — el consenso degrada a decidir
    por score, nunca se cae por el juez.

    Evidencia (las extras son opcionales y mejoran el juicio):
      1. frame con ambos candidatos dibujados
      2. mask_sam: la semilla del segmentador (amarillo translúcido)
      3. frame_contexto: otro momento del video, crudo (dónde fluye el juego)
    """
    from clara_reason import DEFAULT_CLOUD_HOST, ollama_chat
    api_key = api_key or os.environ.get("OLLAMA_API_KEY")
    host = host or os.environ.get("OLLAMA_HOST") or DEFAULT_CLOUD_HOST
    if not api_key and not _es_host_local(host):
        return None
    # Sin esto, model=None viaja tal cual en el payload y Ollama responde
    # error → el juez moría en silencio con los defaults (bug medido).
    model = _resolver_modelo_juez(model, host)
    tdir = tempfile.gettempdir()
    rutas = []

    def _guardar(img, nombre):
        p = os.path.join(tdir, nombre)
        cv2.imwrite(p, img)
        rutas.append(p)

    try:
        h, w = frame.shape[:2]
        pid = os.getpid()   # PID: dos procesos de CLARA no se pisan los jpg
        _guardar(_overlay_cuadricula(
            _overlay_candidatos(frame, cand_a, cand_b, scores=scores)),
            f"clara_juez_overlay_{pid}.jpg")
        if mask_sam is not None:
            _guardar(_overlay_semilla(frame, mask_sam),
                     f"clara_juez_semilla_{pid}.jpg")
        if frame_contexto is not None:
            _guardar(frame_contexto, f"clara_juez_contexto_{pid}.jpg")
        raw = ollama_chat(host, api_key, model,
                          [{"role": "user",
                            "content": JUEZ_PROMPT.format(w=w, h=h)}],
                          images=rutas)
        return _parse_veredicto(raw)
    except SystemExit as e:        # ollama_chat usa SystemExit para errores API
        print(f"[consenso] ⚠ juez no disponible ({e}); decido por score.",
              file=sys.stderr)
        return None
    except Exception as e:                              # noqa: BLE001
        print(f"[consenso] ⚠ juez falló ({type(e).__name__}: {e}); "
              "decido por score.", file=sys.stderr)
        return None
    finally:
        for p in rutas:
            try:
                os.remove(p)
            except OSError:
                pass


PROPUESTA_PROMPT = """Eres un detector experto de canchas de voleibol. La
imagen 1 mide {w}x{h} px y trae una cuadricula con coordenadas cada 100 px.
La imagen 2 (si esta) es otro momento del mismo video — el contexto de juego:
la cancha real es donde se mueven las jugadoras y esta la red.
Da las 4 esquinas del area de juego de voleibol (9x18 m) en pixeles, usando
la cuadricula como regla (orden: lejana-izquierda, lejana-derecha,
cercana-derecha, cercana-izquierda). No confundas la cancha de voleibol con
la de basket, el piso completo ni las gradas. Si las lineas no se distinguen
con claridad, responde esquinas null — inventar es peor que abstenerse.
Tu propuesta se VERIFICARA contra las lineas reales de la imagen.
Responde UNICAMENTE un objeto JSON:
{{"esquinas": [[x,y],[x,y],[x,y],[x,y]] | null, "confianza": 0.0-1.0,
 "razon": "una frase concreta"}}"""


def qwen_propone(frame, frame_contexto=None, model=None,
                 host=None, api_key=None):
    """RESCATE en equipo: cuando ninguna etapa clásica vio la cancha, Qwen
    propone las esquinas desde cero (con cuadrícula y contexto). Devuelve
    (4,2) float32 o None. La propuesta NO se acepta a ciegas: el llamador la
    pasa por los mismos gates y score que a las demás etapas."""
    from clara_reason import DEFAULT_CLOUD_HOST, ollama_chat
    api_key = api_key or os.environ.get("OLLAMA_API_KEY")
    host = host or os.environ.get("OLLAMA_HOST") or DEFAULT_CLOUD_HOST
    if not api_key and not _es_host_local(host):
        return None
    model = _resolver_modelo_juez(model, host)   # mismo bug que el juez
    h, w = frame.shape[:2]
    tdir = tempfile.gettempdir()
    rutas = []
    try:
        p1 = os.path.join(tdir, f"clara_propuesta_frame_{os.getpid()}.jpg")
        cv2.imwrite(p1, _overlay_cuadricula(frame))
        rutas.append(p1)
        if frame_contexto is not None:
            p2 = os.path.join(tdir,
                              f"clara_propuesta_contexto_{os.getpid()}.jpg")
            cv2.imwrite(p2, frame_contexto)
            rutas.append(p2)
        raw = ollama_chat(host, api_key, model,
                          [{"role": "user",
                            "content": PROPUESTA_PROMPT.format(w=w, h=h)}],
                          images=rutas)
        v = _parse_veredicto(raw, requiere_ganador=False)
        if v and v.get("esquinas"):
            return np.float32(v["esquinas"])
        return None
    except SystemExit as e:
        print(f"[consenso] ⚠ propuesta Qwen no disponible ({e}).",
              file=sys.stderr)
        return None
    except Exception as e:                              # noqa: BLE001
        print(f"[consenso] ⚠ propuesta Qwen falló ({type(e).__name__}: {e}).",
              file=sys.stderr)
        return None
    finally:
        for p in rutas:
            try:
                os.remove(p)
            except OSError:
                pass


def _parse_veredicto(raw, requiere_ganador=True):
    """Parsea el JSON del juez con cinturón (texto alrededor, fences)."""
    if not raw:
        return None
    t = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        v = json.loads(t[i:j + 1])
    except json.JSONDecodeError:
        return None
    if requiere_ganador and v.get("ganador") not in ("A", "B", "empate",
                                                     "ninguno"):
        return None
    try:
        conf = float(v.get("confianza") or 0.0)
    except (TypeError, ValueError):
        conf = 0.0   # el VLM a veces responde "alta" — no numérico no revienta
    out = {"ganador": v.get("ganador"),
           "confianza": conf,
           "razon": str(v.get("razon") or "")[:200]}
    # Veredicto del VALIDADOR final (estricto: solo bool real — "no" es truthy)
    if isinstance(v.get("valido"), bool):
        out["valido"] = v["valido"]
    # Propuesta PROPIA de Qwen (trabajo en equipo): 4 puntos numéricos o nada.
    esq = v.get("esquinas")
    if (isinstance(esq, (list, tuple)) and len(esq) == 4
            and all(isinstance(p, (list, tuple)) and len(p) == 2
                    and all(isinstance(x, (int, float)) and np.isfinite(x)
                            for x in p) for p in esq)):
        out["esquinas"] = [[float(p[0]), float(p[1])] for p in esq]
    return out


VALIDACION_PROMPT = """Eres el VALIDADOR final de un detector de canchas de
voleibol. La imagen 1 mide {w}x{h} px, trae una cuadricula con coordenadas
cada 100 px y un cuadrilatero VERDE: el candidato GANADOR a contorno del area
de juego (9x18 m). La imagen 2 (si esta) es otro momento del mismo video sin
marcas — contexto de juego: la cancha real es donde se mueven las jugadoras y
esta la red. TU TRABAJO: decide si el cuadrilatero VERDE delimita el area de
juego de voleibol (no la cancha de basket, no el piso completo, no la red, no
las gradas). Se estricto: una calibracion mala contamina TODO el analisis.
Si ves las 4 esquinas reales con claridad y difieren del verde, aportalas en
"esquinas" (orden: lejana-izquierda, lejana-derecha, cercana-derecha,
cercana-izquierda); si no, pon null — inventar es peor que abstenerse. Tu
propuesta se VERIFICARA contra las lineas reales igual que las de los demas.
Responde UNICAMENTE un objeto JSON:
{{"valido": true | false, "confianza": 0.0-1.0,
 "razon": "una frase concreta",
 "esquinas": [[x,y],[x,y],[x,y],[x,y]] | null}}"""


def juez_valida(frame, corners, model=None, host=None, api_key=None,
                frame_contexto=None):
    """VETO FINAL: valida el quad GANADOR antes de emitir la calibración —
    una sola llamada VLM por video, en el rol donde el juez local chico
    demostró ser confiable (medido 2026-06: gemma4:e2b acertó 3/3 veredictos
    pero alucina cuando propone esquinas). Devuelve {'valido','confianza',
    'razon'[,'esquinas']} o None si el juez no está disponible o su respuesta
    no trae un veredicto usable — sin validador se emite por score, este
    módulo nunca se cae por el VLM."""
    from clara_reason import DEFAULT_CLOUD_HOST, ollama_chat
    api_key = api_key or os.environ.get("OLLAMA_API_KEY")
    host = host or os.environ.get("OLLAMA_HOST") or DEFAULT_CLOUD_HOST
    if not api_key and not _es_host_local(host):
        return None
    model = _resolver_modelo_juez(model, host)
    h, w = frame.shape[:2]
    tdir = tempfile.gettempdir()
    rutas = []
    try:
        p1 = os.path.join(tdir, f"clara_valida_frame_{os.getpid()}.jpg")
        cv2.imwrite(p1, _overlay_cuadricula(
            _overlay_candidatos(frame, None, None, final=corners)))
        rutas.append(p1)
        if frame_contexto is not None:
            p2 = os.path.join(tdir, f"clara_valida_ctx_{os.getpid()}.jpg")
            cv2.imwrite(p2, frame_contexto)
            rutas.append(p2)
        raw = ollama_chat(host, api_key, model,
                          [{"role": "user",
                            "content": VALIDACION_PROMPT.format(w=w, h=h)}],
                          images=rutas)
        v = _parse_veredicto(raw, requiere_ganador=False)
        if v is None or "valido" not in v:
            return None
        return v
    except SystemExit as e:        # ollama_chat usa SystemExit para errores API
        print(f"[consenso] ⚠ validador no disponible ({e}); emito por score.",
              file=sys.stderr)
        return None
    except Exception as e:                              # noqa: BLE001
        print(f"[consenso] ⚠ validador falló ({type(e).__name__}: {e}); "
              "emito por score.", file=sys.stderr)
        return None
    finally:
        for p in rutas:
            try:
                os.remove(p)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Consenso (puro y testeable)
# ---------------------------------------------------------------------------
def consensuar(cand_a, cand_b, score_a, score_b, frame_w,
               juez_fn=None, tol_frac=ACUERDO_TOL_FRAC):
    """Combina los candidatos. Devuelve (corners|None, fuente, diag).

    juez_fn: callable() -> veredicto (se invoca SOLO si hay desacuerdo, para
    no gastar VLM cuando las etapas ya coinciden). Inyectable para tests.
    """
    diag = {"score_sam": round(score_a, 3) if cand_a is not None else None,
            "score_lineas": round(score_b, 3) if cand_b is not None else None}
    if cand_a is None and cand_b is None:
        return None, "ninguna", diag
    if cand_b is None:
        return cand_a, "sam3", diag
    if cand_a is None:
        return cand_b, "lineas", diag

    a = _reordenar_por_posicion(cand_a)
    b = _reordenar_por_posicion(cand_b)
    dist = float(np.mean(np.linalg.norm(a - b, axis=1)))
    diag["acuerdo_px"] = round(dist, 1)

    if dist <= tol_frac * frame_w:
        # ACUERDO entre métodos independientes: promedio ponderado por score
        # (si algún score es inválido, promedio simple).
        wa, wb = max(score_a, 0.0), max(score_b, 0.0)
        if wa + wb <= 0:
            wa = wb = 1.0
        final = (a * wa + b * wb) / (wa + wb)
        return final.astype(np.float32), "acuerdo", diag

    # DESACUERDO → arbitra el juez si hay; si no, gana el score.
    if juez_fn is not None:
        veredicto = juez_fn()
        if veredicto:
            diag["juez"] = veredicto
            if veredicto["ganador"] == "A":
                return a, "juez->sam3", diag
            if veredicto["ganador"] == "B":
                return b, "juez->lineas", diag
            if veredicto["ganador"] == "ninguno":
                # El juez VIO ambos candidatos y ninguno es la cancha: fallar
                # claro vale más que elegir "el menos malo" (medido en vivo:
                # piso-entero vs quad-de-la-red — ambos basura).
                return None, "juez->ninguno", diag
            # empate: cae al score
    fuente = "score->sam3" if score_a >= score_b else "score->lineas"
    return (a if score_a >= score_b else b), fuente, diag


# ---------------------------------------------------------------------------
# Detección por frame y puente a CLARA
# ---------------------------------------------------------------------------
def detect_court_corners(frame, segmenter, usar_juez=True,
                         judge_model=None, judge_host=None, verbose=True,
                         frame_contexto=None):
    """Consenso de 3 etapas sobre UN frame.

    frame_contexto: otro momento del video (crudo) — evidencia extra para el
    juez (dónde fluye el juego). judge_host: host de Ollama para el juez
    (None = $OLLAMA_HOST o cloud; http://localhost:11434 = juez local sin
    key). Devuelve {'corners' (4,2 float32 TL,TR,BR,BL), 'score', 'fuente',
    'diag', 'candidatos'} o None.
    """
    cand_a, diag_a, mask_sam = etapa_sam(frame, segmenter)
    cand_b, diag_b = etapa_lineas(frame)
    score_a = score_esquinas(frame, cand_a) if cand_a is not None else -1.0
    score_b = score_esquinas(frame, cand_b) if cand_b is not None else -1.0
    # Un candidato cuya homografía es SINGULAR (score -1) no puede ser cancha:
    # se descarta ANTES del consenso — si no, gana "por default" cuando la
    # otra etapa falla, o le gasta una llamada de juez VLM a basura (medido
    # en vivo: quads astilla de etapa_lineas llegaban con score -1.0).
    if cand_a is not None and score_a < 0:
        diag_a["error"] = "homografia degenerada (score -1)"
        cand_a = None
    if cand_b is not None and score_b < 0:
        diag_b["error"] = "homografia degenerada (score -1)"
        cand_b = None

    juez_fn = None
    if usar_juez and cand_a is not None and cand_b is not None:
        scores = {"A": score_a, "B": score_b}
        juez_fn = lambda: juez_qwen(frame, cand_a, cand_b, scores,  # noqa: E731
                                    model=judge_model, host=judge_host,
                                    mask_sam=mask_sam,
                                    frame_contexto=frame_contexto)

    final, fuente, diag = consensuar(cand_a, cand_b, score_a, score_b,
                                     frame.shape[1], juez_fn=juez_fn)
    score = score_esquinas(frame, final) if final is not None else -1.0

    # ── TRABAJO EN EQUIPO: la lectura PROPIA de Qwen compite por score ──
    # Dos vías: (a) el juez aportó "esquinas" junto con su veredicto (incluso
    # si dijo "ninguno" — su lectura puede ser mejor que ambos candidatos);
    # (b) RESCATE: ninguna etapa clásica vio nada y el juez nunca corrió, así
    # que se le pide a Qwen proponer desde cero. En ambos casos la propuesta
    # pasa por los MISMOS gates y score que las demás etapas — equipo, no fe.
    h_img, w_img = frame.shape[:2]
    propuesta, via = None, None
    veredicto = diag.get("juez") or {}
    if veredicto.get("esquinas"):
        propuesta, via = np.float32(veredicto["esquinas"]), "qwen-propone"
    elif usar_juez and cand_a is None and cand_b is None:
        propuesta, via = qwen_propone(frame, frame_contexto,
                                      model=judge_model,
                                      host=judge_host), "qwen-rescate"
    if propuesta is not None:
        ok, motivo = _extension_plausible(propuesta, w_img, h_img)
        if ok:
            s_q = score_esquinas(frame, propuesta)
            diag["score_qwen"] = round(s_q, 3)
            if s_q > score:
                final, fuente, score = propuesta, via, s_q
        else:
            diag["qwen_rechazada"] = motivo

    if final is None:
        if verbose:
            if fuente == "juez->ninguno":
                print("[consenso] el juez rechazó AMBOS candidatos "
                      f"({diag.get('juez', {}).get('razon', '')[:80]})")
            else:
                print(f"[consenso] sin candidatos: sam={diag_a.get('error')} "
                      f"lineas={diag_b.get('error')}")
        return None
    if verbose:
        print(f"[consenso] fuente={fuente} score={score:.3f} "
              f"(sam={score_a:.3f} lineas={score_b:.3f} "
              f"qwen={diag.get('score_qwen', '-')} "
              f"acuerdo={diag.get('acuerdo_px', '-')}px"
              + (f" juez={diag['juez']['ganador']}" if "juez" in diag else "")
              + ")")
    return {"corners": _reordenar_por_posicion(final), "score": score,
            "fuente": fuente, "diag": {**diag, "sam": diag_a, "lineas": diag_b},
            "candidatos": {"sam": cand_a, "lineas": cand_b}}


def _cobertura_movimiento(frames, corners, umbral_diff=25):
    """Fracción del MOVIMIENTO del video que cae DENTRO del quad [0,1], o
    None si no hay señal suficiente. La idea de la entrenadora hecha código:
    el juego ocurre en la cancha, así que un quad correcto contiene la mayor
    parte de la energía de movimiento entre frames muestreados — y un quad
    que no llega al fondo cercano (jugadoras de la zona cercana fuera) o que
    se traga gradas con público, se delata. Misma filosofía que
    court_motion_calibration, aquí como VERIFICADOR barato (sin VLM)."""
    if len(frames) < 2:
        return None
    h, w = frames[0].shape[:2]
    mov = np.zeros((h, w), bool)
    base = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    for f in frames[1:]:
        if f.shape[:2] != (h, w):
            continue
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        mov |= cv2.absdiff(g, base) > umbral_diff
        base = g
    total = float(mov.sum())
    if total < 0.001 * w * h:    # video casi estático: señal insuficiente
        return None
    dentro = np.zeros((h, w), np.uint8)
    cv2.fillPoly(dentro, [_reordenar_por_posicion(corners).astype(int)], 1)
    return float(mov[dentro.astype(bool)].sum()) / total


def _leer_frame(cap, idx, retrocede=5):
    """Lee el frame `idx`; si no decodifica, retrocede de a 1 (huecos chicos)
    y luego en saltos GEOMÉTRICOS. CAP_PROP_FRAME_COUNT miente — y a veces en
    grande (medido: val_multiuso reporta 292 frames y solo 242 decodifican,
    un recorte de ffmpeg con metadata vieja) — y el muestreo lineal incluye
    total-1: sin esto se pierde un frame de muestra EN SILENCIO.
    Devuelve (frame, idx_real) o (None, None)."""
    idx = int(idx)
    candidatos = list(range(idx, max(idx - retrocede, 0) - 1, -1))
    salto = max(retrocede * 2, 8)
    while idx - salto > 0:
        candidatos.append(idx - salto)
        salto *= 2
    if not candidatos or candidatos[-1] != 0:
        candidatos.append(0)
    for i in candidatos:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if ok:
            return frame, i
    return None, None


def auto_calibrate_consensus(video_path, weights=None, ppm=40,
                             n_sample_frames=3, conf=0.25, qc_path=None,
                             min_score=MIN_SCORE_DEFAULT, usar_juez=True,
                             judge_model=None, judge_host=None, verbose=True,
                             segmenter=None):
    """Puente a CLARA: muestrea frames, corre el consenso en cada uno y emite
    el cal.json del mejor (misma convención/contrato que los demás backends).
    Con juez: el VLM además RESCATA consensos débiles (propone y compite por
    score) y VALIDA el quad ganador antes de emitirlo (veto final).
    None si nada supera min_score o el validador veta — fallar claro, no cal
    basura. segmenter: inyectable (tests / reuso); si es None se crea de
    weights."""
    import device_utils
    if segmenter is None:
        weights = resolver_pesos_sam(weights)
        segmenter = CourtSegmenter(weights=weights, conf=conf,
                                   device=device_utils.pick_torch_device())
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"No pude abrir video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    Hf = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if verbose:
        print(f"[consenso] Video {W}x{Hf}, {n_sample_frames} frames, "
              f"juez={'on' if usar_juez else 'off'}")
    idxs = np.linspace(0, max(total - 1, 0), n_sample_frames, dtype=int)
    # Frame de CONTEXTO para el juez: un momento distinto a los muestreados
    # (cuarto del video) — le enseña al VLM dónde fluye el juego realmente.
    contexto = None
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(total // 4, 1))
    ok, f_ctx = cap.read()
    if ok:
        contexto = f_ctx
    best = None         # (score, resultado, frame)
    rescate_vlm = None  # (score, corners, frame): esquinas que SOLO vio el VLM
    frames_mov = [] if contexto is None else [contexto]   # p/ cobertura mov.
    try:
        for fi in idxs:
            frame, fi_real = _leer_frame(cap, fi)
            if frame is None:
                if verbose:
                    print(f"[consenso] frame {int(fi)} ilegible — saltado")
                continue
            frames_mov.append(frame.copy())
            res = detect_court_corners(frame, segmenter, usar_juez=usar_juez,
                                       judge_model=judge_model,
                                       judge_host=judge_host, verbose=verbose,
                                       frame_contexto=contexto)
            if not res:
                continue
            if res["fuente"] == "qwen-rescate":
                # Esquinas de FUENTE ÚNICA (ninguna etapa clásica las
                # corrobora): guía para el asistido, jamás candidatas a
                # emisión — ver el comentario del rescate más abajo.
                if rescate_vlm is None or res["score"] > rescate_vlm[0]:
                    rescate_vlm = (res["score"], res["corners"], frame.copy())
                continue
            if best is None or res["score"] > best[0]:
                best = (res["score"], res, frame.copy())
    finally:
        cap.release()

    # ── RESCATE = SOLO GUÍA: si el consenso quedó ausente o débil, el VLM
    # propone desde cero — pero sus esquinas JAMÁS se auto-emiten. Medido en
    # vivo (gym Chihuahua, muchas líneas pintadas): dos propuestas cloud
    # plausibles puntuaron 0.537 y 0.745 y AMBAS eran cancha mala (anchas,
    # cortas del fondo cercano — lo vio la entrenadora en el QC). El score de
    # alineación NO discrimina propuestas de fuente única en gyms con líneas
    # densas, así que van en AMARILLO al QC como guía del calibrado asistido.
    if (usar_juez and rescate_vlm is None
            and (best is None or best[0] < min_score)):
        frame_r = best[2] if best is not None else contexto
        if frame_r is not None:
            propuesta = qwen_propone(frame_r, contexto, model=judge_model,
                                     host=judge_host)
            if propuesta is None:
                if verbose:
                    print("[consenso] rescate VLM: sin propuesta "
                          "(se abstuvo o no disponible)")
            else:
                hr, wr = frame_r.shape[:2]
                ok_g, motivo = _extension_plausible(propuesta, wr, hr)
                if ok_g:
                    rescate_vlm = (score_esquinas(frame_r, propuesta),
                                   propuesta, frame_r.copy())
                elif verbose:
                    print(f"[consenso] sugerencia VLM rechazada ({motivo})")

    propuesta_qc, frame_qc = None, (best[2] if best is not None else None)
    if rescate_vlm is not None and (best is None or best[0] < min_score):
        propuesta_qc = rescate_vlm[1]
        if frame_qc is None:
            frame_qc = rescate_vlm[2]
        if verbose:
            print(f"[consenso] sugerencia VLM (score={rescate_vlm[0]:.3f}) "
                  "en AMARILLO en el QC — solo guía: las esquinas que solo "
                  "vio el VLM no se auto-emiten.")

    if best is None:
        if qc_path is not None and frame_qc is not None:
            cv2.imwrite(str(qc_path), _overlay_candidatos(
                frame_qc, None, None, propuesta=propuesta_qc))
            if verbose:
                print(f"[consenso] QC en {qc_path} — REVÍSALO.")
        if verbose:
            print("[consenso] ✗ ninguna etapa produjo cancha utilizable."
                  + (" Usa la sugerencia AMARILLA del QC como guía para "
                     "calibrar asistido." if propuesta_qc is not None else ""))
        return None
    score, res, frame = best

    # ── VETO FINAL: el juez valida el quad GANADOR antes de emitirlo — una
    # sola llamada VLM por video, en el rol donde el juez local es confiable
    # (juzgar). Sus esquinas, si aporta, compiten por score como las de
    # todos. No se re-valida un frame que un juez ya arbitró.
    veto = None
    if usar_juez and score >= min_score and "juez" not in res["diag"]:
        v = juez_valida(frame, res["corners"], model=judge_model,
                        host=judge_host, frame_contexto=contexto)
        if v is not None:
            res["diag"]["juez_valida"] = v
            mejorado = False
            if v.get("esquinas"):
                prop = np.float32(v["esquinas"])
                hf, wf = frame.shape[:2]
                ok_g, _motivo = _extension_plausible(prop, wf, hf)
                if ok_g:
                    s_v = score_esquinas(frame, prop)
                    if s_v > score:
                        res["corners"] = _reordenar_por_posicion(prop)
                        res["fuente"] = "juez-valida-mejora"
                        score = res["score"] = s_v
                        mejorado = True
            if v.get("valido") is False and not mejorado:
                if score < VETO_SCORE_UMBRAL:
                    veto = v
                elif verbose:
                    print(f"[consenso] ⚠ el validador duda del quad pero el "
                          f"score {score:.3f} ≥ {VETO_SCORE_UMBRAL} — la "
                          "geometría manda; emito CON ADVERTENCIA (revisa "
                          "el QC).")
            elif verbose:
                print(f"[consenso] validador: OK "
                      f"(conf={v.get('confianza', 0):.2f} "
                      f"{v.get('razon', '')[:60]})")

    if qc_path is not None:
        cv2.imwrite(str(qc_path), _overlay_candidatos(
            frame, res["candidatos"]["sam"], res["candidatos"]["lineas"],
            final=(None if (score < min_score or veto is not None)
                   else res["corners"]),
            scores={"A": res["diag"].get("score_sam") or -1,
                    "B": res["diag"].get("score_lineas") or -1},
            propuesta=propuesta_qc))
        if verbose:
            print(f"[consenso] QC en {qc_path} — REVÍSALO.")
    if veto is not None:
        if verbose:
            print("[consenso] ✗ el validador RECHAZÓ el quad ganador "
                  f"({veto.get('razon', '')[:80]}) — sin cal. "
                  "Calibra asistido.")
        return None
    if score < min_score:
        if verbose:
            print(f"[consenso] ✗ score {score:.3f} < {min_score} — ni el "
                  "consenso ve la cancha con confianza. Calibra asistido."
                  + (" El VLM dejó una sugerencia AMARILLA en el QC — "
                     "úsala de guía." if propuesta_qc is not None else ""))
        return None

    ordered = res["corners"]
    cob_mov = _cobertura_movimiento(frames_mov, ordered)
    canon_px = (CANONICAL_CORNERS * ppm).astype(np.float32)
    H_clara = cv2.getPerspectiveTransform(ordered, canon_px)
    return {
        "_comment": "Generado por court_detector.auto_calibrate_consensus "
                    "(SAM3 + lineas + juez QwenVL)",
        "video_reference": Path(video_path).name,
        "frame_shape": [Hf, W],
        "court_size_m": [float(COURT_W), float(COURT_L)],
        "pixels_per_meter": ppm,
        "homography_matrix": H_clara.tolist(),
        "half_court": False,
        "net_y": float(COURT_L) / 2.0,
        "court_horizon_y": None,
        "pixel_corners": ordered.astype(int).tolist(),
        "max_person_height_ratio": 0.55,
        "max_person_width_ratio": 0.40,
        "auto_calibration": {
            "method": "consensus_sam3_lineas_qwen",
            "fuente": res["fuente"],
            "interior_score": round(score, 3),
            "score_sam": res["diag"].get("score_sam"),
            "score_lineas": res["diag"].get("score_lineas"),
            "score_qwen": res["diag"].get("score_qwen"),
            "acuerdo_px": res["diag"].get("acuerdo_px"),
            "juez": res["diag"].get("juez"),
            "juez_valida": res["diag"].get("juez_valida"),
            # Señal INFORMATIVA (no gate — medido: la cobertura cruda premia
            # quads grandes; piso entero dio 0.704 vs 0.471 de la cancha
            # real): fracción del movimiento del video dentro del quad.
            "cobertura_movimiento": (None if cob_mov is None
                                     else round(cob_mov, 3)),
            "corners_px": ordered.astype(int).tolist(),
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _main():
    import argparse
    ap = argparse.ArgumentParser(
        description="Esquinas de cancha por CONSENSO: SAM3 + líneas + juez "
                    "QwenVL (Ollama Cloud).")
    ap.add_argument("video")
    ap.add_argument("--weights", default=None,
                    help="sam3.pt (default: $CLARA_SAM3_WEIGHTS o "
                         "~/Downloads/sam3.pt)")
    ap.add_argument("--out", default="cal_consensus.json")
    ap.add_argument("--qc", default="consensus_qc.jpg")
    ap.add_argument("--frames", type=int, default=3)
    ap.add_argument("--min-score", type=float, default=MIN_SCORE_DEFAULT)
    ap.add_argument("--judge-model", default=None,
                    help="VLM juez/proponente en Ollama (default: qwen3-vl:235b en cloud, gemma4:e2b en local)")
    ap.add_argument("--judge-host", default=None,
                    help="host de Ollama para el juez (default: $OLLAMA_HOST "
                         "o cloud). Local sin API key: http://localhost:11434 "
                         "(modelo default gemma4:e2b)")
    ap.add_argument("--no-judge", action="store_true",
                    help="sin juez VLM: el desacuerdo lo decide el score")
    a = ap.parse_args()

    cal = auto_calibrate_consensus(a.video, weights=a.weights,
                                   n_sample_frames=a.frames, qc_path=a.qc,
                                   min_score=a.min_score,
                                   usar_juez=not a.no_judge,
                                   judge_model=a.judge_model,
                                   judge_host=a.judge_host)
    if cal is None:
        raise SystemExit(1)
    Path(a.out).write_text(json.dumps(cal, indent=2))
    print(f"✓ Calibración por consenso en {a.out} "
          f"(fuente={cal['auto_calibration']['fuente']}, "
          f"score={cal['auto_calibration']['interior_score']})")
    print(f"  Uso: python src/clara.py {Path(a.video).name} "
          f"--calibration {a.out} ...")


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    _main()
