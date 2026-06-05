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

DEFAULT_JUDGE_MODEL = "qwen3-vl:235b"
# Tolerancia de ACUERDO entre etapas: distancia media de esquinas como
# fracción del ancho del frame. 4% de 1280 px ≈ 51 px — dos métodos
# independientes a <4% están viendo la misma cancha.
ACUERDO_TOL_FRAC = 0.04
MIN_SCORE_DEFAULT = 0.45      # mismo umbral honesto que auto_calibrate_sam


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
    reorden de auto_calibrate_sam, para compartir convención canónica."""
    c = np.asarray(corners, np.float32).reshape(4, 2)
    s = c.sum(1)
    d = c[:, 0] - c[:, 1]
    return np.array([c[np.argmin(s)], c[np.argmax(d)],
                     c[np.argmax(s)], c[np.argmin(d)]], np.float32)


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
    tmp = os.path.join(tempfile.gettempdir(), "clara_consensus_frame.jpg")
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

    # Sanidad: dentro del frame extendido, área razonable y EXTENSIÓN de
    # cancha real. El gate de extensión existe por un fallo medido en vivo:
    # la red (banda blanca vertical + antena) producía un quad angosto que
    # pasaba el área mínima — una cancha filmada para análisis SIEMPRE cubre
    # la mayor parte del ancho del frame.
    m = 0.35
    if not ((corners[:, 0] > -m * w).all() and (corners[:, 0] < (1 + m) * w).all()
            and (corners[:, 1] > -m * h).all() and (corners[:, 1] < (1 + m) * h).all()):
        diag["error"] = "esquinas fuera del frame extendido"
        return None, diag
    if _area_quad(corners) < min_area_frac * w * h:
        diag["error"] = "area del cuadrilatero demasiado chica"
        return None, diag
    ancho = float(corners[:, 0].max() - corners[:, 0].min())
    alto = float(corners[:, 1].max() - corners[:, 1].min())
    if ancho < 0.45 * w or alto < 0.20 * h:
        diag["error"] = (f"extension implausible para cancha "
                         f"({ancho:.0f}x{alto:.0f}px — ¿la red?)")
        return None, diag
    return corners.astype(np.float32), diag


# ---------------------------------------------------------------------------
# Etapa 3 — Juez QwenVL (Ollama Cloud)
# ---------------------------------------------------------------------------
def _overlay_candidatos(frame, cand_a, cand_b, final=None, scores=None):
    """Frame con los candidatos dibujados: A=ROJO (SAM3), B=AZUL (líneas),
    final=VERDE. Es lo que ve el juez y lo que se guarda como QC."""
    out = frame.copy()

    def draw(c, color, tag):
        if c is None:
            return
        pts = _reordenar_por_posicion(c).astype(int)
        cv2.polylines(out, [pts.reshape(-1, 1, 2)], True, color, 3)
        cv2.putText(out, tag, tuple(pts[0] + np.array([6, -8])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)

    draw(cand_a, (0, 0, 255), "A")
    draw(cand_b, (255, 80, 0), "B")
    draw(final, (0, 220, 0), "FINAL")
    if scores:
        cv2.putText(out, f"A(sam)={scores.get('A', -1):.2f}  "
                         f"B(lineas)={scores.get('B', -1):.2f}",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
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


JUEZ_PROMPT = """Eres un juez experto en canchas de voleibol. Recibes EVIDENCIA
sobre el mismo gimnasio:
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
Decide cual candidato sigue MEJOR las lineas reales de la cancha de voleibol
(no la cancha de basket, no el piso completo, no la red, no las gradas).
IMPORTANTE: si NINGUNO de los dos delimita la cancha de voleibol (p.ej. uno
abarca el piso entero y el otro es un recorte angosto alrededor de la red),
responde "ninguno" — un mal candidato elegido contamina todo el analisis.
Responde UNICAMENTE un objeto JSON:
{"ganador": "A" | "B" | "empate" | "ninguno", "confianza": 0.0-1.0,
 "razon": "una frase concreta"}"""


def juez_qwen(frame, cand_a, cand_b, scores, model=DEFAULT_JUDGE_MODEL,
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
    if not api_key and "localhost" not in host:
        return None
    tdir = tempfile.gettempdir()
    rutas = []

    def _guardar(img, nombre):
        p = os.path.join(tdir, nombre)
        cv2.imwrite(p, img)
        rutas.append(p)

    try:
        _guardar(_overlay_candidatos(frame, cand_a, cand_b, scores=scores),
                 "clara_juez_overlay.jpg")
        if mask_sam is not None:
            _guardar(_overlay_semilla(frame, mask_sam), "clara_juez_semilla.jpg")
        if frame_contexto is not None:
            _guardar(frame_contexto, "clara_juez_contexto.jpg")
        raw = ollama_chat(host, api_key, model,
                          [{"role": "user", "content": JUEZ_PROMPT}],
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


def _parse_veredicto(raw):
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
    if v.get("ganador") not in ("A", "B", "empate", "ninguno"):
        return None
    return {"ganador": v["ganador"],
            "confianza": float(v.get("confianza") or 0.0),
            "razon": str(v.get("razon") or "")[:200]}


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
                         judge_model=DEFAULT_JUDGE_MODEL, verbose=True,
                         frame_contexto=None):
    """Consenso de 3 etapas sobre UN frame.

    frame_contexto: otro momento del video (crudo) — evidencia extra para el
    juez (dónde fluye el juego). Devuelve {'corners' (4,2 float32
    TL,TR,BR,BL), 'score', 'fuente', 'diag', 'candidatos'} o None.
    """
    cand_a, diag_a, mask_sam = etapa_sam(frame, segmenter)
    cand_b, diag_b = etapa_lineas(frame)
    score_a = score_esquinas(frame, cand_a) if cand_a is not None else -1.0
    score_b = score_esquinas(frame, cand_b) if cand_b is not None else -1.0

    juez_fn = None
    if usar_juez and cand_a is not None and cand_b is not None:
        scores = {"A": score_a, "B": score_b}
        juez_fn = lambda: juez_qwen(frame, cand_a, cand_b, scores,  # noqa: E731
                                    model=judge_model, mask_sam=mask_sam,
                                    frame_contexto=frame_contexto)

    final, fuente, diag = consensuar(cand_a, cand_b, score_a, score_b,
                                     frame.shape[1], juez_fn=juez_fn)
    if final is None:
        if verbose:
            if fuente == "juez->ninguno":
                print("[consenso] el juez rechazó AMBOS candidatos "
                      f"({diag.get('juez', {}).get('razon', '')[:80]})")
            else:
                print(f"[consenso] sin candidatos: sam={diag_a.get('error')} "
                      f"lineas={diag_b.get('error')}")
        return None
    score = score_esquinas(frame, final)
    if verbose:
        print(f"[consenso] fuente={fuente} score={score:.3f} "
              f"(sam={score_a:.3f} lineas={score_b:.3f} "
              f"acuerdo={diag.get('acuerdo_px', '-')}px"
              + (f" juez={diag['juez']['ganador']}" if "juez" in diag else "")
              + ")")
    return {"corners": _reordenar_por_posicion(final), "score": score,
            "fuente": fuente, "diag": {**diag, "sam": diag_a, "lineas": diag_b},
            "candidatos": {"sam": cand_a, "lineas": cand_b}}


def auto_calibrate_consensus(video_path, weights=None, ppm=40,
                             n_sample_frames=3, conf=0.25, qc_path=None,
                             min_score=MIN_SCORE_DEFAULT, usar_juez=True,
                             judge_model=DEFAULT_JUDGE_MODEL, verbose=True):
    """Puente a CLARA: muestrea frames, corre el consenso en cada uno y emite
    el cal.json del mejor (misma convención/contrato que los demás backends).
    None si ningún frame supera min_score — fallar claro, no cal basura."""
    import device_utils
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
    best = None    # (score, resultado, frame)
    try:
        for fi in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, frame = cap.read()
            if not ok:
                continue
            res = detect_court_corners(frame, segmenter, usar_juez=usar_juez,
                                       judge_model=judge_model, verbose=verbose,
                                       frame_contexto=contexto)
            if res and (best is None or res["score"] > best[0]):
                best = (res["score"], res, frame.copy())
    finally:
        cap.release()

    if best is None:
        if verbose:
            print("[consenso] ✗ ninguna etapa produjo cancha utilizable.")
        return None
    score, res, frame = best
    if qc_path is not None:
        cv2.imwrite(str(qc_path), _overlay_candidatos(
            frame, res["candidatos"]["sam"], res["candidatos"]["lineas"],
            final=res["corners"],
            scores={"A": res["diag"].get("score_sam") or -1,
                    "B": res["diag"].get("score_lineas") or -1}))
        if verbose:
            print(f"[consenso] QC en {qc_path} — REVÍSALO.")
    if score < min_score:
        if verbose:
            print(f"[consenso] ✗ score {score:.3f} < {min_score} — ni el "
                  "consenso ve la cancha con confianza. Calibra asistido.")
        return None

    ordered = res["corners"]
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
            "acuerdo_px": res["diag"].get("acuerdo_px"),
            "juez": res["diag"].get("juez"),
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
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL,
                    help=f"VLM juez en Ollama (default {DEFAULT_JUDGE_MODEL})")
    ap.add_argument("--no-judge", action="store_true",
                    help="sin juez VLM: el desacuerdo lo decide el score")
    a = ap.parse_args()

    cal = auto_calibrate_consensus(a.video, weights=a.weights,
                                   n_sample_frames=a.frames, qc_path=a.qc,
                                   min_score=a.min_score,
                                   usar_juez=not a.no_judge,
                                   judge_model=a.judge_model)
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
