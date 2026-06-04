"""
jump_index.py — índice de salto relativo por jugadora, desde raw_tracks.json de CLARA.

Mide cuánto despega cada jugadora respecto a su PROPIA estatura, a partir de los
keypoints de pose que CLARA ya guarda frame a frame en raw_tracks.json (cuando
corres con --pose rtmlib). Es un POST-PROCESADOR, igual que touch_machine.py:
no toca CLARA, solo lee su salida.

QUÉ MIDE Y QUÉ NO
-----------------
- SÍ: un índice RELATIVO de salto — qué fracción de su estatura en píxeles sube
  el cuerpo en cada despegue. Sirve para COMPARAR jugadoras y prospectos, y para
  ver si el resorte de una jugadora sube partido a partido.
- NO: altura en centímetros. Con una sola cámara calibrada al piso, la jugadora
  despega del plano y la perspectiva la distorsiona; el cm honesto necesita más
  geometría. El índice relativo esquiva eso normalizando por el tamaño de la
  propia jugadora en el frame (que también escala con la distancia).

CÓMO
----
- Señal: y del centro de cadera (keypoints 11/12, los más fiables). En imagen la
  y crece hacia abajo, así que saltar = la y BAJA.
- Escala: altura mediana del bbox del track (≈ estatura de pie en px). Escala con
  la distancia igual que el salto, así el cociente es ~invariante a la distancia.
- Línea base LOCAL por salto: la posición más baja del cuerpo en una ventana
  alrededor del pico (pies plantados). Local, no global, para no confundir el
  salto con que la jugadora camine hacia/desde la cámara (que también mueve su y).
- Picos con scipy.find_peaks sobre la señal invertida; cada pico es un despegue.

Uso:
    python jump_index.py raw_tracks.json
    python jump_index.py raw_tracks.json --roster roster.json --out jump.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

# ─── Índices de keypoints COCO (mismos que pose_rtmlib.py) ───
L_SHO, R_SHO = 5, 6
L_HIP, R_HIP = 11, 12

# ─── Perillas a calibrar contra tu video real ───
MIN_KP_CONF = 0.30                # confianza mínima por keypoint para fiarse
MIN_POSE_SAMPLES = 20             # frames con pose mínimos para evaluar un track
SMOOTH_WIN = 3                    # suavizado de la señal (impar; 1 = nada)
JUMP_MIN_PROMINENCE_FRAC = 0.08   # un pico cuenta si sube >= 8% de la estatura px
JUMP_MIN_SPACING_FRAMES = 10      # frames mínimos entre saltos
BASELINE_WIN = 20                 # ventana (frames) p/ estimar el piso local
TOPN = 3                          # promedio de los N mejores saltos


def _pt_y(kp, sc, i):
    """y del keypoint i si su confianza alcanza el umbral; si no, None."""
    # Validar AMBOS arrays: un JSON externo puede traer kp/sc de largos
    # distintos y solo chequear sc dejaba un IndexError latente en kp[i].
    if i >= len(sc) or i >= len(kp) or sc[i] < MIN_KP_CONF:
        return None
    return float(kp[i][1])


def _hip_center_y(kp, sc):
    ys = [y for y in (_pt_y(kp, sc, L_HIP), _pt_y(kp, sc, R_HIP)) if y is not None]
    return float(np.mean(ys)) if ys else None


def _torso_len(kp, sc):
    """|hombro - cadera| en px — escala estable a la pose, fallback si no hay bbox."""
    sho = [y for y in (_pt_y(kp, sc, L_SHO), _pt_y(kp, sc, R_SHO)) if y is not None]
    hip = [y for y in (_pt_y(kp, sc, L_HIP), _pt_y(kp, sc, R_HIP)) if y is not None]
    if not sho or not hip:
        return None
    return abs(float(np.mean(hip)) - float(np.mean(sho)))


def _smooth(a, win):
    if win <= 1 or len(a) < win:
        return a
    return np.convolve(a, np.ones(win) / win, mode="same")


def jump_index_for_track(samples):
    """
    samples: muestras de raw_tracks.json (ordenadas por frame), cada una con
    'bbox' y opcional 'pose' = {'kp','sc','avg'}. Devuelve el índice de salto,
    o None si no hay pose suficiente.
    """
    frames, hip_y, bbox_h, torso = [], [], [], []
    for s in samples:
        p = s.get("pose")
        if not p:
            continue
        kp, sc = p.get("kp"), p.get("sc")
        if not kp or not sc:
            continue
        hy = _hip_center_y(kp, sc)
        if hy is None:                 # cadera no fiable este frame → se omite
            continue
        b = s.get("bbox")
        frames.append(s.get("frame"))
        hip_y.append(hy)
        if b:
            bbox_h.append(float(b[3]) - float(b[1]))
        t = _torso_len(kp, sc)
        if t:
            torso.append(t)

    if len(hip_y) < MIN_POSE_SAMPLES:
        return None

    hip_y = np.asarray(hip_y, float)
    # Escala = estatura de pie en px. Bbox mediana; si falta, ~5x el torso.
    if bbox_h:
        scale = float(np.median(bbox_h))
    elif torso:
        scale = float(np.median(torso)) * 5.0
    else:
        return None
    if scale <= 1:
        return None

    sig = _smooth(hip_y, SMOOTH_WIN)
    # Saltar = y BAJA → picos en la señal invertida.
    peaks, _ = find_peaks(-sig, distance=JUMP_MIN_SPACING_FRAMES,
                          prominence=JUMP_MIN_PROMINENCE_FRAC * scale)

    n = len(sig)
    jumps = []
    for pk in peaks:
        lo, hi = max(0, pk - BASELINE_WIN), min(n, pk + BASELINE_WIN + 1)
        local_ground = float(np.max(sig[lo:hi]))   # pies plantados cerca del salto
        rise_px = local_ground - float(sig[pk])
        if rise_px <= 0:
            continue
        jumps.append({
            "frame": int(frames[pk]) if frames[pk] is not None else None,
            "rise_px": round(rise_px, 1),
            "index": round(rise_px / scale, 3),     # fracción de estatura
        })

    jumps.sort(key=lambda j: -j["index"])
    idxs = [j["index"] for j in jumps]
    return {
        "pose_samples": len(hip_y),
        "scale_px": round(scale, 1),
        "n_jumps": len(jumps),
        "max_index": idxs[0] if idxs else 0.0,
        "topN_mean_index": round(float(np.mean(idxs[:TOPN])), 3) if idxs else 0.0,
        "jumps": jumps[:TOPN],
    }


def run(raw_tracks_path, roster_path=None):
    data = json.loads(Path(raw_tracks_path).read_text())
    players = {}
    if roster_path:
        roster = json.loads(Path(roster_path).read_text())
        players = {str(k): v for k, v in roster.get("players", {}).items()}

    out = {}
    for tid, samples in data.items():
        samples = sorted(samples, key=lambda s: (s.get("frame") or 0))
        res = jump_index_for_track(samples)
        if res is None:
            continue
        res["jersey"] = tid
        res["player_name"] = players.get(str(tid))   # None si rival/anónimo
        out[tid] = res
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Índice de salto relativo por jugadora desde raw_tracks.json de CLARA.")
    ap.add_argument("raw_tracks", help="raw_tracks.json (CLARA con --pose rtmlib)")
    ap.add_argument("--roster", default=None, help="roster.json para nombrar dorsales")
    ap.add_argument("--out", default=None, help="guardar resultado en JSON")
    a = ap.parse_args()

    res = run(a.raw_tracks, a.roster)
    if not res:
        print("Sin tracks con pose suficiente. ¿Corriste CLARA con --pose rtmlib "
              "y --stride bajo?")
        return
    ranked = sorted(res.items(), key=lambda kv: -kv[1]["max_index"])
    print(f"{'dorsal':<8}{'nombre':<14}{'salto máx':>10}{'top3':>8}"
          f"{'#saltos':>9}{'muestras':>10}")
    for tid, r in ranked:
        name = r.get("player_name") or "(anónimo)"
        print(f"{tid:<8}{name:<14}{r['max_index']:>10.3f}{r['topN_mean_index']:>8.3f}"
              f"{r['n_jumps']:>9}{r['pose_samples']:>10}")
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False))
        print(f"\nGuardado en {a.out}")


if __name__ == "__main__":
    import device_utils
    device_utils.enable_utf8_stdout()  # banners con simbolos en consolas cp1252
    main()
