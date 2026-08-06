# -*- coding: utf-8 -*-
"""
ab_deshake_pulso.py — el pareado que faltaba: deshake OFF vs ON sobre
material a pulso REAL (corpus nac_), donde no hay verdad sintética.

Aquí no existe referencia limpia (el movimiento vino con el video), así
que no se puede medir recall. Lo que sí se puede comparar, pareado sobre
LOS MISMOS frames, es la COHERENCIA de lo detectado:

  - detecciones totales (más balón visto = más señal río abajo)
  - vuelos parabólicos que explica `ball_trajectory._segment_flights`
    (la gravedad como regla: un detector que ve mejor produce arcos que
    una parábola explica; el ruido no se deja)
  - puntos dentro de vuelos ajustados ("explicados por gravedad") y su
    residual RMS
  - tiempo de cómputo

Honestidad del diseño:
  - El segmento de trabajo se corta con ffmpeg -c copy (sin recomprimir):
    ambos brazos leen EL MISMO archivo, byte a byte.
  - Un run por video: nada de elegir el pedazo bonito. El inicio se fija
    en el frame 1000 (saltar acomodo de cámara) y el largo en 3000
    (100 s a 30 fps) para todos.
  - Métrica primaria declarada ANTES de correr: puntos explicados por
    vuelos con fit válido. Las demás son contexto.

Uso: ab_deshake_pulso.py [--videos v1,v2,...] [--frames N] [--ini N]
"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"C:\Users\isaac\CLARA\src")
sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
VID = RAIZ / "data" / "videos"
TMP = RAIZ / "scratchpad" / "deshake_pulso_tmp"
SALIDA = None   # se fija en main() con el INI real (tandas separadas)

# Los 5 con _estab_resumen son los confirmados a pulso (por eso se
# estabilizaron); 183WwxRkPW es el donante del perfil de movimiento del
# experimento sintético. Se toman 3 para variedad sin quemar el día.
VIDEOS = ["nac_183WwxRkPW", "nac_1DGcSLrvQR", "nac_1Epgo9vjtX"]
INI = 1000       # frame de arranque (saltar acomodo de cámara)
N = 3000         # frames por video (100 s a 30 fps)

for i, a in enumerate(sys.argv):
    if a == "--videos":
        VIDEOS = sys.argv[i + 1].split(",")
    elif a == "--frames":
        N = int(sys.argv[i + 1])
    elif a == "--ini":
        INI = int(sys.argv[i + 1])


def buscar_modelo():
    for p in (RAIZ / "modelos", RAIZ / "models", RAIZ):
        for f in p.rglob("*vball*.onnx"):
            return f
    raise SystemExit("no encontré el .onnx de VballNet")


def cortar(nombre):
    """Segmento de trabajo sin recomprimir. -ss por frames exactos no
    existe con -c copy (corta en keyframe), pero AMBOS brazos leen este
    mismo archivo: el corte impreciso es idéntico para los dos."""
    src = VID / f"{nombre}.mp4"
    dst = TMP / f"{nombre}_i{INI}_seg.mp4"
    if dst.exists():
        return dst
    import cv2
    cap = cv2.VideoCapture(str(src))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    t0 = INI / fps
    dur = N / fps
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t0:.3f}",
         "-i", str(src), "-t", f"{dur:.3f}", "-c", "copy", str(dst)],
        check=True)
    return dst


def vuelos(dets, fps, W):
    """Coherencia por gravedad: dedup, cortes temporales y split-and-fit
    de ball_trajectory con SUS defaults (min_pts_fit=4, residual 2% del
    ancho REAL del video).

    LECCIÓN (primer intento, 2026-08-06): _segment_flights devuelve el
    fit aunque haya llegado a max_depth sin converger — contar todo lo
    que trae fit dio "1418 de 1443 pts en vuelo" con rms mediano de 95
    px. Un vuelo solo cuenta si su rms PASA el umbral de producción."""
    import ball_trajectory as bt
    pts = [{"frame": int(d["frame"]), "img_x": float(d["x"]),
            "img_y": float(d["y"]), "conf": float(d.get("conf", 0.0))}
           for d in dets]
    pts = bt._dedup_by_frame(pts)
    runs = bt._split_temporal(pts, max_gap_frames=int(1.0 * fps))
    tope = 0.02 * W
    ajustados, puntos_ok, residuales, largos, sueltos = 0, 0, [], [], 0
    for r in runs:
        for seg, fit in bt._segment_flights(
                r, min_pts_fit=4, max_residual_px=tope):
            if fit is not None and len(seg) >= 4 and fit[2] <= tope:
                ajustados += 1
                puntos_ok += len(seg)
                residuales.append(fit[2])
                largos.append(len(seg))
            else:
                sueltos += len(seg)
    import numpy as np
    return {
        "detecciones": len(pts),
        "vuelos_ajustados": ajustados,
        "puntos_en_vuelos": puntos_ok,          # <- métrica primaria
        "puntos_sueltos": sueltos,              # contexto: ruido no explicado
        "largo_mediano": float(np.median(largos)) if largos else 0.0,
        "rms_mediano_px": round(float(np.median(residuales)), 2)
        if residuales else None,
        "umbral_rms_px": round(tope, 1),
    }


def main():
    global SALIDA
    SALIDA = RAIZ / "scratchpad" / f"ab_deshake_pulso_i{INI}.json"
    TMP.mkdir(exist_ok=True)
    modelo = buscar_modelo()
    print(f"modelo: {modelo.name}")
    from ball_vballnet import detect_balls
    import cv2

    resultados = []
    for nombre in VIDEOS:
        seg = cortar(nombre)
        cap = cv2.VideoCapture(str(seg))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()
        print(f"\n=== {nombre} · {nf} frames · {fps:.1f} fps · W={W} ===")
        fila = {"video": nombre, "frames": nf, "fps": round(fps, 2),
                "ancho": W}
        for deshake in (False, True):
            brazo = "ON" if deshake else "OFF"
            crudo = TMP / f"{nombre}_i{INI}_dets_{brazo}.json"
            if crudo.exists():          # reanudable y re-puntuable
                dets = json.loads(crudo.read_text(encoding="utf-8"))
                seg_t = None
            else:
                t0 = time.time()
                dets = detect_balls(str(seg), str(modelo), verbose=False,
                                    deshake=deshake)
                seg_t = round(time.time() - t0, 1)
                crudo.write_text(json.dumps(dets), encoding="utf-8")
            v = vuelos(dets, fps, W)
            v["seg"] = seg_t
            fila["ON" if deshake else "OFF"] = v
            print(f"  deshake {'ON ' if deshake else 'OFF'}: "
                  f"{v['detecciones']} det · {v['vuelos_ajustados']} vuelos "
                  f"· {v['puntos_en_vuelos']} pts en vuelo · "
                  f"rms {v['rms_mediano_px']} px · {seg_t}s", flush=True)
        off, on = fila["OFF"], fila["ON"]
        fila["delta_puntos_en_vuelos"] = on["puntos_en_vuelos"] - \
            off["puntos_en_vuelos"]
        resultados.append(fila)
        SALIDA.write_text(json.dumps(resultados, ensure_ascii=False,
                                     indent=1), encoding="utf-8")

    print(f"\nresultado en {SALIDA}")
    tot_off = sum(r["OFF"]["puntos_en_vuelos"] for r in resultados)
    tot_on = sum(r["ON"]["puntos_en_vuelos"] for r in resultados)
    print(f"TOTAL puntos-en-vuelo: OFF {tot_off} · ON {tot_on} "
          f"({'+' if tot_on >= tot_off else ''}{tot_on - tot_off})")


if __name__ == "__main__":
    main()
