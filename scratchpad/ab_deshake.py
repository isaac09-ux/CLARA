# -*- coding: utf-8 -*-
"""
ab_deshake.py — ¿sirve alinear los 9 frames de la ventana antes de inferir?

Diseño (pareado, con verdad sintética — sin etiquetar nada a mano):

  1. Clip ESTABLE donde el detector ya funciona. Sus detecciones limpias
     son la REFERENCIA.
  2. Se le inyecta movimiento de cámara CONOCIDO. Como la transformada
     es nuestra, la referencia se mapea exacto a coordenadas del video
     movido: verdad de posición gratis y sin error de etiquetado.
  3. Se corre el detector sobre el movido con deshake OFF y ON.
  4. Se comparan los tres brazos sobre LOS MISMOS frames.

El movimiento NO es jitter aleatorio por frame. Isaac ya refutó eso: una
cámara real hace paneos suaves con ráfagas, no ruido blanco. Aquí se
sintetiza como suma de dos ruidos suavizados (lento = paneo del operador,
rápido = pulso) y se REPORTA el perfil resultante para que el experimento
quede caracterizado y no supuesto.

Cuarto brazo obligatorio: deshake ON sobre el clip ESTABLE. Si degrada
material bueno, la palanca no es segura aunque ayude en el malo.

Uso: ab_deshake.py <video> [--frames N] [--nivel real|duro]
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"C:\Users\isaac\CLARA\src")
sys.stdout.reconfigure(encoding="utf-8")
RAIZ = Path(r"C:\Users\isaac\CLARA")
TMP = RAIZ / "scratchpad" / "deshake_tmp"
MODELO = None
TOL_PX = 12.0        # tolerancia de acierto, en píxeles del frame original
MARGEN = 110         # px que se sacrifican por lado para que el recorte
                     # se pueda mover sin salirse del frame grande


def buscar_modelo():
    for p in (RAIZ / "modelos", RAIZ / "models", RAIZ):
        for f in p.rglob("*vball*.onnx"):
            return f
    raise SystemExit("no encontré el .onnx de VballNet")


def perfil_movimiento(n, nivel, semilla=20260803):
    """Offsets acumulados (ox, oy) por frame.

    Se sintetiza la VELOCIDAD y se integra, no al revés. Una cámara a
    pulso está quieta, panea, y vuelve a quedarse quieta: distribución
    de cola pesada, no ruido gaussiano. El primer intento suavizaba
    ruido blanco y salía manso (mediana 0.56 px contra 0.20 real, pero
    p95 1.3 contra 6.9 — sin ráfagas, que es lo que de verdad rompe).

    Objetivo, medido en nac_183WwxRkPW:
    mediana 0.20 · p95 6.87 · max 39.9 · 7% de frames sobre 3 px.
    """
    rng = np.random.default_rng(semilla)
    esc = 1.0 if nivel == "real" else 2.5
    temblor = rng.standard_normal((n, 2)) * 0.25 * esc      # pulso base
    vel = temblor.copy()
    # ráfagas: paneos de ~8-25 frames con perfil de campana (arrancan y
    # frenan suave, como una muñeca que gira)
    n_raf = max(1, int(n * 0.07 / 15))
    for _ in range(n_raf):
        ini = rng.integers(0, max(1, n - 30))
        largo = int(rng.integers(8, 26))
        amp = rng.uniform(4.0, 14.0) * esc
        ang = rng.uniform(0, 2 * np.pi)
        campana = np.sin(np.linspace(0, np.pi, largo)) * amp
        vel[ini:ini + largo, 0] += campana * np.cos(ang)
        vel[ini:ini + largo, 1] += campana * np.sin(ang) * 0.5
    return np.cumsum(vel, axis=0)


def render(src, dst, off, n_frames, margen=MARGEN):
    """Simula la cámara moviendo un RECORTE dentro del frame grande.

    Dos intentos anteriores, dos artefactos:
      1. warpAffine con offsets subpíxel -> interpolación bilineal en
         todos los frames: el clip quedaba movido Y desenfocado. El
         balón son 3-5 px y se lo comía el blur.
      2. np.roll con borde replicado -> una banda de píxeles clonados
         que se desplaza. Una cámara real que panea revela escena NUEVA,
         no una banda clonada; y esa banda móvil es señal de movimiento
         fuerte justo donde el argmax global la puede confundir con el
         balón.

    Recortar resuelve las dos: sin interpolación (offsets enteros), y lo
    que entra por el borde es contenido real del frame. El precio es
    encuadre: se pierde `margen` px por lado, igual en ambos brazos.

    off=None -> recorte centrado fijo (el brazo LIMPIO), para que ambos
    brazos tengan exactamente el mismo encuadre y la misma escala.
    """
    cap = cv2.VideoCapture(str(src))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = W - 2 * margen, H - 2 * margen
    vw = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"),
                         fps, (w, h))
    for i in range(n_frames):
        ok, fr = cap.read()
        if not ok:
            break
        if off is None:
            x0, y0 = margen, margen
        else:
            x0 = int(np.clip(margen + off[i, 0], 0, W - w))
            y0 = int(np.clip(margen + off[i, 1], 0, H - h))
        vw.write(fr[y0:y0 + h, x0:x0 + w])
    cap.release()
    vw.release()
    return w, h


def correr(video, deshake):
    from ball_vballnet import detect_balls
    t0 = time.time()
    dets = detect_balls(str(video), str(MODELO), verbose=False,
                        deshake=deshake)
    return {int(d["frame"]): (d["x"], d["y"]) for d in dets}, \
        round(time.time() - t0, 1)


def evaluar(ref, pred, off, w, h, W, H, margen=MARGEN):
    """Recall pareado: de los frames donde el clip limpio vio balón,
    ¿cuántos lo ven en la posición esperada tras mover el recorte?

    El recorte se desplaza +off, así que dentro del recorte el contenido
    aparece en -off. Se excluyen los balones que el movimiento sacó del
    encuadre: no verlos no es fallo del detector.
    """
    ok = tot = fuera = 0
    for f, (x, y) in ref.items():
        if off is None:
            ex, ey = x, y
        else:
            dx = int(np.clip(margen + off[f, 0], 0, W - w)) - margen
            dy = int(np.clip(margen + off[f, 1], 0, H - h)) - margen
            ex, ey = x - dx, y - dy
        if not (0 <= ex < w and 0 <= ey < h):
            fuera += 1
            continue
        tot += 1
        p = pred.get(f)
        if p and ((p[0] - ex) ** 2 + (p[1] - ey) ** 2) ** 0.5 <= TOL_PX:
            ok += 1
    return ok, tot, fuera


def main():
    global MODELO
    args = sys.argv[1:]
    video = Path(args[0])
    n = int(args[args.index("--frames") + 1]) if "--frames" in args else 900
    nivel = args[args.index("--nivel") + 1] if "--nivel" in args else "real"
    MODELO = buscar_modelo()
    TMP.mkdir(parents=True, exist_ok=True)
    print(f"modelo: {MODELO.name}\nvideo : {video.name} · {n} frames · "
          f"nivel de movimiento: {nivel}")

    # enteros desde el principio: la evaluación debe usar EXACTAMENTE el
    # mismo desplazamiento que se renderizó, o el error de redondeo se
    # cuela como si fuera fallo del detector
    off = np.floor(perfil_movimiento(n, nivel)).astype(np.float64)
    d = np.linalg.norm(np.diff(off, axis=0), axis=1)
    print(f"\nperfil sintético por frame: mediana {np.median(d):.2f}px · "
          f"p95 {np.percentile(d, 95):.2f}px · max {d.max():.1f}px · "
          f">3px {(d > 3).mean():.0%}")
    print("  (referencia real medida en nac_183WwxRkPW: mediana 0.20 · "
          "p95 6.87 · max 39.9 · >3px 7%)")

    limpio = TMP / "limpio.mp4"
    movido = TMP / f"movido_{nivel}.mp4"
    print("\nrenderizando (recorte móvil, sin interpolar ni replicar)...",
          flush=True)
    cap0 = cv2.VideoCapture(str(video))
    W = int(cap0.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap0.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap0.release()
    w, h = render(video, limpio, None, n)
    render(video, movido, off, n)
    print(f"  frame grande {W}x{H} -> recorte {w}x{h} (margen {MARGEN}px)")

    print("corriendo los 4 brazos (esto tarda)...", flush=True)
    ref, t_ref = correr(limpio, False)
    est_on, t_eo = correr(limpio, True)
    mov_off, t_mo = correr(movido, False)
    mov_on, t_mn = correr(movido, True)

    print(f"\nreferencia (limpio, deshake OFF): {len(ref)} detecciones "
          f"en {n} frames · {t_ref}s")

    filas = [
        ("ESTABLE  deshake OFF", *evaluar(ref, ref, None, w, h, W, H), t_ref),
        ("ESTABLE  deshake ON ", *evaluar(ref, est_on, None, w, h, W, H),
         t_eo),
        ("MOVIDO   deshake OFF", *evaluar(ref, mov_off, off, w, h, W, H),
         t_mo),
        ("MOVIDO   deshake ON ", *evaluar(ref, mov_on, off, w, h, W, H),
         t_mn),
    ]

    print(f"\n{'brazo':<22}{'recall':>16}{'fuera':>7}{'seg':>8}")
    print("-" * 55)
    for nombre, ok, tot, fuera, seg in filas:
        r = ok / tot if tot else 0
        print(f"{nombre:<22}{ok:>6}/{tot:<4} ({r:>4.0%}){fuera:>7}{seg:>8.1f}")

    _, _, _, _, _ = filas[0]
    r_off = filas[2][1] / max(filas[2][2], 1)
    r_on = filas[3][1] / max(filas[3][2], 1)
    r_est_on = filas[1][1] / max(filas[1][2], 1)
    print(f"\nEfecto en material MOVIDO : {r_off:.0%} -> {r_on:.0%} "
          f"({(r_on - r_off) * 100:+.1f} puntos)")
    print(f"Control en material ESTABLE: {r_est_on:.0%} "
          f"(si baja mucho, la palanca no es segura)")
    print(f"Costo de tiempo           : {filas[3][4] / max(filas[2][4], 1e-9):.2f}x")

    (RAIZ / "scratchpad" / f"ab_deshake_{nivel}.json").write_text(
        json.dumps({"video": video.name, "frames": n, "nivel": nivel,
                    "perfil": {"mediana": float(np.median(d)),
                               "p95": float(np.percentile(d, 95)),
                               "max": float(d.max())},
                    "brazos": [{"nombre": f[0], "ok": f[1], "tot": f[2],
                                "fuera": f[3], "seg": f[4]} for f in filas]},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
