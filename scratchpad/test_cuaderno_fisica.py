# -*- coding: utf-8 -*-
"""test_cuaderno_fisica.py — la física del cuaderno contra verdad sintética.

Canibalizado del cerebro-de-mosca-en-Minecraft (2026-08-16): un mundo
donde la verdad es GRATIS por construcción. Se fabrican trayectorias
parabólicas con contactos en frames CONOCIDOS (+ ruido, huecos y falsos)
y se mide si detectar_intentos() los encuentra donde son.

CANDADO (lección deshake): esto prueba la CORRECCIÓN del código, no la
capacidad del detector real — lo sintético no acredita transferencia.
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.argv = [sys.argv[0]]
from cuaderno_setter import detectar_intentos

FPS, SPS = 30.0, 15.0        # como la línea real (30 fps, stride 2)
G = 0.55                      # px/frame^2 aparente (gravedad de juguete)
TOL_F = 6                     # tolerancia de acierto del frame de contacto


def arco(f0, x0, y_contacto, subida_px, muestras_por_s=SPS, ruido=1.5,
         dropout=0.05, rng=None):
    """Bajada + contacto en f0 + subida parabólica de `subida_px`."""
    rng = rng or random
    pts = []
    v0 = (2 * G * subida_px) ** 0.5
    paso = int(round(FPS / muestras_por_s))
    # bajada previa: CAÍDA LIBRE real desde ~caida_px arriba (la v1 del
    # generador amortiguaba la bajada y el test culpaba a las compuertas)
    caida_px = rng.uniform(60, 300)
    v_in = (2 * G * caida_px) ** 0.5
    k_max = int(v_in / (G * paso))          # hasta el pico anterior
    for k in range(min(int(0.8 * muestras_por_s), k_max), 0, -1):
        f = f0 - k * paso
        kf = k * paso
        y = y_contacto - (v_in * kf - 0.5 * G * kf * kf)
        pts.append((f, x0 + 0.4 * (f - f0), y))
    # subida + caída post-contacto
    t, f = 0, f0
    while t < 3 * muestras_por_s:
        y = y_contacto - (v0 * t * paso - 0.5 * G * (t * paso) ** 2)
        if y > y_contacto + 5:
            break
        pts.append((f, x0 + 0.6 * (f - f0), y))
        t += 1
        f = f0 + t * paso
    salida = []
    for f, x, y in pts:
        if rng.random() < dropout:
            continue
        salida.append((f, x + rng.gauss(0, ruido), y + rng.gauss(0, ruido)))
    return salida


def escenario(rng):
    """3-6 arcos verdaderos + ruido disperso + un teleport falso."""
    dets, verdad = [], []
    f = 100
    for _ in range(rng.randint(3, 6)):
        y_c = rng.uniform(600, 900)
        sub = rng.uniform(80, 350)
        dets += arco(f, rng.uniform(200, 1600), y_c, sub, rng=rng)
        verdad.append({"f": f, "subida": sub})
        f += rng.randint(90, 160)
    # falsos: detecciones estáticas lejanas (deben morir en tracklets)
    for _ in range(15):
        ff = rng.randint(80, f)
        dets.append((ff, rng.uniform(0, 1920), rng.uniform(100, 200)))
    # falsos ENCADENABLES (el modo de falla real del 08-16): un random
    # walk denso — cabezas/red que el detector confunde por rachas. No
    # deben fabricar contactos ni robarse la pista del balón.
    fx, fy = rng.uniform(300, 1600), rng.uniform(350, 550)
    for ff in range(80, f, 2):
        if rng.random() < 0.5:
            fx += rng.gauss(0, 12)
            fy += rng.gauss(0, 9)
            dets.append((ff, fx, fy))
    return sorted(dets), verdad


def main():
    rng = random.Random(20260816)
    tp = fp = fn = 0
    err_frames, perdidos = [], []
    for esc in range(20):
        dets, verdad = escenario(rng)
        intentos = detectar_intentos(dets, FPS, 1920, sps=SPS)
        hallados = [i["f_contacto"] for i in intentos]
        usados = set()
        for v in verdad:
            mejor = None
            for h in hallados:
                if h in usados or abs(h - v["f"]) > TOL_F:
                    continue
                if mejor is None or abs(h - v["f"]) < abs(mejor - v["f"]):
                    mejor = h
            if mejor is None:
                fn += 1
                perdidos.append(v["subida"])
            else:
                tp += 1
                usados.add(mejor)
                err_frames.append(abs(mejor - v["f"]))
        fp += len([h for h in hallados if h not in usados])
    if perdidos:
        import statistics
        print(f"  PERDIDOS: {len(perdidos)} · subida mediana "
              f"{statistics.median(perdidos):.0f}px "
              f"(rango {min(perdidos):.0f}-{max(perdidos):.0f})")
    total = tp + fn
    print(f"20 escenarios · {total} contactos sintéticos")
    print(f"  recall    : {tp}/{total} ({tp / total:.0%})")
    print(f"  falsos    : {fp}")
    print(f"  error medio del frame de contacto: "
          f"{sum(err_frames) / max(len(err_frames), 1):.1f} frames")
    assert tp / total >= 0.9, "RECALL SINTETICO <90%: la física está rota"
    assert fp <= total * 0.15, f"DEMASIADOS FALSOS: {fp}"
    print("OK: la física del cuaderno pasa la verdad sintética")


if __name__ == "__main__":
    main()
