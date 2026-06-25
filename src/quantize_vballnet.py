#!/usr/bin/env python3
"""
quantize_vballnet.py — Cuantiza VballNet a INT8 y MIDE si vale la pena.

VballNet gatea todo aguas abajo, así que acelerar su inferencia es plata. Pero
INT8 puede degradar la detección del balón (justo lo que no podemos perder), así
que esto NO solo cuantiza: compara fp32 vs INT8 en VELOCIDAD **y** en EXACTITUD
(acuerdo de la posición detectada en frames reales). Tú decides con datos.

Uso:
    # INT8 dinámico (pesos — sin datos de calibración)
    python src/quantize_vballnet.py quantize --model <fp32.onnx> --out <int8.onnx>

    # INT8 estático (QDQ, calibrado con ventanas reales del clip — mejor exactitud)
    python src/quantize_vballnet.py quantize-static --model <fp32.onnx> \
        --out <int8s.onnx> --clip out/Test1_clip.mp4 --n 40

    # fp16 (la palanca que SÍ acelera la iGPU AMD por DirectML)
    python src/quantize_vballnet.py to-fp16 --model <fp32.onnx> --out <fp16.onnx>

    # compara base vs candidato en un clip real (velocidad + acuerdo de posición),
    # MIDIENDO EN EL EP REAL (device_utils: DirectML en AMD, no CPU hardcodeado)
    python src/quantize_vballnet.py compare --fp32 <fp32.onnx> --int8 <cand.onnx> \
        --clip out/Test1_clip.mp4 --n 40

Veredicto que imprime: si INT8 es >X% más rápido Y el balón se mueve <R px de
donde lo ponía fp32 → vale; si degrada la posición → NO lo uses para el balón.
"""
import sys
import time
import argparse
from pathlib import Path

import numpy as np


def quantize(model_fp32, out_int8):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    out_int8 = Path(out_int8)
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(model_fp32), str(out_int8), weight_type=QuantType.QInt8)
    sz0 = Path(model_fp32).stat().st_size / 1e6
    sz1 = out_int8.stat().st_size / 1e6
    print(f"✓ INT8: {out_int8}  ({sz0:.1f}MB → {sz1:.1f}MB, {100*(1-sz1/sz0):.0f}% más chico)")


def to_fp16(model_fp32, out_fp16):
    """Convierte a fp16 — la precisión que SÍ acelera la iGPU AMD por DirectML
    (INT8 en GPU necesita Tensor-Core S8S8 que la 780M no tiene). keep_io_types
    deja las I/O en fp32 para no tocar el pre/post-proceso del adapter."""
    import onnx
    try:
        from onnxconverter_common import float16
    except ImportError:
        try:
            from onnxruntime.transformers import float16  # algunas versiones lo traen
        except ImportError as e:
            raise SystemExit(
                "[quantize] fp16 necesita onnxconverter_common: "
                "pip install onnxconverter-common") from e
    out_fp16 = Path(out_fp16)
    out_fp16.parent.mkdir(parents=True, exist_ok=True)
    m16 = float16.convert_float_to_float16(onnx.load(str(model_fp32)),
                                           keep_io_types=True)
    onnx.save(m16, str(out_fp16))
    sz0 = Path(model_fp32).stat().st_size / 1e6
    sz1 = out_fp16.stat().st_size / 1e6
    print(f"✓ fp16: {out_fp16}  ({sz0:.1f}MB → {sz1:.1f}MB)")


def quantize_static_int8(model_fp32, out_int8, clip, n=40):
    """INT8 ESTÁTICA (QDQ, S8S8) calibrada con ventanas REALES del clip — mejor
    exactitud que la dinámica. Acelera en CPU x86 con VNNI; en la iGPU AMD el INT8
    NO acelera (sin Tensor-Core) → ahí la palanca es fp16 (to-fp16)."""
    from onnxruntime.quantization import (quantize_static, QuantType,
                                          QuantFormat, CalibrationDataReader)
    import onnxruntime as ort
    wins = _windows(clip, n)
    if not wins:
        raise SystemExit("[quantize] no pude extraer ventanas del clip para calibrar")
    iname = ort.InferenceSession(
        str(model_fp32),
        providers=["CPUExecutionProvider"]).get_inputs()[0].name

    class _Reader(CalibrationDataReader):
        def __init__(self):
            self._it = iter([{iname: w} for w in wins])

        def get_next(self):
            return next(self._it, None)

    out_int8 = Path(out_int8)
    out_int8.parent.mkdir(parents=True, exist_ok=True)
    quantize_static(str(model_fp32), str(out_int8), _Reader(),
                    quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8)
    sz0 = Path(model_fp32).stat().st_size / 1e6
    sz1 = out_int8.stat().st_size / 1e6
    print(f"✓ INT8-static: {out_int8}  ({sz0:.1f}MB → {sz1:.1f}MB)")


def _windows(clip, n, seq=9, h=288, w=512):
    """n stacks de 9 frames grises (1,9,288,512) de zonas separadas del clip."""
    import cv2
    cap = cv2.VideoCapture(clip)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    starts = np.linspace(0, max(0, total - seq - 1), n).astype(int)
    out = []
    for s in starts:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(s))
        buf = []
        for _ in range(seq):
            ok, fr = cap.read()
            if not ok:
                break
            g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
            buf.append(cv2.resize(g, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
        if len(buf) == seq:
            out.append(np.stack(buf)[None])
    cap.release()
    return out


def _argmax_xy(heatmap):
    y, x = np.unravel_index(int(np.argmax(heatmap)), heatmap.shape)
    return float(x), float(y)


def compare(fp32, int8, clip, n=40):
    import device_utils
    wins = _windows(clip, n)
    if not wins:
        print("⚠ no pude extraer ventanas del clip"); return
    center = 9 // 2

    def sess(m):
        # Usa el MISMO reparto iGPU+CPU que CLARA en producción (device_utils),
        # NO CPUExecutionProvider hardcodeado. En la caja AMD el balón corre por
        # DirectML; medir en CPU hacía que fp16 saliera MÁS LENTO y se rechazara
        # la única precisión que acelera la iGPU (INT8-GPU necesita Tensor-Core
        # S8S8 que la 780M no tiene). Ahora el veredicto refleja el EP real.
        s = device_utils.make_ort_session(m)
        return s, s.get_inputs()[0].name

    sa, na = sess(str(fp32))
    sb, nb = sess(str(int8))
    print(f"  EP  base={sa.get_providers()[0]} · candidato={sb.get_providers()[0]}")
    # warmup
    sa.run(None, {na: wins[0]}); sb.run(None, {nb: wins[0]})

    ta = tb = 0.0
    dists = []
    for x in wins:
        t = time.perf_counter(); oa = sa.run(None, {na: x})[0]; ta += time.perf_counter() - t
        t = time.perf_counter(); ob = sb.run(None, {nb: x})[0]; tb += time.perf_counter() - t
        ha, hb = oa[0, center], ob[0, center]
        # posición en coords del modelo (512x288); el acuerdo en px del MODELO
        # es proporcional al acuerdo en el video (mismo factor de escala).
        xa, ya = _argmax_xy(ha); xb, yb = _argmax_xy(hb)
        dists.append(((xa - xb) ** 2 + (ya - yb) ** 2) ** 0.5)
    dists = np.array(dists)
    ta = ta / len(wins) * 1000; tb = tb / len(wins) * 1000
    speedup = 100 * (ta - tb) / ta
    agree2 = float((dists <= 2).mean() * 100)
    print(f"\n  velocidad:  fp32 {ta:.1f} ms/inf · INT8 {tb:.1f} ms/inf  → {speedup:+.0f}%")
    print(f"  posición (coords modelo 512x288): mediana Δ={np.median(dists):.1f}px, "
          f"p90={np.percentile(dists,90):.1f}px, acuerdo ≤2px={agree2:.0f}%")
    fast = speedup >= 15
    accurate = np.median(dists) <= 2 and agree2 >= 80
    print("\n  VEREDICTO:")
    if fast and accurate:
        print(f"    → VALE: {speedup:+.0f}% más rápido y la posición casi no se mueve. Úsalo.")
    elif not fast:
        print(f"    → NO vale: solo {speedup:+.0f}% (INT8 no acelera esta ruta/EP).")
    else:
        print(f"    → CUIDADO: acelera {speedup:+.0f}% PERO degrada la posición "
              f"(mediana {np.median(dists):.1f}px) — riesgoso para el balón que gatea todo.")


def main():
    ap = argparse.ArgumentParser(description="Cuantiza VballNet a INT8 y mide")
    sub = ap.add_subparsers(dest="mode", required=True)
    q = sub.add_parser("quantize"); q.add_argument("--model", required=True); q.add_argument("--out", required=True)
    qs = sub.add_parser("quantize-static")
    qs.add_argument("--model", required=True); qs.add_argument("--out", required=True)
    qs.add_argument("--clip", required=True); qs.add_argument("--n", type=int, default=40)
    f = sub.add_parser("to-fp16")
    f.add_argument("--model", required=True); f.add_argument("--out", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--fp32", required=True)
    c.add_argument("--int8", required=True,
                   help="candidato a comparar: INT8 (dinámico/estático) o fp16")
    c.add_argument("--clip", required=True); c.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    if a.mode == "quantize":
        quantize(a.model, a.out)
    elif a.mode == "quantize-static":
        quantize_static_int8(a.model, a.out, a.clip, a.n)
    elif a.mode == "to-fp16":
        to_fp16(a.model, a.out)
    else:
        compare(a.fp32, a.int8, a.clip, a.n)


if __name__ == "__main__":
    try:  # ✓/→ revientan en consolas Windows cp1252 sin esto
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    main()
