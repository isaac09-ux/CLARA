"""Benchmark A/B: PARSeq small vs grande + tasa de escalada a GLM.

Jugada (Isaac 2026-07-07): si las optimizaciones liberan presupuesto, subir a
un PARSeq más grande — lee más crops con confianza >= fast_accept (0.85) →
MENOS escaladas a GLM (3-5 s c/u) → posible ganar velocidad Y calidad juntas.

Mide sobre crops REALES del torneo (out/scout_*/embudo_crops si existen, o
crops recortados de raw_tracks) + el fixture GT del ISSSTE:
  - s/crop de cada PARSeq
  - % de lecturas con conf >= 0.85 (las que NO escalan a GLM)
  - aciertos contra GT donde lo hay
Veredicto: costo total estimado por 100 crops de la cascada con cada variante.

Correr SOLO con el CPU libre (los fps se contaminan con un run activo).
    python scratchpad/bench_ocr_parseq.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import device_utils  # noqa: E402
device_utils.enable_utf8_stdout()

CANDIDATOS = ["parseq", "parseq_patch16_224"]  # small (actual) vs base
GLM_S_POR_CROP = 4.0     # costo medido de GLM en este CPU (3-5 s)
FAST_ACCEPT = 0.85


def cargar_crops():
    """Crops reales: los del embudo (Tokio) + fixture ocr_eval si está."""
    from PIL import Image
    crops = []
    for pat in ("out/scout_134010/embudo_crops/*.jpg",
                "scratchpad/ocr_eval/*.png", "scratchpad/ocr_eval/*.jpg"):
        for p in Path(".").glob(pat):
            try:
                crops.append((p.name, Image.open(p).convert("RGB")))
            except Exception:
                pass
    return crops


def main():
    from jersey_id import ParseqEngine, clean_jersey_text
    crops = cargar_crops()
    if not crops:
        sys.exit("sin crops de prueba — corre primero ocr_embudo.py")
    print(f"[bench] {len(crops)} crops de prueba")
    resultados = {}
    for nombre in CANDIDATOS:
        try:
            eng = ParseqEngine(model_name=nombre)
        except Exception as e:
            print(f"[bench] {nombre}: no cargó ({e}) — se salta")
            continue
        t0 = time.time()
        lecturas = []
        for _, img in crops:
            try:
                txt, conf = eng.read(img)
                lecturas.append((clean_jersey_text(txt), conf))
            except Exception:
                lecturas.append(("", 0.0))
        dt = time.time() - t0
        aceptadas = sum(1 for t, c in lecturas if t and c >= FAST_ACCEPT)
        s_crop = dt / len(crops)
        # costo por 100 crops de la cascada: parseq siempre + GLM en las no aceptadas
        escaladas = 1.0 - aceptadas / len(crops)
        costo100 = 100 * s_crop + 100 * escaladas * GLM_S_POR_CROP
        resultados[nombre] = {
            "s_por_crop": round(s_crop, 3),
            "acepta_pct": round(100 * aceptadas / len(crops), 1),
            "escala_a_glm_pct": round(100 * escaladas, 1),
            "costo_cascada_100crops_s": round(costo100, 1),
            "lecturas_muestra": [f"{t}({c:.2f})" for t, c in lecturas[:10]],
        }
        print(f"[bench] {nombre}: {s_crop:.3f}s/crop, acepta {resultados[nombre]['acepta_pct']}%, "
              f"costo cascada/100 = {costo100:.0f}s")
    Path("out/torneo_2026-07-05/bench_parseq.json").write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False))
    print("[bench] -> out/torneo_2026-07-05/bench_parseq.json")


if __name__ == "__main__":
    main()
