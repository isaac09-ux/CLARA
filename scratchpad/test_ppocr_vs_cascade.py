"""Test A/B: cascade actual (PARSeq-small -> GLM-OCR) vs PP-OCRv5 mobile_rec
(Baidu/PaddleOCR, via transformers) sobre los crops REALES guardados por
scratchpad/ocr_embudo.py en una corrida de scouting anterior.

No hay ground-truth de dorsal por crop (no hay roster.json de este partido),
así que la señal de comparación es:
  1) Acuerdo entre motores por crop.
  2) Consistencia POR TRACK: los ~9 crops de un mismo track deberían leer el
     mismo número si el motor es bueno (son la misma jugadora en distintos
     frames). Un motor que da lecturas dispersas dentro de un track es
     sospechoso; uno que converge a un solo número en la mayoría de sus crops
     es mas confiable.
  3) Tiempo total / por-crop de cada motor (relevante en CPU).

Uso:
    python scratchpad/test_ppocr_vs_cascade.py out/scout_134010/embudo_crops
"""
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import device_utils  # noqa: E402
device_utils.enable_utf8_stdout()
from jersey_id import (preprocess_for_ocr, clean_jersey_text,  # noqa: E402
                        ParseqEngine, GlmOcrEngine)

PPOCR_MODEL_ID = "PaddlePaddle/en_PP-OCRv5_mobile_rec_safetensors"


class PPOcrEngine:
    """Wrapper de prueba para PP-OCRv5 mobile_rec (recognizer puro, sin
    detector: reusa el mismo torso_crop ya localizado por CLARA)."""

    name = "ppocr"

    def __init__(self, model_id=PPOCR_MODEL_ID):
        import torch
        from transformers import AutoModelForTextRecognition, AutoImageProcessor
        self._torch = torch
        print(f"[test] Cargando PP-OCR ({model_id})...")
        self.proc = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForTextRecognition.from_pretrained(model_id)
        self.model.eval()
        n = sum(p.numel() for p in self.model.parameters())
        print(f"[test] PP-OCR cargado: {n/1e6:.1f}M params")

    def read(self, pil_img):
        inputs = self.proc(images=pil_img, return_tensors="pt")
        with self._torch.no_grad():
            out = self.model(**inputs)
        res = self.proc.post_process_text_recognition(out)[0]
        return res["text"], float(res["score"])


def load_crops(crops_dir):
    crops = []
    for p in sorted(Path(crops_dir).glob("*.jpg")):
        # tag = t{track}_{dorado|primeros}{i}_f{frame}
        stem = p.stem
        track = stem.split("_")[0][1:]
        tipo = "dorado" if "dorado" in stem else "primeros"
        crops.append((track, tipo, p))
    return crops


def timed_read(engine, pil_img):
    t0 = time.time()
    try:
        text, conf = engine.read(pil_img)
    except Exception as e:
        return f"ERROR:{e}", 0.0, time.time() - t0
    return text, conf, time.time() - t0


def main():
    crops_dir = sys.argv[1] if len(sys.argv) > 1 else "out/scout_134010/embudo_crops"
    crops = load_crops(crops_dir)
    print(f"{len(crops)} crops encontrados en {crops_dir}")

    parseq = ParseqEngine()
    glm = GlmOcrEngine()
    ppocr = PPOcrEngine()

    rows = []
    totals = defaultdict(float)
    counts = defaultdict(int)

    for track, tipo, path in crops:
        crop_bgr = cv2.imread(str(path))
        proc = preprocess_for_ocr(crop_bgr, min_side=128, max_side=448)
        pil = Image.fromarray(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))

        row = {"track": track, "tipo": tipo, "file": path.name}
        for tag, eng in (("parseq", parseq), ("glm", glm), ("ppocr", ppocr)):
            text, conf, dt = timed_read(eng, pil)
            text = clean_jersey_text(text) if not text.startswith("ERROR") else text
            row[tag] = {"text": text, "conf": round(conf, 3), "ms": round(dt * 1000)}
            totals[tag] += dt
            counts[tag] += 1
        rows.append(row)
        print(f"  t{track:<5} [{tipo:<9}] {path.name:<28} "
              f"parseq={row['parseq']['text']!r}({row['parseq']['conf']:.2f}) "
              f"glm={row['glm']['text']!r}({row['glm']['conf']:.2f}) "
              f"ppocr={row['ppocr']['text']!r}({row['ppocr']['conf']:.2f})")

    print("\n== TIEMPOS ==")
    for tag in ("parseq", "glm", "ppocr"):
        n = counts[tag]
        print(f"  {tag}: total={totals[tag]:.1f}s  promedio={1000*totals[tag]/max(n,1):.0f}ms/crop  n={n}")

    print("\n== CONSISTENCIA POR TRACK (moda == mismo numero en la mayoria de sus crops) ==")
    by_track = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for tag in ("parseq", "glm", "ppocr"):
            t = row[tag]["text"]
            if t and t.isdigit():
                by_track[row["track"]][tag].append(t)

    header = f"{'track':<7}{'parseq':<22}{'glm':<22}{'ppocr':<22}"
    print(header)
    for track in sorted(by_track, key=lambda x: int(x)):
        parts = [f"t{track:<6}"]
        for tag in ("parseq", "glm", "ppocr"):
            vals = by_track[track][tag]
            if not vals:
                parts.append(f"{'(sin lectura)':<22}")
                continue
            moda, n_moda = Counter(vals).most_common(1)[0]
            parts.append(f"{moda}x{n_moda}/{len(vals):<18}")
        print("".join(parts))

    import json
    out_path = Path(crops_dir).parent / "ppocr_ab_test.json"
    out_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    print(f"\nresultados crudos -> {out_path}")


if __name__ == "__main__":
    main()
