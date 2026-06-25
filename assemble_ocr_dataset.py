#!/usr/bin/env python3
"""
assemble_ocr_dataset.py — arma el dataset OCR final desde un manifiesto.

Entrada: manifest.json = [{"file": "<ruta abs al crop>", "number": "12"}, ...]
(lo produce el workflow de etiquetado por agentes).

Salida en --out:
  images/<fn>.jpg            crops planos (copiados)
  gt.txt                     "images/<fn>.jpg\t<number>"  (formato STR)
  gt_train.txt / gt_val.txt  split 90/10 determinista
  labels.json                {fn: number}
  by_number/<n>/<fn>.jpg     copia organizada por número (para ojear balance)

Uso:
  python assemble_ocr_dataset.py --manifest manifest.json --out data/dorsales/ocr_dataset
"""
import argparse
import json
import shutil
from collections import Counter
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="data/dorsales/ocr_dataset")
    ap.add_argument("--val-every", type=int, default=10, help="1 de cada N a validación")
    args = ap.parse_args()

    rows = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    out = Path(args.out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    (out / "by_number").mkdir(parents=True, exist_ok=True)

    labels, gt_lines, train, val = {}, [], [], []
    counts = Counter()
    used = set()
    n = 0
    for i, r in enumerate(sorted(rows, key=lambda x: (str(x["number"]), x["file"]))):
        src = Path(r["file"])
        num = str(r["number"]).strip()
        if not src.exists() or not num:
            continue
        # nombre único y estable: <number>__<stem>
        fn = f"{num}__{src.stem}{src.suffix}"
        if fn in used:
            fn = f"{num}__{src.stem}_{i}{src.suffix}"
        used.add(fn)
        shutil.copy2(src, img_dir / fn)
        bn = out / "by_number" / num
        bn.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, bn / fn)
        rel = f"images/{fn}"
        labels[fn] = num
        gt_lines.append(f"{rel}\t{num}")
        (val if n % args.val_every == args.val_every - 1 else train).append(f"{rel}\t{num}")
        counts[num] += 1
        n += 1

    (out / "gt.txt").write_text("\n".join(gt_lines) + "\n", encoding="utf-8")
    (out / "gt_train.txt").write_text("\n".join(train) + "\n", encoding="utf-8")
    (out / "gt_val.txt").write_text("\n".join(val) + "\n", encoding="utf-8")
    (out / "labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2),
                                     encoding="utf-8")

    print(f"dataset OCR -> {out}/")
    print(f"  {n} crops | {len(counts)} números distintos | train {len(train)} / val {len(val)}")
    print("  distribución:", dict(sorted(counts.items(), key=lambda kv: -kv[1])))


if __name__ == "__main__":
    main()
