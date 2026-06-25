#!/usr/bin/env python3
"""
build_label_workflow.py — inyecta la lista de crops en el template del workflow
de etiquetado por agentes (los scripts de workflow no leen del disco).

Uso:
  python build_label_workflow.py --crops-dir data/dorsales/harvest \
      --out _label_crops.js
Luego (lo corre Claude con la tool Workflow):
  Workflow({ scriptPath: "<ruta absoluta a _label_crops.js>" })
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops-dir", required=True, help="carpeta con los .jpg a etiquetar")
    ap.add_argument("--template", default="label_crops_workflow.template.js")
    ap.add_argument("--out", default="_label_crops.js")
    args = ap.parse_args()

    crops = sorted(Path(args.crops_dir).glob("*.jpg"))
    paths = [p.resolve().as_posix() for p in crops]
    if not paths:
        raise SystemExit(f"No hay .jpg en {args.crops_dir}")

    tpl = Path(args.template).read_text(encoding="utf-8")
    final = tpl.replace("__CROPS_JSON__", json.dumps(paths))
    Path(args.out).write_text(final, encoding="utf-8")
    print(f"{len(paths)} crops embebidos -> {args.out}")
    print(f"ruta absoluta para Workflow: {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
