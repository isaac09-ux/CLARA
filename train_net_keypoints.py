#!/usr/bin/env python3
"""
train_net_keypoints.py - Entrena el detector de keypoints (red/antenas/postes)
de RF-DETR a partir del COCO que produce kp_annotator.py.

PASO 2 del pipeline: red_coco.json (+ frames) -> checkpoint RF-DETR Keypoint.

Hace dos cosas:
  1) Prepara el dataset en el layout que espera RF-DETR (Roboflow-style):
       <out_dir>/dataset/{train,valid}/_annotations.coco.json  (+ imagenes)
     a partir de un solo COCO + carpeta de frames.
  2) Hace fine-tune de RFDETRKeypointPreview siguiendo el cookbook oficial y
     guarda un checkpoint auto-contenido (.pth) cargable con from_checkpoint().

Requisitos (GPU recomendada):
    pip install "rfdetr[train,visual]==1.8.0"   # los keypoints van en el RC, no en la estable
    pip install roboflow pandas seaborn          # solo si quieres las graficas del cookbook

Uso:
    python train_net_keypoints.py --coco red_coco.json --frames ./VID-..._frames \
        --out-dir runs/red --epochs 50 --batch-size 8 --val-split 0.2

NOTA: la parte de entrenamiento NO se prueba aqui (necesita GPU + el paquete RC +
tus datos reales). La preparacion de dataset (split/copia/remap) si esta probada.
"""

import argparse
import json
import random
import shutil
from pathlib import Path


# ---------------------------------------------------------------------------
# 1) Preparacion de dataset: COCO unico -> layout train/valid Roboflow-style.
#    (Importable y testeable sin rfdetr instalado.)
# ---------------------------------------------------------------------------
def _subset_coco(coco, image_ids):
    """Devuelve un COCO nuevo con solo las imagenes/anotaciones de image_ids."""
    ids = set(image_ids)
    images = [im for im in coco["images"] if im["id"] in ids]
    anns = [a for a in coco["annotations"] if a["image_id"] in ids]
    return {"images": images, "annotations": anns, "categories": coco["categories"]}


def prepare_dataset(coco_path, frames_dir, out_dir, val_split=0.2, seed=7):
    """
    Lee un COCO de keypoints + carpeta de frames y escribe:
        out_dir/{train,valid}/_annotations.coco.json  (+ imagenes copiadas)
    Solo incluye imagenes con al menos un keypoint visible. Devuelve (n_train, n_val).
    """
    coco = json.loads(Path(coco_path).read_text())
    frames_dir = Path(frames_dir)
    out_dir = Path(out_dir)

    # imagenes con anotacion utilizable
    annotated_ids = {a["image_id"] for a in coco["annotations"] if a.get("num_keypoints", 0) > 0}
    images = [im for im in coco["images"] if im["id"] in annotated_ids]
    if not images:
        raise SystemExit("El COCO no tiene imagenes con keypoints visibles. Anota mas frames.")

    rng = random.Random(seed)
    rng.shuffle(images)
    n_val = max(1, int(round(len(images) * val_split))) if len(images) > 1 else 0
    val_imgs = images[:n_val]
    train_imgs = images[n_val:] or images  # nunca dejes train vacio
    splits = {"train": train_imgs, "valid": val_imgs}

    counts = {}
    for split, imgs in splits.items():
        split_dir = out_dir / split
        split_dir.mkdir(parents=True, exist_ok=True)
        ids = [im["id"] for im in imgs]
        sub = _subset_coco(coco, ids)
        # copiar imagenes referenciadas
        copied = 0
        for im in imgs:
            src = frames_dir / im["file_name"]
            if not src.exists():
                print(f"  aviso: falta {src}, se omite")
                continue
            shutil.copy2(src, split_dir / im["file_name"])
            copied += 1
        (split_dir / "_annotations.coco.json").write_text(json.dumps(sub, indent=2))
        counts[split] = copied
        print(f"  {split}: {copied} imagenes -> {split_dir}")

    return counts.get("train", 0), counts.get("valid", 0)


def derive_flip_pairs(keypoint_names):
    """
    Pares de flip izquierda<->derecha por convencion de nombres ('left'/'right').
    Indices 0-based. Imprime el resultado para que lo verifiques: un par mal
    indexado corrompe el aug de flip horizontal en un objeto simetrico como la red.
    """
    idx = {n: i for i, n in enumerate(keypoint_names)}
    pairs, seen = [], set()
    for n, i in idx.items():
        if "left" in n:
            mate = n.replace("left", "right")
            if mate in idx and (i, idx[mate]) not in seen and (idx[mate], i) not in seen:
                pairs.append([i, idx[mate]])
                seen.add((i, idx[mate]))
    return pairs


# ---------------------------------------------------------------------------
# 2) Entrenamiento (importa rfdetr de forma perezosa).
# ---------------------------------------------------------------------------
def train(dataset_dir, out_dir, args):
    import torch
    from rfdetr import RFDETRKeypointPreview
    from rfdetr.config import KeypointTrainConfig
    from rfdetr.datasets._keypoint_schema import infer_coco_keypoint_schema
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
    from rfdetr.training.callbacks.best_model import BestModelCallback
    from rfdetr.utilities.reproducibility import seed_all

    dataset_dir = Path(dataset_dir)
    train_ann = dataset_dir / "train" / "_annotations.coco.json"

    # --- esquema desde el COCO de train (nombres, conteo de kpts, sigmas OKS) ---
    schema = infer_coco_keypoint_schema(train_ann)
    class_names = schema.class_names
    num_keypoints_per_class = schema.num_keypoints_per_class
    num_classes = len(class_names)
    oks_sigmas = schema.keypoint_oks_sigmas
    active_counts = [c for c in num_keypoints_per_class if c > 0]
    validate_kpts = len(set(active_counts)) <= 1  # OKS exige un solo conteo de kpts

    keypoint_names = schema.keypoint_names[0] if getattr(schema, "keypoint_names", None) else None
    flip_pairs = [] if args.no_flip_pairs else (
        derive_flip_pairs(keypoint_names) if keypoint_names else []
    )
    print(f"clases={class_names} | kpts/clase={num_keypoints_per_class} | "
          f"validacion_oks={validate_kpts} | flip_pairs={flip_pairs}")

    seed_all(args.seed)
    variant = RFDETRKeypointPreview(
        num_classes=num_classes,
        num_keypoints_per_class=num_keypoints_per_class,
    )
    variant.model_config.model_name = type(variant).__name__

    train_config = KeypointTrainConfig(
        dataset_file="roboflow",
        dataset_dir=str(dataset_dir),
        output_dir=str(out_dir),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,   # sube el batch efectivo sin mas VRAM (clave en RTX 5050)
        num_workers=args.num_workers,
        lr=args.lr,
        lr_encoder=args.lr,
        use_ema=args.use_ema,
        run_test=False,
        compute_train_metrics=True,
        compute_val_loss=True,
        multi_scale=False,
        expanded_scales=False,
        do_random_resize_via_padding=False,
        tensorboard=False,
        wandb=False,
        mlflow=False,
        clearml=False,
        class_names=class_names,
        keypoint_flip_pairs=flip_pairs,
        keypoint_oks_sigmas=oks_sigmas if validate_kpts else None,
        notes={
            "task": "net/antenna/post keypoints for court calibration",
            "num_keypoints_per_class": num_keypoints_per_class,
            "keypoint_flip_pairs": flip_pairs,
        },
        progress_bar="tqdm",
    )

    datamodule = RFDETRDataModule(variant.model_config, train_config)
    model = RFDETRModelModule(variant.model_config, train_config)
    trainer = build_trainer(train_config, variant.model_config)

    # BestModelCallback ya guarda el mejor checkpoint en out_dir durante el fit.
    trainer.fit(model, datamodule=datamodule, ckpt_path=args.resume or None)

    # checkpoint final auto-contenido (cargable con RFDETRKeypointPreview.from_checkpoint)
    raw_model = getattr(model.model, "_orig_mod", model.model)
    final_path = Path(out_dir) / "checkpoint_final.pth"
    torch.save(
        BestModelCallback._build_checkpoint_payload(
            raw_model.state_dict(),
            train_config.model_dump(),
            trainer,
            model_name="RFDETRKeypointPreview",
            model_config_dict=variant.model_config.model_dump(),
        ),
        final_path,
    )
    print(f"checkpoint final -> {final_path}")
    print("carga con: RFDETRKeypointPreview.from_checkpoint(<path>)")
    return final_path


def main():
    ap = argparse.ArgumentParser(description="Entrena keypoints de red para RF-DETR")
    ap.add_argument("--coco", required=True, help="COCO de kp_annotator.py (red_coco.json)")
    ap.add_argument("--frames", required=True, help="carpeta con los frames referenciados")
    ap.add_argument("--out-dir", default="runs/net", help="raiz de salida (dataset + checkpoints)")
    ap.add_argument("--val-split", type=float, default=0.2)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--use-ema", action="store_true", help="EMA: +precision, +tiempo (recomendado en prod)")
    ap.add_argument("--no-flip-pairs", action="store_true", help="desactiva pares de flip izq/der")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--resume", default=None, help="ruta a checkpoint PTL para reanudar")
    ap.add_argument("--prepare-only", action="store_true", help="solo arma el dataset, no entrena")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    dataset_dir = out_dir / "dataset"
    print("Preparando dataset...")
    n_tr, n_val = prepare_dataset(args.coco, args.frames, dataset_dir, args.val_split, args.seed)
    print(f"Dataset listo: {n_tr} train / {n_val} valid en {dataset_dir}")

    if args.prepare_only:
        return
    print("Entrenando...")
    train(dataset_dir, out_dir, args)


if __name__ == "__main__":
    main()
