# Datasets de cancha (court)

## `data/court_keypoints/` — KEYPOINTS de cancha (FUSIONADO, 10-pt)

Dataset **único** de keypoints de cancha, formato COCO / RF-DETR (train/valid/test):

| Split | Imgs | de Roboflow | nuestros (remapeados) |
|---|---|---|---|
| train | 242 | 178 | 64 |
| valid | 68 | 52 | 16 |
| test | 25 | 25 | 0 |
| **total** | **335** | **255** | **80** |

Esquema de **10 keypoints**: `Lu, Ld, Ad, Au, Mu, Md, Su, Sd, Rd, Ru`
= 5 líneas transversales × 2 laterales (R y L = líneas de fondo; S y A = de
ataque; M = línea central/red; u=lateral cercano, d=lateral lejano).

### Cómo se fusionó
- **Roboflow (255, etiquetas humanas reales)** — base limpia del dataset.
- **Nuestros 80 frames** (de `court_coco.json`, auto-etiquetados de los videos de
  scouting, esquema 8-pt) **remapeados** a los slots de 10-pt:
  `base_*→L/R (fondo)`, `atk_*→A/S (ataque)`; `M` sin equivalente (queda v=0).
  - ⚠️ Nuestros 80 son **auto/aproximados y escasos** (2 cámaras, 2 pts c/u) y el
    remapeo de convención (L/R, u/d) es **best-effort**, no garantizado idéntico al
    de Roboflow. Son el 24% del set; la mayoría limpia (255) domina. Si notas ruido
    en el modelo, entrena solo con los 255 (filtra por `file_name` que NO empiece
    con `20260520_` / `20260619_`).

### Entrenar (GPU/nube) — `train_net_keypoints.py` es esquema-agnóstico
```
pip install "rfdetr[train,visual]==1.8.0"
python -c "import train_net_keypoints as T, argparse; T.train('data/court_keypoints','runs/court_kp', argparse.Namespace(epochs=50,batch_size=8,grad_accum=2,num_workers=8,lr=2e-5,use_ema=False,no_flip_pairs=True,seed=7,resume=None))"
```
(el layout ya es RF-DETR; `infer_coco_keypoint_schema` lee los 10 nombres del COCO.)

## `data/court_segmentation/` — SEGMENTACIÓN (tarea distinta, NO fusionable)

Máscara poligonal de cancha (YOLO-seg), 1245 imgs (solo `train/` poblado).
Entrena un modelo **diferente** (no keypoints): no se puede meter en el COCO de
arriba. Complementa al backend `court_segmentation` de CLARA / a SAM.
```
pip install ultralytics
yolo segment train data=data/court_segmentation/data.yaml model=yolo11n-seg.pt epochs=100 imgsz=640
```
(Haz un split antes: `valid/`/`test/` vienen vacíos.)

## Atribución (CC BY 4.0 — requerida)
- Keypoints (parte Roboflow): "Volleykeypoint" v2, `alitmz20` —
  https://universe.roboflow.com/alitmz20/volleykeypoint — CC BY 4.0.
- Segmentación: "court-segmentation" v2, `players-oly33` —
  https://universe.roboflow.com/players-oly33/court-segmentation-qh52o/dataset/2 — CC BY 4.0.
- Parte propia (80): frames de scouting de CLARA, auto-etiquetados (`court_coco.json`).

> `../court_coco.json` (8-pt) queda como **fuente** de nuestra parte; el dataset
> entrenable ya es el fusionado de arriba. La **RED** (`red_coco.json`) sigue
> siendo el modelo principal; cancha es bonus/apoyo.
