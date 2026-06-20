# Datasets de cancha (court) — qué es cada uno y qué entrena

Tres recursos para detección de cancha. **NO son fusionables**: distintas tareas y
esquemas. Cada uno entrena un modelo distinto. Elige según el enfoque.

| Carpeta / archivo | Tarea | Esquema | Imgs | Fuente / licencia |
|---|---|---|---|---|
| `data/court_keypoints/` | Keypoints | **10 pts** (Lu,Ld,Ad,Au,Mu,Md,Su,Sd,Rd,Ru) | 255 (178/52/25) | Roboflow, **CC BY 4.0** |
| `data/court_segmentation/` | Segmentación | máscara polígono "Court" | 1245 (train) | Roboflow, **CC BY 4.0** |
| `../court_coco.json` + `../schema_court.json` | Keypoints | **8 pts** (atk/base × L/R × front/back) | 80 (auto, escaso) | propio (CLARA) |

> Los 10 keypoints de `court_keypoints` = 5 líneas transversales × 2 extremos
> (L=fondo izq, A=ataque cerca, M=línea central/red, S=ataque lejos, R=fondo der;
> u/d = intersección con cada lateral). Es un esquema **distinto** al nuestro de 8
> (atk/base). No se pueden meter en el mismo COCO.

## Atribución (requerida por CC BY 4.0)

- **court_keypoints** — "Volleykeypoint" v2, workspace `alitmz20`.
  https://universe.roboflow.com/alitmz20/volleykeypoint — CC BY 4.0.
- **court_segmentation** — "court-segmentation" v2, workspace `players-oly33`.
  https://universe.roboflow.com/players-oly33/court-segmentation-qh52o/dataset/2 — CC BY 4.0.

Re-descargar (no requiere commitear nada; la API key va por entorno):
```
set ROBOFLOW_API_KEY=...           # NO la pongas en código
python - <<'PY'
import os, dotenv, dotenv.main
dotenv.load_dotenv = dotenv.main.load_dotenv = lambda *a, **k: False  # .env UTF-16 rompe a dotenv
from roboflow import Roboflow
rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
rf.workspace("alitmz20").project("volleykeypoint").version(2).download("coco", location="data/court_keypoints")
rf.workspace("players-oly33").project("court-segmentation-qh52o").version(2).download("yolo26", location="data/court_segmentation")
PY
```

## Cómo entrenar cada uno (en la nube / GPU)

**1) Court KEYPOINTS (10-pt, real) — el que vale para Motor A de `net_calibration`.**
`train_net_keypoints.py` es esquema-agnóstico (lee el esquema del COCO con
`infer_coco_keypoint_schema`), y el layout de Roboflow ya es el de RF-DETR:
```
pip install "rfdetr[train,visual]==1.8.0"
python -c "import train_net_keypoints as T; T.train('data/court_keypoints','runs/court_kp', __import__('argparse').Namespace(epochs=50,batch_size=8,grad_accum=2,num_workers=8,lr=2e-5,use_ema=False,no_flip_pairs=False,seed=7,resume=None))"
```
(o adapta `main()`; el dataset ya trae train/valid/test con `_annotations.coco.json`.)

**2) Court SEGMENTATION (máscara) — modelo aparte (YOLO-seg), complementa a SAM.**
```
pip install ultralytics
yolo segment train data=data/court_segmentation/data.yaml model=yolo11n-seg.pt epochs=100 imgsz=640
```
Nota: el export solo trae `train/` poblado (1245); `valid/`/`test/` vienen vacíos
— haz un split antes, o usa `val` sobre un subconjunto.

**3) Nuestro 8-pt (`court_coco.json`)** — auto-etiquetado escaso (80, 2 cámaras).
Esquema distinto al de Roboflow; quedó como experimento. Para keypoints usa el (1).

## Recomendación

- **Keypoints de cancha**: entrena con `data/court_keypoints` (real, 10-pt). Nuestro
  8-pt no alcanza y es otro esquema.
- **Segmentación**: `data/court_segmentation` (1245 img) es el dataset más grande;
  un YOLO-seg de cancha es robusto y encaja con el backend `court_segmentation` de CLARA.
- **La RED sigue siendo el modelo principal** (`red_coco.json`); cancha es bonus/apoyo.
