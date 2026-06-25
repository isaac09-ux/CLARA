# Fine-tune de VballNet (refuerza tu método sin tocarlo)

VballNet ya es el path recomendado de balón, pero el README es honesto: **34%
de recall en tu gym, 68% en uno nuevo**. Y el recall del balón **gatea todo lo
de aguas abajo** — `segment_rallies` (clara.py) corta rallies por huecos en las
detecciones, y `touch_machine.py` sólo ve un toque donde hay trayectoria. Subir
recall es el multiplicador de fuerza de CLARA.

Este doc cubre los dos levers, del más barato al más caro:

1. **Bajar el umbral** (cero entrenamiento, minutos) → `ball_threshold_sweep.py`.
2. **Fine-tunear los pesos** con footage de Las Chispas, **misma arquitectura**
   (por eso es "sin tocar tu método"): mismo `seq9 grayscale`, sólo mejores
   pesos. Necesita GPU (Colab mientras llega la RTX) y un poco de etiquetado.

---

## Lever 1 — Barrer el umbral (gratis, hoy)

`ball_vballnet.py` trae `HEATMAP_THRESHOLD = 0.5` fijo; ahora `clara.py` lo
expone como `--vballnet-threshold`. Bajarlo (p.ej. `0.3`) sube recall a costa de
precisión — y la trayectoria parabólica (`ball_trajectory.py`) + `touch_machine`
toleran bien falsos balones aislados, así que suele ganar bajarlo.

Elígelo **con datos**, no a ojo:

```bash
# Sin ground-truth: cuántas detecciones / cobertura deja cada umbral
python src/ball_threshold_sweep.py video.mp4 --model VballNetV1.onnx

# Con un clip etiquetado (ball.csv: Frame,Visibility,X,Y) → recall/precision/F1
python src/ball_threshold_sweep.py video.mp4 --model VballNetV1.onnx \
    --ground-truth ball.csv --match-radius 12 --plot
```

Corre VballNet **una sola vez** al umbral más bajo de la rejilla y filtra por
confianza sin re-inferir, así que el barrido entero cuesta una pasada. Elige el
umbral de mayor **F1** y úsalo:

```bash
python src/clara.py video.mp4 --calibration cal.json \
    --ball-detector vballnet --vballnet-model VballNetV1.onnx \
    --vballnet-threshold 0.35 --out results/
```

> El `--vballnet-threshold` entra en la clave del cache (`.vballnet_cache.json`),
> así que cambiarlo recomputa la pasada — no lees detecciones de otro umbral por
> error.

Si con el barrido el F1 ya te alcanza, **paraste aquí**. Si el techo de recall
te sigue quedando corto en TU gym, pasa al Lever 2.

---

## Lever 2 — Fine-tune de los pesos

### El mapa de repos (no confundirlos)

| Repo | Para qué | CLARA lo usa |
|---|---|---|
| [`asigatchov/fast-volleyball-tracking-inference`](https://github.com/asigatchov/fast-volleyball-tracking-inference) | **inferencia** + pesos `.onnx` preentrenados | sí — es de donde sale el `.onnx` que consume `ball_vballnet.py` |
| [`asigatchov/vball-net`](https://github.com/asigatchov/vball-net) | **entrenamiento** (sobre TrackNetV4) + export OpenVINO | aquí entrenas/fine-tuneas |

El fine-tune **no cambia la arquitectura** (`seq9 grayscale`, input
`(1, 9, 288, 512)`, salida heatmap por frame) — sólo re-ajusta los pesos a tus
canchas. Por eso el adapter (`ball_vballnet.py`) sigue funcionando **sin
tocarlo**: apuntas `--vballnet-model` al `.onnx` nuevo y listo.

### Paso 1 — Etiquetar un puñado de clips (lo único laborioso)

VballNet entrena con el formato CSV de TrackNet: una fila por frame con
`Frame,Visibility,X,Y` (el mismo que lee `ball_threshold_sweep --ground-truth`
y `ball_vballnet.load_balls_from_csv`). No necesitas miles de frames: unos pocos
clips representativos de **tu** gym (iluminación, color de pared, ángulo) ya
mueven la aguja porque parten de los pesos preentrenados.

Atajo de etiquetado semi-automático (arranca de lo que CLARA ya detecta):

```bash
# 1. Corre VballNet con umbral bajo para sacar TODOS los candidatos
python src/ball_vballnet.py clip.mp4 --model VballNetV1.onnx \
    --threshold 0.2 --out candidatos.csv
# 2. Corrige a mano los frames mal/sin etiqueta (cualquier labeler de TrackNet,
#    p.ej. el del repo upstream, o un editor de CSV sobre frames extraídos).
```

Etiqueta un clip extra y guárdalo **aparte** como set de validación — lo usarás
para medir honestamente con `ball_threshold_sweep`.

### Paso 2 — Entrenar (Colab ahora, RTX después)

> ⚠️ **OJO (corregido jun 2026):** `clara_train_colab.ipynb` **NO** entrena VballNet —
> es el notebook del path VIEJO de balón por YOLO/Roboflow (`clara_balon_v1.pt`). El
> fine-tune de VballNet vive en el repo `asigatchov/vball-net` (PyTorch sobre TrackNetV4),
> no en ese notebook. No lo uses para esto.

El fine-tune corre en `asigatchov/vball-net` (Colab mientras llega la RTX). El flujo
(comandos exactos en el README de ese repo):

```bash
git clone https://github.com/asigatchov/vball-net
# coloca tus CSV + frames en el layout de dataset que pide el repo
# fine-tune PARTIENDO del checkpoint preentrenado (no entrenes de cero):
#   --weights <checkpoint preentrenado>   (clave: arrancar de los pesos buenos)
# entrena pocas epochs, exporta checkpoints intermedios a ONNX seq9 (1,9,288,512)
```

> Arranca **siempre** del checkpoint preentrenado (`_148` es el de mejor Acc@5px
> según `docs/integrations.md`). Fine-tune ≠ entrenar de cero: con pocos datos,
> de cero das peor que el preentrenado.

**La métrica de selección la decide CLARA, no el repo upstream.** El `Acc@5px` de
`vball-net` no es lo que gatea tu pipeline — el recall/F1@radio sí. Exporta varios
checkpoints intermedios a ONNX y elige el mejor con TU métrica de producción:

```bash
# Selecciona el mejor checkpoint+umbral por F1 de CLARA sobre el clip held-out
python src/ball_threshold_sweep.py val_clip.mp4 --ground-truth val_ball.csv \
    --select-best models/finetune/*.onnx --plot
```

(Ver `--select-best` en `ball_threshold_sweep.py`: corre el barrido sobre cada ONNX y
reporta el ganador por F1 — eval-cadence/best-checkpoint con la métrica que importa.)

### Paso 3 — Exportar a ONNX (+ OpenVINO para la iGPU Intel)

CLARA consume `.onnx` y device_utils ya corre OpenVINO `HETERO:GPU,CPU` en tu
iGPU Intel actual. Exporta el checkpoint fine-tuneado a ONNX (el repo
`vball-net` trae el export; mantén el shape `(1, 9, 288, 512)` que espera
`ball_vballnet.py`). Si exportas también el IR de OpenVINO, encaja directo con
tu hardware presente.

### Paso 4 — Enchufar y validar (la parte que CLARA controla)

```bash
# 1. Mide el modelo nuevo contra tu set de validación etiquetado
python src/ball_threshold_sweep.py val_clip.mp4 --model VballNet_chispas.onnx \
    --ground-truth val_ball.csv --plot
#    → compara recall/precision/F1 vs el preentrenado en el MISMO clip

# 2. Si gana, úsalo en producción (mismo flag, modelo nuevo)
python src/clara.py video.mp4 --calibration cal.json \
    --ball-detector vballnet --vballnet-model VballNet_chispas.onnx \
    --vballnet-threshold <el mejor F1 del barrido> --out results/
```

**Conserva el `.onnx` preentrenado** como fallback (como ya hiciste con
`clara_balon_v1.pt`): si el fine-tune sobreajusta a un gym, vuelves en un flag.

---

## Por qué esto es "sin tocar tu método"

- Misma arquitectura (`seq9 grayscale`), mismo adapter (`ball_vballnet.py`),
  mismo cache, mismo reparto iGPU+CPU. Sólo cambian **pesos** y un **umbral**.
- Todo lo de aguas abajo (`segment_rallies`, `ball_trajectory`, `touch_machine`,
  `play_gate`, el futuro event-spotting) hereda el recall extra **gratis**, sin
  cambiar una línea.

## Checklist

- [ ] Barrer umbral con `ball_threshold_sweep` y fijar `--vballnet-threshold`.
- [ ] ¿Recall aún corto? Etiquetar 2-4 clips de tu gym (`Frame,Visibility,X,Y`).
- [ ] Fine-tune en Colab desde el checkpoint preentrenado.
- [ ] Exportar a ONNX (+ OpenVINO).
- [ ] Validar con `ball_threshold_sweep --ground-truth` en un clip held-out.
- [ ] Si gana, apuntar `--vballnet-model` al nuevo; guardar el viejo de fallback.
