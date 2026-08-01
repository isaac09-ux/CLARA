# Profundidad monocular (YOLO26-depth) en CLARA — EVALUADO con números

> **Estado: EVALUADO — sonda con números sobre frame real, NO cableado.**
> Sonda del 2026-07-30 a raíz del anuncio de Ultralytics ("YOLO26 now supports
> monocular depth estimation"). No se toca `clara.py` ni el venv de producción
> (8.4.81, a media campaña rumbo al Estatal AGO 29-30). Artefactos y script
> reproducible en `scratchpad/depth_yolo26/`.

## Qué se anunció y por qué importa *a CLARA* (no es lo obvio)

Ultralytics volvió `depth` una **tarea nativa** de YOLO26: 5 pesos
(`yolo26n…x-depth.pt`), salida = mapa denso `(H,W)` con **distancia en metros
por píxel**. Métricas del fabricante: δ1 NYU 0.882 (n) → 0.933 (x); abs_rel NYU
0.109 (n); KITTI-80m δ1 0.942.

Lo que **no** es la noticia: la *capacidad* de profundidad monocular ya la tienes
— `transformers>=5.1` (requirements) trae Depth Anything V2, ZoeDepth, Depth Pro,
DPT, con el código de modelo ya instalado (sin pesos bajados). Lo genuinamente
nuevo **para este fierro y este pipeline**:

1. **Footprint**: `yolo26n-depth` = **6.4M params** vs ~24M de Depth Anything V2.
   El blog reclama **20.3× más rápido que DAv2-Base** (7.7× que DAv2-Small).
   En Ryzen móvil sin CUDA ("hardware chico = microscopio"), eso decide viabilidad.
2. **Mismo framework que ya corres**: `person_model = YOLO("yolo26m.pt")`
   (`clara.py:1202`). Depth entra por el mismo `from ultralytics import YOLO`,
   mismos export EPs (ONNX/OpenVINO/DirectML por `device_utils.py`). Un ecosistema,
   una instalación. `requirements.txt` ya pide `ultralytics>=8.4.0`; el salto a
   8.4.113 solo **añade** la task (`TASKS: {…} → {…, depth}`), no rompe la API.

## La sonda (Cómo-sí antes del NO: números sobre tu frame, no impresiones)

- **Frame**: `data/videos/20260720_seg1_ancla.jpg` (Kioto vs Halcones, León),
  1920×1080 — tribuna elevada del lado cercano, red al centro, gentío lejano.
- **Verdad geométrica**: tu calibración verificada `out/scout_20260720_kh_seg1/cal_mira.json`
  (homografía reproj **0.131 m**). Pose de cámara recuperada con tu propia
  maquinaria (`court_geometric_calibration.py`: barrido de FOV + `solvePnP` IPPE):
  hfov 72°, reproyección **2.49 px**, cámara en y≈20.9 m (tras la línea cercana).
- **Modelo**: `yolo26n-depth.pt` (nano, 6.4M), zero-shot, **CPU 6.1 s/frame**.
- Venv **aislado** (ultralytics 8.4.113 / torch 2.13) — producción intacta.

### Resultados

| Métrica | Valor | Lectura |
|---|---|---|
| Rango de profundidad (min/med/max) | **6.36 / 16.40 / 25.93 m** | Físicamente sano para un gimnasio; nada absurdo |
| Piso — Spearman(depth, dist_real) n=159 | **0.895** | Ordena bien la distancia real sobre el plano |
| Piso — tras ajuste afín → dist_real | RMSE **2.12 m**, abs_rel **0.122** | Útil como *prior*, no metrología |
| Jugadoras en cancha (n=6) — Spearman | **1.000** | Orden cerca/lejos perfecto en las bien separadas |
| Jugadoras — tras afín | RMSE **0.30 m**, abs_rel **0.039** | Distancia de jugadora al ~4% |

El abs_rel de gimnasio (0.122) queda **cerca del NYU del propio modelo (0.109)**:
el encuadre no es tan out-of-distribution como se temía. La escala métrica cruda
sí está sesgada (afín scale≈1.67, offset≈−6.7 m) → **necesita anclarse al plano
de cancha** para dar metros; no es plug-and-play.

### Inspección visual (Ojo antes de entregar — y aquí saltó el pero)

`scratchpad/depth_yolo26/depth_colormap.png` y `depth_overlay.png` (azul=cerca,
rojo=lejos):

- **Bien**: gradiente de piso limpio y monótono; el **piso reflejante no revienta**
  el métrico; jugadoras del lado **cercano** salen recortadas nítidas contra el
  fondo (separación figura-fondo excelente → z-order/oclusión); el poste de red se
  resuelve más cerca que la pared.
- **El pero que el Spearman 1.000 escondía**: la **multitud del lado lejano**
  (banca de Halcones apiñada junto a la red, ~18-22 m) **se funde con la pared** —
  el modelo colapsa el detalle lejano. El Spearman salió perfecto con 6 jugadoras
  bien separadas; el gentío pequeño y lejano no se separa. Prueba dura: la jugadora
  fuera de cancha a **15.5 m reales recibió depth 13.0 m** (comprimida hacia
  adelante). **Depth es fuerte en media cancha cercana, mushy en la lejana** — justo
  la asimetría que ya conoces (los nombres `kioto-cerca_halcones-lejos`).
- Regiones difíciles: red centro 22.2 m (lee el fondo, no la malla); ventanas
  quemadas 19.3 m std 1.17 (no revienta); tribuna al frente 7.25 m (lo más cercano,
  correcto).

## Los cuatro asientos en CLARA (dónde encaja)

| # | Asiento | Dónde vive hoy | Qué aporta depth | Veredicto |
|---|---|---|---|---|
| 1 | **Prior 3D del balón** | `src/ball_3d_monocular.py` (física drag+Magnus + PnP; standalone, no en `clara.py`) | Prior de z/escala **independiente** del fit físico para sembrar/regularizar la reproyección | **Fuerte**: el balón es lo más 3D del juego; el puente ya existe |
| 2 | **Zonas / oclusión / z-order** | `clara.py:315` `zone_for_court_pos`, `detections_adapter.py:103` (homografía 2D del pie); stitch en `clara.py:694` | Ordenar quién va delante para coser tracks y desambiguar cercanas | **Parcial**: excelente en media cancha cercana; **inútil en el gentío lejano** |
| 3 | **Salto en cm** | `src/jump_index.py:14-17` (declara: "no altura en cm… falta más geometría") | La geometría de profundidad que le falta | **Candidato**: pie al ~4%, pero per-frame sin razonamiento temporal → ruidoso; necesita suavizado |
| 4 | **Puente relativo→métrico** | `court_geometric_calibration.py:182` `backproject_pixel_to_ray` + plano cancha | Anclar el depth sesgado a metros reales (el afín que medí *es* esto) | **Ya existe**: no hay que construirlo |

## Costo en fierro chico y ruta

- Nano 6.1 s/frame en CPU → **no para todo frame** de un partido; **sí para
  ventanas de evento**. El juez de video (`video_judge.py`) ya selecciona ventanas
  "balón a ≤RADIO_M de una jugadora": ahí un depth por keyframe es barato y directo.
- Export a ONNX/OpenVINO por `device_utils.py` (DirectML/OpenVINO iGPU) baja mucho
  el costo; `model.export(format="onnx"/"engine")` está soportado.

## Veredicto y siguiente paso (alcance estricto)

YOLO26-depth **se gana un asiento** — no como capacidad nueva, sino como la opción
**barata y del mismo framework** para poner profundidad en fierro chico. Orden de
mayor a menor retorno inmediato: **(1) prior de balón** (el puente ya existe) →
**(4) anclaje métrico** (ya existe) → **(2) z-order de media cancha cercana** →
**(3) jump_index** (necesita capa temporal).

**No se cableó a `clara.py` a propósito** (media campaña; decisión tuya cuál asiento
primero). Cuando digas, el v0 natural es sembrar `ball_3d_monocular.py` con un prior
de z de depth en las ventanas del juez de video, comparando contra el fit físico solo.

## Reproducir

```powershell
# venv aislado (no toca producción):
.\.venv\Scripts\python -m venv scratchpad\dpv
scratchpad\dpv\Scripts\python -m pip install -U ultralytics scipy
scratchpad\dpv\Scripts\python scratchpad\depth_yolo26\depth_probe.py
# -> probe_results.json + depth_colormap.png + depth_overlay.png
# DEPTH_W=yolo26s-depth.pt para probar la variante S (13.2M)
```
