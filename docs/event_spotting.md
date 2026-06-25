# Precise Event Spotting (de toques heurísticos a acciones aprendidas)

## Dónde está CLARA hoy

`touch_machine.py` detecta contactos del balón como picos de aceleración sobre la
trayectoria y los atribuye a la jugadora más cercana. Funciona, pero:

1. **Depende del recall del balón** — sin detección de balón, no hay toque.
2. **No clasifica el tipo** — un "toque" no sabe si fue saque, recepción,
   colocada, remate o bloqueo.

El upgrade es **Precise Event Spotting**: un modelo que marca el evento
directamente desde el video (frame-preciso), **independiente de ver la pelota**, y
lo **clasifica**. Es el mayor salto de capacidad disponible.

## Los dos modelos

| Modelo | Qué es | Cuándo |
|---|---|---|
| [E2E-Spot](https://jhong93.github.io/projects/spot.html) | spotting end-to-end, compacto, entrena en **una sola GPU** | **empezar aquí** (Colab mientras llega la RTX) |
| [T-DEED](https://github.com/arturxe2/T-DEED) / [v2](https://github.com/arturxe2/T-DEED_v2) | SOTA, 1º en SoccerNet Ball Action Spotting 2024 | upgrade cuando haya datos + GPU |

T-DEED está entrenado/medido en **fútbol** (SoccerNet); para volley necesita tus
labels. Por eso E2E-Spot primero: es el camino corto a un primer spotter de
volley funcionando.

## El problema de siempre: labels. La solución: bootstrap

Entrenar necesita eventos etiquetados. No empieces de cero — **bootstrapéalos**
con lo que CLARA ya produce, con `event_labels.py`:

```bash
# 1. Detecta toques (heurística actual)
python src/touch_machine.py results/scouting_data.json        # -> *_enriched.json

# 2. Conviértelos a labels de entrenamiento (E2E-Spot y/o SoccerNet/T-DEED)
python src/event_labels.py results/scouting_data_enriched.json --format both
#    -> *_e2espot.json   (lista de entradas por video)
#    -> *_soccernet_labels.json  (estilo Labels-ball.json que consume T-DEED)
```

Estas son **labels débiles**: nacen de la heurística (limitada por el recall del
balón) y sólo separan `serve` (1er toque del rally) de `contact`. El flujo:

1. Genera labels débiles con `event_labels.py` sobre varios clips.
2. **Corrígelas y enriquécelas** en un labeler (mueve frames mal puestos, añade
   los toques que el balón se perdió, y reclasifica `contact` →
   recepción/colocada/remate/bloqueo).
3. El **vocabulario de clases** sale de [`shukkkur/VolleyVision`](https://github.com/shukkkur/VolleyVision)
   (su dataset de 7 clases) — alinéate a él para poder mezclar datasets.
4. Entrena E2E-Spot. El modelo aprendido **supera a la heurística que lo parió**
   (ve el video, no sólo la trayectoria del balón).

> Círculo virtuoso: mejor balón (`docs/training_vballnet.md`) → mejores toques de
> `touch_machine` → mejores labels débiles → mejor spotter. Y el spotter, una vez
> bueno, ya **no depende** del balón.

## Entrenar y evaluar

- **GPU**: E2E-Spot cabe en una sola GPU; entrénalo en Colab siguiendo el README
  del repo upstream (jhong93/e2e-spot) ahora, o en la RTX cuando llegue. T-DEED es
  más pesado — déjalo para la RTX. (OJO: `clara_train_colab.ipynb` **NO** sirve para
  esto — sólo entrena YOLO de balón, no event-spotters; ver `docs/training_vballnet.md`.)
  El andamio del cabezal temporal propio vive en `src/temporal_touch_head.py`.
- **Métrica**: mAP a tolerancia temporal (±1, ±2 frames), igual que SoccerNet
  Ball Action Spotting. Es el análogo directo a "¿marqué el contacto en el frame
  correcto?".
- **Split honesto**: evalúa en clips de un gym/cámara que el modelo NO vio (como
  ya haces con el recall del balón).

## Cómo enchufa en CLARA (cuando exista el modelo)

El spotter entrenado **reemplaza/aumenta** `touch_machine`, emitiendo el **mismo
`touches[]`** (frame + label + track atribuido) para no romper aguas abajo
(`clara_report`, `clara_reason`, el exportador openvolley, `play_gate`):

1. Inferencia del spotter sobre el video → eventos {frame, label, score}.
2. Atribución a jugadora: reusar `touch_machine.attribute_touches` (vecino más
   cercano en coords de cancha) tal cual.
3. Escribir `touches[]` con un `label` real (tipo de acción) además del frame.
4. `play_gate` y los rallies se benefician: un spotter de `serve` da el inicio de
   rally sin depender del balón.

Mantén `touch_machine` como fallback training-free (mismo patrón que conservar el
`.onnx`/`.pt` viejos): si no hay modelo, la heurística sigue corriendo.

## Checklist

- [ ] `touch_machine` + `event_labels --format both` sobre varios clips.
- [ ] Definir clases alineadas a VolleyVision (7 clases).
- [ ] Corregir labels débiles en un labeler.
- [ ] Entrenar E2E-Spot en Colab; medir mAP@tolerancia en un gym held-out.
- [ ] Enchufar como emisor de `touches[]` (reusar `attribute_touches`).
- [ ] Upgrade a T-DEED en la RTX cuando los datos lo justifiquen.
