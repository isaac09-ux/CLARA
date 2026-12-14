# play_gate — PLAY/NO-PLAY independiente del balón

## El problema

CLARA ya segmenta el juego con `segment_rallies` (clara.py), pero ese gate
define el rally como **huecos en las detecciones del BALÓN**. Con VballNet a
34-68% de recall, hereda el agujero: cuando el balón no se detecta, el rally se
parte o desaparece. Es el mismo cuello de botella que afecta a `touch_machine`.

`volleyball_analytics` (masouduut94) resuelve esto con un **clasificador de
estado de juego sobre el frame** (service / play / no-play) — independiente de
ver la pelota. `play_gate.py` es la versión **training-free** de esa idea.

## La señal: jugadoras, no balón

Durante un punto las jugadoras están **en cancha** y se **mueven**; en tiempo
muerto se juntan, caminan fuera o se quedan quietas. `play_gate` usa
`track_samples` (posiciones de cancha por track, que `clara.py` ya emite) y por
ventana de tiempo mide:

- **ocupación** (`n_active`): jugadoras en cancha con muestra en la ventana.
- **movimiento** (`motion`): velocidad media en m/s de las que se pueden medir.

`PLAY = n_active >= min_players AND motion >= umbral`, donde el umbral de
movimiento es **adaptativo** (percentil `MOTION_PCT` del movimiento del clip), no
un número mágico atado a fps/cancha. Ventanas PLAY contiguas se unen; huecos
cortos se puentean (`BRIDGE_S`); segmentos demasiado cortos se descartan
(`MIN_SEGMENT_S`).

> La detección de personas es **mucho** más fiable que la del balón, así que
> este gate sobrevive a los dropouts de VballNet — ese es todo el punto.

## Uso

```bash
python src/play_gate.py results/scouting_data.json

# Componible con touch_machine (añade campos, no pisa):
python src/touch_machine.py results/scouting_data.json            # -> *_enriched.json
python src/play_gate.py     results/scouting_data_enriched.json   # + play_segments[]
```

Salida en el JSON: `play_segments[]` ({start_frame, end_frame, duration_s,
n_active_avg, motion_avg_mps}) y `play_gate_summary`. Si el JSON ya trae los
`rallies` del balón, el summary incluye `vs_ball_rallies`:

| Campo | Qué dice |
|---|---|
| `gate_play_s` / `ball_play_s` | tiempo de juego según jugadoras / según balón |
| `iou` | solape entre ambas líneas de tiempo |
| `n_rallies_ball_in_gate` | rallies del balón que caen dentro del gate (sanidad) |
| `gate_only_play_s` | **PLAY que el balón se perdió** y el gate rescató ← el valor |

`gate_only_play_s` alto = el recall del balón te está costando juego; ataca el
balón (ver `docs/training_vballnet.md`) o confía más en el gate.

## Perillas (cabeza de `play_gate.py`)

- `WINDOW_S` (0.5) — tamaño de ventana.
- `MOTION_PCT` (35) — percentil de movimiento bajo el cual una ventana es
  candidata a NO-PLAY.
- `MIN_PLAYERS_FRAC` (3) — divisor de las esperadas (12 full / 6 media) para el
  mínimo de jugadoras activas. O fíjalo con `--min-players`.
- `BRIDGE_S` (2.0) — huecos NO-PLAY más cortos se rellenan.
- `MIN_SEGMENT_S` (1.5) — segmentos PLAY más cortos se descartan.

## Limitaciones honestas

Es heurístico, como `segment_rallies`. No distingue **tipos** de estado
(saque vs peloteo) — eso lo da el spotting (`docs/event_spotting.md`). Y la
ocupación depende del recall de personas y del `--stride` (sube el stride y se
pierden muestras de movimiento). El movimiento durante calentamiento/ejercicios
puede dar falsos PLAY; ahí el upgrade aprendido gana.

## Upgrade aprendido (cuando llegue la RTX)

Sustituir la heurística por el clasificador de estado de juego de
`volleyball_analytics` (CNN/VLM sobre el frame). Enchufa en el **mismo contrato
de salida** — emite `play_segments[]` con el mismo esquema — así que nada de
aguas abajo cambia; sólo cambia de dónde sale la decisión PLAY/NO-PLAY:

1. Entrena (o reusa el de masouduut94) un clasificador frame→{play, no-play,
   service}. Las clases de `shukkkur/VolleyVision` (dataset de acciones) sirven
   de vocabulario.
2. Bootstrapéalo barato: los `play_segments[]` de esta heurística + los
   `touches[]` de `touch_machine` son **labels débiles** para arrancar (mismo
   truco que `docs/event_spotting.md`).
3. Reemplaza `window_features` por la inferencia del clasificador; conserva
   `gate_windows` (puenteo/min-segmento) y `compare_to_rallies` tal cual.

## Interoperabilidad: openvolley (futuro)

El ecosistema [openvolley](https://github.com/openvolley) (ovml/ovmlpy/ovva) gira
en torno al estándar de scouting **DataVolley** (`.dvw`). No es un detector mejor
que el nuestro; su valor es que, si LUCÍA exportara los rallies/toques al formato
DataVolley, las herramientas de análisis/visualización de openvolley podrían
consumir esos datos tras validar su semántica y compatibilidad. `play_segments[]` + los `touches[]` de
`touch_machine` (con dorsal vía `--identify`) son la materia prima natural para
ese exportador. Pendiente, prioridad baja — se documenta aquí para no perder el
hilo. La [investigación de integración](openvolley_integration.md) detalla el
mapeo actual, los campos pendientes y la validación necesaria; todavía no hay
un exportador `.dvw` implementado.
