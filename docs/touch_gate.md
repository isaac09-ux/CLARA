# touch_gate — guarda espacial de la atribución de toques

## El problema

`touch_machine` detecta un toque como un **pico de aceleración del balón** y se lo
cuelga a la jugadora **más cercana en metros** (`player_distance_m`, distancia
balón→centroide en coords de cancha). El umbral `MAX_ATTRIBUTION_DIST_M` es
deliberadamente **laxo** (3 m) por una razón geométrica: en el contacto el balón
está 2-3 m de **altura**, y la homografía (calibrada al **plano del piso**)
proyecta ese punto aéreo metros más allá de los pies de la jugadora. Sin esa
holgura, los toques buenos quedarían sin atribuir.

El precio de esa holgura: en los **scrambles** de juego real, la distancia en
metros al piso deja de discriminar y `touch_machine` atribuye toques fantasma —
el balón al otro lado de la cancha colgado a alguien que ni lo tocó (se han medido
cocientes de 10, 11, hasta 37× la estatura).

## La señal: píxeles, no metros

Donde la perspectiva engaña en metros, **en píxeles todo está donde se ve**.
`touch_gate` mide la distancia del balón (`touch.img_x/img_y`) a la **silueta** de
la jugadora atribuida —no a un punto, sino a sus **keypoints + los segmentos de
sus extremidades**— y la normaliza por el **tamaño aparente del cuerpo**:

```
ratio = distancia_balón→silueta_px / estatura_aparente_px      (en "estaturas")
```

- **Silueta, no centroide.** Mide contra brazos *y piernas* (un dig bajo /
  pancake toca cerca de los pies y debe contar como real), usando los segmentos
  del esqueleto COCO-17 para no dejar huecos entre articulaciones.
- **Escala por torso.** La estatura aparente sale del torso (hombros→cadera,
  ×2.2 ≈ estatura completa), con piso en el alto del bbox. Robusto a la postura:
  agachada, el bbox encoge pero el torso aguanta, así el cociente no se dispara en
  un dig clavado.
- **Confianza por keypoint.** Usa el `sc` que CLARA guarda por keypoint: descarta
  los keypoints alucinados (baja confianza) para que una muñeca mal estimada
  encima del balón no haga pasar por real un toque imposible.

Insumo: CLARA ya guarda todo en **`raw_tracks.json`** (con `--pose rtmlib`) —
`bbox` y `pose = {kp, sc, avg}` frame a frame, en los mismos píxeles que el balón.
Sin pose la guarda sigue corriendo contra el **bbox** (más grueso, pero igual
tumba lo espacialmente imposible).

## Veredictos

| `gate_verdict` | cuándo | qué hace touch_machine |
|---|---|---|
| `real` | `ratio <= 0.50` | conserva la atribución (`contact_confidence = 1`) |
| `suspect` | `0.50 < ratio < 1.00` | **conserva marcado**, con `contact_confidence` que decae de 1→0 en la banda |
| `reject` | `ratio >= 1.00` (>1 estatura) | **desatribuye**: `track_id → None`, guarda `gate_rejected_track_id` |
| `unknown` | sin pose/bbox de esa jugadora cerca del frame | conserva (ausencia de dato ≠ evidencia de error) |

La banda **suspect** es donde un dig clavado real y un casi-no-lo-toca se
confunden: se deja pasar con confianza baja para que el event-spotting decida
luego, en vez de tirarlo a ciegas. El `reject` no borra el toque (algo le pasó al
balón) — solo le quita la atribución falsa.

## Uso

Corre **sola** dentro de `touch_machine` si `raw_tracks.json` está junto al
`scouting_data.json`:

```bash
python src/clara.py video.mp4 --pose rtmlib          # exporta raw_tracks.json
python src/touch_machine.py results/scouting_data.json   # gatea automáticamente
#   -> *_enriched.json con gate_ratio/gate_verdict/contact_confidence por toque
#      y touch_gate_summary. Desactívala con --no-gate.
```

Como **post-filtro standalone** (re-validar/auditar salidas viejas, igual que
`play_gate`):

```bash
python src/touch_gate.py results/scouting_data_enriched.json
python src/touch_gate.py results/clip30s_scout          # o apuntando a la carpeta
```

> Para poder auditar después, **exporta siempre `raw_tracks.json`** (`--pose`): es
> el único insumo extra de la guarda y sin él no se puede re-validar.

## Perillas (cabeza de `touch_gate.py`)

- `ACCEPT_RATIO` (0.50) — `<=` esto en estaturas → `real`.
- `REJECT_RATIO` (1.00) — `>=` esto (más de una estatura) → `reject`.
- `KP_CONF_MIN` (0.30) — confianza mínima por keypoint para fiarse (igual que
  `jump_index` / `pose_rtmlib`).
- `MATCH_WINDOW_S` (0.30 s) — ventana para casar el frame del toque con una
  muestra de `raw_tracks.json`. Acota el desfase **pre/post-cosido**:
  `raw_tracks.json` es **pre-stitch** y el `track_id` del toque es el
  **superviviente post-stitch** (que conserva su ID original), así que su muestra
  puede caer en un frame vecino; fuera de la ventana → `unknown`.

## Límite honesto

Esto confirma **proximidad, no causalidad**. Junto con el pico de aceleración (que
dice "algo le pasó al balón") es mucho más fiable, pero no prueba que *ella* tocó
vs. que el balón *pasó cerca*. Mata lo espacialmente imposible —que en footage de
juego real es más de la mitad de las atribuciones— y deja en pie lo plausible. La
causalidad de verdad la da el **event-spotting temporal** (T-DEED / E2E-Spot, ver
[docs/event_spotting.md](event_spotting.md)), que ve la trayectoria **inflexionar
sobre el cuerpo**.

No son excluyentes: esta guarda es la ganancia de precisión barata que metes hoy;
el spotter aprendido es el upgrade de fondo. El día que migres, esta misma guarda
sirve para **filtrar candidatos** antes de pasarlos al modelo pesado.
