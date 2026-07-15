# touch_video_fusion — el juez de video como señal externa (DISEÑO v0.1)

> **Estado: DISEÑO — no implementado.** Sintetizado el 2026-07-14 a partir de un
> panel de 3 diseños independientes × 3 jueces (ganador unánime: fusión
> generalizada, con injertos de los otros dos). Sucede al careo del juez de
> video (`OPTIMIZACIONES.md`, 2026-07-14: 93% sensibilidad, 7/7 sondas con
> contacto real, veredicto humano 2/2 contactos / 1/2 acción).

## El problema

El detector de aceleración pierde toques — no solo colocadas (el hueco
conocido): el careo demostró que pierde **ataques y saques enteros** cuando el
ball-track se cae (sospecha: zonas negras del piso naranja). El juez de video
(Gemini flash-lite sobre clips de 3 s) los encuentra: 7/7 sondas honestas con
contacto real. La pregunta de diseño: **cómo entran esos hallazgos al enriched
sin romper la frontera dura** — un dictamen de LLM no puede contaminar datos
medidos ni hacerse pasar por ellos.

## La idea central: segunda instancia del patrón de fusión

La fusión de audio ya resolvió "una señal externa confirma/rescata toques" con
tres piezas: entrada 100 % aditiva con discriminador `source`, un **gate de
fiabilidad con auto-descalificación declarada** (`offset_unreliable` → 0
contaminación), y diag top-level persistido (`<modulo>_version` + dict).
`touch_video_fusion` es la misma máquina con la señal cambiada:

| Pieza | Audio | Video |
|---|---|---|
| Señal externa | onsets de `audio_events` | dictámenes de `video_judge_findings.json` |
| Gate de fiabilidad | offset físico (xcorr + mediana) | **verificación humana de muestra** + sensibilidad de controles |
| Fila nueva | `source='audio_recovered'` | `source='video_recovered'` |
| Prefijo de claves | `audio_*` | `vjudge_*` |
| Auto-descalificación | `reason='offset_unreliable'` | `reason ∈ {'run_mismatch','sensitivity_low','sample_not_verified','human_sample_failed'}` |
| Descarte de toques existentes | triple-gateado, opt-in | **NUNCA en v0.1** (el juez tuvo 1 falso negativo en 15 controles; un dictamen negativo jamás borra un toque medido) |

Lo que en audio es el offset físico verificable, aquí es un gate **fail-closed
de tres candados** (en orden):

1. **`run_mismatch`** — el findings declara `audited_run_id`; si no es igual al
   `run.run_id` del scouting que se está enriqueciendo, la fusión no actúa (el
   juez auditó otra corrida — el análogo de "los relojes no alinean"). Aviso
   ruidoso en consola + diag persistido.
2. **`sensitivity_low`** — cada auditoría re-corre controles y calcula
   `sensibilidad_controles` **por partido**: si `< 0.8` o `n_controles < 10`,
   0 inserciones. Es la única defensa contra la deriva del alias
   `gemini-flash-lite-latest` y contra gimnasios/iluminaciones fuera del
   régimen validado — el juez se re-valida en cada partido, no vive de la
   validación del gimnasio naranja.
3. **`sample_not_verified` / `human_sample_failed`** — sin bloque
   `human_verification` en el findings, la fusión se niega (la verificación
   humana es parte del contrato, no opcional). Si la muestra falló, 0 filas y
   el negativo se documenta como se documentó el `offset_unreliable`.

En cualquier `reason != 'ok'`: passthrough idéntico, conteos en 0, diag
persistido — "0 confirmados, 0 rescatados, 0 contaminación".

## Contrato de datos

### Fila nueva en `touches[]` (`source='video_recovered'`)

```json
{
  "frame": 9775,
  "track_id": null,
  "court_x": 3.41, "court_y": 6.02,
  "is_interpolated": true,
  "source": "video_recovered",
  "video_recovered": true,
  "frame_precision": "window_1.5s",
  "attribution_basis": "none",
  "rally_id": 11,
  "vjudge_contact": true,
  "vjudge_contact_type": "soft",
  "vjudge_action": "set",
  "vjudge_action_reliability": "approximate",
  "vjudge_description": "Una jugadora realiza un toque de dedos...",
  "vjudge_model": "gemini-flash-lite-latest",
  "vjudge_window_id": "sonda_f9775",
  "vjudge_nearest_track_id": 17,
  "vjudge_nearest_dist_m": 0.92,
  "vjudge_human_verified": true
}
```

Decisiones campo por campo (cada una es deliberada):

- **`track_id: null` SIEMPRE.** El dictamen no trae jugadora. `null` hace la
  fila invisible para `pose_en_toques` (filtra `track_id is not None`), la
  aduana, biomecánica y los `touch_counts` de LUCIA — preserva intacto el
  acoplamiento posicional `toque_idx` **sin re-correr nada** y garantiza 0
  contaminación de conteos por jugadora. La contrapartida se declara: la
  cobertura del hueco es de rally/partido, **no de jugadora**, hasta que haya
  atribución fiable (v0.2).
- **`vjudge_nearest_track_id`/`_dist_m`**: el candidato que Python calculó al
  elegir la sonda (hoy el scratchpad lo tira; `video_judge.py` lo propaga). Es
  **evidencia preservada, no atribución** — patrón `gate_rejected_track_id`.
- **`frame` es centro de ventana, no el contacto** — `frame_precision=
  'window_1.5s'` lo declara; cualquier consumidor que asuma frame exacto se
  equivoca hasta 90 frames. Sin `img_x/img_y/accel/accel_z`: nadie los midió
  (igual que `audio_recovered`).
- **`court_x/court_y`**: del ball-track en el frame centro si existía (clave
  ausente si no) — sustrato medido por Python, nunca por el LLM.
- **SIN `label`.** Verificado en LUCIA `ir.py:702-704`: cualquier `label`
  presente asciende a `label_source="label"` ("CLARA lo emitió explícito" —
  señal FUERTE) y el `label_source` entrante se ignora. Emitir el label del
  juez violaría directamente el veredicto humano (acción = aproximada). La
  acción viaja como sustrato `vjudge_action` + `vjudge_action_reliability=
  'approximate'`. `label_source='video_judge'` queda **RESERVADO para v0.2**,
  que exige cambio coordinado en LUCIA (ampliar el `Literal`, leer el
  `label_source` real, bump de contrato + mock_clara + tests). Prohibido como
  atajo.
- **SIN `contact_confidence`.** El juez no emite confianza numérica; inventar
  una constante (0.40/0.30) crearía un tercer productor sin física detrás en
  un campo que ya tiene dos semánticas (gate y audio-fusión). La convención
  del repo es opcional-por-ausencia: sin número real, no se escribe. La
  distinción muestra/lote ya queda en `vjudge_human_verified`.

### Anotación en toques EXISTENTES (controles)

Si una ventana `control` casa con un toque existente, la fusión añade SOLO
claves nuevas: `vjudge_confirmed: bool`, `vjudge_contact_type`,
`vjudge_window_id`. Nunca modifica claves preexistentes. Un
`vjudge_confirmed=false` es dato, no sentencia (nunca descarta).

Anti-doble-conteo explícito al insertar: ninguna fila nueva puede caer a
±0.2 s de un toque ya presente (mismo spacing del detector). El candado
`run_mismatch` ya lo garantiza por construcción (las sondas se eligieron a
>1.5 s de todo toque de ESTE régimen); el check de 3 líneas lo convierte en
garantía verificada.

### Diag top-level (`touch_video_fusion_version='0.1'` + `touch_video_fusion`)

```json
{
  "enabled": true, "applied": true, "reason": "ok",
  "judge_model": "gemini-flash-lite-latest", "prompt_version": "v2",
  "findings_sha256": "<64hex>", "audited_run_id": "750f5464fa0a0398",
  "n_windows": 22, "n_probes": 7, "n_controls": 15,
  "sensibilidad_controles": 0.93,
  "n_recuperados": 7, "n_confirmados": 14, "n_descartados": 0,
  "human_verification": {"n_shown": 6, "n_ok": 6, "n_fail": 0, "n_dudoso": 0,
                          "sample_pass": true, "reviewer": "isaac", "date": "2026-07-14"},
  "params": {"radio_m": 1.5, "ventana_f": 90, "sep_min_f": 240,
             "max_probes": 15, "max_add": 10, "clip_s": 3},
  "warning": "vjudge_action es APROXIMADA — NO copiar a label"
}
```

El bloque `run` del enriched **NO SE TOCA. Jamás.** El juez se declara con el
patrón existente de post-procesador (par `<modulo>_version` + diag, como
touch_gate y touch_audio_fusion). Cadena de procedencia por toque:
`vjudge_window_id` → ventana en el findings (su sha256 fichado en el diag) →
`audited_run_id` == `run.run_id`.

### Insumo: `video_judge_findings.json` (lo escribe `src/video_judge.py`)

```json
{
  "video_judge_version": "0.1",
  "model": "gemini-flash-lite-latest", "prompt_version": "v2",
  "audited_run_id": "750f5464fa0a0398",
  "audited_enriched_sha256": "<64hex>",
  "params": {"radio_m": 1.5, "ventana_f": 90, "sep_min_f": 240, "max_probes": 15},
  "windows": [
    {"window_id": "sonda_f9775", "tipo": "sonda", "frame": 9775,
     "ball_court_x": 3.41, "ball_court_y": 6.02,
     "candidates": [{"track_id": 17, "dist_m": 0.92}],
     "review": "s",
     "juez": {"contact": true, "contact_type": "soft", "action": "set",
              "description": "...", "ms": 2692}}
  ],
  "human_verification": {"reviewed_window_ids": ["..."], "n_ok": 6, "n_fail": 0,
                          "n_dudoso": 0, "sample_pass": true,
                          "reviewer": "isaac", "date": "2026-07-14"}
}
```

Dedupe/checkpoint por `window_id` (`tipo_f{frame}`), no por frame solo.
Ventanas con `juez.error` se conservan pero la fusión las ignora. El
`careo_juez_video.json` histórico (scratchpad) **no es fusible** — le faltan
`audited_run_id`, candidatos y verificación; para fusionar p1 se re-audita con
`video_judge.py` (centavos, minutos).

## Orden en el pipeline: divergencia declarada respecto al audio

La fusión de video corre **DESPUÉS** de `group_into_rallies` y
`label_touches_geometricos`, al final de `run()` — no antes, como el audio.
Razón: los recuperados de audio tienen frame exacto y atribución posible, así
que merecían `seq_in_rally`; los del juez localizan el contacto en ±1.5 s y no
traen jugadora — darles `seq_in_rally` re-numeraría los seq existentes, lo que
cambia los labels `heuristic_seq` de LUCIA y rompe la comparabilidad
longitudinal entre partidos ya ingestados. Al insertar al final: los toques
preexistentes quedan **byte-idénticos**, `touch_rallies` no se toca, el
`rally_id` de la fila nueva sale por lookup de rango de frames (clave ausente
si cae entre rallies — justo donde falló el tracking; se declara, no se
inventa), y `seq_in_rally` queda AUSENTE.

**Pose/biomecánica retroactiva: NO** (decisión explícita). (a) Sin `track_id`
no hay bbox que darle a pose; (b) el frame es centro de ventana — medir
biomecánica ahí sería inventar; (c) mantener idéntica la lista filtrada
`track_id != None` es lo que hace innecesario re-correr pose→aduana→
biomecánica. El camino para darles cuerpo (timestamp fino del juez o
relocalización con ball-track → atribución → pose) es v0.2, no ahora.

## Flujo end-to-end y CLI

```
# 1. auditar (Python elige ventanas, el juez dictamina; post-run, centavos)
python src/video_judge.py out/scout_X --probes 15 [--controls 15]

# 2. verificación humana de muestra (Isaac; ~2-4 min)
python src/video_judge.py out/scout_X --review

# 3. fusionar (touch_machine, opt-in; --out aparte para el estreno = dry-run)
python src/touch_machine.py out/scout_X/scouting_data.json \
    --video-fusion out/scout_X/video_judge_findings.json [--max-add 10] [--out ...]
```

- **Paso 1**: selección de sondas con el criterio v2 del careo (balón ≤1.5 m
  de jugadora trackeada, sin toque detectado en ±90 f, separación mínima
  240 f), tope `--probes`; corta clips ffmpeg idempotentes; checkpoint
  incremental por `window_id` (el rate limit no quema lo ya pagado).
- **Paso 2**: Isaac ve **clips, no JSON**. Política de muestra fija: TODOS los
  `contact_type='soft'` (los candidatos a colocada — el hueco que motivó
  todo; son pocos) + 3 `hard` muestreados, tope 8 clips. Pregunta única:
  "¿hubo contacto real? **[s/n/d]**" — solo se valida la parte FIABLE
  (contacto), no la acción. `d` (dudoso) **excluye esa ventana** de la
  inserción sin tumbar el lote; `n` (falso positivo confirmado) tumba el lote
  entero (`n_fail == 0` es el criterio de paso: el juez viene de 7/7 y 14/15 —
  un falso positivo en muestra chica señala que este gimnasio se sale del
  régimen validado). El veredicto por ventana (`review: 's'|'n'|'d'`) queda
  persistido en el findings — la revisión es re-visitable y auditable.
- **Paso 3**: re-corre touch_machine (barato: JSON, no percepción). La fusión
  valida los 3 candados, inserta ≤`--max-add` filas (techo explícito de
  presupuesto/contaminación independiente del número de sondas), anota
  controles, persiste diag, y escribe el enriched **atómico** (tmp +
  `os.replace` — cierra el riesgo del watcher de LUCIA leyendo a medias; este
  cambio beneficia también al camino sin juez). Al terminar imprime el
  comando exacto que reproduce los flags del run original, detectados por
  presencia de claves en el enriched previo (`touch_audio_fusion_version` ⇒
  `--audio-fusion`, etc.) — mitiga el riesgo de re-correr con flags distintos
  y perder claves.
- **Lo no verificado individualmente**: si la muestra pasa, entra igual — el
  gate valida el LOTE (como el offset de audio valida todos los matches de una
  vez) — pero marcado `vjudge_human_verified=false`, filtrable aguas abajo.
- **Aguas abajo**: el sha nuevo dispara la re-ingesta del watcher de LUCIA
  (`replace=True`) — seguro porque el gate humano corrió ANTES de escribir.
  `touch_counts` idénticos (track_id null se cae del agrupado), `touches_raw`
  conserva el sustrato `vjudge_*` lossless, la validación pydantic no revienta
  (no hay label nuevo). En Minerva/reason el diag es citable como hecho: "el
  juez de video recuperó N contactos, M verificados por humano".
- **Idempotencia**: fusionar dos veces con el mismo findings no duplica filas
  (dedupe por `vjudge_window_id` contra los toques ya presentes).

## Plan de no-regresión (test de equivalencia, predicado viejo explícito)

1. **Sin flag = idéntico**: test que corre `run()` sin `--video-fusion` y
   asserta que el resultado no contiene claves `touch_video_fusion*` y es
   igual al de la rama vieja. Además barrido REAL: re-correr touch_machine
   (rama nueva, sin flag) sobre `out/scout_20260712_p1/scouting_data.json` y
   diff byte a byte contra el enriched existente (637 toques, régimen
   `750f5464fa0a0398`). Divergencia tolerada: ninguna; si la escritura atómica
   cambia el serializado, **se declara, no se entierra**.
2. **Cada candado**: findings sin `human_verification` → `sample_not_verified`,
   0 filas; run_id que no casa → `run_mismatch`; sensibilidad simulada <0.8 →
   `sensitivity_low`. En todos: enriched idéntico + diag persistido.
3. **Inserción**: toques preexistentes byte-idénticos campo a campo, filas
   nuevas con el contrato exacto, sort por frame, `touch_rallies` intacto, y
   la lista `[t for t in touches if t['track_id'] is not None]` idéntica
   antes/después (invariante `toque_idx` probado explícitamente).
4. **Humo contra LUCIA**: ingestar el enriched fusionado en una lucia.db
   temporal → `touch_counts` idénticos, `touches_raw` con `vjudge_*` lossless,
   pydantic sin reventar, y **ningún toque con `label_source='label'` nuevo**.
5. `schema_version` del enriched NO se bumpea: solo claves opcionales
   aditivas (cambio compatible según `run_provenance.py`).

## Riesgos fichados

- **Frame ≈ ±90 f**: consumidor futuro que asuma frame exacto se equivoca.
  Mitigado con `frame_precision` por fila; relocalización fina = v0.2.
- **Cobertura por jugadora nula en v0.1** (track_id null): el hueco de
  colocadas se cubre a nivel rally/partido. No venderlo como más.
- **Tentación de `vjudge_action` → `label`**: asciende a señal fuerte en LUCIA
  (`ir.py:702-704`). Prohibido como atajo; v0.2 coordinado o nada. El diag
  lleva el warning en el artefacto mismo.
- **Gate por lote con n≤8**: poco poder estadístico — un lote puede pasar con
  falsos positivos fuera de la muestra. Mitigación: todos los soft + criterio
  `n_fail==0` + `vjudge_human_verified` por fila + cada partido suma evidencia.
- **Sesgo de selección de sondas**: exigen coincidencia frame-exacto entre
  ball_track y track_samples — la auditoría es parcial y sesgada hacia frames
  con muestras; no es barrido exhaustivo y no debe narrarse como tal.
- **Findings editado a mano** burlaría el gate (`sample_pass: true` falso): el
  sha256 del findings queda en el diag como traza; el riesgo residual se
  acepta (mismo nivel de confianza que el resto de artefactos locales).
- **Re-correr touch_machine re-ejecuta gate/audio-fusión**: determinista con
  los mismos flags; la receta fija usar los flags del run original (el propio
  módulo los imprime — ver Paso 3).

## Convención nueva a fichar (aplica a todo el repo)

`source` en `touches[]` es **vocabulario ABIERTO**: los consumidores filtran
afirmativamente (`source == 'visual'`, `source in {...}`), nunca con un
`else` implícito sobre `visual`/`audio_recovered`. Protege al código futuro
del tercer (y cuarto) valor.

## Plan de implementación (estimado)

| Archivo | Estado | Tamaño aprox. |
|---|---|---|
| `src/touch_video_fusion.py` | NUEVO | ~220 líneas — `fuse_video_touches(data, findings, fps, ...) → (touches, diag)`; deepcopy, passthrough ante gate fallido, inserción aditiva, sort, diag |
| `src/video_judge.py` | NUEVO | ~280 líneas — productiza `scratchpad/careo_juez_video.py`: estampa run_id/sha/params, propaga candidatos espaciales, `window_id` robusto, subcomando `--review` |
| `src/touch_machine.py` | MOD | ~25 líneas — flag `--video-fusion`, llamada al final de `run()`, escritura atómica |
| `tests/test_touch_video_fusion.py` | NUEVO | ~180 líneas — los 5 bloques del plan de no-regresión |
| `docs/OPTIMIZACIONES.md` | MOD | bitácora de la decisión (v0.1 sin label, cita `ir.py:702-704`) |
| `scratchpad/careo_juez_video.py` | SIN CAMBIOS | artefacto histórico del careo |

## v0.2 (fichado, no ahora)

1. `label_source='video_judge'` real: cambio coordinado en LUCIA (Literal,
   `ir_from_scouting`, `_role_source`, contrato, mock_clara, tests).
2. Relocalización fina del contacto (timestamp del juez o ball-track en la
   ventana) → atribución con `vjudge_nearest_track_id` → entonces sí pose.
3. Si algún día se quiere descartar toques por dictamen negativo: replicar el
   triple-gate opt-in del precedente de audio. En v0.1, prohibido.
