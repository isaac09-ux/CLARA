# Paquete del examen de jueces de visión — CLARA v4.3

Generado 2026-08-11 por `scratchpad/paquete_examen.py` (reproducible).
Especificación de la prueba: `docs/SPEC_EXAMEN_VISION.md`.

**Material sensible:** los fotogramas son caras de menores de edad en partido
real. No hay URL pública, no hay artifact hospedado. Si esto sube a algún
lado, que sea a un destino que no entrene con los datos.

---

## 1. `verdad.csv` — 60 casos, verdad humana firmada

Una fila por caso. Columnas:

| columna | qué es |
|---|---|
| `case_id` | identificador de la ventana |
| `clase` | `JUEGO` / `CHATARRA` / `FUERA` / `DUDA`, firmado por Isaac |
| `decidible` | `si` solo para JUEGO y CHATARRA — **las otras 17 salen del scoring** |
| `frame` | fotograma del video FUENTE donde el detector puso el candidato |
| `video` | archivo fuente |
| `fps` | fps real del fuente (59.912 / 59.966 / 59.988 / 30.0 — nunca asumir 30) |
| `t0_s` | segundo del fuente donde arranca la tira: `max(0, frame/fps − 2.5)` |
| `frame_en_tira_aprox` | dónde cae `frame` dentro de los 20 (normalmente 11) |
| `vista` | encuadre: `lateral-piso-madera`, `lateral-elevada`, `detras` |
| `tier` | procedencia del candidato: `C` control del detector, `NEG` negativo |
| `fecha_firma` | cuándo se firmó ese lote (mtime del archivo del lote) |
| `lote` | 1, 2 o 3 — el orden en que se firmaron |
| `reclasificaciones` | cambio respecto de la firma previa, con las dos fechas |

Reparto: **29 JUEGO · 14 CHATARRA · 16 FUERA · 1 DUDA** → 43 decidibles.

**Reclasificaciones: 29 de 60.** Hubo dos rondas de firma sobre el mismo
material, con ventana distinta:

- **2026-08-10, ventana 3 s / 12 fotogramas** → 33 FUERA, 20 CHATARRA, 7 JUEGO.
- **2026-08-11, ventana 5 s / 20 fotogramas** (la de este paquete).

Transiciones: `FUERA→JUEGO` **22** · `CHATARRA→FUERA` 4 · `CHATARRA→JUEGO` 1 ·
`JUEGO→FUERA` 1 · `CHATARRA→DUDA` 1. Las 22 rescatadas son la medida de cuánto
costaba la ventana corta: **eran toques reales que se contaban como fallos del
juez.**

`fecha_firma` tiene granularidad de lote, no de caso: la herramienta de firma
guarda el lote completo de una vez y no estampa por caso.

## 2. `dictamenes.jsonl` — 300 líneas (5 jueces × 60 casos)

Un JSON por línea:

```
case_id, juez, modelo_id, papel, endpoint, endpoint_procedencia,
version{...}, corrida_fecha, estado, error, dictamen{...},
prompt_tokens, latencia_ms, cost_usd, modalidad_ciego, reintentos{...}
```

- **`dictamen`** es el objeto JSON que devolvió el modelo, con sus llaves tal
  cual. **No es el texto crudo:** el harness no persiste la respuesta literal,
  solo el objeto parseado (el parser quita fences y bloques de razonamiento y
  hace `raw_decode` desde la primera llave; llaves extra se conservan). En esta
  corrida **ningún juez devolvió llaves extra ni le faltó ninguna** de las 7 del
  contrato.
- **`prompt_tokens`** es la huella anti-ceguera (un gateway tiró las imágenes en
  silencio una vez y produjo una ficha completa a ciegas). Aquí es constante por
  juez, que es lo esperable con la misma tira: 22,261 los Gemini · 41,111 qwen ·
  54,169 Glimmer. `modalidad_ciego` sale `false` en las 300.
- **`reintentos.intra_llamada` va en `null` a propósito.** El harness reintenta
  hasta 3 veces ante 429/5xx/red y **no deja rastro por ventana**. Lo que sí es
  contable son las corridas anteriores en las que la ventana falló, y eso va en
  `corridas_fallidas_previas` + `motivos_previos` (reconstruido de los logs
  `scratchpad/v43_*.log`). qwen3.8-max trae **1 corrida fallida previa en las 60**
  (429 en la primera pasada completa); los demás, 0.
- **`latencia_ms`** es del intento que devolvió el dictamen, no de la suma.
- **`cost_usd`** viene `null` en Gemini y qwen (esos endpoints no reportan
  costo en `usage`); **Glimmer sí lo reporta** vía OpenRouter: 59 ventanas OK
  con costo línea a línea, ~USD 1.27 acumulado. *(Corregido tras el
  ultrareview del PR #119 — la versión anterior decía "ningún endpoint".)*
- **`endpoint_procedencia`** distingue lo que consta en un lanzador guardado de
  lo que se infiere. **Los dos `gemini-robotics-ER` van marcados INFERIDO**: el
  script de esa corrida no se conservó; el endpoint se deduce del ID del modelo.
- Una sola línea con `estado: "error"`: Glimmer en `n_scout_093011_neg3`
  (por eso su recall va sobre 28 y no sobre 29).

Latencias medidas aquí (mediana / p95): gemini-3.5-flash-lite 7 s / 9 s ·
ER-1.6 23 s / 50 s · ER-2 28 s / 61 s · Glimmer 40 s / 64 s ·
**qwen3.8-max 122 s / 226 s**.

### Comprobación de integridad

Puntuando `dictamenes.jsonl` contra `verdad.csv` salen **exactamente** los
números publicados en la spec: 28/29 y 12/14 el titular, 28/29 y 13/14 qwen,
22/29 y 12/14 ER-2, 21/29 y 13/14 ER-1.6, 1/28 y 13/14 Glimmer. Los dos
archivos reproducen la tabla; no hay pasos a mano en medio.

## 3. `frames/` — 60 fotogramas sueltos, 1920×1080 nativos

Van **sueltos y con nombre autoexplicativo** (`papel__case_id__fNN.jpg`) porque
en una subida se pierden las carpetas y `f01.jpg` de tres casos colisiona.

| papel | case_id | verdad firmada |
|---|---|---|
| `ambiguo` | `n_scout_113312_v2_t38` | CHATARRA — **ver §4** |
| `trampa` | `n_scout_20260722_tb_s1e_neg3` | CHATARRA |
| `control_juego` | `n_scout_115746_neg25` | JUEGO |

La tira es la que consumieron los cinco jueces: 5 s a 4 fps, JPEG q2, sin
escalar. `fNN` va de 01 a 20 en orden temporal; `f01` ≈ `t0_s` del CSV.

**El control** (`n_scout_115746_neg25`) no se eligió a ojo: es el único JUEGO
donde los cuatro jueces buenos coinciden en el contacto **y en el mismo
fotograma (5)**. Revisado a ojo: f04 el balón baja, **f05 la jugadora de negro
lo contacta arriba**, f06 el balón sale hacia arriba. Glimmer dice que no —
su modo de falla conocido.

**La trampa** es el final del 2.º set (marcador 25-23 quemado en la imagen):
el balón muere, las jugadoras se abrazan y el balón rueda por el piso en los
últimos fotogramas. El marcador de sets cambia de 0-1 a 1-1 dentro de la
ventana, o sea el punto se otorga aquí. ER-2 alucinó un remate en el f01.

## 4. Aviso sobre el caso ambiguo — la verdad firmada probablemente esté mal

La spec lo declaraba sin resolver: los cinco jueces dicen SÍ y describen el
mismo remate; Isaac firmó CHATARRA. **Al revisar los 20 fotogramas para armar
este paquete, la discrepancia se explica y no favorece a la verdad firmada.**

En el `f02` la jugadora #12 de blanco está en el aire golpeando el balón por
encima de la red; en el `f03` el balón está sobre la banda de la red y una
rival de negro levanta los brazos a bloquear; del `f09` en adelante el equipo
se agrupa y arma la fila de festejo. **Hay un remate real, con bloqueo
enfrente, y el rally se acaba ahí.** No es calentamiento.

Por qué se firmó CHATARRA de todos modos: el candidato del detector está en
`frame=4288`, que cae en el **fotograma 11** de la tira — y ahí ya no hay nada,
el balón está muerto. La etiqueta se firmó mirando el instante del candidato;
el prompt del examen pregunta por **"algún momento de la secuencia"**. Con la
ventana de 3 s el remate quedaba fuera del clip y CHATARRA era correcto; al
abrir a 5 s el remate entró y la etiqueta no se movió.

O sea: **no es alucinación de los modelos, es la etiqueta.** Si se corrige a
JUEGO, el marcador cambia así:

| juez | ahora | corregido |
|---|---|---|
| gemini-3.5-flash-lite | 28/29 · 12/14 | 29/30 · 12/13 |
| qwen3.8-max | 28/29 · 13/14 | **29/30 · 13/13** |
| gemini-robotics-ER-2 | 22/29 · 12/14 | 23/30 · 12/13 |
| gemini-robotics-ER-1.6 | 21/29 · 13/14 | 22/30 · 13/13 |
| meta/muse-glimmer-30b | 1/28 · 13/14 | 2/29 · 13/13 |

**No se tocó nada.** La verdad la firma Isaac, no el que arma el paquete: el
CSV va con `CHATARRA` y esta nota al lado. Los 20 fotogramas de este caso van
incluidos justamente para que se pueda revisar en pantalla grande.

Y deja un hueco de definición que sí conviene cerrar: cuando la ventana
contiene un toque real que **no es el del candidato**, ¿la clase describe la
ventana o el candidato? Hoy el prompt pregunta una cosa y la etiqueta responde
la otra.
