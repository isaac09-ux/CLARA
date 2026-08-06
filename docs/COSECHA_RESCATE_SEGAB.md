# Cosecha de rescate segA/segB — cierre

**Fecha**: 2026-08-03 · **Origen**: los dos segmentos de
`20260721_kioto_vs_hormigas` que daban **0 tracks** por calibración
inservible, rescatados con cal permisiva (`scratchpad/cal_permisiva.py`).

## Qué salió

866 ventanas candidatas de `touch_machine` → etiquetadas con
qwen3.8-max-preview (6 obreros, cuota fija de Aliyun).

| | |
|---|---|
| etiquetadas | **805** (61 errores de API) |
| play | **81** (10%) |
| junk | 5 |
| none | 719 |
| vista | **detras**, las 805 |

Acciones de los play: serve 27 · reception 22 · attack 10 · dig 10 ·
set 6 · block 6.
Visibilidad: clear 330 · partial 374 · poor 101.

## Los dos números que importan

### 1. La cal permisiva NO inundó de balones ajenos

La sospecha al quitar el polígono era que entraran balones de las canchas
del fondo. Cruzando contra la marca `_zona_dudosa` (balón sobre y<380,
umbral sacado de los runs con cal buena del mismo partido):

| clase | zona ok | zona dudosa |
|---|---|---|
| play | 72 | **9** (11%) |
| none | 602 | 117 |
| junk | 5 | 0 |

**Solo 11% de los play vienen de la zona dudosa.** El rescate salió
limpio justo donde importa. Los 117 `none` dudosos son ruido que el
etiquetado ya descartó — cumplieron su función de negativos.

### 2. La precisión de touch_machine aquí es ~10%, no 32%

81 play de 805 candidatas. En el corpus SportCam la precisión medida fue
0.32. Sin geometría, el gate deja pasar 3× más basura. Es el costo
declarado de correr sin homografía, y queda cuantificado.

## Para qué sirve

`detras` era la vista más flaca del bundle v2: **736 ventanas de 6,700
(11%)**. Estas 805 casi la triplican (736 → 1,541, del 11% al 21% de un
corpus de 7,505). Para Alba — que solo mira imágenes — es material
válido.

## Lo que NO puede hacer

Estas ventanas llevan `_sin_geometria: true` y **no deben ingerirse en
LUCIA** para estadística de zonas ni distancias: no hay homografía real
detrás, la cal permisiva mapea el frame completo a la cancha canónica.
Sirven para entrenar percepción, no para medir dónde pasaron las cosas.

## Lección de operación

De 2 obreros a 6: **0.79 → 5.02 ventanas/min (6.4×)**, ETA de 16.8 h a
2.5 h. La latencia por ventana (~65 s) no bajó — lo que subió fue el
paralelismo. Requirió dos arreglos en `maestro_etiquetas.py`:

- glob dinámico de salidas hermanas en vez de lista fija (con la lista
  hardcodeada, darle a cada obrero su archivo lo volvía ciego al trabajo
  de los demás y se duplicaba la cosecha);
- `try/except` al leer los archivos de los hermanos — una línea a medio
  escribir tumbaba al obrero entero.
