# Deshake de ventana en VballNet — F1 del plan del detector v3

**Fecha**: 2026-08-03 · **Código**: `src/ball_vballnet.py` (flag `deshake`,
default `False`) · **Experimento**: `scratchpad/ab_deshake.py` ·
**Oráculo**: `scratchpad/oraculo_deshake.py`

## La idea

VballNet detecta el balón por su movimiento a lo largo de 9 frames. Si la
cámara se mueve, TODO se mueve y la señal del balón se ahoga. F0.1 dejó
el ego-motion como el asesino #1.

La palanca no es estabilizar el video entero, sino **alinear los 9 frames
de cada ventana entre sí**, al frame CENTRAL:

- Al central y no al primero: el heatmap que se lee es el del central, así
  que las coordenadas de salida ya salen en el sistema del frame que se
  reporta. **No hace falta transformada inversa** — que es donde estas
  cosas se rompen.
- La ventana y no el video: estabilizar completo cuesta una pasada extra,
  acumula deriva y recorta encuadre. Alinear la ventana no hace ninguna.

## Resultado

Movimiento sintético calibrado contra el perfil real medido en
`nac_183WwxRkPW` (mediana 0.20 px · p95 6.87 · max 39.9 · 7% sobre 3 px),
sobre 200 frames de `segE`:

| brazo | recall |
|---|---|
| ESTABLE, deshake OFF *(referencia)* | 100% |
| ESTABLE, deshake ON *(control)* | **94%** |
| MOVIDO, deshake OFF | 26% |
| MOVIDO, deshake ON | **49%** |

**+22.2 puntos en material movido · −6 en material estable · 1.36× de
tiempo.**

O sea: **no es un default razonable, es una palanca que depende de cómo se
grabó.** Enciéndela en material a pulso, apágala en trípode. El protocolo
S24U del Estatal pide trípode justamente para no necesitarla; queda como
seguro para el corpus `nac_` y para material tipo el video de mayo.

## Tres artefactos de medición que casi me hacen reportar mentiras

El número honesto salió al cuarto intento. Los tres primeros medían mi
propio simulador, no el fenómeno.

### 1. Interpolación subpíxel = desenfoque disfrazado de movimiento

El primer render movía los frames con `warpAffine` y offsets subpíxel.
Interpolación bilineal es un filtro paso-bajo aplicado a TODOS los frames
del brazo movido: el clip no quedaba movido, quedaba movido **y
desenfocado**. El balón son 3-5 px y se lo come el blur. Una cámara real
que panea no desenfoca el fondo entre frames.

El mismo error, del otro lado: el deshake también trasladaba con
`INTER_LINEAR`, y por eso hundía el control de estable a 79%. **No era el
alineado, era el subpíxel.** Con traslación a píxel entero el control
vuelve a 100%.

### 2. Banda de borde replicada = movimiento falso

El segundo render usaba `np.roll` con borde replicado. Eso deja una banda
de píxeles clonados que se desplaza — y el detector usa **argmax global**,
así que esa banda móvil compite con el balón. Dio un falso +19.6.

La forma correcta: mover un **recorte** dentro del frame grande. Sin
interpolar, y lo que entra por el borde es escena real. Cuesta 110 px de
encuadre por lado, iguales en ambos brazos.

### 3. El oráculo antes de la conclusión

Antes de culpar al modelo, hay que probar que el estimador acierta. Como
el movimiento lo inventamos nosotros, la respuesta se conoce al píxel:

```
desplazamiento VERDADERO : mediana 0.49px · p95 6.03px · max 17.8px
desplazamiento ESTIMADO  : mediana 0.44px · p95 6.46px · max 16.7px
RESIDUAL                 : mediana 0.26px · p95 0.74px · max  1.7px
                           residual < 2px en 100% de los pares
```

El estimador acierta. Sin este paso, cualquier conclusión habría sido un
bug disfrazado de hallazgo.

## Dos ideas razonables que la medición mató

**Encadenar estimaciones** (una correlación por frame en vez de ocho por
ventana, aprovechando que la ventana desliza de a uno). Más barato, y el
error camina al azar y se compone a lo largo de los 9 frames: hundía el
control a 77% y empeoraba el movido 4.7 puntos. Cada frame se ancla
DIRECTO contra el central.

**Ajustar una parábola a los 9 desplazamientos.** Suena impecable: el
movimiento de una cámara en 0.3 s es suave, el ruido no. Midió **−1.1
puntos contra +22.2 en crudo**. El temblor de una mano es de alta
frecuencia; suavizar borra la señal junto con el ruido.

## El compromiso que no se pudo romper

Barrido de zona muerta (no tocar el frame si el desplazamiento es menor
al umbral):

| zona muerta | ESTABLE | MOVIDO |
|---|---|---|
| **0.0 px** | 94% (−6) | 26% → **49%** (+22) |
| 1.0 px | 100% | 26% → 30% (+3) |
| 2.0 px | 100% | 26% → 28% (+2) |

**Todo el valor vive en correcciones de ±1 px.** Y el daño en material
estable viene de correcciones de la misma magnitud: en material movido
son señal, en cámara fija son ruido de estimación. La magnitud no las
separa.

Se probó separarlas por la **respuesta de `phaseCorrelate`** (nitidez del
pico, que hasta entonces se descartaba). No separa: mediana 0.84 en ambos
casos, y ningún umbral entre 0.0 y 0.5 filtra uno sin filtrar el otro.

Lo que sí separa, pero solo a nivel de distribución: en material estable
apenas 5% de las correcciones se disparan, contra 56% en movido.

## Límites de este resultado

- **Un clip, 200 frames, movimiento sintético.** El perfil está calibrado
  contra material real, pero sintético al fin.
- **La "verdad" son las detecciones del clip limpio**, no etiquetas
  humanas. Mide *recuperación de lo que el detector ya sabía ver*, que es
  exactamente la pregunta de esta palanca, pero no es recall absoluto.
- **Sin motion blur de obturador.** Una cámara real que panea rápido SÍ
  desenfoca por tiempo de exposición. Eso no se simula, y el deshake no
  lo puede arreglar.
- ~~Falta el pareado en material a pulso real~~ → hecho 2026-08-06, y
  salió NEGATIVO. Sigue abajo.

## El pareado real (2026-08-06): el +22.2 sintético NO transfiere

`scratchpad/ab_deshake_pulso.py` — 7 segmentos de 6 videos `nac_` a
pulso (~100 s c/u), OFF vs ON sobre LOS MISMOS frames, sin verdad. La
métrica (declarada antes de correr): **puntos explicados por vuelos
parabólicos** (`ball_trajectory._segment_flights`, residual ≤2% del
ancho — la gravedad como regla). Crudos re-puntuables en
`scratchpad/deshake_pulso_tmp/` y resúmenes en `ab_deshake_pulso*.json`.

| corte de confianza | OFF | ON | delta |
|---|---|---|---|
| ≥0.7 | 641 | 655 | +2% (ruido) |
| ≥0.8 | 1559 | **1366** | **−12%** |

Solo **1 de 7 segmentos mejora** (+33) — y es el MÁS quieto (ego-motion
p95 0.48 px). Los más movidos (p95 5.2 y 12.9 px, medidos con
`medir_egomotion.py`) EMPEORAN (−49, −12). La correlación va al revés de
la hipótesis "enciéndelo a pulso". Costo: 1.55× de tiempo.

Tres mecanismos, los tres ya anunciados por el estudio sintético:

1. **La banda replicada existe en producción.** El sintético esquivó el
   artefacto #2 moviendo un recorte dentro del frame grande; producción
   (`_trasladar`) no tiene frame grande y rellena bordes replicando. Con
   pans reales de 5-29 px esa banda móvil compite con el argmax — el
   propio estudio la midió como falso +19.6 cuando la tuvo.
2. **El pan real trae motion blur de obturador**, y alinear frames
   borrosos no restaura un balón de 3-5 px (caveat declarado desde el
   día uno).
3. **El corpus `nac_` casi no tiembla**: mediana 0.12-0.39 px por frame.
   Es paneo intencional con ráfagas, no jitter — y en piso quieto las
   correcciones de ±1 px son el ruido que ya conocíamos (−6 en estable).

Bonus: en video de 360 px de ancho el deshake es **no-op exacto** (todo
desplazamiento redondea a 0). El régimen chico ni lo ve.

**Recomendación operativa (actualizada)**: la palanca queda en el código,
opt-in, default apagado — pero **NO se enciende en `nac_` ni en material
de gradas real**. Su único caso probado sigue siendo el sintético:
jitter sin blur y sin bordes inventados, que en cancha no existe. El
protocolo S24U en trípode era y sigue siendo la respuesta correcta. Si
algún día se quiere rescatar la palanca, el experimento dice dónde:
bordes con escena real (recorte, como el sintético) y un gate por blur.
