# Espec del rig — Estatal 2ª Fuerza, 29-30 agosto 2026

**No es una lista de deseos: cada punto sale de una medición sobre nuestro
propio material, firmada por Isaac el 2026-08-11.**

## El hallazgo que la motiva

Llevábamos dos días afinando *qué modelo de IA* usar. La batería v4.3 —60
ventanas de tres gimnasios, resolución nativa, firmadas clip a clip— dio
esto:

| vista | alto de jugadora (p10 / mediana) | ventanas decidibles |
|---|---|---|
| lateral-piso-madera | 183 px / 280 px | **83%** |
| lateral-elevada | 146 px / 206 px | 80% |
| **detras (arena grande)** | 139 px / 203 px | **62%** |

Y al puntuar a los jueces **solo donde el material da** (quitando la arena
grande), los cuatro convergen: **15/16 de recall y 5-6/7 de
especificidad**, sean qwen3.8-max, el titular de Gemini o los dos modelos
de razonamiento espacial.

> **Con material decente casi cualquier juez bueno sirve; con material
> malo, ninguno.** Lo que separaba a los modelos en las tablas previas no
> era capacidad: era cuánta basura les dábamos.

Isaac, firmando las 60 desde el celular: *"ese material que les das a la
IA está difícil, fue difícil hasta para mí; definitivamente necesitamos
mejor material"*. **El ojo humano que DEFINE la verdad no pudo resolver
16 de 60 ventanas.** Ahí no hay modelo que valga.

## Lo que NO es el problema

- **No es la resolución.** Ya grabamos 1920×1080 nativo. Subir a 4K no
  mueve nada si la jugadora sigue midiendo 200 px porque está lejos.
- **No es el modelo.** Probado: cuatro jueces de tres familias, incluidos
  dos de *embodied reasoning* entrenados en razonamiento espacial. Ninguno
  rompió el techo.
- **No era solo la ventana.** Subir el clip de 3 a 5 s rescató 22 de 33
  ventanas — enorme, pero quedaron 16 que ni con 5 s se resuelven, y **8
  de esas son de la arena grande**.

## La espec

### 1. Vista: lateral, elevada y CERCA

La `lateral-elevada` (p2) fue la única vista sin una sola ventana
irresoluble en su corte. La `piso-madera` le sigue de cerca, y su ventaja
es la **distancia corta**: mediana de 280 px por jugadora, la más alta
medida.

Combinar lo mejor de las dos: **elevada** (para ver la profundidad de la
cancha y que las jugadoras no se tapen entre sí) **y cerca** (para que
midan 250-300 px, no 200).

### 2. Encuadre a UNA cancha

El defecto de la arena grande no es la cámara: es que en el cuadro caben
**tres canchas**. Cada cancha extra le roba píxeles a la nuestra. Si la
cancha ocupa la mitad del ancho, la jugadora mide la mitad.

**Regla operativa: la cancha de interés debe llenar el cuadro a lo
ancho.** Si en el visor se ve otra cancha completa, la cámara está mal
puesta o el zoom está corto.

### 3. 60 fps

Verificado en las fuentes: los videos propios (`20260705_*`, `p2`) ya
graban a **60 fps**; el material del Nacional que llegó por SportCam viene
a **30**. A 30 fps, en un remate el balón cruza varios metros entre
fotogramas y el instante de contacto simplemente no existe en ningún
cuadro. **60 fps no es lujo: es la diferencia entre que el toque esté o no
esté grabado.**

### 4. Lo que ya está resuelto y no hay que tocar

- **Resolución nativa, sin escalar** (`CLIP_ALTO_MAX = 0`, `CLIP_CRF = 20`
  en `video_judge.py`). El candado anti-upscale ya está puesto.
- **Ventana de 5 s** (`CLIP_S = 5`), verificada de punta a punta el 08-11.

## Cómo se verifica en sitio, antes de grabar el partido

Un minuto de prueba y dos checadas, sin software:

1. **Graba 10 segundos y míralo en el celular.** Si no distingues el
   número de playera de una jugadora del fondo, la cámara está lejos.
2. **¿Se ve otra cancha completa en el cuadro?** Si sí, acerca o reencuadra.
3. **Confirma 60 fps en los ajustes** antes del primer saque, no después.

## Lo que queda pendiente de decidir

- **Altura y ángulo exactos** de la posición elevada: no lo tenemos medido,
  solo sabemos que p2 (elevada) resolvió mejor que la arena. Vale la pena
  probar dos posiciones en el primer partido y comparar.
- **Una segunda cámara** cerrada a la red resolvería los toques suaves
  (colocadas, dedos) que son el hueco histórico del detector — pero es
  logística nueva y no está medido que ayude. No para este torneo.

---

*Fuentes de los números: `scratchpad/candidatos_bateria/verdad_v43_firmada.json`
(60 ventanas firmadas), `raw_tracks.json` de los tres runs, y las fichas de
`docs/EXAMEN_JUECES_V4.md`.*
