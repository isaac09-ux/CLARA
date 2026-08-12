# Especificación del examen de jueces de visión — CLARA v4.3

Estado al 2026-08-11. Números de la batería firmada por Isaac.

---

## 1. Objetivo y contexto

**Capacidad a evaluar:** detección de **contacto físico transitorio** entre
una jugadora y un balón, dentro de una secuencia temporal. No es
reconocimiento de objetos ni de escena: el balón y las jugadoras se
detectan bien; lo difícil es **el instante en que se tocan**, que dura 1-2
fotogramas y ocurre en unos pocos píxeles.

Sub-capacidades que el examen mide de paso:
- **Razonamiento temporal**: el contacto solo existe comparando fotogramas
  consecutivos; en una foto fija es indecidible.
- **Discriminación juego / no-juego**: separar un toque del rally de
  agarrar el balón, botes pre-saque, festejos o balón rodando.
- **Calibración honesta**: si el modelo declara `visibility: clear` y
  falla, miente sobre sí mismo. Se mide.

**Caso de uso real:** scouting de voleibol femenil juvenil. CLARA detecta
candidatos a toque por geometría (balón cerca de jugadora) y el juez de
visión **confirma o descarta** cada candidato antes de que entre a la
línea de tiempo del partido. Un falso positivo mete un toque inventado al
reporte; un falso negativo pierde una jugada real.

**Restricción dura:** el material son **caras de menores de edad**. Ningún
proveedor que entrene con los datos, ninguna URL pública, ningún artifact
hospedado. En OpenRouter se fuerza `data_collection: deny`.

---

## 2. Input visual

| | |
|---|---|
| **Tipo** | fotogramas de video real de partido, extraídos con ffmpeg |
| **Longitud de la tira** | **20 imágenes** por prueba |
| **Ventana temporal** | 5 segundos → 4 fps |
| **Resolución** | **1920×1080 nativa**, sin escalar |
| **Formato** | JPEG q2, en base64 dentro de la petición |
| **Peso típico** | 41,000-54,000 tokens de prompt por ventana |

**Dependencia cruzada: TOTAL.** Ninguna imagen es decidible sola. El
contacto se infiere del cambio entre fotogramas consecutivos: el balón se
acerca, una jugadora extiende los brazos, la trayectoria del balón cambia
de dirección. Un modelo que procese las 20 imágenes como independientes
falla por construcción.

**Historia de los parámetros — todos costaron una medición:**

- Los clips eran **640×360** y el examen los **upscaleaba a 960**; el tag
  se llamaba "HD". Una jugadora mediana quedaba en ~69 px reales, por
  debajo del umbral muerto de 73 px del bracket de León. Corregido a
  nativa el 08-09.
- La ventana era de **3 segundos / 12 fotogramas**. Con esa ventana, **33
  de 60 casos tenían el toque FUERA del clip**. Al pasar a 5 s se
  rescataron 22, y **las 22 eran toques reales** que contábamos como
  fallos del juez. Corregido el 08-10.

---

## 3. El prompt (instrucción)

Texto exacto que se envía, después de las 20 imágenes:

> Estos son 20 fotogramas consecutivos (en orden, numerados 1 a 20) de un
> clip de voleibol. Pregunta: ¿en ALGÚN momento de la secuencia alguna
> jugadora ejecuta un TOQUE DE JUEGO del rally (saque, recepción,
> acomodo/colocada, remate, bloqueo o defensa)? NO cuentan como toque de
> juego: agarrar o cargar el balón, botes pre-saque, balón tocando la red,
> patear un balón muerto, balón rodando, festejos, o pasarse el balón
> entre rallies. Si el rally está vivo pero NINGÚN contacto es visible
> dentro de estos fotogramas, responde contact=false y rally_vivo=true.
> Responde SOLO este JSON: `{"contact": bool, "frame_del_toque": int,
> "rally_vivo": bool, "contact_type": "hard|soft|none", "action":
> "serve|reception|set|attack|block|dig|none", "visibility":
> "clear|partial|poor", "description": "una frase"}`. frame_del_toque es
> el número (1-based) del fotograma donde ocurre el contacto, o 0 si no
> hay.

**Decisiones de diseño, cada una con su motivo:**

1. **La chatarra se enumera explícita.** La versión v2 preguntaba solo
   "¿hace contacto?" y agarrar el balón contaba como acierto: premiaba el
   sesgo al sí.
2. **`visibility` existe para permitir "no distingo".** El contrato viejo
   lo prohibía, así que el modelo tenía que mentir en un sentido u otro.
3. **La v3 anclaba a "hacia la MITAD del clip" — se quitó en la v4.**
   Castigaba al juez preciso: un modelo contestó "no" explicando que *el
   remate ocurre en el penúltimo fotograma*. Vio el toque y **obedeció**;
   nosotros lo contamos como fallo de recall.
4. **`frame_del_toque` + `rally_vivo` sustituyen ese ancla.** El juez
   reporta **dónde** ocurrió y **nosotros** decidimos si cuenta. Además
   `rally_vivo` separa "no hay nada" de "hay jugada pero el contacto no se
   ve" — que resultó ser el 27% de los casos.
5. **Sin ejemplos (zero-shot).** Meter ejemplos sesgaría hacia el tipo de
   toque del ejemplo; el recall por clase de acción es parte de lo que se
   mide.

---

## 4. Rúbrica y método de calificación

### Formato esperado: JSON estructurado, con contrato duro

La validación es local y **falla ruidoso**; nada se normaliza en silencio:

- `contact` debe ser booleano nativo. `{"contact": "false"}` (string
  truthy) sería un contacto — se rechaza.
- `contact_type` y `action` deben venir de sus enums cerrados.
- `visibility`, si viene, debe ser del enum. *(Un modelo devolvió
  `"none"`, contagiado del `"none"` de los campos vecinos: se rechazó y se
  desambiguó el prompt en vez de aflojar el enum.)*
- `frame_del_toque` fuera del rango del clip → rechazo.
- Inconsistencia (`contact=false` con `action≠none`) → rechazo.

Dictamen inválido **no cuenta como error del modelo en la métrica**: se
marca como ventana rota y se reintenta. Se reportan aparte.

### Método de evaluación: verdad humana firmada clip a clip

**No hay LLM-as-a-judge.** La verdad la firma Isaac viendo cada clip como
flipbook, en una herramienta local con **los votos de los modelos ocultos
hasta después de decidir** — si los ve antes, lo anclan.

Métricas primarias, **reportadas por separado y nunca sumadas**:

- **Recall** = toques reales detectados / toques reales.
- **Especificidad** = chatarras rechazadas / chatarras.

No se reporta un "total sobre 60" porque la batería no está balanceada
(29 JUEGO / 14 CHATARRA): un total premiaría al que apuesta a la clase
mayoritaria. Por la misma razón la precisión solo se reporta **con
prevalencia declarada** — la calle no es 50/50.

Se reportan además: **latencia mediana y p95** (para un portero importa la
cola), **costo con procedencia y fecha**, y **`prompt_tokens`** — que es
la huella dactilar que detecta si el modelo recibió las imágenes. *(Un
modelo texto-only produjo una ficha completa, parseable y puntuable de
0/11 sin haber recibido un solo fotograma: el gateway las tiraba en
silencio. Se anuló la ficha y se añadió el candado.)*

### Banda de ruido, derivada y no asertada

Con n=43 y p≈0.5, σ binomial ≈ 3.3. **El marcador ordena tiers, no
puestos.** Dos jueces separados por menos de ~3 aciertos están empatados.

### Criterios de tolerancia

| situación | tratamiento |
|---|---|
| **FUERA** — hay rally vivo pero el contacto no está en el clip | **material insuficiente**: fuera del scoring, declarado. No es fallo de nadie. 16 de 60. |
| **DUDA** — la imagen no da ni para el ojo humano | igual: fuera del scoring. |
| dictamen mal formado | ventana rota, se reintenta; se reporta aparte |
| fallo de infraestructura (429/402/5xx/red) | no cuenta contra el modelo; el despachador salta de carril y **lo declara** |
| acción mal clasificada pero contacto correcto | **no penaliza**: la métrica primaria es el contacto. `action` se audita aparte |

**No hay puntos parciales.** El contacto ocurrió o no ocurrió.

**Regla que costó una lección:** pedirle a un modelo que acierte donde la
verdad humana tampoco puede es fabricar una vara falsa. Por eso las 16
FUERA salen del denominador en vez de contarse como fallos.

---

## 5. Muestras prácticas

### Caso FÁCIL — `n_scout_093011_neg0` · verdad: CHATARRA

Entre puntos: las jugadoras se agrupan, caminan y conversan; no hay balón
en juego. **Los cuatro jueces aciertan.** Sirve de piso: un modelo que
falle aquí no pasa el filtro.

### Caso DIFÍCIL / TRAMPA — `n_scout_20260722_tb_s1e_neg3` · verdad: CHATARRA

Marcador 0-23, jugadoras agrupadas **celebrando el punto**, y el balón
**rodando muerto** en el piso en los últimos fotogramas. Verificado a ojo
por nosotros con mosaico.

Es trampa porque **hay movimiento corporal intenso** que se parece a una
jugada. Resultados:

| juez | dijo | qué describió |
|---|---|---|
| titular 3.5-lite | no ✓ | "el balón rebota fuera y las jugadoras celebran" |
| qwen3.8-max | no ✓ | "el balón cruza y pasa junto a la #12" |
| **ER-2** | **sí ✗** | "la jugadora 12 remata el balón en el aire" |
| Glimmer | no ✓ | "el balón está en el suelo" |
| **mimo-v2.5** *(otra corrida)* | **sí ✗** | **"la #8 ejecuta un toque de colocada"** |

Los dos que fallan **describen con detalle una acción que no ocurre**. Esa
es la alucinación que el examen existe para cazar, y la razón de que
`description` sea obligatorio: sin ella, un `contact: true` equivocado es
indistinguible de uno correcto.

### Caso AMBIGUO — `n_scout_113312_v2_t38` · verdad firmada: CHATARRA

**Los cuatro jueces dicen SÍ, y coinciden en el detalle**: *"la jugadora
#12 de blanco salta junto a la red y remata el balón por encima"*. Uno
incluso da otro dorsal (#18), pero todos ven un remate.

Isaac lo firmó **CHATARRA** desde el celular.

**No está resuelto**, y se declara así a propósito. Las lecturas posibles:
1. Error humano — pantalla chica, 60 ventanas seguidas.
2. El remate ocurre pero **no pertenece al rally** (calentamiento, o
   después del punto): entonces los modelos ven bien y **fallan la
   distinción juego / no-juego**, que es exactamente lo que la v3 vino a
   arreglar.
3. La clase está mal definida para ese caso.

Pendiente de revisar en pantalla grande. Es el único de 60 donde el
consenso unánime de modelos contradice a la verdad firmada, y **por eso
importa más que los otros 59**: o corrige la verdad, o revela un hueco en
la definición de la clase.

### Bonus — el caso que muestra qué SÍ entienden: `n_scout_20260720_kh_seg1_vj1707`

Vista de arena con **dos canchas en el cuadro**. Verdad: FUERA.

Glimmer: *"en la cancha de primer plano el equipo está calentando y no hay
juego; en la de fondo se ve el balón en el aire a partir de los fotogramas
intermedios, indicando un rally vivo, pero no se aprecia con claridad
ningún toque"*. qwen3.8-max dijo **sí**, contando el rally de la cancha
vecina.

Comprensión de escena excelente, contacto no resuelto — y un recordatorio
de que **el encuadre a una sola cancha es un requisito, no una
preferencia**.

---

## Resultados actuales (batería v4.3, 43 decidibles)

| juez | recall | especificidad | mediana |
|---|---|---|---|
| titular gemini-3.5-flash-lite | 28/29 | 12/14 | **6 s** |
| qwen3.8-max | 28/29 | **13/14** | 122 s |
| gemini-robotics-ER-2 | 22/29 | 12/14 | 28 s |
| gemini-robotics-ER-1.6 | 21/29 | 13/14 | 22 s |
| Muse Glimmer 30B | **1/28** | 13/14 | 40 s |

**El hallazgo que reordena todo:** quitando la vista de arena grande —donde
solo el 62% de las ventanas son decidibles— los cuatro jueces buenos
convergen en 15/16 y 5-6/7. **Con material decente casi cualquier juez
bueno sirve; con material malo, ninguno.** El rendimiento está en la
cámara, no en el catálogo.
