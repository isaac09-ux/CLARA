# Doctrina de Coach — criterios y señales medibles para CLARA/LUCIA

Notas de estudio redactadas por nosotros a partir de fuentes públicas.
Las ideas, taxonomías y sistemas no tienen copyright; su expresión sí, y
no se copia — redacción 100% nuestra, crédito a cada fuente.

**Fuentes (tag por línea — la columna vertebral):**

| tag | fuente | qué aporta | estado |
|---|---|---|---|
| `[FIVB]` | Manual del Entrenador Nivel I ES + Nivel II ES + Volleyball Terminology (fivb.com, descarga gratuita; PDFs locales en `material_fivb/`, fuera de git) | taxonomía canónica, modelo de fases, Complejo I/II, términos ES | ✅ integrada |
| `[SCOUT]` | convenciones de scouting/estadística (Data Volley y escala 0-3 de EUA) — **NO están en los manuales FIVB** | **dos** escalas de recepción: una por opciones, otra por geometría | ✅ cerrada 08-10 |
| `[CHIJO]` | Coach Chijo (youtube.com/@coachchijo, 33 años, clínicas juveniles USA) — visto en pantalla, cero descargas | cues, pedagogía, tablas síntoma→causa | ✅ 11 destilados |
| `[AOC]` | The Art of Coaching Volleyball (youtube.com/@aocvb, 104k subs, 413 videos) — visto en pantalla, cero descargas | **careo de escuelas de élite** (Karch/EUA vs Corea vs línea media); nivel alto, no formativo | 🟡 iniciada (recepción) |
| `[FMVB]` | Federación Mexicana — términos ES-MX + banding por edad | pendiente de material | ⏳ |
| `[ISAAC]` | nuestras mediciones y señales CLARA | señal medible + estado | vivo |
| `[CONFLICTO]` | donde las fuentes NO coinciden | el valor real del careo | vivo |

> **⚠️ Lateralidad**: cues escritos para DIESTRAS. Con zurdas, espejear
> (pie/hombro/rodillera contrarios). No aplicar literal.

**Documento hermano**: `PRACTICA_CHISPAS.md` — pedagogía, arquitectura de
sesión, rituales (lo que se abre a las 6pm). Este archivo es el artefacto
técnico para CLARA/LUCIA.

---

## §0. Columna vertebral [FIVB]

### Taxonomía canónica (el ancla del enum del IR)

El Nivel I (cap. VI, Toyoda) define **siete esquemas fundamentales** —
no seis: la postura/movimiento es técnica propia, y **recepción de
servicio y recepción del ataque son habilidades DISTINTAS**:

1. Posturas, posiciones y movimientos fundamentales
2. Juego de pases y pases en ataque (levantada)
3. Servicio
4. Remate
5. **Recepción del ataque** y recuperación en la red (= dig / defensa baja)
6. **Recepción del servicio**
7. Bloqueo

Consecuencia directa para CLARA: el drift `defense` vs `dig` que cazamos
no era pedantería — la taxonomía oficial los separa. El enum del IR se
ancla así (término ES canónico del FIVB Terminology):

| clase IR | término canónico ES | EN |
|---|---|---|
| `serve` | saque / servicio | serve |
| `reception` | recepción del servicio | serve reception |
| `set` | levantada (colocada, armada) | set |
| `attack` | remate / golpe de ataque | spike / attack hit |
| `block` | bloqueo | block |
| `dig` | defensa baja / recepción del ataque | dig |
| — modificadores — | saque flotante · finta (dejadita) · balón fácil ("vendido") · primer tiempo · ataque de zaguero · contraataque · cobertura al ataque | floater · dink/tip · free ball · first tempo · back row attack · counter-attack · attack coverage |

### Modelo de complejos (Nivel II, análisis JJOO)

- **Complejo I — "primer balón del cambio de saque"** (side-out):
  recepción de servicio → combinación de ataque. El análisis L2 lo parte
  por levantador delantero/zaguero y por rotación; la ejecución de la
  combinación DEPENDE de la calidad de la recepción ("recepción no
  perfecta → transferencia a una alternativa limitada" — la cadena de §1
  en palabras FIVB).
- **Complejo II — "transición"** (break point): saque → bloqueo →
  defensa/cobertura → levantada → **contraataque**, en cinco situaciones
  básicas de transición.
- Nota honesta: las etiquetas **K1/K2 no aparecen en los manuales** — son
  taquigrafía de scouting para Complejo I/II. Usamos ambas.

### Modelo de fases por gesto (Nivel II, e-Posters)

Todo gesto se descompone en **fase previa al contacto → fase de contacto
→ fase de seguimiento (post-contacto)**. Es el molde para cualquier
feature de pose futura: las señales 🦴 de §9 se definen por fase, no por
gesto completo.

### Escala de evaluación de recepción [SCOUT] — son DOS, no una

**Corrección (2026-08-10)**: la versión previa de esta sección mezclaba
dos sistemas distintos y definía mal dos símbolos. Coexisten dos escalas
que miden cosas diferentes, y para CLARA la distinción es la que decide
qué podemos calcular.

**(a) Escala numérica 0-3 — convención estadounidense.** Se define por
**las opciones que le quedan al colocador**:

| valor | qué significa |
|---|---|
| 3 | perfecta: el colocador tiene todas las opciones |
| 2 | buena: le quedan ~dos (adelante o atrás) |
| 1 | mala: una sola opción, o coloca alguien que no es el colocador |
| 0 | error de recepción |

Promedio de pase = `(3·perfectas + 2·buenas + 1·malas) / intentos`. Es la
cifra que los coaches leen y comparan; la publica también [AOC] en su
explicación de *pass rating*.

**(b) Símbolos Data Volley `#/+/!/-///=`** — y aquí está la sorpresa:
**no se definen por opciones, se definen por GEOMETRÍA**:

| símbolo | criterio |
|---|---|
| `#` | cae en la zona perfecta, trayectoria alta, el colocador puede colocar de manos altas |
| `+` | el colocador tiene que moverse un poco |
| `!` | **neutra: el balón se recibe dentro de la línea de 3 m** |
| `-` | el balón no llega ni cerca de la red; **excluye el ataque por el centro** |
| `/` | sobre-pase: cruza la red o queda inatacable |
| `=` | error directo, punto para el rival |

*(Erratas corregidas: ayer escribí `!` = "sin rápida" y `-` = "solo alto
afuera". Falso: `!` es un criterio de DISTANCIA —dentro de los 3 m— y el
que excluye la rápida del centro es `-`.)*

**Consecuencia operativa [ISAAC] — mejor de lo que pensábamos**: creíamos
que había que inferir "opciones del colocador", que es un juicio táctico.
Pero los símbolos Data Volley son **predicados geométricos**: zona de
caída, distancia a la red, dentro/fuera de los 3 m, si cruza. **Eso es
exactamente lo que CLARA produce** con calibración. O sea que la clase
funcional no se "estima": **se calcula**, y el 0-3 sale después como
agregado legible para el coach.

Procedencia honesta: estas definiciones vienen de documentación de
scouting y análisis (manuales de estadístico y docs de software de
scouting), **no del manual FIVB** — que no las trae. Sigue pendiente
cotejarlas contra el manual oficial de Data Project si aparece.

### Banding por edad (Nivel I, cap. V)

- Minivoleibol = 11-12 años; cancha reducida, 2c2/3c3/4c4; programa tipo
  de 6 meses (2 días/semana, 2 h) con remate hasta la semana 14.
- Aptitudes 11-12 vs adultos: −29 a −33% en distancias de pase/saque —
  las reglas y la cancha se adaptan, no la niña.
- **Sin cargas pesadas antes de los 12**; máx ~10 repeticiones de lo
  mismo; el miedo al balón es lo PRIMERO que se disipa.
- (El banding fino ES-MX queda para [FMVB].)

---

## Índice

1. [Recepción de saque](#1-recepción-del-servicio) ← **formato columna completo**
2. [Saque flotado](#2-saque-flotado-con-salto)
3. [Timing de aproximación](#3-timing-de-la-aproximación-al-remate)
4. [Wrist snap](#4-wrist-snap)
5. [Dig](#5-dig-recepción-del-ataque)
6. [Repertorio de remate y engaño](#6-repertorio-de-remate-y-engaño)
7. [Pepper y control](#7-pepper-y-el-principio-de-la-altura)
8. [Fuera de sistema](#8-fuera-de-sistema-out-of-system)
9. [⭐ Tabla maestra de señales medibles](#9--tabla-maestra-de-señales-medibles-con-estado)
10. [⭐ Léxico del narrador](#10--léxico-del-narrador-fenómeno-observable--frase-de-coach)

*Las secciones 2-8 conservan el destilado [CHIJO]; se convierten al
formato columna una skill a la vez (recepción fue primero).*

---

## 1. Recepción del servicio

**Fase: Complejo I (K1) · nombre canónico: recepción del servicio ·
escala [SCOUT]: `#/+/!/-///=` por opciones al colocador**

### [FIVB] — el canon

- Moverse hacia el balón y recibirlo **directamente al frente del
  cuerpo**; posición fundamental a media altura.
- **Nunca por encima de la cadera**; el balón se recibe **entre las
  rodillas** y se manda al levantador.
- El flotado cambia de trayectoria de repente cerca de la red y a la
  altura de hombros sobre la línea de ataque — **no estirarse hacia
  arriba** para recibirlo.
- Desplazamiento lateral **solo con pasos laterales, nunca cruzados**.
- L2: la calidad de la recepción DECIDE si la combinación de ataque se
  ejecuta o se degrada a "alternativa limitada" — el Complejo I entero
  cuelga de este gesto.

### [CHIJO] — los cues y el cómo

- **De cara al SERVIDOR, nunca al target**; la dirección la pone el
  **ángulo de hombros/plataforma**. Por zona: izquierda = ángulo máximo;
  centro = menos ángulo y menos swing; derecha = casi sin ángulo. Los
  balones fáciles perdonan girarse; **el flotado fuerte castiga
  cualquier giro**.
- Ready apilada y checable: rodillas más cerca de la red que los dedos
  de los pies; hombros más cerca que las rodillas. **Test del empujón**
  (wobbly tú = wobbly el pase).
- Rastrear el balón a la **rodillera exterior**, no al ombligo; peso pie
  exterior → interior; **swing corto que SE DETIENE en la rodillera
  interior** ("force field") — pasarse manda el balón DETRÁS del setter;
  **pull-up final** para altura.
- **El pie más cercano al target va adelante** (pie equivocado → cadera
  atrás → sobre-corrección → pase atrás; mecanismo, no superstición).
- Footwork = **recrear la ready en otro lugar**: step → touch breve →
  go; nunca lunge; hacia atrás pie contrario primero, hombros al frente.
  **El footwork bueno no se oye.**

| Síntoma del pase | Causa raíz | Cue |
|---|---|---|
| Detrás del setter | swing pasó la rodillera / giro al target | "detén el swing en la rodillera" |
| Tight (pegado a red) | lunge → cintura doblada → plataforma disparada | "step-split, ambos pies al balón" |
| Corto | peso en talones | "peso adelante" |
| Bajo | sin pull-up | "jálalo al final" |
| Contacto al centro del cuerpo | rastreo al ombligo | "rodillera, no panza" |
| Errático | footwork ruidoso | "que no se oigan los pasos" |

### [CONFLICTO] → RESUELTO como DOS ESCUELAS (no como error de nadie)

- **[FIVB] L1**: "seguir el balón con la mirada y **ponerse de cara
  hacia donde esté el levantador** antes de recibir el servicio";
  recibir **al frente del cuerpo, entre las rodillas**.
- **[CHIJO]**: "siempre de cara al **servidor**, nunca al target; la
  dirección la pone la plataforma"; rastrear a la **rodillera exterior**.

Parecían doctrinas opuestas. El tercer testigo lo reencuadra: **[AOC]**
*The Art of Coaching Volleyball* (youtube.com/@aocvb, 104k subs, 413
videos; su video comparativo de técnicas de recepción) muestra
explícitamente que programas de ÉLITE lo enseñan distinto:

| escuela | qué enseña | quién |
|---|---|---|
| **línea media** | recibir de frente al cuerpo, entre las rodillas, orientado al levantador | FIVB L1 (Toyoda) |
| **plataforma angulada** | contacto FUERA de la línea media (por la cadera), angular de regreso al objetivo, postura erguida y brazos extendidos, **movimiento mínimo** | **Karch Kiraly / selección EUA** · Chijo |
| **inclinada** | mucho menos erguida, torso adelante y abajo | selección de Corea |

Y su propia conclusión, en sus palabras: *"no hay correcto o
incorrecto"* — lo que importa es la **consistencia de la instrucción**.

**Chijo no contradecía al FIVB: pertenece a la otra escuela**, que resulta
ser la del entrenador de la selección de Estados Unidos.

**Consecuencia para CLARA (corrige lo escrito el 08-10)**: la orientación
al recibir **NO es señal de calidad, es señal de ESTILO**. Si dos
programas de élite la ejecutan distinto a propósito, medirla como
bien/mal sería inventar una vara que ni los mejores comparten. Se mide
**descriptivamente** (¿a qué escuela pertenece este equipo?), igual que
"la altura compra tiempo" quedó como estilo y no como calidad.

**[AOC→ISAAC] la señal que sí es falsable**: Karch enseña **"la
plataforma va primero, los pies después"**. Eso es un claim de ORDEN, no
de gusto: o la plataforma entra a la trayectoria del balón antes de que
los pies se muevan, o no. Con pose + tiempo es medible y falsable, y
además distingue escuelas por sí sola.

### [CHIJO→ISAAC] — la cadena táctica, ahora con nombre oficial

```
recepción !/-  →  colocador sin rápida / solo alto afuera
             →  set al OUTSIDE por default
             →  el bloqueador medio contrario LO LEE
             →  DOBLE BLOQUEO sobre la exterior
```

La escala [SCOUT] ES esta cadena formalizada: la clase se define por las
opciones que pierde el colocador. CLARA mide la geometría del pase
(altura, punto de caída vs zona del colocador, tight/atrás) y deriva la
clase; el predictor consume la clase.

**Estado epistémico del hallazgo Kyoto (corregido 08-10)**: el 75-89% de
acomodos al tercio derecho (2 partidos) es una asimetría **compatible**
con la cadena — no su confirmación. Alternativas vivas: outside
dominante, una sola rematadora fuerte, convención de lado de cámara, n
chico. **Prueba definida**: condicionar destino del acomodo por clase de
recepción MEDIDA y ver si la asociación sobrevive por partido y por
setter. Cualquier resultado es hallazgo.

**Peor-caso asimétrico [CHIJO]**: quedarse corto de ángulo deja el balón
AL FRENTE del colocador (recuperable); pasarse lo manda ATRÁS (grave).
Se entrena hacia el error barato.

### [ISAAC] — señales de esta skill

| señal | estado |
|---|---|
| Geometría del pase → clase [SCOUT] derivada | 🏷️ (necesita rol/zona del colocador + cal) |
| Kyoto: destino de acomodo condicionado por clase de recepción | 🏷️ (depende de la anterior) |
| Orientación corporal al recibir (careo FIVB-vs-Chijo) | 🦴 (pose) |

---

## 2. Saque flotado con salto

*[CHIJO] — pendiente de formato columna.*

Progresión en 3 niveles (footwork solo → golpear sin saltar → agregar el
brinquito), checks autoauditables (codo más alto que los ojos — "voltea y
míralo"; mano de golpe arriba ANTES del toss), y el remate: abdomen +
hombro firmes al contacto, "lock it into the ball", dedos terminando
hacia arriba — bloque rígido sin follow-through de muñeca.

**Toss**: altura personal = brazo estirado + puntitas (se re-mide al
crecer); el platón de espagueti (palma al cielo) para toss al frente;
balón en yemas con hueco en la palma; codo de toss sin bloquear.

*[FIVB] convergente: el flotado "cambia repentinamente de trayectoria
cerca de la red" (L1) — el fenómeno que la receptora sufre en §1 es el
que este saque fabrica.*

### Señal medible [ISAAC] (RE-especificada 08-10)

~~"Se desploma al final"~~ es narración de coach, no signature. Lo
medible: **spin ≈ 0 + residual de curvatura contra un ajuste balístico**
(desviación no-parabólica, incluida la lateral). El residual sale de las
trayectorias de VballNet; el spin directo NO lo medimos hoy (🔬 hasta
tener resolución/modelo).

---

## 3. Timing de la aproximación al remate

*[CHIJO] — pendiente de formato columna.*

El error dominante juvenil: salir ANTES. El drill del pico: ready (pie en
cancha) → esperar... → **el balón toca su punto más alto → GO** → dos
pasos explosivos. El fix de la red no fue fuerza: fue llegar cuando el
balón baja.

### Señal medible [ISAAC] (CONDICIONADA — corregida 08-10)

**El pico NO es gatillo universal**: en tempo rápido (sets 1-1.5) la
atacante sale legítimamente ANTES del pico. La métrica *delta
salida-vs-pico* solo es diagnóstica **condicionada por tipo/altura de
set**:
- set alto (3+ / fuera de sistema): salida esperada EN o tras el pico.
- tempo rápido: la métrica ahí es otra (sincronía con el contacto del
  colocador).
Sin clasificar el tempo primero, la métrica marca como error a toda
ofensiva rápida bien ejecutada. **No cablear sin ese condicionante.**

---

## 4. Wrist snap

*[CHIJO] — pendiente de formato columna.*

Contacto en TU pico de alcance; la demo del piso: sin saltar, el snap por
encima del balón lo pasa — **la muñeca genera el ángulo descendente; la
altura solo lo mejora**. Encadena con §3. Cue de altura extra: **bíceps a
la oreja**.

*[FIVB] convergente (L2, remate): contacto con brazo extendido y "línea
casi recta balón-hombro-cadera-pierna" (palanca larga) — el marco del
cual el snap es la última articulación.*

---

## 5. Dig (recepción del ataque)

*[CHIJO] — pendiente de formato columna. Canónico [FIVB]: habilidad #5,
DISTINTA de recepción del servicio.*

Claves (en palabras de la alumna): **"brazos arriba, brazos fuera en el
camino, y salir al ENCUENTRO — no esperarlo"**. Balón fuera del cuerpo:
girar los HOMBROS alrededor, plataforma pre-armada mientras te mueves.
El ángulo de plataforma decide el destino — es un espejo.

*[FIVB] L2 (defensa plancha): jugar primero el balón, aterrizar después;
ambas manos siempre que se pueda, una sola como último recurso; el
contacto busca que el balón quede «vivo» para el levantador.*

---

## 6. Repertorio de remate y engaño

*[CHIJO] — pendiente de formato columna.*

| tiro | gesto | uso |
|---|---|---|
| cross | swing natural | el "show" que espera el bloqueo |
| thumb-up | pulgar arriba, SIN girar el cuerpo | línea — "muestra cross, sostenla, psych" |
| fingers-down | dedos abajo, snap seco | recto/abajo (zona 1) |

**La regla del engaño vive en la MUÑECA, no en el torso.** Girar el
cuerpo antes del contacto = te leen y te frontean. Corrección raíz de
todo swing largo: **los pies no llegaron al balón**.

*[FIVB] L2 (bloqueo): el bloqueo bueno LEE — "lectura y respuesta" vs
"anticipado"; la clave es la penetración sobre la red, no la altura. El
engaño de muñeca ataca exactamente al bloqueo lector.*

---

## 7. Pepper y el principio de la altura

*[CHIJO] — pendiente de formato columna.*

Progresión de 6 niveles por RESTA de andamios (la cachada como checkpoint
que se retira). Control > potencia. Cue de calidad de set en continuo:
**alto aunque sea vertical = tiempo para abrirse**.

### El principio sintético — CONDICIONADO A NIVEL (corregido 08-10)

**"La altura compra tiempo, el tiempo compra técnica"** es doctrina de
formación / 12-y-menores [CHIJO], coherente con el banding [FIVB] (cap.
V: minivoley = técnica en construcción). **En nivel alto la tendencia se
INVIERTE**: ofensiva plana y rápida para ganarle al bloqueo (L2: las
combinaciones rápidas del Complejo I existen precisamente para eso).
LUCIA NO usa "juega alto = bueno" como criterio transversal — es métrica
descriptiva de estilo + criterio de calidad SOLO en contexto formativo o
fuera-de-sistema.

---

## 8. Fuera de sistema (out-of-system)

*[CHIJO] — pendiente de formato columna. Canónico [FIVB]: es el Complejo
I degradado — "recepción no perfecta → transferencia a una alternativa
limitada" (L2).*

### El paso cero

Set de zaguera (bump set) = distancia mayor, balón más lento. **Al
contacto del bump set, la atacante va en el paso CERO** — rampa lenta,
"boom" al final, gatillo en el pico (aquí el condicionante de §3 se
cumple por definición: el bump set siempre es alto/lento).

### El principio de obviedad

Bump set lento y visible → el bloqueo llega armado. Consecuencias:
**tirar PROFUNDO a esquinas**, nunca setear al medio desde el fondo; en
defensa los medios aprenden *cheat-shuffle* (shuffle al lado probable,
confirmar, crossover — nunca despegar antes).

**Hipótesis medible [ISAAC]**: tras bump set, la tasa de doble bloqueo
debería dispararse y el destino del ataque concentrarse. Verificable
condicionando por set-de-emergencia. Aún no verificado.

### Seteo consciente de mano hábil

Con diestras: punta derecha = mano de golpe AFUERA → set "hasta afuera";
punta izquierda = mano ADENTRO. Patrón escoutable, requiere rol+lado.

### El arsenal del sobre-pase

1. **Wipe**: barrerlo suave a un costado, bajo y pegado; contra bloqueo:
   lejos de las manos, que no flote.
2. **Drop-step**: sobre-pase tras la cabeza → drop step + hop atrás,
   hombro al frente, codo escondido, topspin PROFUNDO.
3. **Aproximación completa** para el sobre-pase alto.

---

## 9. ⭐ Tabla maestra de señales medibles (con ESTADO)

Leyenda: ✅ ya medible con el stack actual (VballNet + tracks + cal) ·
🏷️ necesita clasificador/rol extra · 🦴 necesita POSE (no confirmada en
stack) · 🔬 especulativa hoy.

| señal | qué necesita | estado |
|---|---|---|
| Altura promedio de sets/pases por rally (estilo alto/plano) | trayectorias VballNet | ✅ |
| % remates con trayectoria descendente post-contacto (snap vs empujón) | trayectoria post-toque | ✅ |
| Residual no-balístico del saque (flotado) | ajuste parabólico vs trayectoria | ✅ (residual) / 🔬 (spin directo) |
| **Clase de recepción `#/+/!/-///=` CALCULADA (no estimada)**: zona de caída, distancia a la red, dentro/fuera de los 3 m, si cruza | cal buena + posición del colocador | 🏷️ (baja a ✅ en cuanto haya cal, ya no necesita juicio táctico) |
| Promedio de pase 0-3 como agregado legible para coach | la anterior | 🏷️ |
| Kyoto: destino de acomodo condicionado por clase de recepción | la anterior | 🏷️ |
| Tasa de doble bloqueo tras bump set (obviedad §8) | clasificador set-normal vs emergencia | 🏷️ |
| Delta salida-vs-pico (solo sets altos/emergencia) | tracks de atacante + pico del set + **clasificador de tempo** | 🏷️ |
| Mano hábil del rival + sets-afuera por punta | rol + lado + lateralidad observada | 🏷️ |
| Contacto adelante-del-torso en digs ("salió al encuentro") | pose (plano del torso) | 🦴 |
| Apertura temprana de hombros/cadera (leibilidad de la atacante) | pose | 🦴 |
| Orientación al recibir → **ESCUELA** (línea media / angulada / inclinada), descriptiva | pose | 🦴 |
| **"Plataforma primero, pies después"** — orden temporal, distingue escuela [AOC] | pose + tiempo | 🦴 |

**Regla de admisión**: nada 🦴/🔬 se promete en reportes de LUCIA ni se
cablea sin subir de estado. Las 🏷️ definen la lista de clasificadores a
construir ANTES que las métricas que los necesitan — el de tempo-de-set
desbloquea dos; el de rol-del-colocador desbloquea la escala [SCOUT]
entera.

---

## 10. ⭐ Léxico del narrador (fenómeno observable → frase de coach)

*Tabla consumible por un prompt. Solo fenómenos OBSERVABLES en video.
Términos anclados al canon ES [FIVB] (levantada/colocación, recepción,
remate, defensa baja).*

| fenómeno observable | frase de coach |
|---|---|
| pase que aterriza pegado a la red | "recepción tight — regalo para el bloqueo" |
| pase que cruza detrás de la posición de la colocadora | "recepción por detrás de la colocadora — la jugada muere" |
| pase bajo/tenso a la colocadora | "recepción plana; la colocadora no alcanza a meterse abajo" |
| pase alto y centrado | "recepción de manual: alta, al lugar, con opciones" *(clase `#`)* |
| levantada que se aleja de la red | "levantada empujada afuera — decisión segura" |
| levantada desde el fondo (emergencia) | "levantada de emergencia desde zaguera; el bloqueo llega armado" |
| remate con trayectoria descendente | "remate con muñeca — quebrado hacia abajo" |
| remate plano/largo | "empujón sin muñeca — se va largo" |
| ataque tras bump set a la esquina profunda | "fuera de sistema bien resuelto: profundo a la esquina" |
| tip/wipe lateral sobre bloqueo | "la barrió del bloqueo con un toque" |
| saque sin rotación con quiebre | "flotado sin rotación — se cae delante de la receptora" |
| receptora que llega tarde/estirada | "la flotada la movió — recepción forzada" |
| defensora que contacta al frente del cuerpo | "salió al encuentro del remate" |
| doble bloqueo formado a tiempo | "el bloqueo leyó la jugada y llegó doble" |
| equipo que sostiene pases/sets altos | "juega alto: se compra tiempo" *(formativo; en nivel alto describir, no elogiar)* |
| ofensiva plana y rápida | "ofensiva a un tiempo: le corre al bloqueo" |
| rally largo con cambios de iniciativa | "transición pura — Complejo II: ganar y perder la iniciativa" |

*(Descartado de la taxonomía: "pase que enoja setters" — humor, no clase.
Vive en PRACTICA_CHISPAS.)*

---

## Fuentes y backlog

- **Columna [FIVB] integrada 2026-08-10**: Terminology (glosario
  trilingüe, 32 pp) + Nivel I ES (172 pp; taxonomía de 7, recepción,
  minivoley) + Nivel II ES (136 pp; Complejo I/II p.64, modelo de fases,
  e-Posters por gesto). No hay Nivel III público (material de curso).
- **La escala `#/+/!/-///=` NO viene de los manuales** — convención Data
  Volley [SCOUT], definida aquí por opciones al colocador.
- **[FMVB] pendiente**: términos ES-MX + banding por edad — cuando Isaac
  pase el material.
- **[CHIJO] v1 completa** (11 destilados; pedagogía en
  `PRACTICA_CHISPAS.md`). Shorts menores del canal: pausados — con la
  columna FIVB puesta, lo que triangula ahora es FMVB y Kessel/USAV, no
  más videos del mismo canal.
- Conversión al formato columna: §1 hecha; §§2-8 una skill a la vez
  (siguiente candidata: §8 fuera-de-sistema, que ya tiene nombre oficial
  "Complejo I degradado").
