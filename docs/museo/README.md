# El Museo de CLARA

Piezas históricas que se conservan TAL CUAL — no se corrigen, no se
modernizan, no se borran. Son el "antes" que explica por qué existe el
"después". Regla del museo: cada pieza lleva su placa (la lectura forense
con las herramientas del momento en que se archivó), pero el artefacto
queda intacto.

---

## Sala 1 — Los primeros análisis (abril 2026, qwen 3.5 omni)

Antes del detector, de la cal, de touch_machine, de la verdad humana y de
los careos, el scouting era esto: un VLM viendo el video y narrando. Dos
piezas de la misma época, archivadas 2026-07-26 a petición de Isaac
("que se queden como recuerdo").

### Pieza 1.1 — `2026-04-24_qwen35omni_reporte_prosa.md`
Reporte "segundo a segundo" de un partido formativo (Chihuahua vs Belén).

**Placa (lectura forense de julio 2026):**
- **La pistola humeante — el metrónomo**: saques a las :06/:16/:26/:36/
  :46/:56 y puntos que terminan a las :05/:15/:25 durante 3 minutos
  exactos. El voleibol real no hace tic-tac (rallies de 3-30s, muertos de
  10-25s). Es un template en bucle (saque→recibe→coloca→ataca→punto)
  rellenado con dorsales plausibles, no un partido observado. Coincide
  con lo medido después: el LLM copia 98% / calcula 31%; el adivino VLM
  5/15 = azar; narradores sin grounding inventan estructura.
- **Se contradice solo**: anuncia "PAUSA DE 3 MINUTOS (03:00)" en un
  video que él mismo dice que dura 3:39.
- **La capa horóscopo**: "depende de zona 4", "transición lenta",
  "bloqueo llega tarde", "la colocadora es líder" — cierto para el 90%
  de los equipos formativos. Infalsable = valor scouting cero.
- **Lo que probablemente SÍ vio**: la #23 alta, saliente, de buen saque.
  Detectar a la jugadora físicamente dominante es de las pocas cosas que
  un VLM hace de verdad (señal saliente).

### Pieza 1.2 — `2026-04_qwen35omni_reporte.json`
Reporte estructurado de otro partido (Azul vs Negro).

**Placa:** la sorpresa del museo. Rotaciones 2-6: `no_identificado`,
`confidence_score: 0.0` — **abstención honesta en abril**, meses antes de
que la formalizáramos con el campo `visibility` del prompt v3. El
contrato (enums, confianza declarada, timestamps como referencias, 4
claims verificables en vez de 200 inventados) es el ADN de la CLARA
actual. El instinto del diseño estaba correcto desde el día uno; lo que
faltaba era la capa de medición debajo (detector, cal, touch_machine,
verdad humana) para volver los claims falsables en vez de creíbles.

### El arco de la sala
La familia qwen pasó de narrador-confabulador (abril) a **líbero titular
del panel de jueces** (julio: qwen3.8, CHATARRA 11/11, segundo lector
oficial) — pero solo después de pasar por la báscula del examen
(docs/EXAMEN_JUECES_V4.md). El de abril nunca fue pesado; el de julio sí.
Esa es toda la diferencia entre creer un reporte y poder usarlo.
