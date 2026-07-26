# Glosario del voleibol mexicano de circuito — destilado de "El Profe"

Fuente: transcripciones públicas de 15 videos del canal de Leo Vizcarra
"El Profe" (coach y árbitro del circuito mexicano, figura querida del
nacional de León). Uso: apuntes de estudio para que el NARRADOR, MINERVA
y los PROMPTS del juez hablen el idioma de los coaches reales. Nada de
este material entra a datasets de entrenamiento (solo conocimiento
destilado, como tomar notas de clase).

## 1. Acciones de juego ↔ nuestro contrato del juez

| Término del circuito | Nuestro enum | Notas de El Profe |
|---|---|---|
| saque (con potencia / flotado / híbrido / con salto y rotación) | `serve` | Flotado = sin rotación, trayectoria impredecible; híbrido genera "constante incertidumbre" |
| recepción / pase | `reception` | "Fundamento muy complicado y en constante aprendizaje" |
| voleo / acomodo / colocada / pase de dedos | `set` | Voleo hacia atrás = variante difícil |
| remate / golpe de ataque | `attack` | OJO REGLA: golpe de ataque puede ser con remate, voleo, antebrazo, **PIE o CABEZA** — el pie es LEGAL (valida el veredicto humano de f13488) |
| bloqueo (individual / colectivo) | `block` | Zaguero puede saltar al bloqueo; el líbero JAMÁS |
| defensa | `dig` | "Estar en posición de defensa evita la reacción de meter el pie" |
| primer tiempo / corta | `set`+`attack` rápido | Ataque veloz del central pegado al colocador |

## 2. Posiciones y roles

- **Colocador/acomodador**: segundo toque, distribuye el ataque.
- **Punta / receptor-atacante**: ataca por las esquinas (banda).
- **Opuesto**: opuesto al colocador en rotación, ataca por derecha.
- **Central**: primeros tiempos y bloqueo central.
- **Zaguero**: fila de atrás; puede atacar tras la línea de 3m.
- **Líbero**: SOLO recepción/defensa. Reglas duras: no saca, no bloquea
  ni intenta bloquear; si acomoda DE DEDOS dentro de la zona de 3m, ese
  balón no puede atacarse por encima del borde de la red; uniforme de
  color contrastante (→ nuestro escáner de color); ya puede ser capitán.

## 3. Criterios de árbitro (afinan nuestra vara v3)

- **Retención y doble golpe**: "cómo SUENA el golpe, cómo GIRA el balón y
  la ALTURA del contacto NO deben ser criterio" — la falta es del
  contacto, no de la estética. (Implicación para el juez: no inferir
  falta por apariencia.)
- **Zona gris**: existe interpretación; el criterio se ADAPTA a la
  categoría (recreativo laxo, Conadeip/Conde estricto) sin perder el
  reglamento. (Nuestra vara: la categoría del partido importa.)
- **8 segundos de saque**: se cuenta desde el silbato ("contar por miles:
  1001, 1002..."); El Profe recomienda dar margen.
- **Sustituciones**: no se piden verbalmente — pararse en la zona de
  sustitución (entre línea central y de 3m, junto a la mesa) basta;
  solicitud fuera de zona = improcedente.
- **Pantalla**: manos altas esperando el saque = falta.
- **Marcador**: lo puede pedir cualquier jugadora, no solo la capitana.

## 4. Dialecto del circuito (para el narrador)

"ponerse pilas" · "andamos en friega" · "echarle ganas" · "hacer Pancho"
(armar drama) · "de pueblito" (informal/austero) · "¿qué pedo?" ·
"balón ponchado" (desinflado) · "pitar/pitando" (arbitrar) · "cobrar una
falta" · "regalar la línea" (ceder ángulo al recibir) · "manos sueltas" ·
"saborcito al festival" · "1000 varos".

## 5. El Poliforum según El Profe (nuestro venue, su ojo)

- Sede principal: **38-40 canchas** sobre cemento pulido, delimitadas con
  cinta; menos de 3m entre canchas (¡por eso las anclas multi-cancha
  confunden al retrieval!).
- Riesgos que él señala: coladeras tapadas con madera, desniveles,
  iluminación irregular de noche, sol en las canchas de la orilla, porras
  y paso de gente ajena (→ nuestro ruido de fondo en audio y ORB).
- Sedes secundarias: canchas plegables y un arcotecho para categorías mini.

## 6. Consejos técnicos que informan features futuras

- Recepción: "salir de la línea media en saques flotados", "regalar la
  línea según el origen del saque" — patrones de POSICIONAMIENTO que el
  predictor de acomodos podría aprender a leer.
- Bloqueo: desplazamientos cortos vs 2-3 pasos cruzados; cuerpo paralelo
  a la red (→ señales de pose para biomecánica).
- El voleo se evalúa por contacto de yemas y extensión — no por sonido
  (→ nuestro audio detecta GOLPES, no faltas; coherente).
