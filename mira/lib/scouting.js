// Lógica de scouting ASISTIDO — la gramática de decisión que usa un scout de
// Data Volley, para que MIRA sienta como la herramienta de la industria.
//
// QUÉ SE CANIBALIZÓ Y DE DÓNDE: las tablas de abajo son de ovscout2
// (openvolley, Ben Raymond — licencia MIT, R/defaults.R, consultado el
// 2026-10-19): `ov_default_compound_table()` y `ov_default_winning_symbols()`.
// Se reimplementan aquí (no se adopta R): MIRA es JavaScript y la idea es la
// tabla, no el paquete. Lo que se DESCARTÓ: el modo "type" puro de ovscout2
// (códigos completos tecleados de memoria, curva de aprendizaje empinada) y el
// prellenado de evaluación "+" por defecto de `ov_default_scouting_table()` —
// aquí lo no confirmado sale `~` en el .dvw, porque CLARA no puede ver la
// calidad de un toque y un "+" por defecto sería afirmar algo que nadie vio.
//
// POR QUÉ ESTO Y NO VISIÓN: Data Volley no detecta toques; los teclea un scout
// humano en vivo y el software autollena lo deducible. CLARA aporta lo que sí
// sabe ver (el segundo, el equipo, la coordenada, el dorsal); el humano aporta
// fundamento y calidad. Esto es la mitad humana.

export const FUNDAMENTOS = ["S", "R", "E", "A", "B", "D", "F"];
export const EVALUACIONES = ["#", "+", "!", "-", "/", "="];

export const NOMBRE_FUNDAMENTO = {
  S: "Saque", R: "Recepción", E: "Acomodo", A: "Ataque",
  B: "Bloqueo", D: "Defensa", F: "Freeball",
};

// ── Códigos compuestos (ovscout2 `ov_default_compound_table`) ─────────────
// Un saque y su recepción son DOS caras del mismo contacto: si el saque fue
// ace (#), la recepción fue error (=). El scout teclea una y el software
// deduce la otra. Igual ataque→bloqueo. Las filas con `porDefecto: false`
// (ataque→defensa, freeball→freeball) existen en la tabla original pero no se
// aplican solas: dependen de lo que pasó después y ovscout2 tampoco las aplica
// por defecto.
//
// Ambigüedad CONSERVADA de la tabla original: un saque "-" admite recepción
// "#" o "+". Se propone la PRIMERA fila ("#"), igual que ovscout2, y el
// humano la corrige si fue "+".
export const TABLA_COMPUESTOS = [
  { de: "S", a: "R", codigo: "/", compuesto: "/", porDefecto: true },
  { de: "S", a: "R", codigo: "-", compuesto: "#", porDefecto: true },
  { de: "S", a: "R", codigo: "-", compuesto: "+", porDefecto: true },
  { de: "S", a: "R", codigo: "!", compuesto: "!", porDefecto: true },
  { de: "S", a: "R", codigo: "+", compuesto: "-", porDefecto: true },
  { de: "S", a: "R", codigo: "#", compuesto: "=", porDefecto: true },
  { de: "A", a: "B", codigo: "/", compuesto: "#", porDefecto: true },
  { de: "A", a: "B", codigo: "-", compuesto: "+", porDefecto: true },
  { de: "A", a: "B", codigo: "!", compuesto: "!", porDefecto: true },
  { de: "A", a: "B", codigo: "+", compuesto: "-", porDefecto: true },
  { de: "A", a: "B", codigo: "#", compuesto: "=", porDefecto: true },
  { de: "A", a: "D", codigo: "-", compuesto: "#", porDefecto: false },
  { de: "A", a: "D", codigo: "-", compuesto: "+", porDefecto: false },
  { de: "A", a: "D", codigo: "-", compuesto: "!", porDefecto: false },
  { de: "A", a: "D", codigo: "+", compuesto: "-", porDefecto: false },
  { de: "A", a: "D", codigo: "+", compuesto: "/", porDefecto: false },
  { de: "A", a: "D", codigo: "#", compuesto: "=", porDefecto: false },
  { de: "F", a: "F", codigo: "+", compuesto: "-", porDefecto: true },
  { de: "F", a: "F", codigo: "!", compuesto: "!", porDefecto: true },
  { de: "F", a: "F", codigo: "-", compuesto: "#", porDefecto: true },
  { de: "F", a: "F", codigo: "-", compuesto: "+", porDefecto: true },
];

/**
 * Evaluación que el toque ANTERIOR implica para éste, o null si no hay regla
 * por defecto. Sólo aplica entre equipos distintos (un saque y su recepción
 * son de equipos contrarios por definición); si el humano marcó el mismo
 * equipo en los dos toques, no hay compuesto que deducir.
 */
export function evaluacionCompuesta(previo, actual) {
  if (!previo || !actual) return null;
  if (!previo.fundamento || !previo.evaluacion || !actual.fundamento) return null;
  if (previo.equipo && actual.equipo && previo.equipo === actual.equipo) return null;
  const fila = TABLA_COMPUESTOS.find(
    (f) => f.porDefecto && f.de === previo.fundamento &&
      f.a === actual.fundamento && f.codigo === previo.evaluacion
  );
  return fila ? fila.compuesto : null;
}

// ── Símbolos ganadores (la cadena [3WINNINGSYMBOLS] estándar de Data Volley) ──
// Qué combinación fundamento+evaluación TERMINA el rally y a favor de quién:
// W = gana el punto el equipo que hizo el toque, L = lo pierde. Con
// evaluaciones confirmadas por un humano, el ganador de cada rally se vuelve
// DERIVABLE — LUCIA escribe las líneas de punto con esta regla.
//
// Se sigue la cadena ESTÁNDAR del formato (la que escribe todo .dvw, parseada
// como lo hace el paquete oficial `datavolley` de R), NO la tabla por defecto
// de ovscout2: difieren en dos códigos. `D=` no cierra (el punto se atribuye al
// ataque `A#`, para no contarlo dos veces) y `E/` sí cierra. La cadena validó
// 125/125 puntos del partido de referencia; MIRA y LUCIA tienen que decir lo
// mismo o el aviso "cierra el rally" mentiría (lucia/dvw.py simbolos_ganadores).
export const SIMBOLOS_GANADORES = [
  { fundamento: "S", resultado: "L", codigo: "=" },
  { fundamento: "S", resultado: "W", codigo: "#" },
  { fundamento: "R", resultado: "L", codigo: "=" },
  { fundamento: "A", resultado: "L", codigo: "=" },
  { fundamento: "A", resultado: "L", codigo: "/" },
  { fundamento: "A", resultado: "W", codigo: "#" },
  { fundamento: "B", resultado: "L", codigo: "=" },
  { fundamento: "B", resultado: "L", codigo: "/" },
  { fundamento: "B", resultado: "W", codigo: "#" },
  { fundamento: "E", resultado: "L", codigo: "=" },
  { fundamento: "E", resultado: "L", codigo: "/" },
  { fundamento: "F", resultado: "L", codigo: "=" },
];

/** "W", "L" o null: si este toque cierra el rally y para quién. */
export function resultadoDelToque(fundamento, evaluacion) {
  const fila = SIMBOLOS_GANADORES.find(
    (s) => s.fundamento === fundamento && s.codigo === evaluacion
  );
  return fila ? fila.resultado : null;
}

// ── Secuencia por defecto ─────────────────────────────────────────────────
// El fundamento que se PROPONE para el siguiente toque. Es una sugerencia para
// ahorrar teclas, no una regla: el voleibol tiene variantes (un ataque puede
// ir a bloqueo o a defensa, un acomodo puede ser segundo toque de ataque) y el
// humano la cambia con una tecla. Tras un ataque se propone DEFENSA y no
// bloqueo porque en categorías juveniles el bloqueo que toca es la excepción.
const SIGUIENTE = { S: "R", R: "E", E: "A", A: "D", B: "D", D: "E", F: "E" };

// Separación entre rallies. Dentro de un rally los toques van a 1-2 s; entre
// rallies pasan 10-20 s (silbato + hasta 8 s para sacar). 3 s parte limpio los
// dos regímenes. Importa por los CIERRES con compuesto: un ace (S#) termina el
// rally, pero si la receptora alcanzó a tocar el balón esa recepción fallida
// (R=) EXISTE y es del mismo rally — Data Volley codifica las dos. Sin el
// tiempo no hay forma de saber si el toque que sigue es esa R= o el siguiente
// saque. (Caso destapado por el test del revisor, 2026-10-19.)
export const VENTANA_RALLY_S = 3.0;

/**
 * Fundamento sugerido para el toque actual. `gapS` = segundos desde el toque
 * previo confirmado (null si no se sabe).
 */
export function fundamentoSugerido(previo, gapS = null) {
  if (!previo || !previo.fundamento) return "S";
  if (resultadoDelToque(previo.fundamento, previo.evaluacion)) {
    // El rally se cerró. Si lo que sigue llega casi pegado, es la otra cara
    // del cierre (R= tras S#, B/D tras A#); si no, es el siguiente saque.
    const pegado = gapS != null && gapS <= VENTANA_RALLY_S;
    return pegado ? (SIGUIENTE[previo.fundamento] || "S") : "S";
  }
  if (gapS != null && gapS > VENTANA_RALLY_S) return "S";   // hueco largo: rally nuevo
  return SIGUIENTE[previo.fundamento] || null;
}

// ── Teclado ───────────────────────────────────────────────────────────────
// Letras de fundamento y símbolos de evaluación LITERALES, como en Data
// Volley: quien ya scoutea con ese software no tiene que reaprender nada. Los
// demás atajos siguen a ovscout2 en modo click.
export const TECLAS = {
  confirmar: ["Enter"],
  rechazar: ["x", "X"],          // CLARA vio un toque que no existió
  siguiente: ["ArrowRight"],
  anterior: ["ArrowLeft"],
  reproducir: [" "],
  repetir: ["r"],                 // vuelve a ver el clip del toque
};

// Equipo y dorsal se teclean IGUAL que en un código de Data Volley: `*` local,
// `a` visita (minúscula — la `A` mayúscula es ataque, como en el formato) y dos
// dígitos de dorsal. Así lo que se escribe es literalmente el código: a07R-.
export const EQUIPOS = ["*", "a"];

/** Traduce una tecla a una acción del revisor, o null. */
export function accionDeTecla(tecla) {
  if (EQUIPOS.includes(tecla)) return { tipo: "equipo", valor: tecla };
  if (/^[0-9]$/.test(tecla)) return { tipo: "digito", valor: tecla };
  if (FUNDAMENTOS.includes(tecla)) return { tipo: "fundamento", valor: tecla };
  if (EVALUACIONES.includes(tecla)) return { tipo: "evaluacion", valor: tecla };
  for (const [accion, teclas] of Object.entries(TECLAS)) {
    if (teclas.includes(tecla)) return { tipo: accion };
  }
  return null;
}

/**
 * Propuesta inicial para un toque que todavía no revisó nadie: el fundamento
 * que sugiere la secuencia y la evaluación que deduce el compuesto. NUNCA
 * inventa una evaluación sin compuesto: queda vacía hasta que el humano la
 * ponga, y si no la pone, el .dvw dice `~`.
 */
export function propuesta(previo, actual, gapS = null) {
  const fundamento = fundamentoSugerido(previo, gapS);
  const evaluacion = evaluacionCompuesta(previo, { ...actual, fundamento });
  return { fundamento, evaluacion };
}

// ── Zonas ─────────────────────────────────────────────────────────────────
// Las 9 zonas de Data Volley vistas COMO LAS VE LA JUGADORA: la red arriba, su
// derecha a la derecha. Frente 4-3-2, medio 7-8-9, atrás 5-6-1. La zona que se
// toca aquí es DONDE ESTABA ELLA al contacto, desde su propio lado — no
// necesita la cal: quien mira el video ve de qué lado está (LUCIA la acomoda en
// el campo de inicio o de fin según el fundamento, como lo hace DV).
export const REJILLA_ZONAS = [[4, 3, 2], [7, 8, 9], [5, 6, 1]];

/**
 * En PC los dígitos se reparten como en un código DV: ANTES del fundamento son
 * el dorsal, DESPUÉS son la zona (a07A4: visita, dorsal 7, ataque desde la 4).
 * `yaHayFundamento` dice si en este borrador ya se pasó de la parte del dorsal
 * (se tecleó fundamento O calificación — con el fundamento prellenado, "+4" es
 * calidad + y zona 4, no dorsal 4).
 */
export function destinoDelDigito(yaHayFundamento, digito) {
  if (yaHayFundamento && /^[1-9]$/.test(digito)) return "zona";
  return "dorsal";
}

/** Dorsal tecleado: dos dígitos como en Data Volley ("7" → 7, "07" → 7). */
export function dorsalTecleado(buffer, digito) {
  const nuevo = (buffer + digito).slice(-2);
  return { buffer: nuevo, dorsal: Number(nuevo) };
}

/**
 * Vista previa del código Data Volley de un toque revisado: los primeros 6
 * caracteres del código CANÓNICO, idénticos a los que LUCIA escribe en el
 * .dvw — equipo, dorsal a 2 dígitos ("00" = desconocido), fundamento, TIPO y
 * evaluación. El tipo (tempo: H, M, Q…) no se captura y va `~`. Ojo: la
 * primera versión se saltaba el tipo ("a07R-") y no coincidía con el archivo
 * ("a07R~-"); lo que se ve tiene que ser lo que queda.
 */
export function codigoDV({ equipo, dorsal, fundamento, evaluacion }) {
  const d = Number.isInteger(dorsal) && dorsal >= 0 && dorsal <= 99
    ? String(dorsal).padStart(2, "0") : "00";
  return `${equipo || "?"}${d}${fundamento || "~"}~${evaluacion || "~"}`;
}
