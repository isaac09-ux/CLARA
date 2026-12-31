// ============================================================
//  MIRA · homography.js
//  Resuelve la matriz de homografía 3x3 a partir de 4 pares de
//  puntos, en JavaScript puro. Equivalente a cv2.findHomography
//  para el caso exacto de 4 correspondencias (DLT).
//  El motor de CLARA (Python) consume el cal.json que sale de aquí.
// ============================================================

// Resuelve un sistema lineal A·x = b por eliminación gaussiana
// con pivoteo parcial. A es n×n (array de arrays), b es n.
function solveLinear(A, b) {
  const n = b.length;
  // Matriz aumentada
  const M = A.map((row, i) => [...row, b[i]]);

  for (let col = 0; col < n; col++) {
    // Pivoteo parcial: fila con mayor valor absoluto en esta columna
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(M[r][col]) > Math.abs(M[pivot][col])) pivot = r;
    }
    if (Math.abs(M[pivot][col]) < 1e-12) {
      throw new Error("Sistema singular — los 4 puntos no forman un cuadrilátero válido.");
    }
    [M[col], M[pivot]] = [M[pivot], M[col]];

    // Eliminación
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const factor = M[r][col] / M[col][col];
      for (let c = col; c <= n; c++) {
        M[r][c] -= factor * M[col][c];
      }
    }
  }
  // Solución
  return M.map((row, i) => row[n] / row[i]);
}

/**
 * Calcula la homografía que mapea src → dst.
 * @param {Array<[number,number]>} src - 4 puntos origen (píxeles)
 * @param {Array<[number,number]>} dst - 4 puntos destino (coords cancha)
 * @returns {number[][]} matriz 3x3
 */
export function computeHomography(src, dst) {
  if (src.length !== 4 || dst.length !== 4) {
    throw new Error("Se requieren exactamente 4 puntos en src y dst.");
  }
  // Cada correspondencia (x,y)→(u,v) aporta 2 ecuaciones.
  // Incógnitas: h0..h7  (h8 fijado a 1).
  //   h0·x + h1·y + h2 - h6·x·u - h7·y·u = u
  //   h3·x + h4·y + h5 - h6·x·v - h7·y·v = v
  const A = [];
  const b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i];
    const [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -x * u, -y * u]);
    b.push(u);
    A.push([0, 0, 0, x, y, 1, -x * v, -y * v]);
    b.push(v);
  }
  const h = solveLinear(A, b);
  return [
    [h[0], h[1], h[2]],
    [h[3], h[4], h[5]],
    [h[6], h[7], 1],
  ];
}

/**
 * Proyecta un punto (x,y) a través de una homografía H.
 * Devuelve [NaN, NaN] si el denominador proyectivo es singular (~0).
 * @returns {[number,number]}
 */
export function projectPoint(H, x, y) {
  const w = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!Number.isFinite(w) || Math.abs(w) < 1e-12) {
    return [NaN, NaN];
  }
  const u = (H[0][0] * x + H[0][1] * y + H[0][2]) / w;
  const v = (H[1][0] * x + H[1][1] * y + H[1][2]) / w;
  return [u, v];
}

/**
 * Proyecta (x,y) con H verificando además el signo de w respecto a un punto de
 * referencia (para evitar envolver segmentos que cruzan detrás de cámara).
 * Devuelve null si el punto es singular o cae al otro lado del plano focal.
 */
export function projectPointFront(H, x, y, wSign) {
  const w = H[2][0] * x + H[2][1] * y + H[2][2];
  if (!Number.isFinite(w) || Math.abs(w) < 1e-9) return null;
  if (wSign != null && w * wSign <= 0) return null;
  const u = (H[0][0] * x + H[0][1] * y + H[0][2]) / w;
  const v = (H[1][0] * x + H[1][1] * y + H[1][2]) / w;
  if (!Number.isFinite(u) || !Number.isFinite(v)) return null;
  return [u, v];
}

/**
 * Invierte una matriz 3x3 (para proyectar de cancha → píxel).
 */
export function invert3x3(M) {
  const [a, b, c] = M[0];
  const [d, e, f] = M[1];
  const [g, h, i] = M[2];
  const det =
    a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (Math.abs(det) < 1e-12) {
    throw new Error("Matriz no invertible.");
  }
  const inv = [
    [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
    [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
    [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
  ];
  return inv;
}

// Producto de dos matrices 3x3.
function mat3mul(A, B) {
  const C = [
    [0, 0, 0],
    [0, 0, 0],
    [0, 0, 0],
  ];
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      let s = 0;
      for (let k = 0; k < 3; k++) s += A[i][k] * B[k][j];
      C[i][j] = s;
    }
  }
  return C;
}

// Normalización de Hartley: centra los puntos en el origen y los escala para
// que la distancia media al centroide sea √2. Devuelve los puntos
// transformados y la matriz T que aplica esa transformación (x' = T·x).
// Imprescindible para que el DLT por mínimos cuadrados sea numéricamente
// estable con N puntos.
function normalizePoints(pts) {
  const n = pts.length;
  let cx = 0;
  let cy = 0;
  for (const [x, y] of pts) {
    cx += x;
    cy += y;
  }
  cx /= n;
  cy /= n;
  let dsum = 0;
  for (const [x, y] of pts) dsum += Math.hypot(x - cx, y - cy);
  const meanDist = dsum / n;
  const scale = meanDist > 1e-12 ? Math.SQRT2 / meanDist : 1;
  const T = [
    [scale, 0, -scale * cx],
    [0, scale, -scale * cy],
    [0, 0, 1],
  ];
  const out = pts.map(([x, y]) => [scale * (x - cx), scale * (y - cy)]);
  return { pts: out, T };
}

/**
 * Homografía por mínimos cuadrados a partir de N≥4 correspondencias.
 * Equivalente a cv2.findHomography (método por defecto, sin RANSAC) para el
 * caso sin outliers: DLT normalizado resuelto con ecuaciones normales.
 * @param {Array<[number,number]>} src
 * @param {Array<[number,number]>} dst
 * @returns {number[][]} matriz 3x3 con H[2][2] = 1
 */
export function findHomography(src, dst) {
  if (src.length !== dst.length) {
    throw new Error("src y dst deben tener el mismo número de puntos.");
  }
  if (src.length < 4) {
    throw new Error("Se requieren al menos 4 puntos.");
  }
  const { pts: s, T: Ts } = normalizePoints(src);
  const { pts: d, T: Td } = normalizePoints(dst);

  // Ecuaciones normales (AᵀA·x = Aᵀb) para las 8 incógnitas h0..h7 (h8=1),
  // acumulando las 2N filas sin materializar A.
  const ATA = Array.from({ length: 8 }, () => new Array(8).fill(0));
  const ATb = new Array(8).fill(0);
  const addRow = (row, bi) => {
    for (let i = 0; i < 8; i++) {
      ATb[i] += row[i] * bi;
      for (let j = 0; j < 8; j++) ATA[i][j] += row[i] * row[j];
    }
  };
  for (let k = 0; k < s.length; k++) {
    const [x, y] = s[k];
    const [u, v] = d[k];
    addRow([x, y, 1, 0, 0, 0, -x * u, -y * u], u);
    addRow([0, 0, 0, x, y, 1, -x * v, -y * v], v);
  }
  const h = solveLinear(ATA, ATb);
  const Hn = [
    [h[0], h[1], h[2]],
    [h[3], h[4], h[5]],
    [h[6], h[7], 1],
  ];
  // Deshacer la normalización: H = Td⁻¹ · Hn · Ts
  let H = mat3mul(mat3mul(invert3x3(Td), Hn), Ts);
  const s22 = H[2][2];
  if (Math.abs(s22) < 1e-12) {
    throw new Error("Homografía degenerada — puntos casi colineales.");
  }
  H = H.map((row) => row.map((val) => val / s22));
  return H;
}

/**
 * Resuelve la homografía eligiendo el método según la cantidad de puntos:
 * exactamente 4 → DLT exacto (como getPerspectiveTransform); 5+ → mínimos
 * cuadrados (findHomography), más robusto ante el ruido de marcado manual.
 */
export function solveHomography(src, dst) {
  if (src.length !== dst.length) {
    throw new Error("src y dst deben tener el mismo número de puntos.");
  }
  if (src.length < 4) {
    throw new Error("Se requieren al menos 4 puntos de referencia.");
  }
  return src.length === 4 ? computeHomography(src, dst) : findHomography(src, dst);
}

// Convención de esquinas de CLARA (orden estricto):
//   0: cercana_izq   1: cercana_der   2: lejana_der   3: lejana_izq
export const CORNER_NAMES = [
  "cercana_izq",
  "cercana_der",
  "lejana_der",
  "lejana_izq",
];

// Winding CANÓNICO [TL,TR,BR,BL] para pixel_corners del cal.json — igual que
// canonical_corners del gate de CLARA y los generadores SAM/keypoints
// (lejana=arriba, cercana=abajo). El gate de reproyección rechaza el inverso.
export const PIXEL_CORNER_ORDER = [
  "lejana_izq",
  "lejana_der",
  "cercana_der",
  "cercana_izq",
];

export const CORNER_LABELS = [
  "Cercana izquierda",
  "Cercana derecha",
  "Lejana derecha",
  "Lejana izquierda",
];

// ── Puntos de referencia ───────────────────────────────────
// Cada punto se describe por su posición normalizada en la cancha física:
//   s ∈ [0,1] de banda izquierda (0) a derecha (1)  → ancho 9 m
//   t ∈ [0,1] de línea cercana (0) a lejana (1)      → fondo (18 m completa / 9 m media)
// `corner` es el índice 0..3 si el punto ES una de las 4 esquinas, o null.
// Estos puntos están SIEMPRE sobre el plano de la cancha, así que su
// coordenada en el espacio-cancha sale por interpolación bilineal de las 4
// esquinas — lo que mantiene la convención exacta del cal.json original,
// incluso con el mapeo "rotado" de cancha completa.
export const REFERENCE_POINTS_FULL = [
  { id: "cercana_izq", label: "Cercana izquierda", short: "1", s: 0, t: 0, corner: 0 },
  { id: "cercana_der", label: "Cercana derecha", short: "2", s: 1, t: 0, corner: 1 },
  { id: "lejana_der", label: "Lejana derecha", short: "3", s: 1, t: 1, corner: 2 },
  { id: "lejana_izq", label: "Lejana izquierda", short: "4", s: 0, t: 1, corner: 3 },
  { id: "ataque_cerca_izq", label: "Ataque (cerca) ∩ banda izq.", short: "Aci", s: 0, t: 1 / 3, corner: null },
  { id: "ataque_cerca_der", label: "Ataque (cerca) ∩ banda der.", short: "Acd", s: 1, t: 1 / 3, corner: null },
  { id: "ataque_lejos_izq", label: "Ataque (lejos) ∩ banda izq.", short: "Ali", s: 0, t: 2 / 3, corner: null },
  { id: "ataque_lejos_der", label: "Ataque (lejos) ∩ banda der.", short: "Ald", s: 1, t: 2 / 3, corner: null },
  { id: "central_izq", label: "Central ∩ banda izq.", short: "Ci", s: 0, t: 1 / 2, corner: null },
  { id: "central_der", label: "Central ∩ banda der.", short: "Cd", s: 1, t: 1 / 2, corner: null },
  { id: "fondo_cercano_medio", label: "Medio fondo cercano", short: "Fc", s: 1 / 2, t: 0, corner: null },
  { id: "fondo_lejano_medio", label: "Medio fondo lejano", short: "Fl", s: 1 / 2, t: 1, corner: null },
];

export const REFERENCE_POINTS_HALF = [
  { id: "cercana_izq", label: "Cercana izquierda (red)", short: "1", s: 0, t: 0, corner: 0 },
  { id: "cercana_der", label: "Cercana derecha (red)", short: "2", s: 1, t: 0, corner: 1 },
  { id: "lejana_der", label: "Lejana derecha (fondo)", short: "3", s: 1, t: 1, corner: 2 },
  { id: "lejana_izq", label: "Lejana izquierda (fondo)", short: "4", s: 0, t: 1, corner: 3 },
  { id: "ataque_izq", label: "Ataque ∩ banda izq.", short: "Ai", s: 0, t: 1 / 3, corner: null },
  { id: "ataque_der", label: "Ataque ∩ banda der.", short: "Ad", s: 1, t: 1 / 3, corner: null },
  { id: "red_medio", label: "Medio de la red", short: "R", s: 1 / 2, t: 0, corner: null },
  { id: "fondo_lejano_medio", label: "Medio del fondo", short: "F", s: 1 / 2, t: 1, corner: null },
];

// ── Media cancha: la RED puede estar en CUALQUIERA de los 4 lados de la
// imagen ───────────────────────────────────────────────────────────────────
// El scouting real se graba casi siempre DESDE LAS GRADAS (vista LATERAL):
// la red queda a la IZQUIERDA o DERECHA del encuadre, no al fondo. Esto NO es
// solo cambiar etiquetas:
//   - la línea de ataque está a 3 m DE LA RED → su posición (s,t) depende del
//     lado de la red (lateral → la línea se ve ~vertical, s constante);
//   - el mapeo (s,t)→cancha se ROTA para que la red quede SIEMPRE en el borde
//     y=0 del espacio-cancha (menos "near", que conserva la convención
//     histórica net_y=ch). Rotación propia (det>0), nunca reflexión — el gate
//     geométrico de CLARA rechaza reflexiones.
export const REFERENCE_POINTS_HALF_FAR = [
  { id: "cercana_izq", label: "Fondo ∩ banda izq. (abajo-izq)", short: "1", s: 0, t: 0, corner: 0 },
  { id: "cercana_der", label: "Fondo ∩ banda der. (abajo-der)", short: "2", s: 1, t: 0, corner: 1 },
  { id: "lejana_der", label: "RED ∩ banda der. (arriba-der)", short: "3", s: 1, t: 1, corner: 2 },
  { id: "lejana_izq", label: "RED ∩ banda izq. (arriba-izq)", short: "4", s: 0, t: 1, corner: 3 },
  { id: "ataque_izq", label: "Ataque ∩ banda izq.", short: "Ai", s: 0, t: 2 / 3, corner: null },
  { id: "ataque_der", label: "Ataque ∩ banda der.", short: "Ad", s: 1, t: 2 / 3, corner: null },
  { id: "red_medio", label: "Medio de la red", short: "R", s: 1 / 2, t: 1, corner: null },
  { id: "fondo_medio", label: "Medio del fondo", short: "F", s: 1 / 2, t: 0, corner: null },
];

// Vista LATERAL con la red a la IZQUIERDA de la imagen. La línea de ataque
// corre "hacia el fondo" de la imagen (s=1/3 constante) e intersecta las dos
// bandas: la cercana a la cámara (abajo) y la lejana (arriba).
export const REFERENCE_POINTS_HALF_LEFT = [
  { id: "cercana_izq", label: "RED ∩ banda cercana (abajo-izq)", short: "1", s: 0, t: 0, corner: 0 },
  { id: "cercana_der", label: "Fondo ∩ banda cercana (abajo-der)", short: "2", s: 1, t: 0, corner: 1 },
  { id: "lejana_der", label: "Fondo ∩ banda lejana (arriba-der)", short: "3", s: 1, t: 1, corner: 2 },
  { id: "lejana_izq", label: "RED ∩ banda lejana (arriba-izq)", short: "4", s: 0, t: 1, corner: 3 },
  { id: "ataque_cerca", label: "Ataque ∩ banda cercana", short: "Ac", s: 1 / 3, t: 0, corner: null },
  { id: "ataque_lejos", label: "Ataque ∩ banda lejana", short: "Al", s: 1 / 3, t: 1, corner: null },
  { id: "red_medio", label: "Medio de la red", short: "R", s: 0, t: 1 / 2, corner: null },
  { id: "fondo_medio", label: "Medio del fondo", short: "F", s: 1, t: 1 / 2, corner: null },
];

// Vista LATERAL con la red a la DERECHA de la imagen (espejo de LEFT).
export const REFERENCE_POINTS_HALF_RIGHT = [
  { id: "cercana_izq", label: "Fondo ∩ banda cercana (abajo-izq)", short: "1", s: 0, t: 0, corner: 0 },
  { id: "cercana_der", label: "RED ∩ banda cercana (abajo-der)", short: "2", s: 1, t: 0, corner: 1 },
  { id: "lejana_der", label: "RED ∩ banda lejana (arriba-der)", short: "3", s: 1, t: 1, corner: 2 },
  { id: "lejana_izq", label: "Fondo ∩ banda lejana (arriba-izq)", short: "4", s: 0, t: 1, corner: 3 },
  { id: "ataque_cerca", label: "Ataque ∩ banda cercana", short: "Ac", s: 2 / 3, t: 0, corner: null },
  { id: "ataque_lejos", label: "Ataque ∩ banda lejana", short: "Al", s: 2 / 3, t: 1, corner: null },
  { id: "red_medio", label: "Medio de la red", short: "R", s: 1, t: 1 / 2, corner: null },
  { id: "fondo_medio", label: "Medio del fondo", short: "F", s: 0, t: 1 / 2, corner: null },
];

// ── Cancha COMPLETA vista LATERAL (desde las gradas/bandas) ────────────────
// El caso REAL de scouting: la cámara está del lado de las LÍNEAS LARGAS.
// En imagen: banda cercana ancha abajo, banda lejana arriba, los DOS fondos
// a izquierda y derecha, y la RED vertical al centro. s corre a lo LARGO de
// la cancha (18 m, fondo izq → fondo der) y t a lo PROFUNDO (9 m, banda
// cercana → lejana). El mapeo (s,t)→cancha se rota (det>0, jamás reflexión)
// en courtPointUV para caer en la convención canónica del gate de CLARA.
export const REFERENCE_POINTS_FULL_LATERAL = [
  { id: "cercana_izq", label: "Fondo IZQ ∩ banda cercana (abajo-izq)", short: "1", s: 0, t: 0, corner: 0 },
  { id: "cercana_der", label: "Fondo DER ∩ banda cercana (abajo-der)", short: "2", s: 1, t: 0, corner: 1 },
  { id: "lejana_der", label: "Fondo DER ∩ banda lejana (arriba-der)", short: "3", s: 1, t: 1, corner: 2 },
  { id: "lejana_izq", label: "Fondo IZQ ∩ banda lejana (arriba-izq)", short: "4", s: 0, t: 1, corner: 3 },
  { id: "central_cerca", label: "RED (central) ∩ banda cercana", short: "Rc", s: 1 / 2, t: 0, corner: null },
  { id: "central_lejos", label: "RED (central) ∩ banda lejana", short: "Rl", s: 1 / 2, t: 1, corner: null },
  { id: "ataque_izq_cerca", label: "Ataque IZQ ∩ banda cercana", short: "Aic", s: 1 / 3, t: 0, corner: null },
  { id: "ataque_der_cerca", label: "Ataque DER ∩ banda cercana", short: "Adc", s: 2 / 3, t: 0, corner: null },
  { id: "ataque_izq_lejos", label: "Ataque IZQ ∩ banda lejana", short: "Ail", s: 1 / 3, t: 1, corner: null },
  { id: "ataque_der_lejos", label: "Ataque DER ∩ banda lejana", short: "Adl", s: 2 / 3, t: 1, corner: null },
  { id: "fondo_izq_medio", label: "Medio del fondo IZQ", short: "Fi", s: 0, t: 1 / 2, corner: null },
  { id: "fondo_der_medio", label: "Medio del fondo DER", short: "Fd", s: 1, t: 1 / 2, corner: null },
];

// ── Cancha COMPLETA vista desde una ESQUINA (diagonal) ─────────────────────
// El caso del material de Copa Cuauhtémoc (2026-10-18): la cámara no está ni
// detrás del fondo ni al costado, sino en una ESQUINA, mirando la cancha a lo
// largo en diagonal. En imagen: un fondo cerca de la cámara (abajo, a menudo
// recortado), el otro fondo HUYENDO hacia el borde opuesto (casi siempre FUERA
// de cuadro), la red cruzando en diagonal, y las dos bandas convergiendo a un
// punto de fuga.
//
// La homografía no distingue la orientación APARENTE — con 4 correspondencias
// no degeneradas queda determinada — así que el mapeo (s,t)→cancha es el MISMO
// de la cancha completa frontal: s a lo ancho (los 9 m del fondo), t hacia el
// fondo opuesto. El primer intento le dio el mapeo de la LATERAL (s a lo largo)
// y el overlay salía chueco: a 45° el ancla real es el fondo que se ve entero,
// no una banda. Lo que cambia, y es la razón de existir del modo, son dos cosas:
//
//   1. Las ETIQUETAS. A 45° "cercana/lejana/izquierda/derecha" no significan
//      nada: la cancha se sale por DOS bordes distintos y qué queda a la
//      izquierda depende de hacia dónde apunte la cámara. Así que los puntos se
//      anclan a lo que la cámara SÍ ve — "el fondo visible", "la banda que se
//      sale" — y la ambigüedad desaparece. Una marca mal puesta por una etiqueta
//      confusa no la caza ningún gate después.
//   2. El orden del catálogo. Arriba el fondo visible y la banda visible (lo que
//      en esta vista se puede clavar), abajo el fondo opuesto. El catálogo es la
//      guía de marcado, y aquí media cancha no está en el cuadro.
//
// Sólo se ofrecen intersecciones de líneas PINTADAS (2 fondos, 2 bandas, la
// central bajo la red y las 2 de ataque) más los medios de fondo, igual que los
// demás catálogos: inventar puntos sin pintura (el centro de la cancha, los
// medios de las líneas de ataque) sería pedir marcas que nadie puede clavar.
//
// OJO — el riesgo propio de este modo es la EXTRAPOLACIÓN: con el fondo lejano
// fuera de cuadro, todas las marcas caen en los dos tercios cercanos y la
// homografía extiende el resto. El overlay cian calza precioso junto a la
// cámara y puede estar metros corrido al fondo. Para eso está `coberturaMarcas`.
export const REFERENCE_POINTS_FULL_ESQUINA = [
  // El ancla es el FONDO QUE SE VE COMPLETO (t=0) y la BANDA QUE SE VE (s=0).
  // Se etiquetan así, y no "cercana/lejana/izquierda/derecha", porque a 45° esos
  // nombres no significan nada: la cancha se sale por dos bordes distintos y
  // "la izquierda" depende de hacia dónde apunte la cámara. Anclar a lo que SÍ
  // se ve quita la ambigüedad — fue exactamente lo que falló en el primer
  // intento de este modo.
  // Cuál de las dos esquinas del fondo visible queda junto a la cámara depende
  // del rincón donde se grabó, así que NINGUNA etiqueta lo afirma: se nombran
  // por el lado de la cancha al que pertenecen y el detector de espejo avisa si
  // el par quedó al revés. (Isaac, 2026-10-18: en Cuauhtémoc la esquina junto a
  // la cámara es la 2, no la 1 — por eso la etiqueta vieja mentía.)
  // Alternar las bandas evita tres marcas colineales en los primeros cuatro clics.
  { id: "cercana_izq", label: "Fondo visible ∩ banda VISIBLE", short: "1", s: 0, t: 0, corner: 0 },
  { id: "cercana_der", label: "Fondo visible ∩ banda que SE SALE", short: "2", s: 1, t: 0, corner: 1 },
  { id: "ataque_cerca_izq", label: "Ataque de ESTE lado ∩ banda visible", short: "Aev", s: 0, t: 1 / 3, corner: null },
  { id: "ataque_cerca_der", label: "Ataque de ESTE lado ∩ banda que se sale", short: "Aes", s: 1, t: 1 / 3, corner: null },
  { id: "ataque_lejos_izq", label: "Ataque del OTRO lado ∩ banda visible", short: "Aov", s: 0, t: 2 / 3, corner: null },
  { id: "ataque_lejos_der", label: "Ataque del OTRO lado ∩ banda que se sale", short: "Aos", s: 1, t: 2 / 3, corner: null },
  { id: "central_izq", label: "RED (central) ∩ banda visible", short: "Rv", s: 0, t: 1 / 2, corner: null },
  { id: "central_der", label: "RED (central) ∩ banda que se sale", short: "Rs", s: 1, t: 1 / 2, corner: null },
  { id: "lejana_izq", label: "Fondo OPUESTO ∩ banda visible", short: "4", s: 0, t: 1, corner: 3 },
  { id: "lejana_der", label: "Fondo OPUESTO ∩ banda que se sale", short: "3", s: 1, t: 1, corner: 2 },
  { id: "fondo_cercano_medio", label: "Medio del fondo VISIBLE", short: "Fv", s: 1 / 2, t: 0, corner: null },
  { id: "fondo_lejano_medio", label: "Medio del fondo OPUESTO", short: "Fo", s: 1 / 2, t: 1, corner: null },
];

const HALF_CATALOGS = {
  near: REFERENCE_POINTS_HALF,
  far: REFERENCE_POINTS_HALF_FAR,
  left: REFERENCE_POINTS_HALF_LEFT,
  right: REFERENCE_POINTS_HALF_RIGHT,
};

export function referencePoints(halfCourt = false, netSide = "near") {
  if (!halfCourt) {
    if (netSide === "esquina") return REFERENCE_POINTS_FULL_ESQUINA;
    return netSide === "lateral"
      ? REFERENCE_POINTS_FULL_LATERAL
      : REFERENCE_POINTS_FULL;
  }
  return HALF_CATALOGS[netSide] || REFERENCE_POINTS_HALF;
}

/**
 * Qué tan frágil es la calibración ante un error de marcado de 1 píxel.
 *
 * El aviso de ANCLAJE que ya trae el calibrador dice si las marcas cubren poco
 * territorio; esto dice qué TAN CARO sale ese poco. Son preguntas distintas:
 * unas marcas apretadas pueden dar una cal decente si están bien repartidas en
 * profundidad, y unas marcas de buen span pueden ser frágiles si caen casi
 * colineales. La única forma honesta de saberlo es medirlo.
 *
 * Nace del modo ESQUINA (Copa Cuauhtémoc, 2026-10-18): con un fondo fuera de
 * cuadro, el overlay cian calza precioso junto a la cámara y puede estar metros
 * corrido al otro extremo, y nada lo avisaba.
 *
 * Devuelve `{nMarcas, esquinaPeor, cmPorPixel}` o null si no hay 4 marcas
 * válidas / la homografía es degenerada. `points` son las marcas [{id,x,y}],
 * `catalog` el catálogo del modo.
 */
export function sensibilidadMarcas(points, catalog, halfCourt = false,
                                   netSide = "near", ppm = 40) {
  const byId = new Map(catalog.map((p) => [p.id, p]));
  const refs = points.map((p) => byId.get(p.id)).filter(Boolean);
  if (refs.length < 4) return null;

  // SENSIBILIDAD. Pregunta exacta que responde: "si me equivoco 1 píxel al
  // marcar, ¿cuántos centímetros se mueve mi estimación de dónde está cada
  // esquina de la cancha?".
  //
  // Método: con el ajuste base, el píxel que corresponde a una esquina de
  // cancha es p = H⁻¹(esquina). Se perturba UNA marca 1 px, se re-ajusta, y se
  // mira a qué punto de cancha manda el ajuste nuevo a ESE MISMO píxel p. La
  // diferencia contra la esquina original es el desacuerdo. Se usa el MISMO
  // solver que el export (4 puntos → DLT exacto, 5+ → mínimos cuadrados), así
  // que el número arrastra el condicionamiento real del ajuste: con marcas
  // apretadas en un tercio de la cancha, se dispara.
  const src = points.map((p) => [p.x, p.y]);
  const dst = refs.map((r) => courtPointUV(halfCourt, ppm, r.s, r.t, netSide));
  let base, baseInv;
  try {
    base = solveHomography(src, dst);
    baseInv = invert3x3(base);
  } catch {
    // Degenerada: pasa cuando 3+ marcas caen sobre la MISMA recta. Es el error
    // típico del modo esquina — se marca el fondo visible y luego se sube por la
    // única banda que se ve, y cuatro marcas terminan alineadas. Se devuelve el
    // diagnóstico en vez de null para que la UI lo diga ANTES de exportar, y no
    // hasta el alert del export.
    return { nMarcas: refs.length, degenerada: true,
             esquinaPeor: null, cmPorPixel: null };
  }

  // ESPEJO. Qué esquina del fondo visible queda junto a la cámara depende del
  // rincón donde te paraste, y las dos asignaciones son internamente
  // consistentes: una produce rotación propia y la otra una REFLEXIÓN, que el
  // gate de CLARA rechaza (o peor, deja el topdown volteado sin avisar). En vez
  // de imponer una, se detecta por el signo del jacobiano local de la H en el
  // centroide de las marcas: imagen +x → cancha +x y imagen +y (hacia abajo) →
  // cancha +y, así que un ajuste sano da det > 0.
  const cxp = src.reduce((a, p) => a + p[0], 0) / src.length;
  const cyp = src.reduce((a, p) => a + p[1], 0) / src.length;
  const j0 = projectPoint(base, cxp, cyp);
  const jx = projectPoint(base, cxp + 1, cyp);
  const jy = projectPoint(base, cxp, cyp + 1);
  const detJ = (jx[0] - j0[0]) * (jy[1] - j0[1]) -
               (jy[0] - j0[0]) * (jx[1] - j0[1]);
  const espejo = detJ < 0;

  const esquinas = referenceCorners(halfCourt, ppm);
  let cmPorPixel = 0;
  let peorIdx = 0;
  for (let i = 0; i < src.length; i++) {
    for (const [dx, dy] of [[1, 0], [0, 1]]) {
      const movido = src.map((p, j) => (j === i ? [p[0] + dx, p[1] + dy] : p));
      let H2;
      try { H2 = solveHomography(movido, dst); } catch { continue; }
      esquinas.forEach((esq, k) => {
        const p = projectPoint(baseInv, esq[0], esq[1]);   // píxel de la esquina
        const q = projectPoint(H2, p[0], p[1]);            // a dónde la manda H2
        const cm = Math.hypot(q[0] - esq[0], q[1] - esq[1]) / ppm * 100;
        if (cm > cmPorPixel) { cmPorPixel = cm; peorIdx = k; }
      });
    }
  }

  return {
    nMarcas: refs.length,
    espejo,
    esquinaPeor: CORNER_NAMES[peorIdx] || `esquina ${peorIdx}`,
    cmPorPixel: Math.round(cmPorPixel * 10) / 10,
  };
}

/**
 * Coordenadas en espacio-cancha (px) de las 4 esquinas, en el orden de
 * CORNER_NAMES. Idéntico al `dst` que usa buildCalibration.
 */
export function referenceCorners(halfCourt = false, ppm = 40) {
  return [
    [0, 0],
    [1, 0],
    [1, 1],
    [0, 1],
  ].map(([s, t]) => courtPointUV(halfCourt, ppm, s, t));
}

/**
 * Coordenada en espacio-cancha (px) de un punto con posición normalizada (s,t),
 * en la convención CANÓNICA de CLARA (idéntica a src/setup_calibration.py): el
 * eje X es el ancho (banda izq→der) y el eje Y la profundidad (cercana → y=ch,
 * lejana → y=0). NO transpuesta. La MIRA web original mapeaba transpuesto, que
 * el gate geométrico de CLARA marca como bug histórico; aquí se alinea al motor.
 */
export function courtPointUV(halfCourt, ppm, s, t, netSide = "near") {
  const cw = 9 * ppm;
  const ch = (halfCourt ? 9 : 18) * ppm;
  // s crece a la derecha y t hacia ARRIBA. En píxeles la fila crece
  // hacia abajo. Para conservar orientación imagen → cancha hay que usar
  // el signo de ese cambio de base también en las vistas laterales.
  if ((halfCourt && netSide === "left") || (!halfCourt && netSide === "lateral")) {
    return [t * cw, s * ch];
  }
  if (halfCourt && netSide === "right") {
    return [(1 - t) * cw, (1 - s) * ch];
  }
  // OJO con "esquina": NO lleva mapeo propio — cae al de abajo (s=ancho,
  // t=profundidad), el mismo de la cancha completa frontal. El primer intento
  // le dio el mapeo de la lateral y el overlay salía CHUECO (Isaac, 2026-10-18):
  // en una vista a 45° el ancla real es el FONDO que se ve completo, así que s
  // tiene que correr a lo largo de ese fondo (los 9 m de ancho) y t alejarse
  // hacia el fondo opuesto. Lo que el modo aporta son las etiquetas ancladas a
  // lo que la cámara SÍ ve y el orden del catálogo, no una geometría distinta.
  // near/far y cancha completa: mapeo histórico (x=ancho, y=profundidad).
  // far: la red (t=1) cae en y=0; near: la red (t=0) cae en y=ch.
  return [s * cw, (1 - t) * ch];
}

/** Los centros sin señal pintada son guías. Solo los clics explícitos son mediciones. */
export const esPuntoMedio = (id) => id.endsWith("_medio");

export function guiasDeCentro(marks, halfCourt = false, netSide = "near", ppm = 40) {
  const catalog = referencePoints(halfCourt, netSide);
  const clicks = new Map(marks.map((m) => [m.id, m]));
  const anchors = catalog.filter((p) => !esPuntoMedio(p.id) && clicks.has(p.id));
  if (anchors.length < 4) return [];
  const uv = (p) => courtPointUV(halfCourt, ppm, p.s, p.t, netSide);
  const pixels = anchors.map(({ id }) => [clicks.get(id).x, clicks.get(id).y]);
  try {
    // Ajustar cancha → imagen sin usar ningún centro, incluso si fue marcado.
    const H = solveHomography(anchors.map(uv), pixels);
    const project = ([u, v]) => projectPointFront(H, u, v, 1);
    const corners = referenceCorners(halfCourt, ppm).map(project);
    if (corners.some((p) => !p)) return [];
    const [a, b, c] = corners;
    // En referenceCorners el primer lado va de abajo a la derecha.
    if ((b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0]) >= 0) return [];
    for (const p of anchors) {
      const q = project(uv(p));
      const m = clicks.get(p.id);
      if (!q || Math.hypot(q[0] - m.x, q[1] - m.y) > 12) return [];
    }
    const guides = [];
    for (const p of catalog.filter((p) => esPuntoMedio(p.id))) {
      // Exigir los dos extremos reales del fondo o de la línea central.
      const ends = anchors.filter((r) => r.corner !== null &&
        (p.s === 0.5 ? r.t === p.t : r.s === p.s));
      if (ends.length !== 2) continue;
      const xy = project(uv(p));
      if (!xy) continue;
      const [x, y] = xy;
      const m = clicks.get(p.id);
      guides.push({ id: p.id, label: p.label, x, y,
        delta: m ? Math.hypot(m.x - x, m.y - y) : null });
    }
    return guides;
  } catch {
    // El dibujo debe seguir funcionando mientras las marcas estén incompletas.
    return [];
  }
}

/**
 * Orden de ids de esquina cuyo mapeo (s,t)→cancha produce el winding CANÓNICO
 * [court TL(0,0), TR(cw,0), BR(cw,ch), BL(0,ch)] que exige el gate de CLARA.
 * Con los mapeos rotados (red left/right) el id de imagen que cae en cada
 * esquina de cancha CAMBIA — usar el orden fijo produciría un cal rechazado.
 */
export function pixelCornerOrder(halfCourt = false, netSide = "near") {
  if ((halfCourt && netSide === "left") || (!halfCourt && netSide === "lateral"))
    return ["cercana_izq", "lejana_izq", "lejana_der", "cercana_der"];
  if (halfCourt && netSide === "right")
    return ["lejana_der", "cercana_der", "cercana_izq", "lejana_izq"];
  return PIXEL_CORNER_ORDER;
}

/**
 * Construye el objeto cal.json que consume CLARA.
 * Replica el formato de src/setup_calibration.py y lo extiende: acepta de 4 a
 * N puntos de referencia (no solo las 4 esquinas) para videos donde alguna
 * esquina no se ve.
 *
 * @param {Object} opts
 * @param {Array<{id:string,x:number,y:number}>} [opts.points] - puntos marcados
 *   (cada uno con el id de su punto de referencia). Vía preferida.
 * @param {Array<[number,number]>} [opts.corners] - compat: 4 esquinas en píxeles
 *   en el orden de CORNER_NAMES. Se usa si no se pasa `points`.
 * @param {[number,number]} opts.frameShape - [alto, ancho] del frame
 * @param {boolean} opts.halfCourt
 * @param {string} opts.videoReference
 * @param {number} opts.ppm - pixels per meter (default 40)
 */
export function buildCalibration({
  points,
  corners,
  frameShape,
  halfCourt = false,
  netSide = "near",
  videoReference = "video.mp4",
  ppm = 40,
}) {
  const courtW = 9;
  const courtH = halfCourt ? 9 : 18;

  // Normalizar la entrada a una lista de marcas {id,x,y}.
  let marks;
  if (Array.isArray(points) && points.length) {
    marks = points;
  } else if (Array.isArray(corners) && corners.length) {
    marks = corners.map(([x, y], i) => ({ id: CORNER_NAMES[i], x, y }));
  } else {
    marks = [];
  }
  if (marks.length < 4) {
    throw new Error(
      "Se requieren al menos 4 puntos de referencia para calibrar."
    );
  }

  const byId = Object.fromEntries(
    referencePoints(halfCourt, netSide).map((p) => [p.id, p])
  );

  // Correspondencias píxel → espacio-cancha (vía interpolación bilineal).
  const src = [];
  const dst = [];
  for (const m of marks) {
    const rp = byId[m.id];
    if (!rp) throw new Error(`Punto de referencia desconocido: ${m.id}`);
    src.push([m.x, m.y]);
    dst.push(courtPointUV(halfCourt, ppm, rp.s, rp.t, netSide));
  }

  const H = solveHomography(src, dst);
  const Hinv = invert3x3(H);

  // pixel_corners en winding CANÓNICO [TL,TR,BR,BL] = lejana_izq, lejana_der,
  // cercana_der, cercana_izq — el MISMO orden que canonical_corners del gate de
  // CLARA y que los generadores SAM/keypoints. (El orden inverso de
  // setup_calibration lo rechaza el gate de reproyección, que solo tolera
  // rotación cíclica, no reflexión.) Si la esquina se marcó, usa el píxel real;
  // si no, se extrapola proyectando la esquina de espacio-cancha con H⁻¹.
  const markById = Object.fromEntries(marks.map((m) => [m.id, m]));
  const pixel_corners = pixelCornerOrder(halfCourt, netSide).map((id) => {
    const m = markById[id];
    if (m) return [Math.round(m.x), Math.round(m.y)];
    const rp = byId[id];
    const uv = courtPointUV(halfCourt, ppm, rp.s, rp.t, netSide);
    const [px, py] = projectPoint(Hinv, uv[0], uv[1]);
    return [Math.round(px), Math.round(py)];
  });

  // reference_points: marcas que NO son esquina (campo aditivo; no rompe el
  // esquema actual que CLARA ya lee). court_m deriva DIRECTO de courtPointUV/ppm
  // para coincidir al 100% con marked_points.court_px y la convención canónica
  // de CLARA en todas las vistas (frontal, esquina, lateral y media-rotada).
  const reference_points = marks
    .filter((m) => byId[m.id] && byId[m.id].corner === null)
    .map((m) => {
      const rp = byId[m.id];
      const cuv = courtPointUV(halfCourt, ppm, rp.s, rp.t, netSide);
      return {
        name: rp.id,
        label: rp.label,
        court_m: [
          Math.round((cuv[0] / ppm) * 100) / 100,
          Math.round((cuv[1] / ppm) * 100) / 100,
        ],
        pixel: [Math.round(m.x), Math.round(m.y)],
      };
    });

  // Todas las marcas que el usuario REALMENTE clicó (esquinas + internos), con
  // su id de punto de referencia. Distinto de pixel_corners: ahí las esquinas
  // no marcadas van EXTRAPOLADAS (proyectadas con H⁻¹), así que medir cobertura
  // sobre pixel_corners mentiría (siempre da cancha completa). cal_diagnose usa
  // marked_points para saber cuánto del campo abarcan tus clics de verdad.
  // Cada marca viaja TAMBIÉN con su coordenada de espacio-cancha (px), para
  // que el MOTOR (Python/cv2) pueda RE-AJUSTAR la homografía con refinamiento
  // geométrico sin conocer los catálogos de MIRA: MIRA marca, Python calcula
  // (Isaac, 2026-07-12: "asegúrate de que calcule de forma correcta con
  // Python" — el refit de cv2 es igual o mejor que el DLT de JS, siempre).
  const marked_points = marks
    .filter((m) => byId[m.id])
    .map((m) => {
      const rp = byId[m.id];
      const cuv = courtPointUV(halfCourt, ppm, rp.s, rp.t, netSide);
      return {
        name: m.id,
        pixel: [Math.round(m.x), Math.round(m.y)],
        court_px: [Math.round(cuv[0] * 100) / 100,
                   Math.round(cuv[1] * 100) / 100],
      };
    });

  const cal = {
    _comment:
      "Generado con MIRA — calibrador de CLARA. Verificado visualmente antes de exportar.",
    video_reference: videoReference,
    frame_shape: frameShape,
    court_size_m: [courtW, courtH],
    pixels_per_meter: ppm,
    pixel_corners,
    homography_matrix: H,
    half_court: halfCourt,
    court_horizon_y: null,
    max_person_height_ratio: 0.55,
    max_person_width_ratio: 0.4,
    marked_points,
  };
  // Media cancha: registra dónde estaba la red EN LA IMAGEN (auditable) y
  // net_y en METROS de espacio-cancha. Los mapeos far/left/right normalizan
  // la red a y=0; solo "near" (histórico) la deja en y=courtH. Para el motor:
  // con near usa --net-side near; con el resto, --net-side far.
  if (halfCourt) {
    cal.net_side = netSide;
    cal.net_y = netSide === "near" ? courtH : 0.0;
  } else if (netSide === "lateral") {
    // Cancha completa lateral: la red (vertical al centro de la imagen) cae
    // en y = mitad de la profundidad del espacio-cancha. Explícito para el
    // motor (touch_machine/zonas), igual que en media cancha.
    cal.net_side = "lateral";
    cal.net_y = courtH / 2;
  }
  // Solo se agrega cuando hay puntos no-esquina, para que el caso clásico de
  // 4 esquinas produzca exactamente el mismo JSON de antes.
  if (reference_points.length) cal.reference_points = reference_points;
  return cal;
}

/**
 * Genera las líneas de la cancha (en coords de cancha, metros·ppm) para
 * dibujarlas de vuelta sobre el frame como verificación visual.
 * Devuelve segmentos [[x1,y1],[x2,y2]] en coordenadas de cancha.
 */
export function courtLines(halfCourt = false, ppm = 40, netSide = "near") {
  const courtW = 9 * ppm;
  const courtH = (halfCourt ? 9 : 18) * ppm;
  const lines = [];
  // Perímetro
  lines.push([[0, 0], [courtW, 0]]);
  lines.push([[courtW, 0], [courtW, courtH]]);
  lines.push([[courtW, courtH], [0, courtH]]);
  lines.push([[0, courtH], [0, 0]]);

  if (halfCourt) {
    // La línea de ataque va a 3 m DE LA RED. En espacio-cancha la red queda
    // en y=0 con todos los mapeos salvo "near" (histórico: y=courtH) — ver
    // courtPointUV. Así que: near → ataque en y=courtH-3m; resto → y=3m.
    const yAtaque = netSide === "near" ? courtH - 3 * ppm : 3 * ppm;
    lines.push([[0, yAtaque], [courtW, yAtaque]]);
  } else {
    // Convención CANÓNICA de CLARA (NO transpuesta): x = ancho (izq↔der), y =
    // profundidad (cercana↔lejana). La red es HORIZONTAL a media profundidad y
    // las líneas de ataque a 3 m de ella — así calzan con las líneas reales y
    // con los puntos de referencia internos (central/ataque ∩ banda).
    const mid = courtH / 2; // red: mitad de la profundidad (9 m de 18)
    const off = 3 * ppm;    // líneas de ataque a 3 m de la red
    lines.push([[0, mid], [courtW, mid]]);
    lines.push([[0, mid - off], [courtW, mid - off]]);
    lines.push([[0, mid + off], [courtW, mid + off]]);
  }
  return lines;
}
