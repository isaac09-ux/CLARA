/**
 * @jest-environment node
 *
 * Sanity check de lib/homography.js — la matemática que CLARA consume.
 * Si esto pasa: el cal.json que genera MIRA es matemáticamente equivalente
 * a cv2.findHomography para 4 correspondencias.
 */
import {
  computeHomography,
  findHomography,
  solveHomography,
  invert3x3,
  projectPoint,
  buildCalibration,
  courtLines,
  courtPointUV,
  referenceCorners,
  referencePoints,
  CORNER_NAMES,
  CORNER_LABELS,
} from "@/lib/homography";

const close = (a, b, tol = 1e-6) => Math.abs(a - b) < tol;

describe("computeHomography", () => {
  test("identidad: src == dst → H proyecta cualquier punto a sí mismo", () => {
    const pts = [
      [0, 0],
      [100, 0],
      [100, 100],
      [0, 100],
    ];
    const H = computeHomography(pts, pts);
    const [x, y] = projectPoint(H, 50, 50);
    expect(close(x, 50)).toBe(true);
    expect(close(y, 50)).toBe(true);
  });

  test("forward: cada src[i] proyecta exactamente a dst[i]", () => {
    const src = [
      [120, 80],
      [880, 100],
      [950, 600],
      [80, 580],
    ];
    const dst = [
      [360, 0],
      [360, 720],
      [0, 720],
      [0, 0],
    ];
    const H = computeHomography(src, dst);
    for (let i = 0; i < 4; i++) {
      const [u, v] = projectPoint(H, src[i][0], src[i][1]);
      expect(close(u, dst[i][0], 1e-4)).toBe(true);
      expect(close(v, dst[i][1], 1e-4)).toBe(true);
    }
  });

  test("round-trip: H⁻¹(H(p)) ≈ p para puntos interiores", () => {
    const src = [
      [120, 80],
      [880, 100],
      [950, 600],
      [80, 580],
    ];
    const dst = [
      [360, 0],
      [360, 720],
      [0, 720],
      [0, 0],
    ];
    const H = computeHomography(src, dst);
    const Hi = invert3x3(H);
    for (const [x, y] of [
      [200, 200],
      [500, 300],
      [800, 500],
    ]) {
      const [u, v] = projectPoint(H, x, y);
      const [x2, y2] = projectPoint(Hi, u, v);
      expect(close(x, x2, 1e-4)).toBe(true);
      expect(close(y, y2, 1e-4)).toBe(true);
    }
  });

  test("degenerado: 4 puntos colineales tiran 'Sistema singular'", () => {
    expect(() =>
      computeHomography(
        [
          [0, 0],
          [10, 10],
          [20, 20],
          [30, 30],
        ],
        [
          [0, 0],
          [1, 0],
          [1, 1],
          [0, 1],
        ]
      )
    ).toThrow(/singular/i);
  });

  test("validación: src o dst con !=4 puntos tira", () => {
    expect(() => computeHomography([[0, 0]], [[0, 0]])).toThrow(/4 puntos/);
  });
});

describe("findHomography (N puntos, mínimos cuadrados)", () => {
  // Homografía "verdadera" arbitraria para generar correspondencias exactas.
  const Htrue = computeHomography(
    [
      [120, 80],
      [880, 100],
      [950, 600],
      [80, 580],
    ],
    [
      [360, 0],
      [360, 720],
      [0, 720],
      [0, 0],
    ]
  );
  const srcPts = [
    [120, 80],
    [880, 100],
    [950, 600],
    [80, 580],
    [500, 90],
    [510, 600],
    [300, 300],
  ];
  const dstPts = srcPts.map(([x, y]) => projectPoint(Htrue, x, y));

  test("recupera la homografía con 6+ puntos sin ruido (error ~0)", () => {
    const H = findHomography(srcPts, dstPts);
    for (let i = 0; i < srcPts.length; i++) {
      const [u, v] = projectPoint(H, srcPts[i][0], srcPts[i][1]);
      expect(close(u, dstPts[i][0], 1e-4)).toBe(true);
      expect(close(v, dstPts[i][1], 1e-4)).toBe(true);
    }
  });

  test("absorbe ruido leve: el ajuste sigue cerca de los destinos", () => {
    const noisy = srcPts.map(([x, y]) => [x + (x % 3) - 1, y + (y % 3) - 1]);
    const H = findHomography(noisy, dstPts);
    let maxErr = 0;
    for (let i = 0; i < noisy.length; i++) {
      const [u, v] = projectPoint(H, noisy[i][0], noisy[i][1]);
      maxErr = Math.max(maxErr, Math.hypot(u - dstPts[i][0], v - dstPts[i][1]));
    }
    // Con ruido sub-píxel en src el residuo en espacio-cancha queda acotado.
    expect(maxErr).toBeLessThan(20);
  });

  test("H[2][2] queda normalizado a 1", () => {
    const H = findHomography(srcPts, dstPts);
    expect(close(H[2][2], 1)).toBe(true);
  });

  test("menos de 4 puntos tira", () => {
    expect(() => findHomography([[0, 0]], [[0, 0]])).toThrow(/al menos 4/i);
  });
});

describe("solveHomography (elige exacto vs mínimos cuadrados)", () => {
  const src4 = [
    [120, 80],
    [880, 100],
    [950, 600],
    [80, 580],
  ];
  const dst4 = [
    [360, 0],
    [360, 720],
    [0, 720],
    [0, 0],
  ];

  test("con 4 puntos coincide con computeHomography (DLT exacto)", () => {
    const a = solveHomography(src4, dst4);
    const b = computeHomography(src4, dst4);
    for (let i = 0; i < 3; i++)
      for (let j = 0; j < 3; j++) expect(close(a[i][j], b[i][j], 1e-9)).toBe(true);
  });

  test("con 5+ puntos resuelve por mínimos cuadrados y mapea bien", () => {
    const Htrue = computeHomography(src4, dst4);
    const src = [...src4, [500, 300]];
    const dst = src.map(([x, y]) => projectPoint(Htrue, x, y));
    const H = solveHomography(src, dst);
    const [u, v] = projectPoint(H, 500, 300);
    expect(close(u, dst[4][0], 1e-3)).toBe(true);
    expect(close(v, dst[4][1], 1e-3)).toBe(true);
  });

  test("menos de 4 puntos tira", () => {
    expect(() => solveHomography([[0, 0]], [[0, 0]])).toThrow(/al menos 4/i);
  });
});

describe("courtPointUV (interpolación de puntos de referencia)", () => {
  test("las 4 esquinas reproducen referenceCorners", () => {
    const C = referenceCorners(false, 40);
    const rp = referencePoints(false);
    for (const p of rp.filter((p) => p.corner !== null)) {
      const uv = courtPointUV(false, 40, p.s, p.t);
      expect(close(uv[0], C[p.corner][0])).toBe(true);
      expect(close(uv[1], C[p.corner][1])).toBe(true);
    }
  });

  test("medio fondo cercano cae en el punto medio de la línea cercana", () => {
    // Convención canónica: cercana_izq=(0,720), cercana_der=(360,720) →
    // medio = (180,720) (x=ancho, y=profundidad; cercana → y=courtH).
    const uv = courtPointUV(false, 40, 0.5, 0);
    expect(close(uv[0], 180)).toBe(true);
    expect(close(uv[1], 720)).toBe(true);
  });
});

describe("buildCalibration con puntos flexibles", () => {
  test("acepta puntos no-esquina y los guarda en reference_points", () => {
    const cal = buildCalibration({
      points: [
        { id: "cercana_izq", x: 100, y: 50 },
        { id: "cercana_der", x: 900, y: 60 },
        { id: "lejana_der", x: 950, y: 700 },
        { id: "ataque_cerca_izq", x: 120, y: 300 },
        { id: "central_der", x: 930, y: 380 },
      ],
      frameShape: [720, 1280],
      halfCourt: false,
      ppm: 40,
    });
    expect(cal.pixel_corners).toHaveLength(4);
    expect(cal.homography_matrix).toHaveLength(3);
    expect(Array.isArray(cal.reference_points)).toBe(true);
    expect(cal.reference_points).toHaveLength(2);
    const names = cal.reference_points.map((r) => r.name);
    expect(names).toContain("ataque_cerca_izq");
    expect(names).toContain("central_der");
    cal.pixel_corners.forEach(([x, y]) => {
      expect(Number.isInteger(x)).toBe(true);
      expect(Number.isInteger(y)).toBe(true);
    });
  });

  test("extrapola una esquina no marcada vía H⁻¹", () => {
    // No se marca lejana_izq; se usan 4 puntos (3 esquinas + 1 interno).
    const cal = buildCalibration({
      points: [
        { id: "cercana_izq", x: 100, y: 50 },
        { id: "cercana_der", x: 900, y: 60 },
        { id: "lejana_der", x: 950, y: 700 },
        { id: "fondo_lejano_medio", x: 500, y: 690 },
      ],
      frameShape: [720, 1280],
      ppm: 40,
    });
    expect(cal.pixel_corners).toHaveLength(4);
    // pixel_corners en winding canónico [lejana_izq, lejana_der, cercana_der,
    // cercana_izq] → la esquina extrapolada (lejana_izq) es el índice 0.
    const [lx, ly] = cal.pixel_corners[0];
    expect(Number.isInteger(lx)).toBe(true);
    expect(Number.isInteger(ly)).toBe(true);
    expect(Number.isFinite(lx)).toBe(true);
  });

  test("menos de 4 puntos tira y no exporta", () => {
    expect(() =>
      buildCalibration({
        points: [
          { id: "cercana_izq", x: 1, y: 1 },
          { id: "cercana_der", x: 2, y: 2 },
          { id: "lejana_der", x: 3, y: 1 },
        ],
        frameShape: [720, 1280],
      })
    ).toThrow(/al menos 4/i);
  });

  test("el camino clásico de 4 esquinas no agrega reference_points", () => {
    const cal = buildCalibration({
      corners: [
        [100, 50],
        [900, 60],
        [950, 700],
        [50, 690],
      ],
      frameShape: [720, 1280],
      ppm: 40,
    });
    expect(cal.reference_points).toBeUndefined();
  });
});

describe("invert3x3", () => {
  test("M · M⁻¹ ≈ I", () => {
    const M = [
      [2, 0, 1],
      [1, 3, 0],
      [0, 1, 2],
    ];
    const Mi = invert3x3(M);
    // Producto M·Mi (filas de M, columnas de Mi)
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const v = M[i][0] * Mi[0][j] + M[i][1] * Mi[1][j] + M[i][2] * Mi[2][j];
        expect(close(v, i === j ? 1 : 0)).toBe(true);
      }
    }
  });

  test("matriz singular tira", () => {
    expect(() =>
      invert3x3([
        [1, 2, 3],
        [2, 4, 6],
        [3, 6, 9],
      ])
    ).toThrow(/invertible/i);
  });
});

describe("buildCalibration", () => {
  test("produce el shape que CLARA espera (full-court)", () => {
    const cal = buildCalibration({
      corners: [
        [100, 50],
        [900, 60],
        [950, 700],
        [50, 690],
      ],
      frameShape: [720, 1280],
      halfCourt: false,
      videoReference: "test.mp4",
      ppm: 40,
    });
    expect(cal.video_reference).toBe("test.mp4");
    expect(cal.half_court).toBe(false);
    expect(cal.frame_shape).toEqual([720, 1280]);
    expect(cal.pixels_per_meter).toBe(40);
    expect(cal.court_size_m).toEqual([9, 18]);
    expect(cal.pixel_corners).toHaveLength(4);
    expect(cal.homography_matrix).toHaveLength(3);
    expect(cal.homography_matrix[0]).toHaveLength(3);
    // h[2][2] debe ser 1 por construcción (DLT con h8 fijo)
    expect(close(cal.homography_matrix[2][2], 1)).toBe(true);
    // pixel_corners debe estar redondeado a enteros
    cal.pixel_corners.forEach(([x, y]) => {
      expect(Number.isInteger(x)).toBe(true);
      expect(Number.isInteger(y)).toBe(true);
    });
  });

  test("half-court usa court_size_m [9, 9]", () => {
    const cal = buildCalibration({
      corners: [
        [0, 0],
        [100, 0],
        [100, 100],
        [0, 100],
      ],
      frameShape: [200, 200],
      halfCourt: true,
    });
    expect(cal.half_court).toBe(true);
    expect(cal.court_size_m).toEqual([9, 9]);
  });
});

describe("courtLines", () => {
  test("full-court tiene perímetro + red + 2 líneas de ataque (7 segmentos)", () => {
    expect(courtLines(false, 40)).toHaveLength(7);
  });

  test("half-court tiene perímetro + 1 línea de ataque (5 segmentos)", () => {
    expect(courtLines(true, 40)).toHaveLength(5);
  });

  test("full-court: la red coincide con los puntos centrales de referencia", () => {
    // courtLines[4] es la red. Sus extremos deben caer sobre central_izq y
    // central_der (la red ∩ cada banda) — así el overlay calza con los puntos.
    const net = courtLines(false, 40)[4];
    const ci = courtPointUV(false, 40, 0, 0.5);
    const cd = courtPointUV(false, 40, 1, 0.5);
    const ends = [net[0], net[1]];
    // Sin asumir orden: ambos extremos están entre {central_izq, central_der}.
    const eq = (a, b) => close(a[0], b[0]) && close(a[1], b[1]);
    expect(ends.some((e) => eq(e, ci))).toBe(true);
    expect(ends.some((e) => eq(e, cd))).toBe(true);
  });

  test("full-court: las líneas de ataque caen en y = red ± 3 m", () => {
    // Convención canónica: ataque a 3 m de la red sobre el eje de profundidad
    // (y). Red en y = courtH/2 = 360; ataque en 360 ± 120 = 240 y 480.
    const ys = courtLines(false, 40)
      .slice(5, 7)
      .map((seg) => seg[0][1])
      .sort((a, b) => a - b);
    expect(ys).toEqual([240, 480]); // red(360) ∓ 3·ppm(120)
  });
});

describe("media cancha: red en los 4 lados (scouting lateral desde gradas)", () => {
  const { referencePoints, pixelCornerOrder } = require("@/lib/homography");

  test("red a la DERECHA: la línea de ataque queda en s=2/3", () => {
    const atk = referencePoints(true, "right").filter((p) =>
      p.id.startsWith("ataque")
    );
    expect(atk.map((p) => p.s)).toEqual([2 / 3, 2 / 3]);
    expect(new Set(atk.map((p) => p.t))).toEqual(new Set([0, 1]));
  });

  test("red a la IZQUIERDA: ataque en s=1/3; red AL FONDO: ataque en t=2/3", () => {
    const atkL = referencePoints(true, "left").filter((p) =>
      p.id.startsWith("ataque")
    );
    expect(atkL.map((p) => p.s)).toEqual([1 / 3, 1 / 3]);
    const atkF = referencePoints(true, "far").filter((p) =>
      p.id.startsWith("ataque")
    );
    expect(atkF.map((p) => p.t)).toEqual([2 / 3, 2 / 3]);
  });

  test("los mapeos laterales ponen la RED en y=0 del espacio-cancha", () => {
    // left: la red es el borde s=0 de la imagen → y=0 en cancha para TODO t.
    expect(courtPointUV(true, 40, 0, 0.3, "left")[1]).toBe(0);
    expect(courtPointUV(true, 40, 0, 0, "left")).toEqual([360, 0]);
    // right: la red es el borde s=1 → y=0 para todo t.
    expect(courtPointUV(true, 40, 1, 0.7, "right")[1]).toBe(0);
    expect(courtPointUV(true, 40, 1, 1, "right")).toEqual([360, 0]);
    expect(courtPointUV(true, 40, 1, 0, "right")).toEqual([0, 0]);
  });

  test("mapeos laterales son ROTACIÓN, no reflexión (el gate rechaza espejos)", () => {
    // Jacobiano [d(x,y)/d(s,t)] con determinante POSITIVO en ambos laterales.
    for (const side of ["left", "right"]) {
      const p00 = courtPointUV(true, 40, 0, 0, side);
      const p10 = courtPointUV(true, 40, 1, 0, side);
      const p01 = courtPointUV(true, 40, 0, 1, side);
      const ds = [p10[0] - p00[0], p10[1] - p00[1]];
      const dt = [p01[0] - p00[0], p01[1] - p00[1]];
      const det = ds[0] * dt[1] - ds[1] * dt[0];
      expect(det).toBeGreaterThan(0);
    }
  });

  test("courtLines: la línea de ataque queda a 3 m de la red normalizada", () => {
    // near: red en y=ch=360 → ataque 240. far/left/right: red y=0 → ataque 120.
    expect(courtLines(true, 40, "near")[4][0][1]).toBe(240);
    for (const side of ["far", "left", "right"]) {
      expect(courtLines(true, 40, side)[4][0][1]).toBe(120);
    }
  });

  test("pixel_corners conserva el winding canónico con red a la derecha", () => {
    // Cuadrado sintético en imagen: cercana_izq(0,100) cercana_der(100,100)
    // lejana_der(100,0) lejana_izq(0,0). Con red a la DERECHA, court TL (0,0)
    // debe ser cercana_der = (100,100).
    const cal = buildCalibration({
      points: [
        { id: "cercana_izq", x: 0, y: 100 },
        { id: "cercana_der", x: 100, y: 100 },
        { id: "lejana_der", x: 100, y: 0 },
        { id: "lejana_izq", x: 0, y: 0 },
      ],
      frameShape: [110, 110],
      halfCourt: true,
      netSide: "right",
      videoReference: "lateral.mp4",
      ppm: 40,
    });
    expect(cal.pixel_corners[0]).toEqual([100, 100]); // cercana_der → TL
    expect(cal.pixel_corners[1]).toEqual([100, 0]);   // lejana_der → TR
    expect(cal.net_side).toBe("right");
    expect(cal.net_y).toBe(0.0);
    expect(pixelCornerOrder(true, "right")[0]).toBe("cercana_der");
  });

  test("cancha COMPLETA lateral: rotación propia, red al centro, winding canónico", () => {
    // El caso REAL de scouting (Isaac 2026-07-12): cámara desde las bandas
    // (líneas largas), cancha completa, red vertical al centro.
    // 1) rotación, no reflexión
    const p00 = courtPointUV(false, 40, 0, 0, "lateral");
    const p10 = courtPointUV(false, 40, 1, 0, "lateral");
    const p01 = courtPointUV(false, 40, 0, 1, "lateral");
    const ds = [p10[0] - p00[0], p10[1] - p00[1]];
    const dt = [p01[0] - p00[0], p01[1] - p00[1]];
    expect(ds[0] * dt[1] - ds[1] * dt[0]).toBeGreaterThan(0);
    // 2) la red (s=1/2) cae a media profundidad del espacio-cancha (y=ch/2)
    expect(courtPointUV(false, 40, 0.5, 0, "lateral")[1]).toBe(360); // 9m·40
    // 3) cal completo: winding canónico + net explícita
    const cal = buildCalibration({
      points: [
        { id: "cercana_izq", x: 0, y: 100 },
        { id: "cercana_der", x: 200, y: 100 },
        { id: "lejana_der", x: 200, y: 0 },
        { id: "lejana_izq", x: 0, y: 0 },
      ],
      frameShape: [110, 210],
      halfCourt: false,
      netSide: "lateral",
      videoReference: "lateral_completa.mp4",
      ppm: 40,
    });
    expect(pixelCornerOrder(false, "lateral")[0]).toBe("lejana_izq");
    expect(cal.pixel_corners[0]).toEqual([0, 0]);     // lejana_izq → TL
    expect(cal.pixel_corners[1]).toEqual([0, 100]);   // cercana_izq → TR
    expect(cal.net_side).toBe("lateral");
    expect(cal.net_y).toBe(9);                        // 18 m / 2, en metros
    expect(cal.court_size_m).toEqual([9, 18]);
    // 4) el catálogo lateral trae red y ataques donde el video los ve
    const ids = referencePoints(false, "lateral").map((p) => p.id);
    expect(ids).toContain("central_cerca");
    expect(ids).toContain("ataque_izq_cerca");
  });

  test("net_y histórico se conserva con red cercana", () => {
    const cal = buildCalibration({
      points: [
        { id: "cercana_izq", x: 0, y: 100 },
        { id: "cercana_der", x: 100, y: 100 },
        { id: "lejana_der", x: 100, y: 0 },
        { id: "lejana_izq", x: 0, y: 0 },
      ],
      frameShape: [110, 110],
      halfCourt: true,
      netSide: "near",
      ppm: 40,
    });
    expect(cal.net_y).toBe(9);
  });
});

describe("constantes", () => {
  test("CORNER_NAMES y CORNER_LABELS tienen 4 entradas alineadas", () => {
    expect(CORNER_NAMES).toHaveLength(4);
    expect(CORNER_LABELS).toHaveLength(4);
    expect(CORNER_NAMES[0]).toBe("cercana_izq");
  });
});
