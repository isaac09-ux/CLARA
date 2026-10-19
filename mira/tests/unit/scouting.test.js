/**
 * @jest-environment node
 *
 * La gramática de decisión del scout (lib/scouting.js). Las tablas vienen de
 * ovscout2 (MIT); estos tests fijan que la reimplementación dice lo mismo que
 * el original y que nunca se inventa una evaluación.
 */
import {
  TABLA_COMPUESTOS,
  SIMBOLOS_GANADORES,
  evaluacionCompuesta,
  resultadoDelToque,
  fundamentoSugerido,
  accionDeTecla,
  propuesta,
  dorsalTecleado,
  codigoDV,
  REJILLA_ZONAS,
  destinoDelDigito,
} from "@/lib/scouting";

describe("tabla de compuestos (ovscout2 ov_default_compound_table)", () => {
  test("tiene las 21 filas del original, 15 por defecto", () => {
    expect(TABLA_COMPUESTOS).toHaveLength(21);
    expect(TABLA_COMPUESTOS.filter((f) => f.porDefecto)).toHaveLength(15);
  });

  test.each([
    ["#", "="],   // ace → recepción en error
    ["+", "-"],
    ["!", "!"],
    ["/", "/"],
    ["-", "#"],   // ambigua en el original (# o +): se propone la primera
  ])("saque %s implica recepción %s", (saque, recepcion) => {
    expect(evaluacionCompuesta(
      { fundamento: "S", evaluacion: saque, equipo: "*" },
      { fundamento: "R", equipo: "a" })).toBe(recepcion);
  });

  test.each([
    ["/", "#"],   // ataque bloqueado → bloqueo punto
    ["#", "="],
    ["+", "-"],
    ["-", "+"],
    ["!", "!"],
  ])("ataque %s implica bloqueo %s", (ataque, bloqueo) => {
    expect(evaluacionCompuesta(
      { fundamento: "A", evaluacion: ataque, equipo: "a" },
      { fundamento: "B", equipo: "*" })).toBe(bloqueo);
  });

  test("ataque→defensa NO se deduce sola (no es por defecto en ovscout2)", () => {
    expect(evaluacionCompuesta(
      { fundamento: "A", evaluacion: "+", equipo: "a" },
      { fundamento: "D", equipo: "*" })).toBeNull();
  });

  test("no hay compuesto dentro del MISMO equipo", () => {
    // un saque y su recepción son de equipos contrarios por definición
    expect(evaluacionCompuesta(
      { fundamento: "S", evaluacion: "+", equipo: "*" },
      { fundamento: "R", equipo: "*" })).toBeNull();
  });

  test("sin evaluación previa no se deduce nada", () => {
    expect(evaluacionCompuesta(
      { fundamento: "S", evaluacion: null, equipo: "*" },
      { fundamento: "R", equipo: "a" })).toBeNull();
  });
});

describe("símbolos ganadores (cadena estándar de Data Volley)", () => {
  test("12 cierres, idénticos a los que LUCIA lee de [3WINNINGSYMBOLS]", () => {
    expect(SIMBOLOS_GANADORES).toHaveLength(12);
  });
  test.each([
    ["S", "#", "W"], ["S", "=", "L"], ["A", "#", "W"], ["A", "/", "L"],
    ["B", "#", "W"], ["R", "=", "L"], ["E", "=", "L"],
    ["S", "+", null], ["A", "-", null], ["R", "#", null],
    // donde la cadena estándar difiere de ovscout2: D= NO cierra, E/ SÍ
    ["D", "=", null], ["E", "/", "L"],
  ])("%s%s → %s", (f, e, r) => {
    expect(resultadoDelToque(f, e)).toBe(r);
  });
});

describe("secuencia sugerida", () => {
  test("el rally empieza con saque", () => {
    expect(fundamentoSugerido(null)).toBe("S");
  });
  test("S→R→E→A→D→E", () => {
    expect(fundamentoSugerido({ fundamento: "S", evaluacion: "+" })).toBe("R");
    expect(fundamentoSugerido({ fundamento: "R", evaluacion: "-" })).toBe("E");
    expect(fundamentoSugerido({ fundamento: "E", evaluacion: "+" })).toBe("A");
    expect(fundamentoSugerido({ fundamento: "A", evaluacion: "+" })).toBe("D");
    expect(fundamentoSugerido({ fundamento: "D", evaluacion: "+" })).toBe("E");
  });
  test("si el toque anterior cerró el rally, lo siguiente es un saque", () => {
    expect(fundamentoSugerido({ fundamento: "A", evaluacion: "#" })).toBe("S");
    expect(fundamentoSugerido({ fundamento: "S", evaluacion: "=" })).toBe("S");
  });
});

describe("teclado estilo Data Volley", () => {
  test("letras de fundamento y símbolos de evaluación literales", () => {
    expect(accionDeTecla("A")).toEqual({ tipo: "fundamento", valor: "A" });
    expect(accionDeTecla("#")).toEqual({ tipo: "evaluacion", valor: "#" });
    expect(accionDeTecla("=")).toEqual({ tipo: "evaluacion", valor: "=" });
    expect(accionDeTecla("Enter")).toEqual({ tipo: "confirmar" });
    expect(accionDeTecla("x")).toEqual({ tipo: "rechazar" });
    expect(accionDeTecla("ArrowRight")).toEqual({ tipo: "siguiente" });
    expect(accionDeTecla("q")).toBeNull();
  });
});

describe("propuesta", () => {
  test("tras un saque + propone recepción -", () => {
    expect(propuesta({ fundamento: "S", evaluacion: "+", equipo: "*" }, { equipo: "a" }))
      .toEqual({ fundamento: "R", evaluacion: "-" });
  });
  test("NUNCA inventa una evaluación sin compuesto", () => {
    // tras una recepción, el acomodo no tiene compuesto: la evaluación queda
    // vacía y, si nadie la pone, el .dvw dice `~`
    expect(propuesta({ fundamento: "R", evaluacion: "+", equipo: "a" }, { equipo: "a" }))
      .toEqual({ fundamento: "E", evaluacion: null });
  });
});

describe("equipo y dorsal como en un código Data Volley", () => {
  test("* local, a visita (minúscula: la A mayúscula es ataque)", () => {
    expect(accionDeTecla("*")).toEqual({ tipo: "equipo", valor: "*" });
    expect(accionDeTecla("a")).toEqual({ tipo: "equipo", valor: "a" });
    expect(accionDeTecla("A")).toEqual({ tipo: "fundamento", valor: "A" });
  });
  test("dígitos arman el dorsal a dos cifras", () => {
    expect(accionDeTecla("7")).toEqual({ tipo: "digito", valor: "7" });
    let b = dorsalTecleado("", "0"); b = dorsalTecleado(b.buffer, "7");
    expect(b.dorsal).toBe(7);
    b = dorsalTecleado(b.buffer, "1");          // tercer dígito: se queda con los 2 últimos
    expect(b).toEqual({ buffer: "71", dorsal: 71 });
  });
  test("codigoDV escribe lo que se sabe y ~ en lo que falta", () => {
    expect(codigoDV({ equipo: "a", dorsal: 7, fundamento: "R", evaluacion: "-" })).toBe("a07R~-");
    expect(codigoDV({ equipo: "*", dorsal: null, fundamento: "E", evaluacion: null })).toBe("*00E~~");
    expect(codigoDV({ equipo: null, dorsal: null, fundamento: null, evaluacion: null })).toBe("?00~~~");
  });
});

describe("cierres con compuesto: el tiempo decide si sigue el rally", () => {
  const ace = { fundamento: "S", evaluacion: "#", equipo: "*" };
  test("tras un ace, un toque PEGADO es la recepción fallida (R=)", () => {
    expect(propuesta(ace, { equipo: "a" }, 1.2)).toEqual({ fundamento: "R", evaluacion: "=" });
  });
  test("tras un ace, un toque LEJANO es el siguiente saque", () => {
    expect(propuesta(ace, { equipo: "*" }, 14)).toEqual({ fundamento: "S", evaluacion: null });
  });
  test("sin tiempo conocido, un cierre propone saque (conservador)", () => {
    expect(fundamentoSugerido(ace, null)).toBe("S");
  });
  test("un hueco largo a media secuencia también abre rally nuevo", () => {
    expect(fundamentoSugerido({ fundamento: "E", evaluacion: "+" }, 12)).toBe("S");
  });
});

describe("zonas", () => {
  test("la canchita va como la ve la jugadora: red arriba, 4-3-2 / 7-8-9 / 5-6-1", () => {
    expect(REJILLA_ZONAS).toEqual([[4, 3, 2], [7, 8, 9], [5, 6, 1]]);
  });
  test("dígito: dorsal antes del fundamento, zona después", () => {
    expect(destinoDelDigito(false, "7")).toBe("dorsal");
    expect(destinoDelDigito(true, "4")).toBe("zona");
    expect(destinoDelDigito(true, "0")).toBe("dorsal");    // no hay zona 0
  });
});
