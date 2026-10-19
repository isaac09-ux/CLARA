// Puente MIRA → disco para el scouting asistido: guarda las revisiones de
// toques que el humano confirma en /toques, para que LUCIA las convierta en un
// .dvw con fundamentos y evaluaciones REALES (no `~`).
//
// Escribe sólo bajo ../out/toques/<id>.confirmados.json — misma regla de
// contención que la sesión de calibración (lib/clara-session.js): nada fuera
// de out/. GET devuelve lo guardado para retomar una revisión a medias. En
// Vercel no hay disco escribible: 503, igual que save-cal sin sesión.
import { mkdirSync, readFileSync, writeFileSync } from "fs";
import { resolve } from "path";

export const dynamic = "force-dynamic";

const ID_VALIDO = /^[a-z0-9-]{1,64}$/;
const FUNDAMENTOS = new Set(["S", "R", "E", "A", "B", "D", "F"]);
const EVALUACIONES = new Set(["#", "+", "!", "-", "/", "="]);

export function rutaConfirmados(id, cwd = process.cwd()) {
  return resolve(cwd, "..", "out", "toques", `${id}.confirmados.json`);
}

/**
 * Valida una revisión ANTES de escribirla: una letra o símbolo fuera del
 * formato llegaría al .dvw y el oráculo no lo cazaría (valida tipos, no
 * gramática — medido el 2026-10-18). Devuelve el mensaje de error o null.
 */
export function errorDeRevision(t) {
  if (typeof t?.clave !== "string" || !Number.isInteger(t?.frame)) return "toque sin clave/frame";
  if (!["confirmado", "rechazado"].includes(t.estado)) return `estado inválido en ${t.clave}`;
  if (t.estado === "rechazado") return null;
  if (!FUNDAMENTOS.has(t.fundamento)) return `fundamento inválido en ${t.clave}`;
  if (t.evaluacion != null && !EVALUACIONES.has(t.evaluacion)) return `evaluación inválida en ${t.clave}`;
  if (t.equipo != null && !["*", "a"].includes(t.equipo)) return `equipo inválido en ${t.clave}`;
  if (t.dorsal != null && !(Number.isInteger(t.dorsal) && t.dorsal >= 0 && t.dorsal <= 99))
    return `dorsal inválido en ${t.clave}`;
  if (t.zona != null && !(Number.isInteger(t.zona) && t.zona >= 1 && t.zona <= 9))
    return `zona inválida en ${t.clave}`;
  return null;
}

export async function GET(req) {
  const id = new URL(req.url).searchParams.get("id") || "";
  if (!ID_VALIDO.test(id)) return Response.json({ error: "id inválido" }, { status: 400 });
  try {
    return Response.json(JSON.parse(readFileSync(rutaConfirmados(id), "utf-8")));
  } catch {
    return Response.json({ toques: [] });   // nada revisado todavía
  }
}

export async function POST(req) {
  if (process.env.VERCEL) {
    return Response.json({ error: "Sin disco local: el scouting asistido corre en tu compu." },
      { status: 503 });
  }
  let datos;
  try { datos = await req.json(); } catch {
    return Response.json({ error: "JSON inválido." }, { status: 400 });
  }
  if (!ID_VALIDO.test(datos?.id || "")) return Response.json({ error: "id inválido" }, { status: 400 });
  if (!Array.isArray(datos.toques)) return Response.json({ error: "faltan toques" }, { status: 400 });
  for (const t of datos.toques) {
    const error = errorDeRevision(t);
    if (error) return Response.json({ error }, { status: 400 });
  }
  const ruta = rutaConfirmados(datos.id);
  try {
    mkdirSync(resolve(ruta, ".."), { recursive: true });
    writeFileSync(ruta, JSON.stringify({ ...datos, guardado_el: new Date().toISOString() }, null, 2), "utf-8");
  } catch (e) {
    return Response.json({ error: `No pude escribir ${ruta}: ${e.message}` }, { status: 500 });
  }
  return Response.json({ ok: true, ruta, n: datos.toques.length });
}
