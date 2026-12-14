// Puente MIRA → CLARA: recibe el cal.json del calibrador y lo escribe DIRECTO
// al disco, en la ruta que CLARA pasó por env (CLARA_CAL_OUT). Así no hay que
// descargar el archivo y moverlo a mano — CLARA lo detecta y sigue al análisis.
// Activo con CLARA_CAL_OUT o una sesión local preparada en .clara-session.json.
// Sin una sesión local del motor responde 503.
import { writeFileSync } from "fs";
import { readClaraSession } from "@/lib/clara-session";
import { requestCoachPilot } from "@/lib/coach-pilot";

export const dynamic = "force-dynamic";

export async function POST(req) {
  const session = readClaraSession();
  const out = session?.calOut;
  if (!out) {
    return Response.json(
      { error: "No hay sesión de CLARA activa (CLARA_CAL_OUT no seteado)." },
      { status: 503 }
    );
  }
  let cal;
  try {
    cal = await req.json();
  } catch {
    return Response.json({ error: "JSON inválido." }, { status: 400 });
  }
  try {
    writeFileSync(out, JSON.stringify(cal, null, 2), "utf-8");
  } catch (e) {
    return Response.json(
      { error: `No pude escribir ${out}: ${e.message}` },
      { status: 500 }
    );
  }
  if (session.coachPilot) {
    try {
      await requestCoachPilot();
    } catch (e) {
      return Response.json({ error: "La cancha se guardó, pero CLARA no pudo iniciar: " + e.message },
        { status: 503 });
    }
  }
  return Response.json({ ok: true, path: out });
}
