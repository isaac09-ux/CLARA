// Puente MIRA → CLARA: recibe el cal.json del calibrador y lo escribe DIRECTO
// al disco, en la ruta que CLARA pasó por env (CLARA_CAL_OUT). Así no hay que
// descargar el archivo y moverlo a mano — CLARA lo detecta y sigue al análisis.
// Solo activo cuando CLARA lanzó MIRA (`python src/clara.py --ui`); en el modo
// web normal (Vercel) no hay CLARA_CAL_OUT y responde 503.
import { writeFileSync } from "fs";

export const dynamic = "force-dynamic";

export async function POST(req) {
  const out = process.env.CLARA_CAL_OUT;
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
  return Response.json({ ok: true, path: out });
}
