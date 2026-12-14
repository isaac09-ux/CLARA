// Informa al calibrador si esta instancia de MIRA fue lanzada por CLARA
// (`python src/clara.py --ui`). Si lo fue, el front auto-carga el frame que
// CLARA extrajo y muestra el botón "Guardar en CLARA". En el modo web normal
// (sin CLARA), responde { active: false } y MIRA se comporta como siempre.
import { readClaraSession } from "@/lib/clara-session";

export const dynamic = "force-dynamic";

export async function GET() {
  return Response.json(readClaraSession() || { active: false });
}
