// Informa al calibrador si esta instancia de MIRA fue lanzada por CLARA
// (`python src/clara.py --ui`). Si lo fue, el front auto-carga el frame que
// CLARA extrajo y muestra el botón "Guardar en CLARA". En el modo web normal
// (sin CLARA), responde { active: false } y MIRA se comporta como siempre.
export const dynamic = "force-dynamic";

export async function GET() {
  const calOut = process.env.CLARA_CAL_OUT;
  if (!calOut) return Response.json({ active: false });
  return Response.json({
    active: true,
    calOut,
    frameUrl: process.env.CLARA_FRAME_URL || null,
    videoRef: process.env.CLARA_VIDEO_REF || "video.mp4",
    halfCourt: process.env.CLARA_HALF_COURT === "1",
  });
}
