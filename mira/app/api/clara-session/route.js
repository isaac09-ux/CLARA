// Informa al calibrador si esta instancia de MIRA fue lanzada por CLARA
// (`python src/clara.py --ui`). Si lo fue, el front auto-carga el frame que
// CLARA extrajo y muestra el botón "Guardar en CLARA". En el modo web normal
// (sin CLARA), responde { active: false } y MIRA se comporta como siempre.
export const dynamic = "force-dynamic";

export async function GET() {
  const calOut = process.env.CLARA_CAL_OUT;
  if (!calOut) return Response.json({ active: false });
  // Galería de frames repartidos que clara.py publicó en public/clara/frames
  // (para cambiar a un frame limpio sin cargar el video al navegador).
  let frames = [];
  try {
    frames = JSON.parse(process.env.CLARA_FRAMES_JSON || "[]");
  } catch {
    frames = [];
  }
  return Response.json({
    active: true,
    calOut,
    frameUrl: process.env.CLARA_FRAME_URL || null,
    videoRef: process.env.CLARA_VIDEO_REF || "video.mp4",
    halfCourt: process.env.CLARA_HALF_COURT === "1",
    netSide: ["near", "far", "left", "right"].includes(
      process.env.CLARA_NET_SIDE
    )
      ? process.env.CLARA_NET_SIDE
      : "far",
    frames,
  });
}
