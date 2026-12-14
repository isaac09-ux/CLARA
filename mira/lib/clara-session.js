// Sesión local del motor. Las variables de CLARA conservan precedencia;
// el archivo permite preparar una revisión sin reiniciar el servidor de MIRA.
import { readFileSync } from "fs";
import { isAbsolute, relative, resolve } from "path";

export function readClaraSession(env = process.env, cwd = process.cwd()) {
  let session;
  if (env.CLARA_CAL_OUT) {
    let frames = [];
    try { frames = JSON.parse(env.CLARA_FRAMES_JSON || "[]"); } catch {}
    session = { calOut: env.CLARA_CAL_OUT, frameUrl: env.CLARA_FRAME_URL,
      videoRef: env.CLARA_VIDEO_REF, halfCourt: env.CLARA_HALF_COURT === "1",
      netSide: env.CLARA_NET_SIDE, frames };
  } else {
    try {
      session = JSON.parse(readFileSync(resolve(cwd, ".clara-session.json"), "utf8"));
      if (typeof session.calOut !== "string") return null;
      const target = resolve(cwd, session.calOut);
      const rel = relative(resolve(cwd, "..", "out"), target);
      if (!rel || rel.startsWith("..") || isAbsolute(rel)) return null;
      session.calOut = target;
    } catch { return null; }
  }
  return { active: true, calOut: session.calOut, frameUrl: session.frameUrl || null,
    videoRef: session.videoRef || "video.mp4", halfCourt: Boolean(session.halfCourt),
    coachPilot: session.coachPilot === true,
    netSide: ["near", "far", "left", "right", "lateral", "esquina"].includes(session.netSide)
      ? session.netSide : "far", frames: Array.isArray(session.frames) ? session.frames : [] };
}
