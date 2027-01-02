// Variante de la toma de esquina del smoke. Se ejecuta en Cloud Shell con Node.
// El lanzador proporciona homography.js del mismo commit como módulo .mjs.
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
import { buildCalibration, invert3x3, projectPointFront } from "./mira-homography.mjs";

const raw = readFileSync(0);
const source = createHash("sha256").update(raw).digest("hex");
if (source !== process.argv[2]) throw new Error("Cambió la calibración original. Revisa las marcas.");
const cal = JSON.parse(raw);
const ids = ["cercana_izq", "cercana_der", "ataque_cerca_izq", "ataque_cerca_der",
             "ataque_lejos_izq", "ataque_lejos_der"];
const centers = ["fondo_cercano_medio", "fondo_lejano_medio"];
const marks = cal.marked_points ?? [];
const names = new Set(marks.map((m) => m.name));
if (marks.length !== 8 || names.size !== 8 || ![...ids, ...centers].every((id) => names.has(id))
    || cal.net_y !== 9 || cal.half_court !== false
    || cal.frame_shape?.[0] !== 1080 || cal.frame_shape?.[1] !== 1920) {
  throw new Error("Se requiere la vista de esquina completa con seis cruces y dos centros.");
}
const kept = marks.filter((m) => ids.includes(m.name));
const points = kept.map(({name, pixel}) => {
  if (!Array.isArray(pixel) || pixel.length !== 2 || !pixel.every(Number.isInteger)
      || pixel[0] < 0 || pixel[0] >= 1920 || pixel[1] < 0 || pixel[1] >= 1080) {
    throw new Error("Clic inválido en " + name);
  }
  return {id: name, x: pixel[0], y: pixel[1]};
});
const fit = buildCalibration({points, frameShape: cal.frame_shape, netSide: "esquina",
                              videoReference: cal.video_reference, ppm: cal.pixels_per_meter});
const toImage = invert3x3(fit.homography_matrix);
const errors = kept.map((m, i) => {
  const uv = fit.marked_points[i].court_px;
  if (JSON.stringify(uv) !== JSON.stringify(m.court_px)) {
    throw new Error("Coordenadas de cancha incompatibles en " + m.name);
  }
  const xy = projectPointFront(toImage, ...uv, null);
  if (!xy) throw new Error("Cruce no proyectable en " + m.name);
  return Math.hypot(xy[0] - m.pixel[0], xy[1] - m.pixel[1]);
});
const max = Math.max(...errors);
const rms = Math.sqrt(errors.reduce((a, b) => a + b*b, 0) / errors.length);
if (!Number.isFinite(max) || max > 12) throw new Error("Revisa las seis marcas antes de lanzar.");
console.error("Seis cruces · RMS " + rms.toFixed(2) + " px · máximo " + max.toFixed(2) + " px");
// Reemplazar solo la geometría. Conservar escala, red y filtros de personas.
const candidate = {
  ...cal,
  _comment: "CLARA · ensayo de seis cruces. Validación visual pendiente.",
  homography_matrix: fit.homography_matrix,
  pixel_corners: fit.pixel_corners,
  marked_points: fit.marked_points,
  reference_points: fit.reference_points,
  calibration_trial: { source_sha256: source, omitted_marks: centers },
};
process.stdout.write(JSON.stringify(candidate, null, 2) + "\n");
