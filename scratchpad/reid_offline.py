"""Re-identificación de dorsales OFFLINE sobre un run ya procesado.

Para runs afectados por el bug de valid_persons (--identify sin --pose daba 0
dorsales en silencio; fix en clara.py 2026-07-06): repite SOLO la identidad
usando los bboxes ya guardados en raw_tracks.json + el video — sin repetir el
análisis completo (3.5 h) — e inyecta identity/roster al scouting_data.json
(y al *_enriched.json si existe).

Mejora sobre el pipeline en-línea: las observaciones van en orden de CALIDAD
(bbox grande + jugadora quieta primero, repartidas en el tiempo), así el
presupuesto max_obs_per_track se gasta en crops dorados y no en el huddle.

Uso:
    python scratchpad/reid_offline.py out/scout_134010 data/videos/20260705_134010_sdr.mp4
"""
import json
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import device_utils  # noqa: E402
device_utils.enable_utf8_stdout()
from jersey_id import JerseyIdentifier  # noqa: E402

MIN_SAMPLES_TRACK = 100   # tracks más cortos no aportan perfil útil
MAX_OBS_TRACK = 24        # candidatos por track (el identifier corta antes si resuelve)
GAP_MIN_S = 1.0           # separación mínima entre candidatos (diversidad temporal)


def candidatos(ss, fps):
    """Top crops por calidad: grandes y quietos, repartidos en el tiempo."""
    scored = []
    for i, s in enumerate(ss):
        bb = s["bbox"]
        h = bb[3] - bb[1]
        lado = min(bb[2] - bb[0], h) * 0.5
        if lado < 30:
            continue
        if i > 0:
            mov = ((s["court_x"] - ss[i-1]["court_x"]) ** 2 +
                   (s["court_y"] - ss[i-1]["court_y"]) ** 2) ** 0.5
        else:
            mov = 9.9
        scored.append((h - 120.0 * min(mov, 2.0), s["frame"], bb))
    scored.sort(key=lambda x: -x[0])
    sel, usados = [], []
    gap = GAP_MIN_S * fps
    for sc, fr, bb in scored:
        if any(abs(fr - u) < gap for u in usados):
            continue
        sel.append((fr, bb))
        usados.append(fr)
        if len(sel) >= MAX_OBS_TRACK:
            break
    return sel


def main():
    out_dir = Path(sys.argv[1])
    video = sys.argv[2]
    rt = json.loads((out_dir / "raw_tracks.json").read_text())
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    # Solo los tracks FINALES del scouting (post-cosido): gastar OCR en
    # tracklets crudos que luego se fusionaron es puro desperdicio.
    scouting = json.loads((out_dir / "scouting_data.json").read_text())
    finales = {str(t["id"]) for t in scouting.get("tracks", [])}

    ident = JerseyIdentifier(engine="cascade")
    t0 = time.time()
    tracks = {tid: ss for tid, ss in rt.items()
              if tid in finales and len(ss) >= MIN_SAMPLES_TRACK}
    print(f"[reid] {len(tracks)} tracks finales con >= {MIN_SAMPLES_TRACK} "
          f"muestras (de {len(rt)} crudos, {len(finales)} finales)")
    for k, (tid, ss) in enumerate(sorted(tracks.items(),
                                         key=lambda kv: -len(kv[1]))):
        sel = candidatos(ss, fps)
        for fr, bb in sel:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fr))
            ok, img = cap.read()
            if not ok:
                continue
            try:
                ident.observe(int(tid), img, bb)
            except Exception as e:
                print(f"[reid] ⚠ observe track {tid} f{fr}: {e}")
        print(f"[reid] {k+1}/{len(tracks)} track {tid}: {len(sel)} candidatos "
              f"({time.time()-t0:.0f}s)", flush=True)
    cap.release()

    ids = ident.resolve()
    con_num = {t: i for t, i in ids.items() if i.get("number") is not None}
    print(f"\n[reid] identidades con número: {len(con_num)}")
    for t, i in sorted(con_num.items(), key=lambda kv: -kv[1]["weight"]):
        print(f"  track {t}: #{i['number']} dominancia={i['confidence']} "
              f"peso={i['weight']} obs={i['votes']}")

    # Inyectar al scouting (y enriquecido) por tid
    for nombre in ("scouting_data.json", "scouting_data_enriched.json"):
        p = out_dir / nombre
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        n_asig = 0
        for t in d.get("tracks", []):
            i = ids.get(t["id"])
            if i:
                t["identity"] = i
                if i.get("number") is not None:
                    n_asig += 1
        d["roster_detected"] = sorted({i["number"] for i in con_num.values()})
        d["reid_offline"] = {"fecha": "2026-07-06", "con_numero": len(con_num)}
        p.write_text(json.dumps(d, indent=2, ensure_ascii=False))
        print(f"[reid] ✓ {nombre}: {n_asig} tracks con dorsal inyectado")


if __name__ == "__main__":
    main()
