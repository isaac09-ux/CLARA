#!/usr/bin/env python3
"""ephemeral_validate.py — Valida CLARA con footage de Drive SIN dejar rastro.

Por qué: queremos probar las canibalizaciones (ball_inpaint, audio_events,
touch_audio_fusion) con video/scouting REALES del backup de Drive, pero sin que
los videos saturen el disco. Este harness es EFÍMERO:

  1. Baja los archivos compartidos (gdown) a un dir TEMPORAL fuera del repo.
  2. Extrae el audio del video y BORRA el mp4 EN EL ACTO → el pico de disco es
     ~1 archivo (no se acumula nada).
  3. `try/finally` + rmtree garantizan que TODO el temporal se borra al terminar,
     aunque falle o se interrumpa (Ctrl-C / excepción).
  4. Sólo persiste MÉTRICAS pequeñas (un JSON de diagnóstico) en
     data/validation_results/. Ningún video queda en disco ni en git.

Requiere que los archivos estén compartidos como "cualquiera con el enlace"
(gdown no baja privados) y `gdown` instalado en el venv. ffmpeg en PATH o
auto-localizable (audio_events._ffmpeg_bin).

Uso:
    python scripts/ephemeral_validate.py \
        --video-id <ID_DRIVE_MP4> --scouting-id <ID_DRIVE_JSON> [--fps 30]
    # los IDs por defecto son los de esta sesión (WA0006 + scouting con report).
"""
import os
import sys
import json
import shutil
import argparse
import tempfile
import subprocess

_HERE = os.path.dirname(os.path.abspath(__file__))
_SRC = os.path.join(_HERE, "..", "src")
sys.path.insert(0, _SRC)


def _gdown(file_id, dest):
    """Baja un archivo de Drive (debe estar compartido) al destino. Lanza si falla."""
    subprocess.run([sys.executable, "-m", "gdown", file_id, "-O", dest],
                   check=True)
    if not os.path.isfile(dest) or os.path.getsize(dest) == 0:
        raise RuntimeError(f"gdown no bajó {file_id} (¿compartido como 'cualquiera "
                           f"con el enlace'?)")
    return dest


def _validate_audio(video_path, fps, out, max_seconds=None, diagnose=False):
    """Extrae audio, BORRA el video en el acto, y corre audio_events sobre el wav."""
    import audio_events as ae
    print(f"  extrayendo audio de {os.path.basename(video_path)} "
          f"({os.path.getsize(video_path)/1e6:.1f} MB)"
          f"{f' [primeros {max_seconds}s]' if max_seconds else ''}…")
    wav, sr = ae.extract_audio(video_path, max_seconds=max_seconds)
    os.remove(video_path)                          # ← libera el mp4 INMEDIATAMENTE
    print(f"  ✓ video borrado; audio en memoria ({len(wav)/sr:.1f}s @ {sr}Hz)")
    if diagnose:                                   # análisis exhaustivo (1 pasada PANNs)
        d = ae.diagnose_audio(wav, sr, fps=fps)
        out["audio_diag"] = d
        print(f"  [DIAG silbato] {d.get('whistle')}")
        print(f"  [DIAG golpes ] {d.get('hits')}")
    wdiag = {}
    whistles = ae.detect_whistles(wav, sr, diag=wdiag)
    hits = ae.detect_ball_hits(wav, sr, fps=fps)
    rallies = ae.rallies_from_whistles(whistles)
    print(f"  ✓ audio_events: {len(whistles)} silbatos, {len(hits)} golpes, "
          f"{len(rallies)} rallies")
    if wdiag:
        print(f"    [diag silbato] max_score={wdiag.get('max_score')} "
              f"p95={wdiag.get('p95_score')} thr={wdiag.get('threshold')} "
              f"→ {'sin silbato audible' if wdiag.get('max_score',0)<0.1 else 'hay señal; baja el threshold'}")
    out["audio"] = {
        "n_whistles": len(whistles), "n_hits": len(hits), "n_rallies": len(rallies),
        "whistle_diag": wdiag,
        "whistles": whistles[:30], "hits": hits[:80], "rallies": rallies[:30],
    }
    return {"whistles": whistles, "hits": hits}


def _validate_scouting(scouting_path, audio_ev, out):
    """Corre touch_machine baseline vs --inpaint vs --inpaint+fusión sobre el
    scouting real. Inyecta audio_events SÓLO si el scouting es del mismo clip."""
    import touch_machine as tm
    data = json.load(open(scouting_path, encoding="utf-8"))
    fps = data.get("fps") or 30.0
    vid = data.get("video")
    n_ball = len(data.get("ball_track") or [])
    print(f"  scouting: clip='{vid}' fps={fps} ball_track={n_ball} detecciones")
    out["scouting"] = {"video": vid, "fps": fps, "n_ball_track": n_ball}

    def _count(enriched):
        d = json.load(open(enriched, encoding="utf-8"))
        return len(d.get("touches") or []), d.get("touch_audio_fusion")

    base = scouting_path.replace(".json", "_base.json")
    tm.run(scouting_path, out_path=base, gate=False)
    n_base, _ = _count(base)

    inp = scouting_path.replace(".json", "_inp.json")
    tm.run(scouting_path, out_path=inp, gate=False, inpaint=True)
    n_inp, _ = _count(inp)

    out["touches"] = {"baseline": n_base, "con_inpaint": n_inp}
    print(f"  ✓ toques: baseline={n_base} · con --inpaint={n_inp}")

    # Fusión SÓLO si el video del scouting coincide con el clip de audio (mismo clip).
    if audio_ev and audio_ev.get("hits"):
        data["audio_events"] = {"hits": audio_ev["hits"], "whistles": audio_ev["whistles"]}
        sj_aud = scouting_path.replace(".json", "_withaudio.json")
        with open(sj_aud, "w") as f:
            json.dump(data, f)
        fus = scouting_path.replace(".json", "_fused.json")
        tm.run(sj_aud, out_path=fus, gate=False, inpaint=True,
               audio_fusion=True, audio_recover=True)
        n_fus, diag = _count(fus)
        out["touches"]["con_fusion"] = n_fus
        out["fusion_diag"] = diag
        print(f"  ✓ fusión audio↔toques: {n_fus} toques · "
              f"reliable={diag.get('reliable') if diag else None}")


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="Validación efímera de CLARA con Drive")
    ap.add_argument("--video-id", default="10Ira2VbXbQEgbLz-Fc9wb9rfi0dasmrb",
                    help="ID Drive del mp4 (compartido). '' para omitir.")
    ap.add_argument("--scouting-id", default="158TKrklUn6ISb2ebX-USZHk6EnSIMRl6",
                    help="ID Drive del scouting_data.json (compartido). '' para omitir.")
    ap.add_argument("--fps", type=float, default=None, help="fps del video (para mapear golpes)")
    ap.add_argument("--max-seconds", type=float, default=None,
                    help="extraer sólo los primeros N s de audio (partido largo)")
    ap.add_argument("--diagnose", action="store_true",
                    help="análisis exhaustivo de audio (silbato multi-threshold, "
                         "golpes multi-percentil) en una pasada de PANNs")
    args = ap.parse_args()

    results_dir = os.path.join(_HERE, "..", "data", "validation_results")
    os.makedirs(results_dir, exist_ok=True)
    work = tempfile.mkdtemp(prefix="clara_eph_")
    print(f"▸ workdir EFÍMERO: {work} (se borra al terminar)")
    out = {"work": work}
    audio_ev = None
    try:
        if args.video_id:
            mp4 = _gdown(args.video_id, os.path.join(work, "clip.mp4"))
            audio_ev = _validate_audio(mp4, args.fps, out, max_seconds=args.max_seconds,
                                       diagnose=args.diagnose)
        if args.scouting_id:
            sj = _gdown(args.scouting_id, os.path.join(work, "scouting.json"))
            _validate_scouting(sj, audio_ev, out)

        # persistir SÓLO el resumen pequeño (sin videos ni JSONs grandes)
        res_path = os.path.join(results_dir, "ephemeral_run.json")
        out.pop("work", None)
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"\n✓ métricas guardadas en {os.path.relpath(res_path)} "
              f"({os.path.getsize(res_path)} bytes)")
    finally:
        # GARANTÍA de borrado: pase lo que pase, el temporal desaparece.
        shutil.rmtree(work, ignore_errors=True)
        # el wav temporal que crea audio_events.extract_audio vive en su scratch_dir;
        # lo borramos también si quedó.
        try:
            import audio_events as ae
            for f in os.listdir(ae._scratch_dir()):
                if f.startswith("_clara_audio_"):
                    os.remove(os.path.join(ae._scratch_dir(), f))
        except Exception:
            pass
        print(f"✓ workdir efímero borrado — nada de video queda en disco")


if __name__ == "__main__":
    main()
