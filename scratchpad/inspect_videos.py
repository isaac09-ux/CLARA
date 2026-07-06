"""Inspeccion por clip de los videos de scouting.

Para cada video: metadata ffprobe (duracion, resolucion, fps, codec, audio)
+ hoja de contacto (grid de frames repartidos) para revisar encuadre/lado
antes de correr auto-cal y scouting.

Uso:
    python scratchpad/inspect_videos.py [videos...]
    (sin args: toma data/videos/*.mp4)
"""
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "data" / "videos" / "inspect"


def ffprobe(path: Path) -> dict:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    if r.returncode != 0:
        raise RuntimeError(f"ffprobe fallo en {path.name}: {r.stderr.strip()}")
    return json.loads(r.stdout)


def resumen(path: Path, info: dict) -> dict:
    fmt = info["format"]
    v = next(s for s in info["streams"] if s["codec_type"] == "video")
    a = next((s for s in info["streams"] if s["codec_type"] == "audio"), None)
    dur = float(fmt["duration"])
    num, den = (int(x) for x in v["avg_frame_rate"].split("/"))
    fps = num / den if den else 0.0
    rot = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rot = int(sd["rotation"])
    return {
        "archivo": path.name,
        "dur_min": round(dur / 60, 1),
        "res": f'{v["width"]}x{v["height"]}',
        "rotacion": rot,
        "fps": round(fps, 2),
        "codec": v["codec_name"],
        "mbps": round(int(fmt["bit_rate"]) / 1e6, 1) if fmt.get("bit_rate") else None,
        "audio": f'{a["codec_name"]} {a.get("sample_rate", "?")}Hz' if a else "SIN AUDIO",
    }


def hoja_contacto(path: Path, dur_s: float, n: int = 12) -> Path:
    """Grid 4x3 de frames repartidos a lo largo del clip."""
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"{path.stem}_contacto.jpg"
    paso = dur_s / (n + 1)
    filtro = f"fps=1/{paso:.3f},scale=480:-1,tile=4x3"
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-skip_frame", "nokey", "-i", str(path),
         "-vf", filtro, "-frames:v", "1", "-q:v", "3", str(dest)],
        check=True, capture_output=True,
    )
    return dest


def main(argv: list[str]) -> None:
    videos = [Path(p) for p in argv] or sorted((REPO / "data" / "videos").glob("*.mp4"))
    if not videos:
        sys.exit("No hay videos que inspeccionar en data/videos/")
    filas = []
    for v in videos:
        info = ffprobe(v)
        r = resumen(v, info)
        try:
            r["contacto"] = str(hoja_contacto(v, float(info["format"]["duration"])))
        except subprocess.CalledProcessError as e:
            r["contacto"] = f"fallo: {e.stderr.decode(errors='replace').strip()}"
        filas.append(r)
        print(json.dumps(r, ensure_ascii=False))
    (OUT / "resumen.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "resumen.json").write_text(json.dumps(filas, indent=2, ensure_ascii=False))
    print(f"\nResumen: {OUT / 'resumen.json'}")


if __name__ == "__main__":
    main(sys.argv[1:])
