"""A/B en la misma L4. Acepta los argumentos de lucia_pipeline.py."""

import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _measure(path, group, wall_s, annotated):
    progress = _read(path / "progress.json")
    data = _read(path / "scouting_data.json")
    n = progress["total"]
    timing = progress["timing"]
    calls = timing["calls"]
    run = data["run"]
    params = data["run_signature"]["params"]
    if not (n > 0 and progress["phase"] == "done" and n == progress["frame"] == timing["frames"]
            == data["samples_processed"] == calls["vballnet"]
            and calls["yolo_track"] == math.ceil(n / group)
            and progress["vballnet_raw_sha256"]
            and progress["yolo_group_size"] == group
            and params.get("yolo_group_size", 1) == group):
        raise ValueError(f"{path}: cuadros o inferencias incompletos")
    if not (str(progress["yolo_device"]).startswith("cuda")
            and progress["yolo_fp16"] is data["yolo_half"]
            and progress["vballnet_providers"][:1] == ["CUDAExecutionProvider"]
            and progress["vballnet_dtype"] == "tensor(float)"
            and data["pose_model"] == "yolo26x-pose"
            and data["pose_mode"] == "yolo" and data["ball_detector"] == "vballnet"
            and params["stride"] == params["vballnet_stride"] == params.get("pose_stride", 1) == 1):
        raise ValueError(f"{path}: se requiere YOLO26x-pose y VballNet FP32 en CUDA, stride 1")
    if not data["tracks"] or not data["pose_stats"] or not data["ball_frames_oncourt"]:
        raise ValueError(f"{path}: sin evidencia suficiente de jugadoras, poses o balón")
    if annotated:
        import cv2
        video = cv2.VideoCapture(str(path / "annotated.mp4"))
        try:
            if int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != n:
                raise ValueError(f"{path}: video anotado incompleto")
        finally:
            video.release()
    summary = {
        "frames": n, "group": group, "imgsz": run["inference_resolution"],
        "cuda_graph": progress["yolo_cuda_graph"],
        "fps_loop": progress["fps_bucle"], "fps_final": n * 1000 / progress["elapsed_ms"],
        "fps_process": n / wall_s, "quality": data["quality_score"],
        "timing": timing, "annotation_s": progress["annotation_s"],
        "raw_sha256": _digest(path / "raw_tracks.json"),
        "vballnet_raw_sha256": progress["vballnet_raw_sha256"],
    }
    # Comparar TODA la salida analítica, incluso poses, geometría y trayectoria.
    # Omitir solo los identificadores, el tamaño de grupo y los tiempos.
    data.pop("timing")
    run.pop("run_id")
    run["modelos"]["deteccion"].pop("group_size", None)
    params.pop("yolo_group_size", None)
    data["run_signature"].pop("timestamp", None)
    return summary, data


def compare(reference, candidate):
    a, before = reference
    b, after = candidate
    changed = sorted(k for k in before.keys() | after.keys()
                     if k not in before or k not in after or before[k] != after[k])
    if a["raw_sha256"] != b["raw_sha256"]:
        changed.append("raw_tracks.json")
    if a["vballnet_raw_sha256"] != b["vballnet_raw_sha256"]:
        changed.append("vballnet_raw")
    if a["frames"] != b["frames"]:
        changed.append("frames")
    same = not changed
    return {
        "baseline": a, "candidate": b, "differences": changed,
        "exact_match": same, "speedup": b["fps_final"] / a["fps_final"],
        "passed": same and b["fps_final"] > 30.0,
    }


def main(argv):
    sys.path.insert(0, str(ROOT))
    import lucia_pipeline
    import torch

    args = lucia_pipeline._build_argparser().parse_args(argv)
    if not torch.cuda.is_available() or "L4" not in torch.cuda.get_device_name(0).split():
        raise SystemExit("Esta comparación requiere una NVIDIA L4.")
    group = args.yolo_group_size if args.yolo_group_size != 1 else 4
    if not 2 <= group <= 16 or args.ball_detector != "vballnet":
        raise SystemExit("Usa --ball-detector vballnet y grupos de 2 a 16 cuadros.")
    if (args.pose not in (None, "yolo")
            or Path(args.person_model or "yolo26x-pose.pt").name != "yolo26x-pose.pt"):
        raise SystemExit("La comparación exige --pose yolo con yolo26x-pose.pt.")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results = []
    for name, size in (("baseline", 1), ("candidate", group)):
        dest = out / name
        dest.mkdir(exist_ok=False)
        # Procesos nuevos para que el estado del tracker, el allocator y el
        # calentamiento sean independientes. Los dos leen el mismo archivo.
        cmd = [sys.executable, str(ROOT / "lucia_pipeline.py"), *argv,
               "--out", str(dest), "--skip-preprocess", "--no-vballnet-cache",
               "--stride", "1", "--vballnet-stride", "1", "--pose-stride", "1",
               "--yolo-group-size", str(size)]
        start = time.perf_counter()
        subprocess.run(cmd, check=True)
        results.append(_measure(dest, size, time.perf_counter() - start, not args.no_annotate))
    report = compare(*results)
    report["gpu"] = torch.cuda.get_device_name(0)
    payload = json.dumps(report, indent=2, allow_nan=False)
    (out / "benchmark.json").write_text(payload, encoding="utf-8")
    print(payload, flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
