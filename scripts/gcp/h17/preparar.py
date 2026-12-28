"""Prepara el ensayo aislado. Implementado por OpenAI Codex."""
from pathlib import Path
import sys

source, dest = map(Path, sys.argv[1:])
gcp = source / "scripts" / "gcp"
script = (gcp / "startup_clara.sh").read_text()
setup = script[script.index("# Verificar libnvidia-encode.so.1"):script.index("# 4. Cargar secretos")]
if "nvidia-ctk" not in setup or "secrets versions" in setup:
    raise RuntimeError("El arranque de NVIDIA cambió")
worker = Path(__file__).with_name("worker.sh").read_text()
worker = worker.replace("# H17_MEDIR", Path(__file__).with_name("arranque.py").read_text())
(dest / "worker.sh").write_text(worker.replace("# GPU_DOCKER_SETUP", setup))
config = source / "cloudbuild.yaml"
build = config.read_text().replace("clara:${_BASE_TAG}", "clara@${_BASE_TAG}")
if "clara@${_BASE_TAG}" not in build:
    raise RuntimeError("Cambió la referencia de base-cu13")
config.write_text(build.rstrip() + '\n\ntimeout: "1800s"\n')
check = "\nRUN echo '08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d  /app/yolo26x-pose.pt' | sha256sum -c -\n"
gpu = gcp / "Dockerfile.deepocsort"
# ByteTrack no requiere el clasificador de ReID.
base = gpu.read_text()
runtime = Path(__file__).with_name("Dockerfile.l4").read_text()
end = base.index("ARG CLARA_TRACKING_REVISION")
gpu.write_text(runtime + "\n" + base[end:] + check
               + 'RUN PYTHONPATH=/app/src python -c "from google.cloud import storage; import clara, yolo_pipeline, jersey_id"\n')
