"""Prepara el ensayo aislado. Implementado por OpenAI Codex."""
from pathlib import Path
import os
import sys

source, dest = map(Path, sys.argv[1:])
gcp = source / "scripts" / "gcp"
script = (gcp / "startup_clara.sh").read_text()
setup = script[script.index("# Verificar libnvidia-encode.so.1"):script.index("# 4. Cargar secretos")]
if "nvidia-ctk" not in setup or "secrets versions" in setup:
    raise RuntimeError("El arranque de NVIDIA cambió")
deep = os.getenv("H17_BUILD_DEEP") == "1"
worker = Path(__file__).with_name("worker.sh").read_text()
worker = worker.replace("# H17_MEDIR", Path(__file__).with_name("arranque.py").read_text())
(dest / "worker.sh").write_text(worker.replace("# GPU_DOCKER_SETUP", setup))
config = source / "cloudbuild.yaml"
build = config.read_text().replace("clara:${_BASE_TAG}", "clara@${_BASE_TAG}")
if "clara@${_BASE_TAG}" not in build:
    raise RuntimeError("Cambió la referencia de base-cu13")
config.write_text(build.rstrip() + '\n\ntimeout: "1800s"\n')
docker = gcp / "Dockerfile.tpu"
content = docker.read_text().replace("ultralytics>=8.4.254", "ultralytics==8.4.254")
if "ultralytics==8.4.254" not in content:
    raise RuntimeError("No se pudo fijar ultralytics")
# El ensayo no ejecuta análisis de audio ni embeddings de equipo.
start = content.index('        "transformers>=')
end = content.index('# Comprobar el enlace', start)
content = content[:start] + '        "google-cloud-storage>=2.16,<4" "google-genai>=1.0.0"\n\n' + content[end:]
if not deep:
    content = content.replace(" y yolo26x-cls.pt (ReID Deep OC-SORT)", "")
    start = content.index("; ", content.index("assert getattr(m, 'task', None) == 'pose'"))
    end = content.index("RUN mkdir", start)
    content = content[:start] + '"\n\n' + content[end:]
else:
    # Comprobar el mismo encoder y la asociación en la imagen CPU antes de pagar por la TPU.
    content += """
RUN echo 'ee88a0c71e9596cdfdbb71892725929cb4489b874d24fb581d20bffe79724386  /app/yolo26x-cls.pt' | sha256sum -c - \\
    && PYTHONPATH=/app/scripts/gcp:/app/src python -c "from check_deepocsort import check_encoder; from pathlib import Path; check_encoder(Path('/app/yolo26x-cls.pt'))"
"""
content += """
RUN python /app/lucia_pipeline.py --help >/dev/null\nRUN PYTHONPATH=/app/src python -c "from google.cloud import storage; import clara, yolo_pipeline, jersey_id, hybrid_coordinator"
"""
if "libgl1" not in content:
    content = content.replace("libglib2.0-0 ", "libglib2.0-0 libgl1 ")
check = "\nRUN echo '08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d  /app/yolo26x-pose.pt' | sha256sum -c -\n"
docker.write_text(content + check)
gpu = gcp / "Dockerfile.deepocsort"
# El worker de balón y el control ByteTrack no usan el clasificador de ReID.
base = gpu.read_text()
runtime = Path(__file__).with_name("Dockerfile.l4").read_text()
end = base.index("ARG CLARA_TRACKING_REVISION")
gpu.write_text(runtime + "\n" + base[end:] + check
               + "RUN python /app/src/hybrid_coordinator.py nvidia-worker --help >/dev/null\n"
               + 'RUN PYTHONPATH=/app/src python -c "from google.cloud import storage; import clara, yolo_pipeline, jersey_id"\n')
