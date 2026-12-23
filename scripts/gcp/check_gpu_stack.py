"""Verifica el runtime de inferencia de CLARA sin necesitar una GPU en Cloud Build."""

import os
from pathlib import Path
import subprocess
import sys


def check_cudnn_paths(cudnn, maps, ldd):
    # El driver lo monta NVIDIA al arrancar la VM. El resto debe venir en la imagen.
    missing = [
        line.strip() for line in ldd.splitlines()
        if "not found" in line and not line.lstrip().startswith(("libcuda.so", "libnvidia-"))
    ]
    if missing:
        raise RuntimeError(f"Libs CUDA/cuDNN faltantes en imagen: {missing}")

    # ldd solo ve los enlaces ELF. /proc/self/maps incluye los dlopen de este proceso.
    loaded = {
        Path(line.split()[-1]).resolve().parent for line in maps.splitlines()
        if "/libcudnn" in line and ".so.9" in line
    }
    linked = {
        Path(line.split("=>")[-1].split()[0]).resolve().parent for line in ldd.splitlines()
        if "libcudnn" in line and ".so.9" in line
    }
    if loaded != {cudnn} or linked != {cudnn}:
        raise RuntimeError(f"cuDNN esperado en {cudnn}, cargado desde {loaded}, ORT enlaza {linked}")


def check_gpu_stack(trt_pin):
    # Mismo orden y proceso que en la L4. Importar ORT a solas oculta conflictos de símbolos.
    import torch
    import tensorrt as trt
    import onnxruntime as ort
    import ctypes

    print("torch:", torch.__version__, "CUDA:", torch.version.cuda,
          "TensorRT:", trt.__version__, "ORT:", ort.__version__)
    if f"tensorrt=={trt.__version__}" != trt_pin:
        raise RuntimeError(f"El engine de la L4 requiere {trt_pin}, se encontró {trt.__version__}")
    if torch.version.cuda != "13.2" or ort.__version__ != "1.27.0":
        raise RuntimeError("Se requiere PyTorch con CUDA 13.2 y ONNX Runtime GPU 1.27.0")
    eps = ort.get_available_providers()
    print("ORT providers:", eps)
    if "CUDAExecutionProvider" not in eps:
        raise RuntimeError(f"CUDAExecutionProvider ausente: {eps}")

    # CPython expone RTLD_NOW en os en Linux. Resolver los símbolos al abrir cada biblioteca.
    ctypes.CDLL("libcudnn_cnn.so.9", mode=os.RTLD_NOW)
    ctypes.CDLL("libcudnn_graph.so.9", mode=os.RTLD_NOW)
    cudnn = Path(os.environ["CUDNN_LIB"]).resolve(strict=True)
    capi = Path(ort.__file__).resolve().parent / "capi"
    provider = capi / "libonnxruntime_providers_cuda.so"
    env = dict(os.environ, LD_LIBRARY_PATH=f"{capi}:{os.environ['LD_LIBRARY_PATH']}")
    ldd = subprocess.check_output(["ldd", str(provider)], text=True, env=env)
    print(ldd)
    check_cudnn_paths(cudnn, Path("/proc/self/maps").read_text(), ldd)

    import onnx
    import onnxslim  # noqa: F401
    print("ONNX:", onnx.__version__)


if __name__ == "__main__":
    check_gpu_stack(sys.argv[1])
