"""Tests de la selección de dispositivo vendor-agnóstica (device_utils.py).

Sin GPU ni torch/onnxruntime reales: inyectamos módulos falsos en sys.modules
para simular cada hardware (Apple/Intel/AMD/NVIDIA/nada) y verificar que:
  - el acelerador correcto gana,
  - CPU SIEMPRE queda como último provider de ONNX (reparto iGPU+CPU),
  - el OpenVINO EP pide HETERO:GPU,CPU,
  - un install pelado (sin torch/ort) cae a CPU sin reventar.

Corre con:  pytest tests/test_device_utils.py   (o python -m unittest)
"""
import os
import sys
import types
import unittest
from contextlib import contextmanager
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import device_utils


def _fake_torch(cuda=False, mps=False, xpu=None):
    """Módulo torch falso. xpu=None simula un torch viejo sin atributo xpu.

    Registra las llamadas a set_num_threads en m._num_threads para que los tests
    de configure_cpu_threads verifiquen el conteo sin un torch real.
    """
    m = types.ModuleType("torch")
    m.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    m.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: mps))
    if xpu is not None:
        m.xpu = types.SimpleNamespace(is_available=lambda: xpu)
    m._num_threads = []
    m.set_num_threads = lambda n: m._num_threads.append(n)
    return m


class _FakeSessionOptions:
    """ort.SessionOptions falso: sólo guarda los atributos que CLARA fija."""
    def __init__(self):
        self.graph_optimization_level = None
        self.intra_op_num_threads = 0


def _fake_ort(providers):
    m = types.ModuleType("onnxruntime")
    m.get_available_providers = lambda: list(providers)
    m.__version__ = "0.0-fake"
    # API que usa make_ort_session_options (additivo: no afecta tests previos).
    m.GraphOptimizationLevel = types.SimpleNamespace(
        ORT_DISABLE_ALL=0, ORT_ENABLE_BASIC=1,
        ORT_ENABLE_EXTENDED=2, ORT_ENABLE_ALL=99)
    m.SessionOptions = _FakeSessionOptions
    return m


@contextmanager
def hardware(torch_mod="absent", ort_providers="absent", env=None):
    """Parchea sys.modules (torch/onnxruntime) y os.environ.

    torch_mod: 'absent' -> import torch falla; o un módulo falso.
    ort_providers: 'absent' -> import onnxruntime falla; o lista de EPs.
    """
    saved = {}
    for name, val in (("torch", torch_mod), ("onnxruntime", ort_providers)):
        saved[name] = sys.modules.get(name, "UNSET")
        if val == "absent":
            sys.modules[name] = None          # import -> ModuleNotFoundError
        elif name == "onnxruntime":
            sys.modules[name] = _fake_ort(val)
        else:
            sys.modules[name] = val
    env = env or {}
    # Limpia overrides que cambiarían el default para que el test sea hermético.
    clean = dict(os.environ)
    clean.pop("CLARA_DEVICE", None)
    clean.pop("CLARA_OPENVINO_DEVICE", None)
    clean.pop("CLARA_THREADS", None)
    clean.update(env)
    try:
        with mock.patch.dict(os.environ, clean, clear=True):
            yield
    finally:
        for name, prev in saved.items():
            if prev == "UNSET":
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev


class TestPickTorchDevice(unittest.TestCase):
    def test_cuda_wins(self):
        with hardware(torch_mod=_fake_torch(cuda=True, mps=True)):
            self.assertEqual(device_utils.pick_torch_device("auto"), "cuda")

    def test_mps_when_no_cuda(self):
        with hardware(torch_mod=_fake_torch(cuda=False, mps=True)):
            self.assertEqual(device_utils.pick_torch_device("auto"), "mps")

    def test_xpu_intel_igpu(self):
        with hardware(torch_mod=_fake_torch(cuda=False, mps=False, xpu=True)):
            self.assertEqual(device_utils.pick_torch_device("auto"), "xpu")

    def test_cpu_when_no_accelerator(self):
        with hardware(torch_mod=_fake_torch()):
            self.assertEqual(device_utils.pick_torch_device("auto"), "cpu")

    def test_cpu_when_no_torch(self):
        with hardware(torch_mod="absent"):
            self.assertEqual(device_utils.pick_torch_device("auto"), "cpu")

    def test_prefer_cpu_overrides_gpu(self):
        with hardware(torch_mod=_fake_torch(cuda=True)):
            self.assertEqual(device_utils.pick_torch_device("cpu"), "cpu")

    def test_prefer_explicit_unavailable_falls_to_cpu(self):
        with hardware(torch_mod=_fake_torch(cuda=False, mps=True)):
            # pedí cuda pero no hay -> cpu, no mps
            self.assertEqual(device_utils.pick_torch_device("cuda"), "cpu")

    def test_old_torch_without_xpu_attr(self):
        with hardware(torch_mod=_fake_torch(xpu=None)):
            self.assertEqual(device_utils.pick_torch_device("auto"), "cpu")


class TestOnnxProviders(unittest.TestCase):
    def test_no_ort_is_cpu(self):
        with hardware(ort_providers="absent"):
            providers, opts = device_utils.onnx_providers("auto")
            self.assertEqual(providers, ["CPUExecutionProvider"])
            self.assertIsNone(opts)

    def test_prefer_cpu(self):
        with hardware(ort_providers=["CUDAExecutionProvider",
                                     "CPUExecutionProvider"]):
            providers, opts = device_utils.onnx_providers("cpu")
            self.assertEqual(providers, ["CPUExecutionProvider"])

    def test_cpu_is_always_last(self):
        with hardware(ort_providers=["CUDAExecutionProvider",
                                     "CPUExecutionProvider"]):
            providers, _ = device_utils.onnx_providers("auto")
            self.assertEqual(providers,
                             ["CUDAExecutionProvider", "CPUExecutionProvider"])
            self.assertEqual(providers[-1], "CPUExecutionProvider")

    def test_priority_cuda_before_dml(self):
        with hardware(ort_providers=["DmlExecutionProvider",
                                     "CUDAExecutionProvider",
                                     "CPUExecutionProvider"]):
            providers, _ = device_utils.onnx_providers("auto")
            self.assertEqual(providers[0], "CUDAExecutionProvider")
            self.assertEqual(providers[-1], "CPUExecutionProvider")

    def test_openvino_requests_hetero_gpu_cpu(self):
        with hardware(ort_providers=["OpenVINOExecutionProvider",
                                     "CPUExecutionProvider"]):
            providers, opts = device_utils.onnx_providers("auto")
            self.assertEqual(providers,
                             ["OpenVINOExecutionProvider", "CPUExecutionProvider"])
            self.assertIsNotNone(opts)
            self.assertEqual(opts[0]["device_type"], "HETERO:GPU,CPU")
            self.assertEqual(opts[1], {})   # CPU sin opciones

    def test_openvino_env_override(self):
        with hardware(ort_providers=["OpenVINOExecutionProvider",
                                     "CPUExecutionProvider"],
                      env={"CLARA_OPENVINO_DEVICE": "MULTI:GPU,CPU"}):
            _, opts = device_utils.onnx_providers("auto")
            self.assertEqual(opts[0]["device_type"], "MULTI:GPU,CPU")

    def test_explicit_dml(self):
        with hardware(ort_providers=["DmlExecutionProvider",
                                     "CPUExecutionProvider"]):
            providers, opts = device_utils.onnx_providers("dml")
            self.assertEqual(providers,
                             ["DmlExecutionProvider", "CPUExecutionProvider"])
            self.assertIsNone(opts)   # sin device_type -> todas vacías -> None

    def test_explicit_unavailable_falls_back_to_any_gpu(self):
        # pedí cuda pero sólo hay DirectML -> usa el mejor GPU disponible (dml)
        with hardware(ort_providers=["DmlExecutionProvider",
                                     "CPUExecutionProvider"]):
            providers, _ = device_utils.onnx_providers("cuda")
            self.assertEqual(providers,
                             ["DmlExecutionProvider", "CPUExecutionProvider"])


class TestRtmlibBackend(unittest.TestCase):
    def test_intel_openvino(self):
        with hardware(torch_mod=_fake_torch(),
                      ort_providers=["OpenVINOExecutionProvider",
                                     "CPUExecutionProvider"]):
            dev, backend = device_utils.rtmlib_device_backend("auto")
            self.assertEqual((dev, backend), ("cpu", "openvino"))

    def test_cuda(self):
        with hardware(torch_mod=_fake_torch(cuda=True),
                      ort_providers=["CUDAExecutionProvider",
                                     "CPUExecutionProvider"]):
            dev, backend = device_utils.rtmlib_device_backend("auto")
            self.assertEqual((dev, backend), ("cuda", "onnxruntime"))

    def test_apple_mps(self):
        with hardware(torch_mod=_fake_torch(mps=True),
                      ort_providers=["CoreMLExecutionProvider",
                                     "CPUExecutionProvider"]):
            dev, backend = device_utils.rtmlib_device_backend("auto")
            self.assertEqual((dev, backend), ("mps", "onnxruntime"))

    def test_cpu_fallback(self):
        with hardware(torch_mod="absent", ort_providers="absent"):
            self.assertEqual(device_utils.rtmlib_device_backend("auto"),
                             ("cpu", "onnxruntime"))


_INTEL_GPU = {"vendor": "intel", "name": "Intel iGPU", "kind": "igpu"}


class TestForceGPU(unittest.TestCase):
    """`gpu` (y cuda/openvino/dml/...) EXIGEN GPU: error si todo cae a CPU."""

    def test_is_force_only_for_gpu_intents(self):
        for p in ("gpu", "cuda", "mps", "xpu", "openvino", "dml"):
            self.assertTrue(device_utils.is_force(p), p)
        for p in ("auto", "cpu", None):
            self.assertFalse(device_utils.is_force(p), p)

    def test_force_raises_when_everything_is_cpu(self):
        # iGPU Intel presente pero sin runtime (ni torch ni ort) -> todo CPU.
        with hardware(torch_mod=_fake_torch(), ort_providers="absent"):
            with mock.patch.object(device_utils, "detect_gpus",
                                   lambda: [_INTEL_GPU]):
                with self.assertRaises(device_utils.NoAcceleratorError) as cm:
                    device_utils.require_acceleration("gpu")
                # El mensaje dice QUÉ instalar para el hardware detectado.
                self.assertIn("onnxruntime-openvino", str(cm.exception))

    def test_force_raises_even_without_physical_gpu(self):
        with hardware(torch_mod=_fake_torch(), ort_providers="absent"):
            with mock.patch.object(device_utils, "detect_gpus", lambda: []):
                with self.assertRaises(device_utils.NoAcceleratorError):
                    device_utils.require_acceleration("cuda")

    def test_force_ok_when_torch_accel_present(self):
        with hardware(torch_mod=_fake_torch(cuda=True)):
            plan = device_utils.require_acceleration("gpu")   # no raise
            self.assertTrue(plan["any_gpu"])

    def test_force_ok_when_onnx_gpu_ep_present(self):
        with hardware(torch_mod=_fake_torch(),
                      ort_providers=["OpenVINOExecutionProvider",
                                     "CPUExecutionProvider"]):
            plan = device_utils.require_acceleration("gpu")   # no raise
            self.assertTrue(plan["onnx_on_gpu"])

    def test_auto_never_raises(self):
        with hardware(torch_mod=_fake_torch(), ort_providers="absent"):
            with mock.patch.object(device_utils, "detect_gpus",
                                   lambda: [_INTEL_GPU]):
                # auto degrada a CPU a propósito: jamás lanza (devuelve el plan).
                plan = device_utils.require_acceleration("auto")
                self.assertFalse(plan["any_gpu"])

    def test_cpu_never_raises(self):
        with hardware(torch_mod=_fake_torch(cuda=True)):
            device_utils.require_acceleration("cpu")   # no raise


class TestDetectAndPlan(unittest.TestCase):
    def test_detect_gpus_never_throws_and_is_list(self):
        self.assertIsInstance(device_utils.detect_gpus(), list)

    def test_install_hint_intel_is_openvino(self):
        _, cmd = device_utils.install_hint("intel")
        self.assertIn("onnxruntime-openvino", cmd)

    def test_plan_marks_missing_runtime(self):
        with hardware(torch_mod=_fake_torch(), ort_providers="absent"):
            with mock.patch.object(device_utils, "detect_gpus",
                                   lambda: [_INTEL_GPU]):
                plan = device_utils.acceleration_plan("auto")
                self.assertFalse(plan["any_gpu"])
                self.assertTrue(plan["missing_runtime"])

    def test_plan_any_gpu_true_with_accel(self):
        with hardware(torch_mod=_fake_torch(mps=True)):
            plan = device_utils.acceleration_plan("auto")
            self.assertTrue(plan["any_gpu"])
            self.assertFalse(plan["missing_runtime"])

    def test_describe_shows_install_hint_when_runtime_missing(self):
        with hardware(torch_mod="absent", ort_providers="absent"):
            with mock.patch.object(device_utils, "detect_gpus",
                                   lambda: [_INTEL_GPU]):
                text = device_utils.describe("auto")
                self.assertIn("onnxruntime-openvino", text)
                self.assertIn("Intel iGPU", text)


class TestNormalizeAndDescribe(unittest.TestCase):
    def test_env_sets_prefer(self):
        with hardware(env={"CLARA_DEVICE": "cpu"}):
            self.assertEqual(device_utils.normalize_prefer(None), "cpu")

    def test_explicit_arg_beats_env(self):
        with hardware(env={"CLARA_DEVICE": "cpu"}):
            self.assertEqual(device_utils.normalize_prefer("cuda"), "cuda")

    def test_describe_mentions_engines_and_warns_on_cpu(self):
        with hardware(torch_mod="absent", ort_providers="absent"):
            text = device_utils.describe("auto")
            self.assertIn("PyTorch", text)
            self.assertIn("ONNX", text)
            self.assertIn("CPU", text)   # aviso de "todo en CPU"


@contextmanager
def _inject_module(name, mod):
    """Inyecta (o ausenta con mod=None) un módulo en sys.modules y lo restaura."""
    saved = sys.modules.get(name, "UNSET")
    sys.modules[name] = mod      # None -> import lanza ModuleNotFoundError
    try:
        yield
    finally:
        if saved == "UNSET":
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = saved


class TestConfigureCpuThreads(unittest.TestCase):
    """Hilos de CPU: metric-safe (sólo reparten cómputo, no cambian salidas)."""

    def test_explicit_arg_sets_threads(self):
        t = _fake_torch()
        with hardware(torch_mod=t):
            n = device_utils.configure_cpu_threads(num_threads=5)
        self.assertEqual(n, 5)
        self.assertEqual(t._num_threads, [5])

    def test_env_var_used_when_no_arg(self):
        t = _fake_torch()
        with hardware(torch_mod=t, env={"CLARA_THREADS": "7"}):
            n = device_utils.configure_cpu_threads()
        self.assertEqual(n, 7)
        self.assertEqual(t._num_threads, [7])

    def test_explicit_arg_beats_env(self):
        t = _fake_torch()
        with hardware(torch_mod=t, env={"CLARA_THREADS": "7"}):
            n = device_utils.configure_cpu_threads(num_threads=3)
        self.assertEqual(n, 3)
        self.assertEqual(t._num_threads, [3])

    def test_default_is_positive_and_applied(self):
        t = _fake_torch()
        with hardware(torch_mod=t):
            n = device_utils.configure_cpu_threads()
        self.assertIsInstance(n, int)
        self.assertGreaterEqual(n, 1)
        self.assertEqual(t._num_threads, [n])   # se aplicó el conteo resuelto

    def test_no_torch_returns_none_and_no_throw(self):
        with hardware(torch_mod="absent"):
            self.assertIsNone(device_utils.configure_cpu_threads(4))

    def test_invalid_count_returns_none(self):
        t = _fake_torch()
        with hardware(torch_mod=t):
            self.assertIsNone(device_utils.configure_cpu_threads(0))
            self.assertIsNone(device_utils.configure_cpu_threads(-2))
            self.assertIsNone(device_utils.configure_cpu_threads("abc"))
        self.assertEqual(t._num_threads, [])    # nunca tocó set_num_threads


class TestOrtSessionOptions(unittest.TestCase):
    """SessionOptions por defecto: ORT_ENABLE_ALL + intra_op (metric-safe)."""

    def test_enables_all_graph_opt_and_threads(self):
        with hardware(ort_providers=["CPUExecutionProvider"]):
            import onnxruntime as fort
            so = device_utils.make_ort_session_options(num_threads=4)
            self.assertIsNotNone(so)
            self.assertEqual(so.graph_optimization_level,
                             fort.GraphOptimizationLevel.ORT_ENABLE_ALL)
            self.assertEqual(so.intra_op_num_threads, 4)

    def test_threads_from_env(self):
        with hardware(ort_providers=["CPUExecutionProvider"],
                      env={"CLARA_THREADS": "9"}):
            so = device_utils.make_ort_session_options()
        self.assertEqual(so.intra_op_num_threads, 9)

    def test_none_without_onnxruntime(self):
        with hardware(ort_providers="absent"):
            self.assertIsNone(device_utils.make_ort_session_options(4))


class TestTorchDirectmlDevice(unittest.TestCase):
    """iGPU AMD/APU vía torch-directml para la familia torch (ViT)."""

    @staticmethod
    def _fake_dml(available=True, dev="DML0"):
        m = types.ModuleType("torch_directml")
        m.is_available = lambda: available
        m.device = lambda: dev
        return m

    def test_returns_device_when_available(self):
        with _inject_module("torch_directml", self._fake_dml(True, "DML0")):
            self.assertEqual(device_utils.torch_directml_device("auto"), "DML0")
            self.assertEqual(device_utils.torch_directml_device("gpu"), "DML0")
            self.assertEqual(device_utils.torch_directml_device("dml"), "DML0")

    def test_none_when_unavailable(self):
        with _inject_module("torch_directml", self._fake_dml(available=False)):
            self.assertIsNone(device_utils.torch_directml_device("auto"))

    def test_none_when_module_absent(self):
        with _inject_module("torch_directml", None):
            self.assertIsNone(device_utils.torch_directml_device("auto"))

    def test_cpu_or_other_prefer_returns_none(self):
        # Aun con DML disponible, prefer cpu/cuda/mps NO debe usarlo.
        with _inject_module("torch_directml", self._fake_dml(True, "DML0")):
            self.assertIsNone(device_utils.torch_directml_device("cpu"))
            self.assertIsNone(device_utils.torch_directml_device("cuda"))
            self.assertIsNone(device_utils.torch_directml_device("mps"))


if __name__ == "__main__":
    unittest.main()
