"""Tests de la selección de dispositivo vendor-agnóstica (device_utils.py).

POLÍTICA FIJA: no hay elección de dispositivo. El reparto iGPU+CPU es
obligatorio (`normalize_prefer` ignora argumento y entorno), pedir solo-CPU
ABORTA (`reject_cpu_only`) y, si no hay GPU, `require_acceleration` lanza.

Sin GPU ni torch/onnxruntime reales: inyectamos módulos falsos en sys.modules
para simular cada hardware (Apple/Intel/AMD/NVIDIA/nada) y verificar que:
  - el acelerador correcto gana (y la petición del usuario se ignora),
  - CPU SIEMPRE queda como último provider de ONNX (reparto iGPU+CPU),
  - el OpenVINO EP pide HETERO:GPU,CPU fijo (sin override de entorno),
  - solo-CPU (--device cpu / --no-gpu / CLARA_DEVICE=cpu) se rechaza.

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
    """Módulo torch falso. xpu=None simula un torch viejo sin atributo xpu."""
    m = types.ModuleType("torch")
    m.cuda = types.SimpleNamespace(is_available=lambda: cuda)
    m.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: mps))
    if xpu is not None:
        m.xpu = types.SimpleNamespace(is_available=lambda: xpu)
    return m


def _fake_ort(providers):
    m = types.ModuleType("onnxruntime")
    m.get_available_providers = lambda: list(providers)
    m.__version__ = "0.0-fake"
    return m


@contextmanager
def hardware(torch_mod="absent", ort_providers="absent", env=None,
             cpu="intel", zentorch=False):
    """Parchea sys.modules (torch/onnxruntime), os.environ y el CPU.

    torch_mod: 'absent' -> import torch falla; o un módulo falso.
    ort_providers: 'absent' -> import onnxruntime falla; o lista de EPs.
    cpu: fabricante de CPU simulado ('intel' por defecto para que las pruebas
         del veto solo-CPU sean herméticas; 'amd' activa la excepción AMD).
    zentorch: si zentorch_available() debe reportar True.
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
    clean.update(env)
    try:
        with mock.patch.dict(os.environ, clean, clear=True), \
             mock.patch.object(device_utils, "detect_cpu",
                               lambda: {"vendor": cpu,
                                        "brand": f"test-{cpu}-cpu"}), \
             mock.patch.object(device_utils, "zentorch_available",
                               lambda: zentorch):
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

    def test_cpu_request_is_ignored_uses_gpu(self):
        # No hay elección de dispositivo: pedir 'cpu' se IGNORA, gana la GPU.
        with hardware(torch_mod=_fake_torch(cuda=True)):
            self.assertEqual(device_utils.pick_torch_device("cpu"), "cuda")

    def test_explicit_request_ignored_uses_available_accel(self):
        with hardware(torch_mod=_fake_torch(cuda=False, mps=True)):
            # 'cuda' pedido se ignora (no se elige); usa el acelerador presente.
            self.assertEqual(device_utils.pick_torch_device("cuda"), "mps")

    def test_old_torch_without_xpu_attr(self):
        with hardware(torch_mod=_fake_torch(xpu=None)):
            self.assertEqual(device_utils.pick_torch_device("auto"), "cpu")


class TestOnnxProviders(unittest.TestCase):
    def test_no_ort_is_cpu(self):
        with hardware(ort_providers="absent"):
            providers, opts = device_utils.onnx_providers("auto")
            self.assertEqual(providers, ["CPUExecutionProvider"])
            self.assertIsNone(opts)

    def test_cpu_request_ignored_still_splits(self):
        # Pedir 'cpu' se ignora: el reparto iGPU+CPU es obligatorio.
        with hardware(ort_providers=["CUDAExecutionProvider",
                                     "CPUExecutionProvider"]):
            providers, _ = device_utils.onnx_providers("cpu")
            self.assertEqual(providers,
                             ["CUDAExecutionProvider", "CPUExecutionProvider"])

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

    def test_openvino_device_type_is_fixed_hetero(self):
        # CLARA_OPENVINO_DEVICE ya NO se respeta: el reparto Intel es fijo.
        with hardware(ort_providers=["OpenVINOExecutionProvider",
                                     "CPUExecutionProvider"],
                      env={"CLARA_OPENVINO_DEVICE": "MULTI:GPU,CPU"}):
            _, opts = device_utils.onnx_providers("auto")
            self.assertEqual(opts[0]["device_type"], "HETERO:GPU,CPU")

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

    def test_rocm_torch_not_routed_to_fake_cuda(self):
        # ROCm: torch reporta cuda (HIP) pero rtmlib NO puede usar la GPU AMD
        # (no hay CUDAExecutionProvider) -> 'cpu' honesto, no un 'cuda' falso
        # que degradaría en silencio. Solo está DML (no lo usa rtmlib).
        with hardware(torch_mod=_fake_torch(cuda=True),
                      ort_providers=["DmlExecutionProvider",
                                     "CPUExecutionProvider"]):
            with mock.patch.object(device_utils, "_torch_is_rocm",
                                   lambda: True):
                self.assertEqual(device_utils.rtmlib_device_backend("auto"),
                                 ("cpu", "onnxruntime"))

    def test_real_nvidia_cuda_still_routes_to_cuda(self):
        # Control: CUDA real (no ROCm) sí va a 'cuda' cuando CUDAExecutionProvider está presente.
        with hardware(torch_mod=_fake_torch(cuda=True),
                      ort_providers=["CUDAExecutionProvider",
                                     "CPUExecutionProvider"]):
            with mock.patch.object(device_utils, "_torch_is_rocm",
                                   lambda: False):
                self.assertEqual(device_utils.rtmlib_device_backend("auto"),
                                 ("cuda", "onnxruntime"))

    def test_torch_cuda_without_cuda_ep_stays_on_cpu(self):
        # Si torch tiene CUDA pero onnxruntime instalado es CPU-only (sin CUDAExecutionProvider),
        # rtmlib no debe reportar 'cuda' en falso.
        with hardware(torch_mod=_fake_torch(cuda=True),
                      ort_providers=["CPUExecutionProvider"]):
            with mock.patch.object(device_utils, "_torch_is_rocm",
                                   lambda: False):
                self.assertEqual(device_utils.rtmlib_device_backend("auto"),
                                 ("cpu", "onnxruntime"))


_INTEL_GPU = {"vendor": "intel", "name": "Intel iGPU", "kind": "igpu"}


class TestForceGPU(unittest.TestCase):
    """`gpu` (y cuda/openvino/dml/...) EXIGEN GPU: error si todo cae a CPU."""

    def test_everything_forces_now(self):
        # Sin elección: TODO se normaliza al modo forzado iGPU+CPU, así que
        # is_force es siempre True (incluidos 'auto', 'cpu' y None).
        for p in ("gpu", "cuda", "mps", "xpu", "openvino", "dml",
                  "auto", "cpu", None):
            self.assertTrue(device_utils.is_force(p), p)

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

    def test_auto_now_forces_split_and_raises(self):
        # 'auto' ya NO degrada en silencio: el reparto es obligatorio, así que
        # si no hay GPU utilizable aborta como cualquier otra petición.
        with hardware(torch_mod=_fake_torch(), ort_providers="absent"):
            with mock.patch.object(device_utils, "detect_gpus",
                                   lambda: [_INTEL_GPU]):
                with self.assertRaises(device_utils.NoAcceleratorError):
                    device_utils.require_acceleration("auto")

    def test_cpu_request_also_forces_split(self):
        # 'cpu' se ignora como elección: si no hay GPU, igual exige y aborta.
        with hardware(torch_mod=_fake_torch(), ort_providers="absent"):
            with mock.patch.object(device_utils, "detect_gpus", lambda: []):
                with self.assertRaises(device_utils.NoAcceleratorError):
                    device_utils.require_acceleration("cpu")


class TestDetectAndPlan(unittest.TestCase):
    def test_detect_gpus_never_throws_and_is_list(self):
        self.assertIsInstance(device_utils.detect_gpus(), list)

    def _windows_detect(self, names):
        """detect_gpus() en un Windows simulado que reporta `names`."""
        saved = device_utils._detect_gpus_cache
        device_utils._detect_gpus_cache = None   # invalida el memo
        try:
            with mock.patch.object(device_utils.platform, "system",
                                   lambda: "Windows"):
                with mock.patch.object(device_utils, "_windows_gpu_names",
                                       lambda: names):
                    return device_utils.detect_gpus()
        finally:
            device_utils._detect_gpus_cache = saved

    def test_detect_gpus_windows_amd_igpu(self):
        # La máquina objetivo real: APU AMD en Windows. Antes detect_gpus no
        # tenía rama Windows y decía "no se detectó GPU física".
        gpus = self._windows_detect(["AMD Radeon (TM) Graphics"])
        self.assertEqual(len(gpus), 1)
        self.assertEqual(gpus[0]["vendor"], "amd")
        self.assertEqual(gpus[0]["kind"], "igpu")

    def test_detect_gpus_windows_nvidia_discreta(self):
        gpus = self._windows_detect(["NVIDIA GeForce RTX 3060"])
        self.assertEqual(gpus[0]["vendor"], "nvidia")
        self.assertEqual(gpus[0]["kind"], "dgpu")

    def test_detect_gpus_windows_amd_rdna4_discreta(self):
        # RX 9070 (RDNA4) → dgpu: cae por la ruta ROCm (torch en GPU).
        gpus = self._windows_detect(["AMD Radeon RX 9070 XT"])
        self.assertEqual(gpus[0]["vendor"], "amd")
        self.assertEqual(gpus[0]["kind"], "dgpu")

    def test_detect_gpus_windows_amd_780m_es_igpu(self):
        # 780M → igpu: ruta DirectML (ROCm no la soporta en Windows).
        gpus = self._windows_detect(["AMD Radeon(TM) 780M Graphics"])
        self.assertEqual(gpus[0]["vendor"], "amd")
        self.assertEqual(gpus[0]["kind"], "igpu")

    def test_detect_gpus_windows_amd_vega_es_igpu(self):
        # iGPU Vega (APU Ryzen) → igpu: ruta DirectML como cualquier iGPU AMD.
        for nm in ("AMD Radeon(TM) Vega 8 Graphics",
                   "AMD Radeon(TM) RX Vega 11 Graphics"):
            gpus = self._windows_detect([nm])
            self.assertEqual(gpus[0]["vendor"], "amd", nm)
            self.assertEqual(gpus[0]["kind"], "igpu", nm)

    def test_detect_gpus_windows_sin_adaptadores_no_truena(self):
        self.assertEqual(self._windows_detect([]), [])

    def test_install_hint_amd_windows_rdna4_es_rocm(self):
        # RX 9070 (RDNA4, gfx1201) en Windows → ROCm: torch en GPU (YOLO/ViT/SAM).
        with mock.patch.object(device_utils.platform, "system",
                               lambda: "Windows"):
            label, cmd = device_utils.install_hint("amd",
                                                   "AMD Radeon RX 9070 XT")
        self.assertIn("ROCm", label)
        self.assertIn("rocm.nightlies.amd.com/v2/gfx1201", cmd)
        self.assertIn("torch", cmd)
        self.assertIn("GPU", cmd)   # YOLO/ViT/SAM ya NO se quedan en CPU

    def test_install_hint_amd_windows_rx9060_es_gfx1200(self):
        with mock.patch.object(device_utils.platform, "system",
                               lambda: "Windows"):
            _, cmd = device_utils.install_hint("amd", "AMD Radeon RX 9060 XT")
        self.assertIn("gfx1200", cmd)

    def test_install_hint_amd_windows_igpu_780m_es_directml(self):
        # 780M (gfx1103): ROCm no la soporta en Windows → DirectML, torch en CPU.
        with mock.patch.object(device_utils.platform, "system",
                               lambda: "Windows"):
            label, cmd = device_utils.install_hint(
                "amd", "AMD Radeon(TM) 780M Graphics")
        self.assertIn("DirectML", label)
        self.assertIn("onnxruntime-directml", cmd)
        # Honesto: NO promete torch-directml (ultralytics no usa privateuseone).
        self.assertNotIn("torch-directml", cmd)

    def test_install_hint_amd_windows_generico_ofrece_ambas_rutas(self):
        # Sin modelo concreto: el hint menciona ROCm (RDNA4) y DirectML (iGPU).
        with mock.patch.object(device_utils.platform, "system",
                               lambda: "Windows"):
            _, cmd = device_utils.install_hint("amd")
        self.assertIn("onnxruntime-directml", cmd)
        self.assertIn("rocm", cmd.lower())

    def test_install_hint_amd_windows_vega_es_directml(self):
        # iGPU Vega en Windows → DirectML (ROCm no la soporta ahí).
        with mock.patch.object(device_utils.platform, "system",
                               lambda: "Windows"):
            label, cmd = device_utils.install_hint(
                "amd", "AMD Radeon(TM) Vega 8 Graphics")
        self.assertIn("DirectML", label)
        self.assertIn("onnxruntime-directml", cmd)

    def test_install_hint_amd_linux_es_rocm(self):
        with mock.patch.object(device_utils.platform, "system",
                               lambda: "Linux"):
            label, cmd = device_utils.install_hint("amd")
        self.assertIn("ROCm", label)
        self.assertIn("rocm", cmd.lower())

    def test_install_hint_amd_linux_vega_sugiere_hsa_override(self):
        # En Linux una Vega corre con HSA_OVERRIDE_GFX_VERSION=9.0.0.
        with mock.patch.object(device_utils.platform, "system",
                               lambda: "Linux"):
            _, cmd = device_utils.install_hint(
                "amd", "AMD Radeon(TM) Vega 8 Graphics")
        self.assertIn("HSA_OVERRIDE_GFX_VERSION=9.0.0", cmd)

    def test_install_hint_amd_linux_780m_hsa_override_11(self):
        with mock.patch.object(device_utils.platform, "system",
                               lambda: "Linux"):
            _, cmd = device_utils.install_hint(
                "amd", "AMD Radeon(TM) 780M Graphics")
        self.assertIn("HSA_OVERRIDE_GFX_VERSION=11.0.0", cmd)

    def test_amd_igpu_hsa_override_mapping(self):
        f = device_utils._amd_igpu_hsa_override
        self.assertEqual(f("AMD Radeon(TM) Vega 8 Graphics"), "9.0.0")
        self.assertEqual(f("AMD Radeon 680M"), "10.3.0")
        self.assertEqual(f("AMD Radeon 780M"), "11.0.0")
        self.assertEqual(f("AMD Radeon RX 9070 XT"), "")   # discreta, no aplica

    def test_amd_gfx_arch_mapping(self):
        self.assertEqual(device_utils._amd_gfx_arch("AMD Radeon RX 9070 XT"),
                         "gfx1201")
        self.assertEqual(device_utils._amd_gfx_arch("Radeon RX 9060 XT"),
                         "gfx1200")
        # iGPU y no-AMD no tienen arch ROCm soportada en Windows → None.
        self.assertIsNone(device_utils._amd_gfx_arch("AMD Radeon(TM) 780M Graphics"))
        self.assertIsNone(device_utils._amd_gfx_arch("Intel Iris Xe"))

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
    def test_env_is_ignored(self):
        # CLARA_DEVICE ya no elige: normalize_prefer siempre fuerza el reparto.
        with hardware(env={"CLARA_DEVICE": "cpu"}):
            self.assertEqual(device_utils.normalize_prefer(None),
                             device_utils.FORCED_PREFER)

    def test_arg_is_ignored(self):
        with hardware(env={"CLARA_DEVICE": "cpu"}):
            self.assertEqual(device_utils.normalize_prefer("cuda"),
                             device_utils.FORCED_PREFER)

    def test_describe_mentions_engines_and_warns_on_cpu(self):
        with hardware(torch_mod="absent", ort_providers="absent"):
            text = device_utils.describe("auto")
            self.assertIn("PyTorch", text)
            self.assertIn("ONNX", text)
            self.assertIn("CPU", text)   # aviso de "todo en CPU"


class TestRejectCpuOnly(unittest.TestCase):
    """CPU-only vetado en NO-AMD (hardware() simula CPU Intel por defecto)."""

    def test_cpu_requests_raise(self):
        with hardware():
            for req in ("cpu", "CPU", " cpu ", "no-gpu", "nogpu", "none"):
                with self.assertRaises(device_utils.CpuOnlyForbiddenError,
                                       msg=req):
                    device_utils.reject_cpu_only(req)

    def test_non_cpu_requests_pass(self):
        with hardware():
            for req in ("auto", "gpu", "cuda", "mps", "xpu", "openvino",
                        "dml", None):
                device_utils.reject_cpu_only(req)   # no raise

    def test_env_cpu_is_rejected_even_with_ok_arg(self):
        with hardware(env={"CLARA_DEVICE": "cpu"}):
            with self.assertRaises(device_utils.CpuOnlyForbiddenError):
                device_utils.reject_cpu_only("auto")

    def test_message_is_actionable(self):
        with hardware():
            with self.assertRaises(device_utils.CpuOnlyForbiddenError) as cm:
                device_utils.reject_cpu_only("cpu")
            self.assertIn("iGPU", str(cm.exception))

    def test_amd_cpu_allows_cpu_only(self):
        # EXCEPCIÓN AMD: en una CPU AMD, solo-CPU está PERMITIDO (no lanza).
        with hardware(cpu="amd"):
            for req in ("cpu", "no-gpu", "none", "CLARA_DEVICE-via-env"):
                device_utils.reject_cpu_only(req)   # no raise
        with hardware(cpu="amd", env={"CLARA_DEVICE": "cpu"}):
            device_utils.reject_cpu_only("cpu")     # no raise


class TestAmdCpuTarget(unittest.TestCase):
    """AMD-first: una CPU AMD es objetivo válido por sí sola (corre sin GPU)."""

    def test_detect_cpu_never_throws_and_has_vendor(self):
        cpu = device_utils.detect_cpu()
        self.assertIn("vendor", cpu)
        self.assertIn("brand", cpu)

    def test_plan_exposes_cpu_fields(self):
        with hardware(torch_mod=_fake_torch(mps=True), cpu="amd",
                      zentorch=True):
            plan = device_utils.acceleration_plan("auto")
            self.assertEqual(plan["cpu_vendor"], "amd")
            self.assertTrue(plan["cpu_is_amd"])
            self.assertTrue(plan["zentorch"])

    def test_require_acceleration_amd_cpu_no_gpu_does_not_raise(self):
        # CPU AMD, ninguna GPU: NO aborta (corre en CPU AMD), devuelve el plan.
        with hardware(torch_mod=_fake_torch(), ort_providers="absent",
                      cpu="amd"):
            with mock.patch.object(device_utils, "detect_gpus", lambda: []):
                plan = device_utils.require_acceleration("gpu")
                self.assertTrue(plan["cpu_is_amd"])
                self.assertFalse(plan["any_gpu"])

    def test_require_acceleration_amd_cpu_missing_runtime_warns_not_raises(self):
        # GPU AMD presente sin runtime + CPU AMD: avisa pero NO bloquea.
        amd_gpu = {"vendor": "amd", "name": "AMD Radeon RX 9070 XT",
                   "kind": "dgpu"}
        with hardware(torch_mod=_fake_torch(), ort_providers="absent",
                      cpu="amd"):
            with mock.patch.object(device_utils, "detect_gpus",
                                   lambda: [amd_gpu]):
                plan = device_utils.require_acceleration("gpu")  # no raise
                self.assertTrue(plan["missing_runtime"])
                self.assertTrue(plan["cpu_is_amd"])

    def test_non_amd_cpu_still_raises_without_gpu(self):
        # Control: en CPU NO-AMD sin GPU sigue abortando (política intacta).
        with hardware(torch_mod=_fake_torch(), ort_providers="absent",
                      cpu="intel"):
            with mock.patch.object(device_utils, "detect_gpus", lambda: []):
                with self.assertRaises(device_utils.NoAcceleratorError):
                    device_utils.require_acceleration("gpu")

    def test_describe_amd_cpu_mentions_zentorch_hint(self):
        with hardware(torch_mod=_fake_torch(), ort_providers="absent",
                      cpu="amd", zentorch=False):
            with mock.patch.object(device_utils, "detect_gpus", lambda: []):
                text = device_utils.describe("auto")
                self.assertIn("CPU AMD", text)
                self.assertIn("zentorch", text)

    def test_maybe_zentorch_compile_passthrough_when_unavailable(self):
        # Sin zentorch / CPU no-AMD: devuelve el modelo intacto (no rompe).
        sentinel = object()
        with hardware(cpu="intel", zentorch=False):
            self.assertIs(device_utils.maybe_zentorch_compile(sentinel),
                          sentinel)

    def test_cpu_install_hint_amd_without_zentorch(self):
        with hardware(cpu="amd", zentorch=False):
            label, cmd = device_utils.cpu_install_hint()
            self.assertIn("zentorch", cmd)
        with hardware(cpu="intel", zentorch=False):
            self.assertEqual(device_utils.cpu_install_hint(), ("", ""))


class TestFreeTorchMemory(unittest.TestCase):
    """free_torch_memory(): suelta la VRAM cacheada entre fases. Best-effort,
    nunca lanza, y solo toca cuda cuando hay GPU."""

    @staticmethod
    def _fake_torch_cuda(available):
        m = types.ModuleType("torch")
        calls = []
        m.cuda = types.SimpleNamespace(
            is_available=lambda: available,
            empty_cache=lambda: calls.append("empty"),
        )
        m.version = types.SimpleNamespace(hip=None)
        m._empty_calls = calls
        return m

    def test_no_torch_is_noop(self):
        with hardware(torch_mod="absent"):
            device_utils.free_torch_memory()   # no raise

    def test_empties_cache_when_cuda_available(self):
        t = self._fake_torch_cuda(True)
        with hardware(torch_mod=t):
            device_utils.free_torch_memory()
        self.assertEqual(t._empty_calls, ["empty"])

    def test_skips_empty_when_no_cuda(self):
        t = self._fake_torch_cuda(False)
        with hardware(torch_mod=t):
            device_utils.free_torch_memory()
        self.assertEqual(t._empty_calls, [])

    def test_swallows_empty_cache_errors(self):
        m = types.ModuleType("torch")
        def boom():
            raise RuntimeError("driver hiccup")
        m.cuda = types.SimpleNamespace(is_available=lambda: True,
                                       empty_cache=boom)
        m.version = types.SimpleNamespace(hip=None)
        with hardware(torch_mod=m):
            device_utils.free_torch_memory()   # no raise


if __name__ == "__main__":
    unittest.main()
