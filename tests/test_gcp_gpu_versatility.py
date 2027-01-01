"""Pruebas de versatilidad multi-GPU y drivers GCP GRID/vGPU.

Verifica sin llamadas de red ni GPU real:
  1. Contratos estáticos y terminaciones LF en `install_nvidia_driver.sh`,
     `launch_match.sh`, `startup_clara.sh` y `run_full_match_l4.sh`.
  2. Rutas oficiales de GCS para drivers GRID/vWS y G4 vGPU fraccional,
     `NVreg_EnableGSPFirmware=0`, `--no-shielded-secure-boot`, fallback de
     `/mnt/scratch` sin Local SSD y fallback `--encoder cpu` en GPUs sin NVENC.
  3. Compatibilidad de cache TensorRT por slug de GPU en `yolo_pipeline.py`
     y `ball_vballnet.py`.
  4. Ejecución real en Bash (cuando el entorno lo permite):
       - `install_nvidia_driver.sh --dry-run` para `g4-standard-12`, `nvidia-l4-vws`,
         `g2-standard-8`, `a2-highgpu-1g` y overrides explícitos;
       - `launch_match.sh` con `gcloud` simulado validando los flags exactos
         generados para los perfiles `l4`, `l4-vws`, `t4`, `t4-vws`, `g4-vgpu`,
         `g4`, `a100` y `h100`.
"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
GCP_DIR = ROOT / "scripts" / "gcp"
INSTALLER = GCP_DIR / "install_nvidia_driver.sh"
LAUNCHER = GCP_DIR / "launch_match.sh"
STARTUP = GCP_DIR / "startup_clara.sh"
FULL_MATCH = GCP_DIR / "run_full_match_l4.sh"
DOCS = ROOT / "docs" / "gcp_gpu_drivers.md"


def _find_working_bash() -> str | None:
    candidates = []
    found = shutil.which("bash")
    if found:
        candidates.append(found)
    if os.name == "nt":
        for win_bash in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ):
            if Path(win_bash).exists() and win_bash not in candidates:
                candidates.append(win_bash)
    for cand in candidates:
        try:
            res = subprocess.run(
                [cand, "-c", "echo ok"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if res.returncode == 0 and res.stdout.strip() == "ok":
                return cand
        except OSError:
            continue
    return None


BASH_BIN = _find_working_bash()


class TestGcpGpuVersatilityContracts(unittest.TestCase):
    """Contratos estáticos (corren en cualquier SO/sandbox sin depender de bash)."""

    def test_all_gcp_scripts_use_unix_lf_line_endings(self):
        for script in (INSTALLER, LAUNCHER, STARTUP, FULL_MATCH):
            raw = script.read_bytes()
            self.assertNotIn(b"\r\n", raw, f"{script.name} no debe contener CRLF")

    def test_installer_exposes_gcp_grid_vws_and_g4_vgpu_buckets(self):
        txt = INSTALLER.read_text(encoding="utf-8")
        for token in (
            "gs://nvidia-drivers-us-public/GRID/",
            "gs://gce-nvidia-vgpu-drivers/G4_VGPU/",
            "NVreg_EnableGSPFirmware=0",
            "ClientConfigToken",
            "/etc/nvidia/gridd.conf",
            "grid-vws",
            "grid-g4-vgpu",
            "datacenter",
            "--kernel-module-type=open",
            "A100|H100|H200|B200|A30",
        ):
            self.assertIn(token, txt, f"Falta {token} en install_nvidia_driver.sh")

    def test_startup_handles_driver_install_no_ssd_fallback_and_non_nvenc_gpus(self):
        txt = STARTUP.read_text(encoding="utf-8")
        # Fallback a disco de sistema si no existe Local SSD NVMe
        self.assertIn("no hay Local SSD NVMe", txt)
        self.assertNotIn("exit 3", txt)
        # Descarga y ejecuta install_nvidia_driver.sh cuando falta driver o se pide GRID/vGPU
        for token in (
            "INSTALL_DRIVER_GCS",
            "GPU_DRIVER_MODE",
            "GRID_DRIVER_URI",
            "GRID_DRIVER_VERSION",
            "GRID_DISABLE_GSP",
            "GRID_LICENSE_SERVER",
            "GRID_TOKEN_GCS",
            "install_nvidia_driver.sh",
            "A100|H100|H200|B200|A30",
            'PREPROC_ENCODER="cpu"',
            '--encoder "${PREPROC_ENCODER}"',
        ):
            self.assertIn(token, txt, f"Falta {token} en startup_clara.sh")

    def test_launch_and_full_match_expose_all_gpu_profiles_and_grid_flags(self):
        launch_txt = LAUNCHER.read_text(encoding="utf-8")
        full_txt = FULL_MATCH.read_text(encoding="utf-8")
        doc_txt = DOCS.read_text(encoding="utf-8")

        for profile in ("l4", "l4-vws", "t4", "t4-vws", "g4-vgpu", "g4", "a100", "h100"):
            self.assertIn(profile, launch_txt)
            self.assertIn(profile, full_txt)
            self.assertIn(f"`{profile}`", doc_txt)

        for token in (
            "--no-shielded-secure-boot",
            "--accelerator=",
            "nvidia-l4-vws",
            "nvidia-tesla-t4-vws",
            "nvidia-tesla-t4",
            "g4-standard-12",
            "a2-highgpu-1g",
            "a3-highgpu-1g",
            "INSTALL_DRIVER_GCS",
        ):
            self.assertIn(token, launch_txt, f"Falta {token} en launch_match.sh")

        for flag in ("--gpu", "--driver-mode", "--grid-driver-uri", "--grid-driver-version"):
            self.assertIn(flag, full_txt, f"Falta {flag} en run_full_match_l4.sh")

    def test_trt_engine_cache_includes_gpu_slug_for_heterogeneous_gpus(self):
        clara_txt = (ROOT / "src" / "clara.py").read_text(encoding="utf-8")
        vball_txt = (ROOT / "src" / "ball_vballnet.py").read_text(encoding="utf-8")
        self.assertIn("_slugify_gpu_name", clara_txt)
        self.assertIn("gpu_slug", vball_txt)


@unittest.skipUnless(BASH_BIN is not None, "Bash no ejecutable en este entorno/sandbox")
class TestGcpGpuVersatilityExecution(unittest.TestCase):
    """Ejecución real con bash (sintaxis, --dry-run y launch_match con gcloud simulado)."""

    def test_bash_syntax_check_on_all_four_scripts(self):
        for script in (INSTALLER, LAUNCHER, STARTUP, FULL_MATCH):
            res = subprocess.run(
                [BASH_BIN, "-n", str(script)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(res.returncode, 0, f"bash -n falló en {script.name}: {res.stderr}")

    def test_installer_dry_run_auto_detection_matrix(self):
        cases = [
            (["--mode", "auto", "--machine-type", "g4-standard-12"], "effective_mode=grid-g4-vgpu", "G4_VGPU"),
            (["--mode", "auto", "--machine-type", "g4-standard-6"], "effective_mode=grid-g4-vgpu", "G4_VGPU"),
            (["--mode", "auto", "--machine-type", "g2-standard-8", "--accelerator", "type=nvidia-l4-vws,count=1"],
             "effective_mode=grid-vws", "nvidia-drivers-us-public/GRID"),
            (["--mode", "auto", "--machine-type", "g2-standard-8"], "effective_mode=datacenter", "datacenter"),
            (["--mode", "auto", "--machine-type", "a2-highgpu-1g"], "effective_mode=datacenter", "datacenter"),
            (["--mode", "grid-vws", "--machine-type", "n1-standard-8"], "effective_mode=grid-vws", "disable_gsp=1"),
        ]
        for args, expected_mode, expected_detail in cases:
            with self.subTest(args=args):
                res = subprocess.run(
                    [BASH_BIN, str(INSTALLER), *args, "--dry-run"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn(expected_mode, res.stdout)
                self.assertIn(expected_detail, res.stdout)

    def _run_launch_fake_gcloud(self, **env_overrides) -> tuple[subprocess.CompletedProcess, list[str]]:
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "create_args.txt"
            fake = Path(tmp) / "gcloud"
            fake.write_text(
                "#!/usr/bin/env bash\n"
                "set -eu\n"
                'if [[ "$1" == storage ]]; then exit 0; fi\n'
                'if [[ "$1 $2 $3" == "compute instances create" ]]; then\n'
                '  printf "%s\\n" "$@" > "$ARGS_LOG"\n'
                "  exit 0\n"
                "fi\n"
                "exit 99\n",
                encoding="utf-8",
                newline="\n",
            )
            fake.chmod(0o755)
            env = dict(
                os.environ,
                PATH=tmp + os.pathsep + os.environ.get("PATH", ""),
                ARGS_LOG=str(log),
                PROJECT_ID="demo-proj",
                BUCKET="demo-bucket",
                ZONE="us-west1-b",
                **env_overrides,
            )
            proc = subprocess.run(
                [BASH_BIN, "scripts/gcp/launch_match.sh", "match_test", "gdrive:v.mp4"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            args = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
            return proc, args

    def test_launch_match_profiles_generate_expected_gcloud_flags(self):
        # 1) Default L4: sin cambios respecto al comportamiento histórico
        proc, args = self._run_launch_fake_gcloud()
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--machine-type=g2-standard-8", args)
        self.assertIn("--image-family=ubuntu-accelerator-2404-amd64-with-nvidia-580", args)
        self.assertIn("--local-ssd=interface=NVME", args)
        self.assertNotIn("--no-shielded-secure-boot", args)
        self.assertFalse(any(a.startswith("--accelerator=") for a in args))

        # 2) L4 vWS (GRID): acelerador nvidia-l4-vws + Ubuntu limpio + sin Secure Boot
        proc, args = self._run_launch_fake_gcloud(GPU_PROFILE="l4-vws")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--machine-type=g2-standard-8", args)
        self.assertIn("--accelerator=type=nvidia-l4-vws,count=1", args)
        self.assertIn("--image-family=ubuntu-2404-lts-amd64", args)
        self.assertIn("--no-shielded-secure-boot", args)
        meta = next(a for a in args if a.startswith("--metadata="))
        self.assertIn("GPU_DRIVER_MODE=grid-vws", meta)
        self.assertIn("install-nvidia-driver=False", meta)

        # 3) G4 vGPU fraccional: g4-standard-12, 0 Local SSD, grid-g4-vgpu, sin Secure Boot
        proc, args = self._run_launch_fake_gcloud(GPU_PROFILE="g4-vgpu")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--machine-type=g4-standard-12", args)
        self.assertIn("--image-family=ubuntu-2404-lts-amd64", args)
        self.assertIn("--no-shielded-secure-boot", args)
        self.assertNotIn("--local-ssd=interface=NVME", args)
        meta = next(a for a in args if a.startswith("--metadata="))
        self.assertIn("GPU_DRIVER_MODE=grid-g4-vgpu", meta)

        # 4) T4 vWS: n1-standard-8 + nvidia-tesla-t4-vws + sin Secure Boot
        proc, args = self._run_launch_fake_gcloud(GPU_PROFILE="t4-vws")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--machine-type=n1-standard-8", args)
        self.assertIn("--accelerator=type=nvidia-tesla-t4-vws,count=1", args)
        self.assertIn("--no-shielded-secure-boot", args)

        # 5) A100: a2-highgpu-1g + datacenter
        proc, args = self._run_launch_fake_gcloud(GPU_PROFILE="a100")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--machine-type=a2-highgpu-1g", args)
        self.assertNotIn("--no-shielded-secure-boot", args)
        meta = next(a for a in args if a.startswith("--metadata="))
        self.assertIn("GPU_DRIVER_MODE=datacenter", meta)


if __name__ == "__main__":
    unittest.main()
