"""Pruebas del lanzador Spot con CLI simulada, sin acceso a Google Cloud."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
STOCKOUT = """code: ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS
errorDetails:
- errorInfo:
    metadatas:
      zone: us-west1-a
      zonesAvailable: us-west1-b
    reason: resource_availability
"""


class SpotZones(unittest.TestCase):
    def launch(self, error=STOCKOUT, success="us-west1-b", **overrides):
        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "calls"
            fake = Path(tmp) / "gcloud"
            fake.write_text("""#!/bin/bash
set -eu
[[ "$1" == storage ]] && exit 0
[[ "$1 $2 $3" == "compute instances create" ]] || exit 99
for arg in "$@"; do
  if [[ "$arg" == --zone=* ]]; then
    echo "${arg#*=}" >> "$LOG"
    [[ "${arg#*=}" == "$SUCCESS" ]] && exit 0
    echo "$ERROR" >&2
    exit 7
  fi
done
exit 98
""", encoding="utf-8")
            fake.chmod(0o700)
            env = dict(PATH=tmp + os.pathsep + os.environ["PATH"], LOG=str(log),
                       PROJECT_ID="demo", BUCKET="test", ZONE="us-west1-a",
                       SUCCESS=success, ERROR=error, **overrides)
            proc = subprocess.run(
                ["bash", "scripts/gcp/launch_match.sh", "smoke_20261010", ""],
                env=env, cwd=ROOT, text=True, capture_output=True, timeout=10,
            )
            return proc, log.read_text().splitlines()

    def test_stockout_uses_suggested_zone_and_stops(self):
        proc, zones = self.launch(BENCHMARK_L4="1")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(zones, ["us-west1-a", "us-west1-b"])
        self.assertIn("--zone=us-west1-b", proc.stdout)

    def test_hints_only_reorder_pending_candidates(self):
        proc, zones = self.launch(error=STOCKOUT.replace("us-west1-b", "us-east4-b,us-east4-a,us-west1-a"),
                                  success="us-east4-a", FALLBACK_ZONES="us-west1-b us-east4-a")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(zones, ["us-west1-a", "us-east4-a"])

    def test_capacity_exhaustion_is_bounded(self):
        proc, zones = self.launch(error="POOL_CAPACITY_INSUFFICIENT", success="")
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("us-central1-b", zones)
        self.assertEqual(len(zones), len(set(zones)))
        self.assertFalse(set(zones) & {"us-west1-c", "us-east1-d", "us-east4-b"})

    def test_never_retry_ambiguous_or_non_capacity_errors(self):
        for error in ("QUOTA_EXCEEDED", "PERMISSION_DENIED", "connection timed out"):
            with self.subTest(error=error):
                proc, zones = self.launch(error=error)
                self.assertEqual(proc.returncode, 7)
                self.assertEqual(zones, ["us-west1-a"])

    def test_disabled_and_checkpoint_default(self):
        for opts in ({"FALLBACK_ZONES": ""},
                     {"SPOT_CHECKPOINT": "1", "OUTPUT_SUFFIX": "bytetrack_12345678_20261228T210101Z"}):
            with self.subTest(opts=opts):
                proc, zones = self.launch(**opts)
                self.assertEqual(proc.returncode, 7)
                self.assertEqual(zones, ["us-west1-a"])
                self.assertIn("Respaldo desactivado", proc.stderr)
