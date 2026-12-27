"""Test the H17 shutdown path without network, credentials or accelerators."""
from pathlib import Path
import subprocess

import pytest


H17 = Path(__file__).resolve().parents[1] / "scripts/gcp/h17"


@pytest.mark.parametrize("action,scenario,rc,owned", [
    ("comprobar", "ready", 0, 1),
    ("comprobar", "gone", 1, 0),
    ("comprobar", "deleting", 1, 1),
    ("comprobar", "preempted", 1, 1),
    ("comprobar", "denied", 0, 1),
    ("comprobar", "unavailable", 0, 1),
    ("comprobar", "list_failed", 0, 1),
    ("comprobar", "present", 0, 1),
    ("liberar", "gone", 0, 0),
    ("liberar", "deleted", 0, 0),
    ("liberar", "present", 1, 1),
    ("liberar", "denied", 1, 1),
    ("liberar", "list_failed", 1, 1),
])
def test_tpu_lifecycle(tmp_path, action, scenario, rc, owned):
    result = subprocess.run(["bash", "-c", r"""
set -euo pipefail
source "$1"
TMP=$2
action=$3
scenario=$4
TPU=1
PROJECT=test
TZONE=us-east1-d
JOB=hyb-261227063155-adfb5673
gcloud() {
    [[ $* == "compute tpus tpu-vm "* && $* == *"--project=test --zone=us-east1-d"* ]] || exit 20
    if [[ $4 == list ]]; then
        [[ $scenario != list_failed ]] || return 9
        echo "$JOB-tpu-other"
        if [[ $scenario == present ]]; then echo "projects/test/locations/us-east1-d/nodes/$JOB-tpu"; fi
        return 0
    fi
    [[ $5 == "$JOB-tpu" ]] || exit 21
    case "$scenario" in
        ready|preempted|deleting) echo "${scenario^^}"; return 0 ;;
        deleted) [[ $4 == delete ]] || exit 22; return 0 ;;
        denied) echo 'PERMISSION_DENIED: not allowed' >&2 ;;
        unavailable) echo 'UNAVAILABLE: retry later' >&2 ;;
        *) echo "NOT_FOUND: Resource '$JOB-tpu' was not found" >&2 ;;
    esac
    return 1
}
rc=0
"h17_${action}_tpu" || rc=$?
echo "$rc $TPU"
""", "test", str(H17 / "supervisar.sh"), str(tmp_path), action, scenario],
        check=True, capture_output=True, text=True)
    assert result.stdout.strip() == f"{rc} {owned}"
    if scenario == "denied":
        assert "PERMISSION_DENIED" in result.stderr
    if action == "comprobar" and scenario == "gone":
        assert "falta tpu.ok" in result.stderr


@pytest.mark.parametrize("value,expected", [
    ("TRUE", "TRUE"), ("FALSE", "FALSE"), ("offline", "UNKNOWN"), ("<html>", "UNKNOWN"),
])
def test_shutdown_records_only_unfinished_tpu(tmp_path, value, expected):
    # Isolate absolute paths and replace every external service with a function.
    script = (H17 / "apagado.sh").read_text().replace("/mnt/scratch", str(tmp_path))
    script = script.replace("/var/log", str(tmp_path))
    (tmp_path / "test-tpu.log").write_text("x" * 100000 + "last line")
    script = r"""
JOB=test PROJECT=demo ROOT=gs://fake/job
curl() { [[ $VALUE != offline ]] || return 1; echo "$VALUE"; }
timeout() {
    [[ ${!#} == gs://fake/job/estado/tpu.apagado ]] || exit 9
    cat
}
VALUE=$1
""" + script
    for marker in (None, "tpu.ok", "tpu.error"):
        if marker:
            (tmp_path / marker).touch()
        result = subprocess.run(["bash", "-c", script, "test", value],
                                check=True, capture_output=True, text=True)
        if marker:
            assert not result.stdout
            (tmp_path / marker).unlink()
        else:
            header, log = result.stdout.split("\n", 1)
            assert header.endswith("preempted=" + expected)
            assert len(log) == 65536 and log.endswith("last line")
