"""Retirada de TPU y confirmación de bajas Spot sin tocar la nube."""
from pathlib import Path
import subprocess

import pytest


GCP = Path(__file__).resolve().parents[1] / "scripts/gcp"


@pytest.mark.parametrize("script", ["launch_match_tpu.sh", "launch_match_hybrid.sh"])
def test_disabled_before_any_gcloud(script, tmp_path):
    result = subprocess.run(["bash", str(GCP / script), "smoke", "video.mp4"],
                            env={"PATH": str(tmp_path), "BUCKET": "fake"}, text=True,
                            capture_output=True, executable="/bin/bash")
    assert result.returncode == 2 and "NVIDIA" in result.stderr


@pytest.mark.parametrize("case", ["deleted", "gone", "denied", "present", "list_failed"])
def test_l4_release_requires_confirmed_absence(tmp_path, case):
    result = subprocess.run(["bash", "-c", r"""
set -euo pipefail
source "$1"
TMP=$2
scenario=$3
PROJECT=test GZONE=us-west1-a JOB=job L4=1
gcloud() {
    [[ $* == "compute instances "* && $* == *"--project=test"* ]] || exit 10
    if [[ $3 == list ]]; then
        [[ $* == *"--zones=us-west1-a --filter=name=job-l4"* ]] || exit 11
        [[ $scenario != list_failed && $scenario != denied ]] || return 1
        if [[ $scenario == present ]]; then echo job-l4; fi
        return 0
    fi
    [[ $3 == delete && $4 == job-l4 && $* == *"--zone=us-west1-a"* ]] || exit 12
    if [[ $scenario == deleted ]]; then return 0; fi
    echo "failed" >&2
    return 1
}
rc=0
h17_liberar_l4 || rc=$?
echo "$rc $L4"
""", "test", str(GCP / "h17/supervisar.sh"), str(tmp_path), case], check=True, text=True, capture_output=True)
    assert result.stdout.strip() == ("0 0" if case in ("deleted", "gone") else "1 1")


@pytest.mark.parametrize("compare,done,expected", [
    (0, "", ["l4_base"]),
    (1, "", ["l4_base", "l4_byte"]),
    (1, "l4_base.fin", ["l4_byte"]),
    (0, "l4_base.fin", []),
])
def test_worker_phase_selection(tmp_path, compare, done, expected):
    # Ejecutar el tramo de inferencia del worker, sustituyendo sólo los servicios externos.
    worker = (GCP / "h17/worker.sh").read_text()
    script = r"""
set -euo pipefail
S=$1 COMPARAR=$2 DONE=$3
ROOT=gs://test ATT=intentos/1 ROLE=l4 MODEL=test.onnx PROJECT=test LOG="$S/log"
log() { :; }
complete() { [[ " $DONE " == *" $1.fin "* ]]; }
signal_job() { echo "$1"; }
upload() { :; }
check_video() { :; }
run_py() {
    [[ $* == *"--accelerator cuda --yolo-half --yolo-trt"* ]]
    [[ $* == *"--player-tracker bytetrack --ball-detector vballnet"* ]]
    [[ $* == *"--vballnet-stride 1 --vballnet-pred-step 1"* ]]
    [[ $* == *"--id-max-workers $workers"* ]]
    [[ $CLARA_CHECKPOINT_URI == "$ROOT/checkpoints/$name" ]]
    if [[ $name == l4_base ]]; then
        [[ $workers == 12 && $CLARA_NVENC_PREFETCH == 0 ]]
    else
        [[ $workers == 16 && $CLARA_NVENC_PREFETCH == 1 ]]
    fi
    echo "[TRT] Cache HIT:" >> "$LOG"
    for item in progress.json scouting_data.json raw_tracks.json; do echo '{}' > "$dir/$item"; done
}
""" + next(line for line in worker.splitlines() if line.startswith("ball=(")) + "\n" + worker[worker.index("trial() {"):]
    result = subprocess.run(["bash", "-c", script, "test", str(tmp_path), str(compare), done],
                            check=True, text=True, capture_output=True)
    assert result.stdout.splitlines() == [f"{name}.fin" for name in expected]
