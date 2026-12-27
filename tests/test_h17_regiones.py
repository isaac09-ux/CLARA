"""Run the real H17 launcher against isolated fake Cloud Shell commands."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[1]
H17 = ROOT / "scripts/gcp/h17"


def test_zones_keep_class_and_skip_unsupported():
    subprocess.run(["bash", "-c", r"""
set -euo pipefail
source "$1"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
die() { exit 4; }
gcloud() {
    case "$*" in
      *west*) echo '"v5litepod-1"' ;;
      *versions*) echo '"v2-alpha-tpuv6e"' ;;
      *) echo '"v6e-1"' ;;
    esac
}
h17_zonas tpu us-west1-c,us-east1-d,us-central1-b,us-east1-d
[[ ${ZONAS[*]} == "us-east1-d us-central1-b" ]]
h17_orden us-east1-d "" "${ZONAS[@]}"
[[ ${ZONAS[*]} == "us-central1-b us-east1-d" ]]
h17_orden "" us-east1-d us-west1-a us-central1-b us-east1-c
[[ ${ZONAS[*]} == "us-east1-c us-west1-a us-central1-b" ]]
for msg in 'PERMISSION_DENIED' 'RESOURCE_EXHAUSTED: quota exceeded' 'ZONE_RESOURCE_POOL_EXHAUSTED (rate_limit)' 'timeout'; do
    echo "$msg" > "$TMP/problem"
    if h17_sin_capacidad "$TMP/problem"; then exit 1; fi
done
""", "test", str(H17 / "regiones.sh")], check=True)


FAKE = r"""#!/bin/bash
set -eu
echo "$*" >> "$HOME/calls"
if [[ $SCENARIO == parallel ]]; then
  barrier() {
    touch "$HOME/$1"
    for i in {1..120}; do
      if [[ -f $HOME/$2 ]]; then return; fi
      /bin/sleep .02
    done
    exit 23
  }
  if [[ $* == 'compute instances create '* ]]; then barrier l4 tpu; fi
  if [[ $* == 'compute tpus tpu-vm create '* ]]; then barrier tpu l4; fi
fi
case "$*" in
'config get-value project') echo gen-lang-client-0253000117;;
'compute images list '*)
  if [[ $SCENARIO == hot || $SCENARIO == hot_capacity ]]; then
    value="$*"
    value=${value#*--filter=name=}
    echo "${value%% *}"
  fi;;
'storage cp --quiet gs://'*'.arranque.json '*) echo '{}' > "$5";;
'services list'*) printf '%s.googleapis.com\n' compute tpu aiplatform cloudbuild artifactregistry;;
'compute tpus tpu-vm accelerator-types list'*) echo '"v6e-1"';;
'compute tpus tpu-vm versions list'*) echo '"v2-alpha-tpuv6e"';;
'artifacts docker images describe'*) printf 'sha256:%064d\n' 3;;
'storage cp --quiet '*'modelos/'*'cal.json '*) echo '{"frame_shape":[1080,1920],"pixel_corners":[0,1]}' > "$5";;
'storage cp --quiet '*'onnx '*) echo model > "$5";;
'storage cp --quiet '*'clara.mp4 '*) echo video > "$5";;
'storage cp --quiet '*'/estado/'*'.pose '*) echo 08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d > "$5";;
'storage cp --quiet '*'estado/inicio') touch "$HOME/go";;
'storage cp --quiet '*'--if-generation-match=0 '*)
  rm -f "$HOME/go"
  cp "$5" "$HOME/plan";;
'storage cp --quiet '*'/prueba.json '*'/original.json') cp "$HOME/plan" "$5";;
'storage cp --quiet gs://'*'/zonas '*'/zonas') echo "us-central1-b,us-west1-a" > "$5";;
'storage ls '*'/intentos/*/reserva') echo gs://test/intentos/1/reserva;;
'storage ls '*'/fases/*')
  echo gs://test/fases/plan
  if [[ -e $HOME/finished-l4 ]]; then echo gs://test/fases/l4_byte.fin; fi;;
'storage ls '*'/estado/*')
  printf 'gs://test/estado/%s.listo\n' tpu l4
  if [[ -e $HOME/go ]]; then
    if [[ $* == */intentos/1/* ]]; then
      case "$SCENARIO" in
        shutdown|resume) touch "$HOME/finished-l4"; echo gs://test/estado/tpu.apagado;;
        worker) echo gs://test/estado/tpu.error;;
        lost_l4) touch "$HOME/missing";;
        *) printf 'gs://test/estado/%s.ok\n' l4 tpu;;
      esac
    else
      printf 'gs://test/estado/%s.ok\n' l4 tpu
    fi
  fi;;
'compute tpus tpu-vm describe'*) echo READY;;
'compute instances list'*)
  if [[ $* == *value\(status\)* && ( ! -e $HOME/missing || $* == *-a2-l4* ) ]]; then echo RUNNING; fi;;
'compute tpus tpu-vm create '*)
  z=${6#--zone=}
  metadata="$*"
  metadata=${metadata#*--metadata-from-file=startup-script=}
  worker=${metadata%%,*}
  grep -q "^TZONE=$z$" "$worker"
  grep -q "^ATT=intentos/" "$worker"
  if [[ $SCENARIO == *capacity && $z == us-central1-b ]]; then
    echo "RESOURCE_EXHAUSTED: There is no more capacity in the zone" >&2; exit 1
  fi;;
'compute instances create '*)
  if [[ $SCENARIO == capacity && $* == *--zone=us-west1-a* ]]; then
    echo "ZONE_RESOURCE_POOL_EXHAUSTED_WITH_DETAILS" >&2; exit 1
  fi
  if [[ $SCENARIO == denied ]]; then echo PERMISSION_DENIED >&2; exit 1; fi;;
'compute instances delete '*)
  if [[ $SCENARIO == lost_l4 && $4 == *-a1-l4 ]]; then echo NOT_FOUND >&2; exit 1; fi;;
esac
"""


def launcher(tmp_path, scenario):
    repo = tmp_path / "repo"
    dst = repo / "scripts/gcp/h17"
    shutil.copytree(H17, dst)
    for rel in ("cloudbuild.yaml", "scripts/gcp/Dockerfile.tpu", "scripts/gcp/Dockerfile.deepocsort",
                "scripts/gcp/startup_clara.sh"):
        shutil.copyfile(ROOT / rel, repo / rel)
    (repo / "src").mkdir()
    for file in ("clara.py", "yolo_pipeline.py", "detections_adapter.py"):
        (repo / "src" / file).touch()
    for file in ("comprobar.py", "evaluar.py"):
        (dst / file).write_text("")
    # Only bypass the fixture hashes, wall clock delay and separate report stage.
    launch = dst / "lanzar.sh"
    code = launch.read_text().replace("SECONDS - last_msg >= 30", "SECONDS - last_msg >= 0")
    for key, text in (
        ("MODEL_SHA", "model"), ("VIDEO_SHA", "video"),
        ("cal_sha", '{"frame_shape":[1080,1920],"pixel_corners":[0,1]}'),
    ):
        digest = hashlib.sha256((text + "\n").encode()).hexdigest()
        if key == "cal_sha":
            code = code.replace("5396baaf10ce98c481d886ed7100e04ff04c9d0eaeb8317ba26d8d7c67781ca6", digest)
        else:
            code = code.replace(key + "=", key + "=" + digest + " #", 1)
    launch.write_text(code.rsplit("\nrecoger", 1)[0] + "\n")
    for name, body in (
        ("gcloud", FAKE), ("sleep", "#!/bin/bash\nexit 0"),
        ("git", """#!/bin/bash
case "$*" in
  *' archive '*) tar -c -C "$HOME/repo" .;;
  *rev-parse*) printf '%040d\\n' 1;;
esac
"""), ("ffmpeg", '#!/bin/bash\necho video > "${!#}"'),
    ):
        f = tmp_path / name
        f.write_text(body)
        f.chmod(0o755)
    env = dict(os.environ, HOME=str(tmp_path), SCENARIO=scenario,
               PATH=str(tmp_path) + os.pathsep + os.environ["PATH"], H17_INTENTOS="2",
               H17_TPU_ZONES="us-central1-b,us-east1-d", H17_L4_ZONES="us-west1-a,us-east1-c")
    env.pop("CLARA_REFERENCIA", None)
    return launch, env


@pytest.mark.parametrize("scenario", ["parallel", "hot", "hot_capacity", "capacity", "shutdown", "lost_l4", "worker", "denied", "resume", "solo"])
def test_h17_attempts(tmp_path, scenario):
    import json

    script, env = launcher(tmp_path, scenario)
    if scenario == "resume":
        env["H17_INTENTOS"] = "1"

    def run(*args):
        return subprocess.run(["bash", str(script), *args], env=env, timeout=18, text=True,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    result = run("--solo-l4" if scenario == "solo" else "--ejecutar")
    if scenario == "resume":
        assert result.returncode and "--reanudar" in result.stdout, result.stdout
        result = run("--reanudar", json.loads((tmp_path / "plan").read_text())["job"])
    calls = (tmp_path / "calls").read_text()
    assert bool(result.returncode) == (scenario in ("denied", "worker")), result.stdout
    creates = [line for line in calls.splitlines() if " create " in line and "disks create" not in line]
    if scenario.startswith("hot"):
        assert "--data-disk=source=projects/" in calls and "--create-disk=image=clara-h17-l4-" in calls
        assert calls.count("disks create") == calls.count("disks delete") == (2 if scenario == "hot_capacity" else 1)
        assert "--type=hyperdisk-balanced" in calls
    else:
        assert "--data-disk" not in calls and "--create-disk" not in calls
    assert all("--spot " in c or "--provisioning-model=SPOT" in c for c in creates)
    assert calls.count("preproc/smoke_20261010_clara.mp4") == 1
    if scenario == "solo":
        assert len(creates) == 1 and "compute tpus" not in calls
    elif scenario == "hot_capacity":
        assert len(creates) == 3 and "-tpu --zone=us-east1-d" in calls
    elif scenario == "capacity":
        assert len(creates) == 4
        assert any("-tpu --zone=us-east1-d" in line for line in creates)
        assert any("-l4 --zone=us-east1-c" in line for line in creates)
    elif scenario in ("shutdown", "resume"):
        assert len(creates) == 3 and "-a2-tpu" in creates[2] and "us-east1-d" in creates[2]
        assert calls.index("instances delete") < calls.index(creates[2])
    elif scenario == "lost_l4":
        assert len(creates) == 4 and any("-a2-l4 --zone=us-east1-c" in line for line in creates)
    else:
        assert len(creates) == 2


def test_image_prepare_without_accelerators(tmp_path):
    launch, env = launcher(tmp_path, "new")
    result = subprocess.run(["bash", str(launch), "--precargar"], env=env, timeout=15,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text()
    assert calls.count("builds submit --no-source") == 2
    assert calls.count("images create clara-h17-") == 2
    assert calls.count("storage rm --quiet") == 2
    assert "compute instances create" not in calls and "tpu-vm create" not in calls
    assert "clip.mp4" not in calls and "preproc/" not in calls


@pytest.mark.parametrize("deep", ("0", "1"))
def test_images_per_role(tmp_path, deep):
    import sys
    import yaml

    launch, env = launcher(tmp_path, "new")
    env["H17_BUILD_DEEP"] = deep
    ctx = tmp_path / "repo"
    d = ctx / "scripts/gcp"
    subprocess.run([sys.executable, str(launch.with_name("preparar.py")), str(ctx), str(tmp_path)],
                   env=env, check=True)
    subprocess.run(["bash", "-n", str(tmp_path / "worker.sh")], check=True)
    cpu = (d / "Dockerfile.tpu").read_text()
    gpu = (d / "Dockerfile.deepocsort").read_text()
    assert "torch_xla[tpu]" in cpu and "google-cloud-storage" in cpu
    assert "transformers>=" not in cpu and "panns-inference" not in cpu
    assert ("yolo26x-cls.pt" in cpu) == (deep == "1")
    assert "yolo26x-cls.pt" not in gpu and "COPY --from=dependencias" in gpu
    assert "FROM nvidia/cuda:" in gpu and "check_gpu_stack.py" in gpu
    assert "clara@${_BASE_TAG}" in (ctx / "cloudbuild.yaml").read_text()
    for step in yaml.safe_load((H17 / "precarga.yaml").read_text())["steps"]:
        script = step["args"][-1].replace("$$", "$")
        subprocess.run(["bash", "-n", "-c", script], check=True)


def test_measure_pull_stream_and_overlap(tmp_path, monkeypatch):
    import runpy

    runtime = runpy.run_path(str(H17 / "arranque.py"))
    meter = runtime["Pull"]()
    assert meter.report()["descarga_s"] is None
    a, b = "a270940b3b74: ", "7f702385c1c8: "
    meter.line(a + "Downloading", 1)
    meter.line(b + "Downloading", 4)
    meter.line(a + "Downloading", 4.5)
    meter.line(a + "Download complete", 5)
    meter.line(a + "Extracting", 6)
    meter.line(b + "Verifying Checksum", 7)
    meter.line(a + "Pull complete", 10)
    assert meter.report()["descarga_s"] == 6
    assert meter.report()["descompresion_s"] == 4
    cli = tmp_path / "docker"
    cli.write_text("#!/bin/bash\n[[ -t 1 ]] || exit 3\n"
                   "echo 'a270940b3b74: Downloading'\necho 'a270940b3b74: Download complete'\n")
    cli.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    report, name = runtime["pull"]("pinned")
    assert name == "pinned" and report["descarga_s"] is not None
    assert report["descompresion_s"] is None


def test_preload_uses_exact_config_id(tmp_path, monkeypatch):
    import runpy
    import json

    runtime = runpy.run_path(str(H17 / "arranque.py"))
    expected = "sha256:" + "b" * 64
    image = "host/role@sha256:" + "c" * 64
    (tmp_path / "digest").write_text(image)
    with pytest.raises(ValueError, match="otra imagen"):
        runtime["preload"]("other", tmp_path)
    calls = []

    def inspect(cmd, **kwargs):
        calls.append(cmd)
        if "manifest" in cmd:
            return json.dumps({"config": {"digest": expected}})
        return expected if not fail else "sha256:" + "9" * 64

    monkeypatch.setattr(subprocess, "check_output", inspect)
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    fail = False
    measured, actual = runtime["preload"](image, tmp_path)
    assert measured["descarga_s"] == 0 and measured["carga_local_s"] >= 0 and actual == expected
    assert [c[1] for c in calls] == ["manifest", "load", "image"]
    fail = True
    with pytest.raises(ValueError, match="no coincide"):
        runtime["preload"](image, tmp_path)
