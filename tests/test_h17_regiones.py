"""Run the real H17 launcher against isolated fake Cloud Shell commands."""
import hashlib
import json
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
      *west*) echo 'NOT_FOUND' >&2; return 1 ;;
      'compute machine-types describe g2-standard-8'*) return 0 ;;
      *) exit 3 ;;
    esac
}
h17_zonas l4 us-west1-c,us-east1-c,us-central1-b,us-east1-c
[[ ${ZONAS[*]} == "us-east1-c us-central1-b" ]]
h17_orden us-east1-c "${ZONAS[@]}" us-east1-d
[[ ${ZONAS[*]} == "us-central1-b us-east1-d us-east1-c" ]]
for msg in 'PERMISSION_DENIED' 'RESOURCE_EXHAUSTED: quota exceeded' 'ZONE_RESOURCE_POOL_EXHAUSTED (rate_limit)' 'timeout'; do
    echo "$msg" > "$TMP/problem"
    if h17_sin_capacidad "$TMP/problem"; then exit 1; fi
done
""", "test", str(H17 / "regiones.sh")], check=True)


FAKE = r"""#!/bin/bash
set -eu
echo "$*" >> "$HOME/calls"
if [[ $* == *"compute tpus"* || $* == *"compute disks"* || $* == *"-tpu"* ]]; then exit 23; fi
case "$*" in
'config get-value project') echo gen-lang-client-0253000117;;
'compute images list '*)
  if [[ $SCENARIO == hot || $SCENARIO == hot_capacity ]]; then
    value="$*"
    value=${value#*--filter=name=}
    echo "${value%% *}"
  fi;;
'storage cp --quiet gs://'*'.arranque.json '*) echo '{}' > "$5";;
'services list'*) printf '%s.googleapis.com\n' compute aiplatform cloudbuild artifactregistry;;
'artifacts docker images describe'*) printf 'sha256:%064d\n' 3;;
'storage cp --quiet '*'modelos/'*'cal.json '*) echo '{"frame_shape":[1080,1920],"pixel_corners":[0,1]}' > "$5";;
'storage cp --quiet gs://'*'onnx '*) echo model > "$5";;
'storage cp --quiet '*'clara.mp4 '*) echo video > "$5";;
'storage cp --quiet '*'/estado/'*'.pose '*) echo 08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d > "$5";;
'storage cp --quiet '*'estado/inicio') touch "$HOME/go";;
'storage cat '*'/logs/l4.parcial.log') echo '[progreso] 40/1800';;
'storage cp --quiet '*'--if-generation-match=0 '*)
  rm -f "$HOME/go"
  cp "$5" "$HOME/plan";;
'storage cp --quiet '*'/prueba.json '*'/original.json') cp "$HOME/plan" "$5";;
'storage cp --quiet gs://'*'/zonas '*'/zonas') echo ",us-west1-a" > "$5";;
'storage ls '*'/intentos/*/reserva') echo gs://test/intentos/1/reserva;;
'storage ls '*'/fases/*')
  echo gs://test/fases/plan
  if [[ -e $HOME/finished-l4 ]]; then echo gs://test/fases/l4_base.fin; fi;;
'storage ls '*'/estado/*')
  printf 'gs://test/estado/%s.listo\n' l4
  if [[ -e $HOME/go ]]; then
    if [[ $* == */intentos/1/* ]]; then
      case "$SCENARIO" in
        resume) touch "$HOME/missing";;
        worker) echo gs://test/estado/l4.error;;
        lost_l4) touch "$HOME/missing";;
        *) printf 'gs://test/estado/%s.ok\n' l4;;
      esac
    else
      printf 'gs://test/estado/%s.ok\n' l4
    fi
  fi;;
'compute instances list'*)
  if [[ $* == *value\(status\)* && ( ! -e $HOME/missing || $* == *-a2-l4* ) ]]; then echo RUNNING; fi;;
'compute instances create '*)
  metadata="$*"
  metadata=${metadata#*--metadata-from-file=startup-script=}
  cp "${metadata%% *}" "$HOME/start.sh"
  if [[ $SCENARIO == *capacity && $* == *--zone=us-west1-a* ]]; then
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
    for rel in ("cloudbuild.yaml", "scripts/gcp/Dockerfile.deepocsort",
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
    for key in ("CLARA_REFERENCIA", "H17_IMAGENES", "H17_PRECARGA", "RECONSTRUIR"):
        env.pop(key, None)
    return launch, env


@pytest.mark.parametrize("scenario", ["hot", "hot_capacity", "capacity", "lost_l4", "worker", "denied", "resume", "solo"])
def test_h17_attempts(tmp_path, scenario):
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
    assert "compute tpus" not in calls and "disks create" not in calls and "tpu.image" not in calls
    assert ("--create-disk=image=clara-h17-l4-" in calls) == scenario.startswith("hot")
    assert "--data-disk" not in calls
    assert all("--provisioning-model=SPOT" in c and "--machine-type=g2-standard-8" in c for c in creates)
    assert calls.count("preproc/smoke_20261010_clara.mp4") == 1
    plan = json.loads((tmp_path / "plan").read_text())
    assert plan["solo_l4"] == 1 and plan["tpu"] == "" and plan["deep"] == 0
    assert plan["comparar_l4"] == int(scenario == "solo")
    worker = (tmp_path / "start.sh").read_text()
    assert f'COMPARAR={plan["comparar_l4"]}\n' in worker
    assert "CLARA_ACCELERATOR=nvidia" in worker and "--accelerator cuda" in worker
    assert all(x not in worker for x in ("render_manifest", "--accelerator tpu", "PJRT_DEVICE", "hybrid_coordinator"))
    if scenario.endswith("capacity"):
        assert len(creates) == 2 and "-l4 --zone=us-east1-c" in creates[1]
    elif scenario in ("lost_l4", "resume"):
        assert len(creates) == 2 and "-a2-l4 --zone=us-east1-c" in creates[1]
        assert calls.index("instances delete") < calls.index(creates[1])
    else:
        assert len(creates) == 1


@pytest.mark.parametrize("args", [[], ["--comprobar"], ["--comprobar-l4"], ["--con-deep"], ["--precargar", "--con-deep"]])
def test_l4_preflight_and_disabled_modes(tmp_path, args):
    script, env = launcher(tmp_path, "hot")
    result = subprocess.run(["bash", str(script), *args], env=env, timeout=12, text=True, capture_output=True)
    disabled = "--con-deep" in args
    assert bool(result.returncode) == disabled, result.stderr
    calls = (tmp_path / "calls").read_text() if not disabled else ""
    assert " create " not in calls and "builds submit" not in calls and "tpu" not in calls
    assert not disabled or not (tmp_path / "calls").exists()


@pytest.mark.parametrize("patch", [dict(solo_l4=0), dict(deep=1), dict(tpu="image"), dict(xla_module_sha256="abc")])
def test_no_hybrid_recovery(tmp_path, patch):
    script, env = launcher(tmp_path, "hot")
    job = "hyb-261228021307-779c1cc6"
    plan = dict(job=job, git_base="1"*40, recovery=1, variante="h17_e2e", solo_l4=1, deep=0, tpu="",
                clip_sha256="3"*64, cal_sha256="1"*64, ensayo="3"*24, l4="registry")
    plan.update(patch)
    (tmp_path / "plan").write_text(json.dumps(plan))
    r = subprocess.run(["bash", str(script), "--reanudar", job], env=env, capture_output=True, text=True)
    assert r.returncode and "Sólo se reanudan pruebas NVIDIA L4" in r.stderr
    calls = (tmp_path / "calls").read_text().splitlines()
    assert len(calls) == 2 and all(c.startswith(("config get-value", "storage cp --quiet gs://")) for c in calls)


def test_image_prepare_without_accelerators(tmp_path):
    launch, env = launcher(tmp_path, "new")
    result = subprocess.run(["bash", str(launch), "--precargar"], env=env, timeout=15,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    calls = (tmp_path / "calls").read_text()
    assert calls.count("builds submit --no-source") == 1
    assert calls.count("images create clara-h17-l4-") == 1
    assert calls.count("storage rm --quiet") == 1
    assert "compute instances create" not in calls and "tpu-vm create" not in calls
    assert "clip.mp4" not in calls and "preproc/" not in calls
    assert not (tmp_path / "pose").exists()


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
    assert not (d / "Dockerfile.tpu").exists()
    gpu = (d / "Dockerfile.deepocsort").read_text()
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
    import json
    import runpy

    runtime = runpy.run_path(str(H17 / "arranque.py"))
    layers = ["sha256:" + "1" * 64, "sha256:" + "2" * 64]
    cfg_payload = json.dumps({
        "rootfs": {"type": "layers", "diff_ids": layers},
        "config": {
            "Env": ["PATH=/opt/venv/bin:/usr/bin", "CLARA_ACCELERATOR=tpu"],
            "Entrypoint": ["python", "src/clara.py"],
            "Cmd": None,
            "WorkingDir": "/app",
            "User": "",
        },
    }).encode("utf-8")
    expected = "sha256:" + hashlib.sha256(cfg_payload).hexdigest()
    manifest_digest = "sha256:" + "c" * 64
    image = f"us-central1-docker.pkg.dev/proj/repo/clara@{manifest_digest}"
    (tmp_path / "digest").write_text(image)
    with pytest.raises(ValueError, match="otra imagen"):
        runtime["preload"]("other", tmp_path)

    # 1. Classic Docker graphdriver: local .Id == config.digest (no blob fetch needed)
    calls = []

    def inspect_classic(cmd, **kwargs):
        calls.append(cmd)
        if cmd[:3] == ["docker", "manifest", "inspect"]:
            return json.dumps({"config": {"digest": expected}})
        if cmd == ["docker", "image", "inspect", "clara-h17:offline"]:
            return json.dumps([{"Id": expected}])
        if cmd == ["docker", "image", "inspect", "--format={{.Id}}", expected]:
            return expected
        raise AssertionError(f"Comando inesperado: {cmd}")

    monkeypatch.setattr(subprocess, "check_output", inspect_classic)
    monkeypatch.setattr(subprocess, "run", lambda cmd, check: calls.append(cmd))
    measured, actual = runtime["preload"](image, tmp_path)
    assert measured["descarga_s"] == 0 and measured["carga_local_s"] >= 0 and actual == expected
    assert [c[1] for c in calls] == ["manifest", "load", "image", "image"]

    # 2. Docker 29+ containerd image store: .Id is a synthesized OCI index digest,
    #    not config.digest. Verify via Registry V2 config blob (with 401 token exchange
    #    and cross-host redirect stripping Authorization) + RootFS.Layers + Config.
    oci_local_id = "sha256:" + "9" * 64
    (tmp_path / "config.json").unlink(missing_ok=True)
    local_doc = {
        "Id": oci_local_id,
        "RootFS": {"Type": "layers", "Layers": list(layers)},
        "Config": {
            "Env": ["PATH=/opt/venv/bin:/usr/bin", "CLARA_ACCELERATOR=tpu"],
            "Entrypoint": ["python", "src/clara.py"],
            "Cmd": None,
            "WorkingDir": "/app",
            "User": "",
        },
    }

    def inspect_containerd(cmd, **kwargs):
        if cmd[:3] == ["docker", "manifest", "inspect"]:
            return json.dumps({"config": {"digest": expected}})
        if cmd == ["docker", "image", "inspect", "clara-h17:offline"]:
            return json.dumps([local_doc])
        if cmd == ["docker", "image", "inspect", "--format={{.Id}}", oci_local_id]:
            return oci_local_id
        if cmd == ["gcloud", "auth", "print-access-token"]:
            return "oauth-tok\n"
        raise AssertionError(f"Comando inesperado: {cmd}")

    import io
    import urllib.error
    import urllib.request

    http_calls = []

    class FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.close()

    class FakeOpener:
        def open(self, req, timeout=None):
            url = req.full_url
            auth = req.get_header("Authorization")
            http_calls.append((url, auth))
            if "/v2/token" in url:
                assert auth.startswith("Basic ")
                return FakeResp(json.dumps({"token": "reg-jwt"}).encode("utf-8"))
            if auth == "Bearer oauth-tok":
                hdrs = {"WWW-Authenticate": (
                    'Bearer realm="https://us-central1-docker.pkg.dev/v2/token",'
                    'service="us-central1-docker.pkg.dev",'
                    'scope="repository:proj/repo/clara:pull"'
                )}
                raise urllib.error.HTTPError(url, 401, "Unauthorized", hdrs, io.BytesIO(b""))
            assert auth == "Bearer reg-jwt"
            return FakeResp(cfg_payload)

    monkeypatch.setattr(subprocess, "check_output", inspect_containerd)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: FakeOpener())
    measured2, actual2 = runtime["preload"](image, tmp_path)
    assert measured2["descarga_s"] == 0 and actual2 == oci_local_id
    assert len(http_calls) == 3

    # Verify cross-host redirect handler strips Authorization header (e.g. GAR -> GCS signed URL)
    redirect_handler = runtime["_StripCrossHostAuth"]()
    orig = urllib.request.Request(
        "https://us-central1-docker.pkg.dev/v2/proj/repo/clara/blobs/" + expected,
        headers={"Authorization": "Bearer reg-jwt"},
    )
    same_host = redirect_handler.redirect_request(
        orig, None, 302, "Found", {}, "https://us-central1-docker.pkg.dev/other"
    )
    assert same_host.get_header("Authorization") == "Bearer reg-jwt"
    cross_host = redirect_handler.redirect_request(
        orig, None, 302, "Found", {}, "https://storage.googleapis.com/bucket/blob?X-Goog-Signature=abc"
    )
    assert cross_host.get_header("Authorization") is None

    # 3. Tampered local layers or env must be rejected
    local_doc["RootFS"]["Layers"] = ["sha256:" + "f" * 64]
    with pytest.raises(ValueError, match="no coincide"):
        runtime["preload"](image, tmp_path)

    local_doc["RootFS"]["Layers"] = list(layers)
    local_doc["Config"]["Env"] = ["PATH=/evil"]
    with pytest.raises(ValueError, match="no coincide"):
        runtime["preload"](image, tmp_path)

    # 4. Fallback to clara-h17:offline if daemon rejects raw sha256 ID lookup
    local_doc["Config"]["Env"] = ["PATH=/opt/venv/bin:/usr/bin", "CLARA_ACCELERATOR=tpu"]

    def inspect_no_raw_id(cmd, **kwargs):
        if cmd == ["docker", "image", "inspect", "--format={{.Id}}", oci_local_id]:
            raise subprocess.CalledProcessError(1, cmd)
        return inspect_containerd(cmd, **kwargs)

    monkeypatch.setattr(subprocess, "check_output", inspect_no_raw_id)
    _, actual_tag = runtime["preload"](image, tmp_path)
    assert actual_tag == "clara-h17:offline"


@pytest.mark.parametrize("layout", ["legacy", "oci"])
def test_preload_verifies_archived_config_without_credentials(tmp_path, monkeypatch, layout):
    import io
    import json
    import runpy
    import tarfile
    import urllib.request

    rt = runpy.run_path(str(H17 / "arranque.py"))
    image = "us-central1-docker.pkg.dev/p/r/image@sha256:" + "a" * 64
    tag = rt["OFFLINE_TAG"]
    layers = ["sha256:" + "b" * 64]
    raw = json.dumps({"rootfs": {"type": "layers", "diff_ids": layers},
                      "config": {"WorkingDir": "/app"}}).encode()
    key = hashlib.sha256(raw).hexdigest()
    local = {"Id": "sha256:" + "c" * 64, "Config": {"WorkingDir": "/app"},
             "RootFS": {"Type": "layers", "Layers": layers}}
    (tmp_path / "digest").write_text(image)
    source = "blobs/sha256/" + key if layout == "oci" else key + ".json"
    with tarfile.open(tmp_path / "runtime.tar", "w") as tar:
        for name, data in [("other/layer.tar", b"layer"), (source, raw)]:
            member = tarfile.TarInfo(name)
            member.size = len(data)
            tar.addfile(member, io.BytesIO(data))

    def inspect(args, **kwargs):
        if args[:3] == ["docker", "manifest", "inspect"]:
            return json.dumps({"config": {"digest": "sha256:" + key}})
        if args == ["docker", "image", "inspect", tag]:
            return json.dumps([local])
        if args == ["docker", "image", "inspect", "--format={{.Id}}", local["Id"]]:
            return identity
        raise AssertionError(args)

    monkeypatch.setattr(subprocess, "run", lambda args, check: None)
    monkeypatch.setattr(subprocess, "check_output", inspect)
    identity = local["Id"]
    report, executable = rt["preload"](image, tmp_path)
    assert executable == identity and report["verificacion"] == "config_local"
    identity = "sha256:" + "d" * 64
    with pytest.raises(ValueError, match="contradictorio"):
        rt["preload"](image, tmp_path)
    local["Config"]["Volumes"] = {"/app": {}}
    with pytest.raises(ValueError, match="Volumes"):
        rt["preload"](image, tmp_path)
    req = urllib.request.Request("https://host/v2/source", headers={"Authorization": "Bearer fake"})
    with pytest.raises(ValueError, match="HTTPS"):
        rt["_StripCrossHostAuth"]().redirect_request(req, None, 302, "Found", {}, "http://host/other")


def test_launcher_update_reuses_only_compatible_images(tmp_path):
    """Real Git history, simulated GCP and a legacy H17 cache key."""
    launch, env = launcher(tmp_path, "hot")
    (tmp_path / "git").unlink()
    repo = tmp_path / "repo"
    for name in ("lucia_pipeline.py", "video_preprocessor.py", "match_report.py", ".dockerignore"):
        (repo / name).touch()
    for name in ("H17_IMAGENES", "RECONSTRUIR", "H17_PRECARGA", "GIT_DIR", "GIT_WORK_TREE"):
        env.pop(name, None)
    cli = tmp_path / "gcloud"
    cli.write_text(FAKE.replace("'artifacts docker images describe'*)", """
'artifacts docker images describe'*':prueba-h17-'*)
  if [[ $* != *"$EXPECTED_TAG"* || $* == *"$MISSING_TAG"* ]]; then
    echo NOT_FOUND >&2
    exit 1
  fi
  printf 'sha256:%064d\\n' 3;;
'artifacts docker images describe'*)"""))

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], env=env, text=True).strip()

    def commit():
        git("add", "-A")
        git("-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-qm", "fixture")
        return git("rev-parse", "HEAD")

    def run(mode, *args):
        (tmp_path / "calls").write_text("")
        result = subprocess.run(["bash", str(launch), mode, *args], env=env, timeout=20,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        calls = (tmp_path / "calls").read_text()
        assert "builds submit" not in calls, result.stdout
        if result.returncode or mode == "--comprobar":
            assert " create " not in calls, result.stdout
        return result

    git("init", "-q")
    (launch.parent / "estado.sh").unlink()
    module = repo / "src/yolo_pipeline.py"
    module.write_bytes(b"# legacy pose\n")
    original = commit()
    base = "sha256:" + "3".zfill(64)
    key = hashlib.sha256((original + base).encode() + b"".join(
        (launch.parent / name).read_bytes() for name in ("preparar.py", "worker.sh", "lanzar.sh")
    )).hexdigest()[:24]
    env.update(EXPECTED_TAG="prueba-h17-" + key, MISSING_TAG="absent")
    launch.write_text(launch.read_text() + "\n# launcher only\n")
    (launch.parent / "arranque.py").write_text("# host update\n")
    (launch.parent / "estado.sh").write_text("# host diagnostics\n")
    # La revisión intermedia cambió la pose. La reversa restaura exactamente los bytes de la imagen.
    module.write_bytes(b"# temporary XLA change\n")
    commit()
    module.write_bytes(b"# legacy pose\n")
    current = commit()
    result = run("--ejecutar")
    assert result.returncode == 0, result.stdout
    plan = json.loads((tmp_path / "plan").read_text())
    assert plan["git_base"] == original and plan["git_lanzador"] == current and plan["ensayo"] == key
    env["H17_IMAGENES"] = original[:9]
    result = run("--comprobar")
    assert result.returncode == 0 and "usará la precarga" in result.stdout, result.stdout
    env["MISSING_TAG"] = "-l4"
    assert run("--ejecutar").returncode != 0
    env.update(MISSING_TAG="absent", SCENARIO="cold")
    assert "Falta la precarga" in run("--ejecutar").stdout
    env["SCENARIO"] = "hot"
    result = run("--ejecutar")
    assert result.returncode == 0, result.stdout
    env.pop("H17_IMAGENES")
    plan = json.loads((tmp_path / "plan").read_text())
    result = run("--reanudar", plan["job"])
    assert result.returncode == 0, result.stdout
    module.write_bytes(module.read_bytes() + b"\n# unpinned change\n")
    commit()
    env["H17_IMAGENES"] = original
    assert "difiere" in run("--ejecutar").stdout
    env.pop("H17_IMAGENES")
    module.write_bytes(b"# legacy pose\n")
    (repo / "src/clara.py").write_text("# inference change")
    commit()
    assert "cambió" in run("--reanudar", plan["job"]).stdout
    env["H17_IMAGENES"] = original
    assert "difiere" in run("--ejecutar").stdout


@pytest.mark.parametrize("scenario", [
    "wait", "ready", "failed", "another", "no_log", "denied", "pending", "failed_import",
    "status", "worker_logs", "tpu",
])
def test_h17_disconnected_shell(tmp_path, scenario):
    script, env = launcher(tmp_path, scenario)
    job = "hyb-260101010101-1234abcd"
    uid = "00000000-1111-2222-3333-444444444444"
    role, size = ("tpu", "16") if scenario == "tpu" else ("l4", "48")
    project = "gen-lang-client-0253000117"
    bucket = "gs://clara-scouting-" + project
    folder = f"{bucket}/h17-temporal/{job}/{role}"
    local = tmp_path / "CLARA_pruebas" / job
    local.mkdir(parents=True)
    (local.parent / "hyb-260101010102-aaaaaaaa").mkdir()
    if scenario != "no_log":
        (local / f"build-cache-{role}.log").write_text(f"Created [https://test/builds/{uid}].\n")
    if scenario == "worker_logs":
        (local / "prueba.json").write_text("{}")
    env.update(UID_TEST=uid, ROLE_TEST=role, FOLDER=folder, SIZE_TEST=size, DIGEST="a" * 64,
               ROOT_TEST=f"{bucket}/out/smoke_20261010_{job}")
    (tmp_path / "gcloud").write_text(r"""#!/bin/bash
set -eu
echo "$*" >> "$HOME/calls"
case "$*" in
  'builds describe '*)
    [[ $3 == "$UID_TEST" ]] || exit 19
    if [[ $SCENARIO == status ]]; then echo WORKING; exit; fi
    state=SUCCESS
    if [[ $SCENARIO == failed ]]; then state=FAILURE; fi
    if [[ $SCENARIO == another ]]; then FOLDER="$FOLDER/../l4"; fi
    if [[ $SCENARIO == wait && ! -e $HOME/working ]]; then touch "$HOME/working"; state=WORKING; fi
    printf '{"status":"%s","substitutions":{"_DIR":"%s","_IMAGE":"%s","_SIZE":"%s"}}\n' \
      "$state" "$FOLDER" "us-central1-docker.pkg.dev/$CLOUDSDK_CORE_PROJECT/clara-repo/clara@sha256:$DIGEST" "$SIZE_TEST" ;;
  'logging read '*) echo '[{"textPayload":"Pull complete"}]' ;;
  'compute images list '*)
    case "$SCENARIO" in
      ready) echo READY;; denied) exit 12;; pending) echo PENDING;;
    esac ;;
  'storage ls '*'intentos/**')
    for suffix in 1/reserva 1/logs/l4.log 10/reserva 10/logs/l4.parcial.log 10/logs/l4.log 10/logs/tpu.parcial.log 10/estado/tpu.listo; do
      echo "$ROOT_TEST/intentos/$suffix"
    done ;;
  'storage ls '*'fases/*') echo "$ROOT_TEST/fases/plan";;
  'storage cat '*) echo "content $3";;
  'storage ls '*) [[ $3 == "$FOLDER/runtime.tar.gz" ]];;
  'compute images create '*)
    [[ $4 == "clara-h17-$ROLE_TEST-${DIGEST:0:40}" && $* == *"--source-uri=$FOLDER/runtime.tar.gz"* ]] || exit 17
    if [[ $SCENARIO == failed_import ]]; then exit 5; fi ;;
  'compute images describe '*) echo READY ;;
  'storage rm '*) [[ $* == "storage rm --quiet $FOLDER/runtime.tar.gz" ]];;
  *) exit 99 ;;
esac
""")
    readonly = scenario in ("status", "worker_logs")
    args = ["--estado"] if readonly else ["--recuperar-precarga", uid]
    result = subprocess.run(["bash", str(script), *args], env=env, timeout=6,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    calls = (tmp_path / "calls").read_text()
    assert all(c.startswith(("builds describe ", "logging read ", "compute images ", "storage ls ",
                             "storage cat ", "storage rm ")) for c in calls.splitlines())
    assert (result.returncode == 0) == (readonly or scenario in ("wait", "ready")), result.stdout
    assert ("compute images create " in calls) == (scenario in ("wait", "failed_import"))
    assert ("storage rm " in calls) == (scenario == "wait")
    if scenario == "wait":
        assert "WORKING" in result.stdout and calls.count("builds describe ") == 2
    if scenario == "status":
        assert job in result.stdout and uid in result.stdout and "Pull complete" in result.stdout
    if scenario == "worker_logs":
        assert "Intento 10" in result.stdout and "tpu.listo" in result.stdout
        assert "10/logs/l4.log" in calls and "10/logs/tpu.parcial.log" in calls
        assert "1/logs/l4.log" not in calls and "l4.parcial.log" not in calls
