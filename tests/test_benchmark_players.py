"""CPU checks of launch isolation and the stage 3 report. No GCP credentials."""
from contextlib import contextmanager
from copy import deepcopy
import inspect
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
import lucia_pipeline
import radio_embedder as radio
from player_registry import rebuild
from scripts.gcp import benchmark_l4 as bench, benchmark_players as players, validate_players as validator


def fixture():
    d = dict(fps=60, identify=True, id_model="gemini-helium", tracks=[], track_samples=[],
             run=dict(modelos=dict(ocr=dict(backend="vertex_ai", modelo="gemini-helium"))),
             ocr_resolve_stats=dict(max_workers=16, requests=2, failures=0, throttling=0, prep_failures=0))
    visual = dict(nombre=radio.RADIO_MODEL, revision=radio.RADIO_REVISION, dim=radio.RADIO_DIM,
                  input_hw=list(radio.RADIO_HW), descriptor="summary_l2", precision="bf16")
    d["run"]["modelos"]["apariencia"] = dict(visual, habilitado=True)
    d["run_signature"] = dict(params=dict(appearance=visual))
    d["appearance_stats"] = dict(valid_crops=10, embedding_s=.08, device="cuda:0")
    for t, start in ((19, 0), (3, 30)):
        ss = [dict(frame=f) for f in range(start, start+5)]
        ident = dict(number=7, scope_stable=True, identity_scope="side:A", confidence=.97,
                     per_image=[dict(**s, legible=True, reading=7) for s in ss])
        d["tracks"].append(dict(id=t, side="A", samples=5, identity=ident, appearance_embedding=[1.] + [0.]*(radio.RADIO_DIM-1)))
        d["track_samples"].append(dict(id=t, samples=ss))
    rebuild(d)
    summary = dict(
        timing=dict(loop_wall_s=72., post_loop_breakdown_s=dict(team_cluster_s=0.01, ocr_wait_s=28.5)),
        quality=80, fps_final=21., fps_process=16.,
    )
    return summary, d


class TestBenchmarkPlayers(unittest.TestCase):
    def test_registry_integrity_and_scoring(self):
        s, d = fixture()
        report = players.summarize(s, d, expected_workers=16)
        self.assertEqual(report["ids_confirmados"], 1)
        self.assertEqual(report["fps_bucle"], 25.)
        self.assertEqual(report["fps_proceso"], 16.)
        self.assertEqual(report["desglose_post_s"]["team_cluster_s"], 0.01)
        self.assertFalse(report["incidencias"])
        self.assertIn(
            "No se verificó Gemini Helium por Vertex",
            players.summarize(s, d, expected_workers=12)["incidencias"],
        )
        for bad_workers in (0, 3, 17, True):
            _, d_bad = fixture()
            d_bad["ocr_resolve_stats"]["max_workers"] = bad_workers
            self.assertIn(
                "No se verificó Gemini Helium por Vertex",
                players.summarize(s, d_bad)["incidencias"],
            )
        d["ocr_resolve_stats"]["failures"] = 1
        s["timing"]["loop_wall_s"] = 80.
        report = players.summarize(s, d)
        self.assertTrue(report["minimo_bucle_21"])
        self.assertFalse(report["objetivo_bucle_24"])
        self.assertIn("OCR failures = 1", report["incidencias"])
        d["track_samples"][1]["samples"][0]["frame"] = 4
        with self.assertRaises(ValueError):
            players.audit(d)

    def test_one_confirmed_and_eleven_unresolved_do_not_pass_coverage(self):
        summary, data = fixture()
        data["tracks"][1]["identity"]["mixed_identities"] = True
        for n in range(10):
            for field in ("tracks", "track_samples"):
                copy = deepcopy(data[field][1])
                copy["id"] = n + 100
                data[field].append(copy)
        rebuild(data)
        report = players.summarize(summary, data)
        self.assertTrue(report["objetivo_bucle_24"])
        self.assertFalse(report["cobertura_completa"])
        self.assertEqual(report["cobertura_observaciones"], 1/12)
        self.assertEqual(report["sin_id"], 11)
        self.assertEqual(report["cuadros_por_ocupacion"][0], 1790)
        data["track_samples"][-1]["samples"][0]["frame"] = 31
        with self.assertRaises(ValueError):
            players.audit(data)

    def test_audit_rejects_stale_registry(self):
        for field, value in (("needs_review", True), ("number", 8), ("mixed_identities", True)):
            _, data = fixture()
            data["tracks"][1]["identity"][field] = value
            with self.assertRaises(ValueError):
                players.audit(data)

    def test_visual_evidence(self):
        _, data = fixture()
        data["track_samples"][0]["samples"][0].update(court_x=4, court_y=7)
        ref = validator.template(data, "test")
        self.assertEqual(ref["cuadros"][0]["cuadro_video"], 3600)
        self.assertEqual(ref["cuadros"][0]["jugadoras"][0]["posicion_m"], [4, 7])
        with self.assertRaises(ValueError):
            validator.evaluate(data, ref)
        for frame in ref["cuadros"]:
            frame["revisado"] = True
            for label in frame["jugadoras"]:
                self.assertIsNone(label["dorsal"])
                label.update(lado="A", dorsal=7)
        result = validator.evaluate(data, ref)
        self.assertTrue(result["muestra_aprobada"])
        self.assertEqual(result["regresos_correctos"], 1)
        self.assertEqual(result["por_jugadora"]["A#7"]["aciertos"], 4)
        data["tracks"][1]["player_id"] = "P0003"
        result = validator.evaluate(data, ref)
        self.assertFalse(result["muestra_aprobada"])
        self.assertEqual(result["cambios_id"], 1)
        rebuild(data)
        ref["cuadros"][0]["jugadoras"][0]["dorsal"] = 9
        result = validator.evaluate(data, ref)
        self.assertEqual(result["fusiones_erroneas"], 1)
        self.assertFalse(result["muestra_aprobada"])
        ref["cuadros"][0]["jugadoras"][0].update(track_id=None)
        result = validator.evaluate(data, ref)
        self.assertEqual((result["omitidas"], result["sobrantes"]), (1, 1))
        self.assertFalse(result["muestra_aprobada"])
        ref["cuadros"].pop()
        with self.assertRaises(ValueError):
            validator.evaluate(data, ref)

    def test_default_appearance_and_explicit_legacy_route(self):
        parser = lucia_pipeline._build_argparser()
        self.assertFalse(parser.parse_args(["clip.mp4"]).vit)
        defaults = parser.parse_args(["clip.mp4", "--vit"])
        self.assertEqual(defaults.vit_model, radio.RADIO_MODEL)
        self.assertEqual(inspect.signature(lucia_pipeline.ingest_match).parameters["vit_model"].default,
                         radio.RADIO_MODEL)
        old = "google/siglip-base-patch16-224"
        legacy = parser.parse_args(["clip.mp4", "--vit", "--vit-model", old])
        with patch.dict(sys.modules, team_classifier=SimpleNamespace(SiglipEmbedder=lambda **kw: kw)):
            self.assertEqual(radio.make_embedder(legacy.vit_model, "cpu")["model_name"], old)

    def test_stage3_requires_actual_radio_output(self):
        for key, value in (("nombre", "google/siglip-base-patch16-224"), ("revision", "main"),
                           ("habilitado", False), ("dim", 768), ("descriptor", "cls")):
            summary, data = fixture()
            data["run"]["modelos"]["apariencia"][key] = value
            self.assertTrue(players.summarize(summary, data)["incidencias"], key)
        for vector in ([1, 0], [float("nan")]*radio.RADIO_DIM, [0.]*radio.RADIO_DIM):
            summary, data = fixture()
            data["tracks"][0]["appearance_embedding"] = vector
            self.assertIn("Vector de apariencia inválido", players.summarize(summary, data)["incidencias"])
        summary, data = fixture()
        data["appearance_stats"]["device"] = "cpu"
        self.assertTrue(players.summarize(summary, data)["incidencias"])

    def test_report_is_still_keyed_by_track(self):
        _, d = fixture()
        with TemporaryDirectory() as temp:
            (Path(temp)/"scouting_data.json").write_text(json.dumps(d))
            report = lucia_pipeline._build_scouting_report(Path(temp))
        entries = report["team_a"]["metrics_per_player"]
        self.assertEqual(entries["19"]["player_id"], entries["3"]["player_id"])
        self.assertEqual(report["tactical_flags"]["n_left_confirmed_players"], 1)

    @contextmanager
    def simulated_launch(self):
        with TemporaryDirectory() as temp:
            home = Path(temp)
            repo = home / "CLARA"
            for name in ("scripts/gcp/check_court_calibration.py",
                         "scripts/gcp/cal_seis.mjs", "mira/lib/homography.js",
                         "scripts/gcp/launch_match.sh", "scripts/gcp/startup_clara.sh",
                         "scripts/gcp/run_etapa1_l4.sh", "scripts/gcp/run_etapa3_l4.sh",
                         "scripts/gcp/benchmark_players.py", "src/player_registry.py",
                         "scripts/gcp/Dockerfile.etapa3", "src/radio_embedder.py"):
                (repo/name).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(ROOT/name, repo/name)
            for name in ("Dockerfile.gcp", "cloudbuild.yaml", ".dockerignore", "lucia_pipeline.py",
                         "video_preprocessor.py", "match_report.py"):
                (repo/name).touch()
            for flags in (["init", "-q"], ["add", "."], ["-c", "user.email=test@example.org",
                          "-c", "user.name=test", "commit", "-qm", "fixture"]):
                subprocess.run(["git", *flags], cwd=repo, check=True)
            fake = home/"gcloud"
            fake.write_text('#!/bin/bash\necho "$*" >> "$HOME/log"\n')
            with fake.open("a") as handle:
                handle.write('if [[ "$*" == "storage cat gs://bucket/modelos/smoke_20261010_cal.json" ]]; then cat "$HOME/cal.json"; fi\n')
                handle.write('if [[ "$*" == "storage cp --no-clobber "* ]]; then cp -n "$4" "$HOME/candidate.json"; fi\n')
                handle.write('if [[ "$*" == "storage cat gs://bucket/modelos/smoke_20261010_cal_6_"* ]]; then cat "$HOME/candidate.json"; fi\n')
            fake.chmod(0o755)
            env = dict(os.environ, HOME=temp, PROJECT_ID="demo", BUCKET="bucket", ZONE="us-west1-b",
                       MACHINE_TYPE="g2-standard-24", CLARA_VISIBLE_CORES="7",
                       PATH=temp + ":" + os.environ["PATH"])
            cmd = ["bash", "scripts/gcp/run_etapa3_l4.sh"]
            yield home, repo, env, cmd

    def test_visible_vcpus_and_single_l4(self):
        with self.simulated_launch() as (home, repo, env, cmd):
            for cpus, machine in ((24, 32), (32, 32), (16, 16), (8, 8)):
                with self.subTest(vcpus=cpus):
                    (home/"log").write_text("")
                    flags = ["--vcpus", str(cpus)]
                    check = subprocess.run(cmd + ["--comprobar", *flags], check=True, cwd=repo, env=env,
                                           text=True, capture_output=True)
                    self.assertIn(f"g2-standard-{machine} · {cpus} vCPU visibles", check.stdout)
                    self.assertEqual("Se factura" in check.stdout, cpus == 24)
                    self.assertTrue(all(x.startswith("storage ls ") for x in (home/"log").read_text().splitlines()))
                    subprocess.run(cmd + ["--ejecutar", *flags], check=True, cwd=repo, env=env, capture_output=True)
                    vm, = [x for x in (home/"log").read_text().splitlines() if x.startswith("compute instances create")]
                    self.assertIn(f"--machine-type=g2-standard-{machine}", vm.split())
                    self.assertEqual(vm.count("--local-ssd="), 1)
                    self.assertEqual([x for x in vm.split() if x.startswith("--visible-core-count")],
                                     ["--visible-core-count=12"] if cpus == 24 else [])
                    self.assertIn("--max-run-duration=45m", vm)
                    self.assertIn("--provisioning-model=SPOT", vm)
                    self.assertIn(vm.split("|EXTRA_ARGS=")[1].split("|")[0], check.stdout)

    def test_dynamic_launch_validates_and_pins_calibration(self):
        with self.simulated_launch() as (home, repo, env, cmd):
            cal = home / "cal.json"
            cal.write_text(json.dumps(dict(court_size_m=[9, 18], pixels_per_meter=40,
                                           homography_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])))
            digest = bench._digest(cal)
            check = subprocess.run(cmd + ["--comprobar", "--track-court", "--vcpus", "32"],
                                   check=True, cwd=repo, env=env, text=True, capture_output=True)
            self.assertIn("Calibración dinámica", check.stdout)
            self.assertIn(digest, check.stdout)
            self.assertTrue(all(x.startswith("storage ") for x in (home/"log").read_text().splitlines()))
            subprocess.run(cmd + ["--ejecutar", "--vcpus", "32", "--track-court"],
                           check=True, cwd=repo, env=env, capture_output=True)
            vm, = [x for x in (home/"log").read_text().splitlines() if x.startswith("compute instances create")]
            flags = vm.split("|EXTRA_ARGS=")[1].split("|")[0].split()
            self.assertEqual(flags.count("--track-court"), 1)
            self.assertIn("--bench-cal-sha256=" + digest, flags)
            flags[flags.index("--calibration")+1] = str(cal)
            cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                   get_device_name=lambda _: "NVIDIA L4")
            summary, data = fixture()
            self._dynamic(data, digest)

            def simulate(command, **kw):
                parsed = lucia_pipeline._build_argparser().parse_args(command[2:])
                self.assertTrue(parsed.track_court)
                self.assertEqual(parsed.calibration, str(cal))
                (Path(parsed.out)/"scouting_data.json").write_text(json.dumps(data))

            with patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)), \
                    patch.object(players, "extract", lambda _, path: path.touch()), \
                    patch.object(subprocess, "run", simulate), \
                    patch.object(bench, "_measure_stage1", return_value=(summary, data)):
                argv = ["input.mp4", "--skip-preprocess", "--device", "cuda", *flags, "--out", str(home/"ok")]
                self.assertEqual(bench.main(argv), 0)
                report = json.loads((home/"ok"/"benchmark.json").read_text())
                self.assertTrue(report["passed_technical"])
                self.assertFalse(report["passed"])
                self.assertTrue(report["resumen"]["calibracion"]["track_court"])
                cal.write_text("{}")
                with patch.object(players, "extract") as extract:
                    self.assertEqual(bench.main(argv[:-1]+[str(home/"wrong")]), 1)
                    extract.assert_not_called()
                self.assertIn("no coincide", json.loads((home/"wrong"/"benchmark.json").read_text())["error"])

    @unittest.skipUnless(shutil.which("node"), "El ensayo de seis cruces usa Node de Cloud Shell")
    def test_six_intersections_are_pinned_and_never_replace_the_original(self):
        with self.simulated_launch() as (home, repo, env, cmd):
            source = home / "cal.json"
            positions = [
                ("cercana_izq", 0, 720), ("cercana_der", 360, 720),
                ("ataque_cerca_izq", 0, 480), ("ataque_cerca_der", 360, 480),
                ("ataque_lejos_izq", 0, 240), ("ataque_lejos_der", 360, 240),
                ("fondo_cercano_medio", 180, 720), ("fondo_lejano_medio", 180, 0),
            ]
            marks = [dict(name=name, pixel=[x+100, y+60], court_px=[x, y])
                     for name, x, y in positions]
            original = dict(court_size_m=[9, 18], pixels_per_meter=40, net_y=9,
                            half_court=False, max_person_width_ratio=.28,
                            frame_shape=[1080, 1920], marked_points=marks,
                            homography_matrix=[[1, 0, -100], [0, 1, -60], [0, 0, 1]])
            source.write_text(json.dumps(original))
            sha = bench._digest(source)
            flags = ["--vcpus", "32", "--track-court", "--cal-seis", sha]

            def run(mode, args):
                (home / "log").write_text("")
                return subprocess.run(cmd + [mode, *args], cwd=repo, env=env, capture_output=True, text=True)

            for invalid in (flags[:-1] + ["a"*64], flags[:-1], flags[3:], flags + flags[3:]):
                self.assertNotEqual(run("--ejecutar", invalid).returncode, 0)
                self.assertNotIn("storage cp", (home/"log").read_text())
                self.assertNotIn("builds submit", (home/"log").read_text())
            dry = run("--comprobar", flags)
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertTrue(all(s.startswith(("storage ls ", "storage cat "))
                                for s in (home/"log").read_text().splitlines()))
            self.assertFalse((home / "candidate.json").exists())
            # Simular una colisión y comprobar que no hay build ni VM.
            copy_path = home / "candidate.json"
            copy_path.write_text(source.read_text())
            self.assertNotEqual(run("--ejecutar", flags).returncode, 0)
            self.assertNotIn("builds submit", (home/"log").read_text())
            self.assertNotIn("instances create", (home/"log").read_text())
            copy_path.unlink()
            launch = run("--ejecutar", flags)
            self.assertEqual(launch.returncode, 0, launch.stderr)
            candidate = json.loads(copy_path.read_text())
            self.assertEqual(candidate["marked_points"], marks[:6])
            self.assertEqual(candidate["max_person_width_ratio"], .28)
            self.assertEqual(candidate["calibration_trial"]["source_sha256"], sha)
            self.assertEqual(bench._digest(source), sha)
            digest = bench._digest(copy_path)
            name = f"smoke_20261010_cal_6_{digest}.json"
            self.assertIn(name, dry.stdout)
            calls = (home/"log").read_text().splitlines()
            cp, = [s for s in calls if s.startswith("storage cp --no-clobber ")]
            self.assertTrue(cp.endswith("gs://bucket/modelos/" + name))
            vm, = [s for s in calls if s.startswith("compute instances create")]
            self.assertIn("--calibration /mnt/scratch/modelos/" + name, vm)
            self.assertIn("--bench-cal-sha256=" + digest, vm)
            self.assertIn("--machine-type=g2-standard-32", vm)
            self.assertIn("--track-court", vm)

    @staticmethod
    def _dynamic(d, sha):
        d.update(calibrated=True, track_court=True, court_tracking=dict(
            updates=900, accepted=900, held=0, lost=False, wall_s=.5),
            ball_metrics=dict(homography_snapshots=1, moving_camera_homography_corrected=True))
        d["run_signature"]["params"]["track_court"] = True
        d["run"]["calibracion"] = dict(artefacto_sha256=sha, gate_score=dict(
            track_court=True, reference_frame=0, interior=.77, interior_warn=False))

    def test_dynamic_report_rejects_missing_or_degraded_tracking(self):
        summary, data = fixture()
        sha = "a"*64
        self._dynamic(data, sha)
        self.assertTrue(players.summarize(summary, data)["incidencias"])
        for key, field, value in [
                ((), "track_court", False), ((), "calibrated", False), ((), "court_tracking", {}),
                (("run_signature", "params"), "track_court", False),
                (("run", "calibracion"), "artefacto_sha256", "b"*64),
                (("run", "calibracion", "gate_score"), "interior_warn", True),
                (("ball_metrics",), "homography_snapshots", 0),
                (("court_tracking",), "accepted", 899), (("court_tracking",), "held", 1),
                (("court_tracking",), "lost", True)]:
            d = deepcopy(data)
            block = d
            for name in key:
                block = block[name]
            block[field] = value
            with self.subTest(field=field):
                self.assertTrue(players.summarize(summary, d, track_court=True, expected_cal_sha=sha)["incidencias"])

    def test_invalid_calibration_stops_before_build(self):
        from scripts.gcp.check_court_calibration import check
        valid = dict(court_size_m=[9, 18], pixels_per_meter=40,
                     homography_matrix=[[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        check(json.dumps(dict(valid, homography_matrix=[[-1, 0, 0], [0, -1, 0], [0, 0, -1]])).encode())
        check(json.dumps(dict(valid, frame_shape=[1080, 1920])).encode())
        for bad in (dict(homography_matrix=[[1, 2, 3]]*3), dict(homography_matrix=[]),
                    dict(frame_shape=[1920, 1080]), dict(frame_shape=None),
                    dict(frame_shape=[720, 1280], frame_size_px=[1920, 1080]),
                    dict(homography_matrix=[[-1, 0, 0], [0, 1, 0], [0, 0, 1]]),
                    dict(homography_matrix=[[1, 0, 0], [0, 1, 0], [0, .01, 1]]),
                    dict(half_court=True), dict(pixels_per_meter=float("nan")),
                    dict(court_size_m=[9, 9]), dict(frame_size_px=[1280, 720]), dict(pixel_corners=[])):
            with self.assertRaises(ValueError):
                check(json.dumps(dict(valid, **bad)).encode())
        with self.simulated_launch() as (home, repo, env, cmd):
            (home / "cal.json").write_text("{}")
            result = subprocess.run(cmd + ["--ejecutar", "--track-court"], cwd=repo, env=env,
                                    text=True, capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Calibración inválida", result.stderr)
            self.assertTrue(all(x.startswith("storage ") for x in (home/"log").read_text().splitlines()))

    def test_invalid_cpu_requests_do_not_launch(self):
        with self.simulated_launch() as (home, repo, env, cmd):
            for flags in (["--ejecutar", "--track-court", "--track-court"], ["--resultado", "--track-court"],
                          ["--ejecutar", "--vcpus", "48"], ["--ejecutar", "--vcpus"],
                          ["--resultado", "--vcpus", "24"], ["--ejecutar", "--cpu", "24"],
                          ["--ejecutar", "--vcpus", "24", "--vcpus", "32"]):
                result = subprocess.run(cmd + flags, cwd=repo, env=env, capture_output=True)
                self.assertEqual(result.returncode, 2)
            self.assertFalse((home/"log").exists())

    def test_launch_and_one_pass(self):
        with self.simulated_launch() as (home, repo, env, cmd):
            subprocess.run(cmd + ["--comprobar"], check=True, cwd=repo, env=env)
            self.assertTrue(all(x.startswith("storage ls ") for x in (home/"log").read_text().splitlines()))
            subprocess.run(cmd + ["--ejecutar"], check=True, cwd=repo, env=env)
            subprocess.run(cmd + ["--resultado"], check=True, cwd=repo, env=env)
            calls = (home/"log").read_text().splitlines()
            build, = [x for x in calls if x.startswith("builds submit")]
            self.assertIn("_DOCKERFILE=scripts/gcp/Dockerfile.etapa3", build)
            docker = (repo/"scripts/gcp/Dockerfile.etapa3").read_text()
            self.assertIn("einops==0.8.2", docker)
            self.assertIn("--no-deps", docker)
            self.assertIn("check_gpu_stack.py", docker)
            sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
            self.assertIn("_GIT_SHA=" + sha, build)
            self.assertIn("CLARA_TRACKING_REVISION=${_GIT_SHA}", (ROOT / "cloudbuild.yaml").read_text())
            self.assertIn("ARG CLARA_TRACKING_REVISION=", docker)
            self.assertIn("ENV CLARA_GIT_SHA=${CLARA_TRACKING_REVISION}", docker)
            vm, = [x for x in calls if x.startswith("compute instances create")]
            self.assertIn("--max-run-duration=45m", vm)
            self.assertIn("--machine-type=g2-standard-8", vm)
            self.assertNotIn("--visible-core-count", vm)
            self.assertIn("--provisioning-model=SPOT", vm)
            self.assertIn(":etapa3-", vm)
            self.assertEqual(calls[-1], "storage cat gs://bucket/benchmarks/"+vm.split()[3]+"/benchmark.json")
            flags = vm.split("|EXTRA_ARGS=")[1].split("|")[0].split()
            self.assertEqual(flags[flags.index("--vit-model")+1], radio.RADIO_MODEL)
            self.assertEqual(flags[flags.index("--id-max-workers")+1], "16")
            out = home/"out"
            argv = ["input.mp4", "--skip-preprocess", "--device", "cuda", "--out", str(out), *flags]
            cuda = SimpleNamespace(is_available=lambda: True, device_count=lambda: 1,
                                   get_device_name=lambda _: "NVIDIA L4")
            invocations = []

            def simulate(command, **kw):
                if command[0] == "ffmpeg":
                    self.assertEqual(command[command.index("-ss")+1], "60")
                    self.assertEqual(command[command.index("-qp")+1], "0")
                    Path(command[-1]).touch()
                    return
                args = lucia_pipeline._build_argparser().parse_args(command[2:])
                self.assertTrue(args.identify and args.vit and args.stride == 1 and args.no_vballnet_cache)
                self.assertEqual(args.id_model, "gemini-helium")
                self.assertEqual(args.vit_model, radio.RADIO_MODEL)
                invocations.append(args.out)
                (Path(args.out)/"scouting_data.json").write_text(json.dumps(fixture()[1]))

            with patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)), \
                    patch.object(subprocess, "run", simulate), \
                    patch.object(bench, "_measure_stage1", return_value=fixture()) as measured:
                self.assertEqual(bench.main(argv), 0)
                self.assertTrue(measured.call_args.kwargs["identify"])
            self.assertEqual(invocations, [str(out/"con_ocr")])
            report = json.loads((out/"benchmark.json").read_text())
            self.assertEqual(report["vcpus_visibles"], os.cpu_count())
            self.assertFalse(report["passed"])
            self.assertTrue(report["passed_technical"])
            self.assertEqual(report["estado_calidad"], "pendiente_revision")
            ref = validator.review(out)
            for frame in ref["cuadros"]:
                frame["revisado"] = True
                for label in frame["jugadoras"]:
                    label.update(lado="A", dorsal=7)
            path = home/"ref.json"
            path.write_text(json.dumps(ref))
            self.assertTrue(validator.review(out, path)["passed"])
            self.assertFalse(json.loads((out/"benchmark.json").read_text())["passed"])
            report["passed_technical"] = False
            (out/"benchmark.json").write_text(json.dumps(report))
            self.assertFalse(validator.review(out, path)["passed"])
            (out/"con_ocr"/"scouting_data.json").write_text("{}")
            with self.assertRaises(ValueError):
                validator.review(out, path)
