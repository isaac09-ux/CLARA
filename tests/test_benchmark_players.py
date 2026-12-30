"""CPU checks of launch isolation and the stage 3 report. No GCP credentials."""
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
from player_registry import rebuild
from scripts.gcp import benchmark_l4 as bench, benchmark_players as players


def fixture():
    d = dict(fps=60, identify=True, id_model="gemini-helium", tracks=[], track_samples=[],
             run=dict(modelos=dict(ocr=dict(backend="vertex_ai", modelo="gemini-helium"))),
             ocr_resolve_stats=dict(max_workers=4, requests=2, failures=0, throttling=0, prep_failures=0))
    for t, start in ((19, 0), (3, 30)):
        ss = [dict(frame=f) for f in range(start, start+5)]
        ident = dict(number=7, scope_stable=True, identity_scope="side:A", confidence=.97,
                     per_image=[dict(**s, legible=True, reading=7) for s in ss])
        d["tracks"].append(dict(id=t, side="A", samples=5, identity=ident, appearance_embedding=[1, 0]))
        d["track_samples"].append(dict(id=t, samples=ss))
    rebuild(d)
    summary = dict(timing=dict(loop_wall_s=72.), quality=80, fps_final=21., fps_process=16.)
    return summary, d


class TestBenchmarkPlayers(unittest.TestCase):
    def test_registry_integrity_and_scoring(self):
        s, d = fixture()
        report = players.summarize(s, d)
        self.assertEqual(report["ids_confirmados"], 1)
        self.assertEqual(report["fps_bucle"], 25.)
        self.assertEqual(report["fps_proceso"], 16.)
        self.assertFalse(report["incidencias"])
        d["ocr_resolve_stats"]["failures"] = 1
        s["timing"]["loop_wall_s"] = 80.
        report = players.summarize(s, d)
        self.assertTrue(report["minimo_bucle_21"])
        self.assertFalse(report["objetivo_bucle_24"])
        self.assertIn("OCR failures = 1", report["incidencias"])
        d["track_samples"][1]["samples"][0]["frame"] = 4
        with self.assertRaises(ValueError):
            players.audit(d)

    def test_report_is_still_keyed_by_track(self):
        _, d = fixture()
        with TemporaryDirectory() as temp:
            (Path(temp)/"scouting_data.json").write_text(json.dumps(d))
            report = lucia_pipeline._build_scouting_report(Path(temp))
        entries = report["team_a"]["metrics_per_player"]
        self.assertEqual(entries["19"]["player_id"], entries["3"]["player_id"])
        self.assertEqual(report["tactical_flags"]["n_left_confirmed_players"], 1)

    def test_launch_and_one_pass(self):
        with TemporaryDirectory() as temp:
            home = Path(temp)
            repo = home / "CLARA"
            for name in ("scripts/gcp/launch_match.sh", "scripts/gcp/startup_clara.sh",
                         "scripts/gcp/run_etapa1_l4.sh", "scripts/gcp/run_etapa3_l4.sh",
                         "scripts/gcp/benchmark_players.py", "src/player_registry.py"):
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
            fake.chmod(0o755)
            env = dict(os.environ, HOME=temp, PROJECT_ID="demo", BUCKET="bucket", ZONE="us-west1-b",
                       PATH=temp + ":" + os.environ["PATH"])
            cmd = ["bash", "scripts/gcp/run_etapa3_l4.sh"]
            subprocess.run(cmd + ["--comprobar"], check=True, cwd=repo, env=env)
            self.assertTrue(all(x.startswith("storage ls ") for x in (home/"log").read_text().splitlines()))
            subprocess.run(cmd + ["--ejecutar"], check=True, cwd=repo, env=env)
            subprocess.run(cmd + ["--resultado"], check=True, cwd=repo, env=env)
            calls = (home/"log").read_text().splitlines()
            vm, = [x for x in calls if x.startswith("compute instances create")]
            self.assertIn("--max-run-duration=45m", vm)
            self.assertIn("--machine-type=g2-standard-8", vm)
            self.assertIn("--provisioning-model=SPOT", vm)
            self.assertIn(":etapa3-", vm)
            self.assertEqual(calls[-1], "storage cat gs://bucket/benchmarks/"+vm.split()[3]+"/benchmark.json")
            flags = vm.split("|EXTRA_ARGS=")[1].split("|")[0].split()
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
                invocations.append(args.out)

            with patch.dict(sys.modules, torch=SimpleNamespace(cuda=cuda)), \
                    patch.object(subprocess, "run", simulate), \
                    patch.object(bench, "_measure_stage1", return_value=fixture()) as measured:
                self.assertEqual(bench.main(argv), 0)
                self.assertTrue(measured.call_args.kwargs["identify"])
            self.assertEqual(invocations, [str(out/"con_ocr")])
            self.assertTrue(json.loads((out/"benchmark.json").read_text())["passed"])
