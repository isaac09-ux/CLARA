"""Regression tests for Artifact Registry pruning in scripts/gcp/build_image.sh.

Executes build_image.sh --prune strictly against an isolated stubbed `gcloud`
on PATH that records all arguments without ever invoking real gcloud or any
remote registry.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import stat
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = ROOT / "scripts" / "gcp" / "build_image.sh"

PROJECT_ID = "test-proj"
REGION = "us-central1"
REPO = "clara-repo"
IMAGE_NAME = "clara"
BASE_TAG = "base-cu13"
IMAGE_PATH = f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{REPO}/{IMAGE_NAME}"

DIGEST_UNTAGGED = "sha256:" + "1" * 64
DIGEST_LATEST = "sha256:" + "2" * 64
DIGEST_BASE = "sha256:" + "3" * 64
DIGEST_CUSTOM = "sha256:" + "4" * 64
DIGEST_UNKNOWN_TAG = "sha256:" + "5" * 64
DIGEST_OTHER_IMG = "sha256:" + "6" * 64
DIGEST_DUP_CONFLICT = "sha256:" + "7" * 64
DIGEST_CSV_TAG = "sha256:" + "8" * 64
DIGEST_EMPTY_STR_TAG = "sha256:" + "9" * 64


def _run_prune_with_stub(
    tmp_path: Path,
    list_stdout: str,
    *,
    list_exit_code: int = 0,
    list_stderr: str = "",
    extra_args: list[str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], list[list[str]]]:
    bash_bin = shutil.which("bash")
    assert bash_bin is not None, "bash is required to run build_image.sh regression tests"

    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    call_log = tmp_path / "gcloud_calls.jsonl"
    if call_log.exists():
        call_log.unlink()
    stdout_file = tmp_path / "gcloud_list_stdout.txt"
    stdout_file.write_text(list_stdout, encoding="utf-8")

    stub_py = fake_bin / "gcloud_stub.py"
    stub_py.write_text(
        "\n".join([
            "import json",
            "import os",
            "from pathlib import Path",
            "import sys",
            "",
            "args = sys.argv[1:]",
            "log_path = Path(os.environ['GCLOUD_CALL_LOG'])",
            "with open(log_path, 'a', encoding='utf-8') as fh:",
            "    fh.write(json.dumps(args) + '\\n')",
            "",
            "if args[:2] == ['builds', 'submit']:",
            "    print('unexpected builds submit during --prune', file=sys.stderr)",
            "    sys.exit(99)",
            "if args[:4] == ['artifacts', 'docker', 'images', 'list']:",
            "    payload = Path(os.environ['GCLOUD_LIST_STDOUT_FILE']).read_text(encoding='utf-8')",
            "    sys.stdout.write(payload)",
            "    err = os.environ.get('GCLOUD_LIST_STDERR', '')",
            "    if err:",
            "        sys.stderr.write(err)",
            "    sys.exit(int(os.environ.get('GCLOUD_LIST_EXIT_CODE', '0')))",
            "if args[:4] == ['artifacts', 'docker', 'images', 'delete']:",
            "    sys.exit(0)",
            "print(f'unexpected gcloud invocation: {args}', file=sys.stderr)",
            "sys.exit(2)",
        ]) + "\n",
        encoding="utf-8",
    )

    fake_gcloud = fake_bin / "gcloud"
    fake_gcloud.write_text(
        "#!/usr/bin/env bash\n"
        f"exec {shlex.quote(sys.executable)} {shlex.quote(str(stub_py))} \"$@\"\n",
        encoding="utf-8",
    )
    fake_gcloud.chmod(
        fake_gcloud.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH
    )

    env = dict(os.environ)
    env.pop("GOOGLE_APPLICATION_CREDENTIALS", None)
    env["PATH"] = f"{fake_bin}{os.pathsep}{env.get('PATH', '')}"
    env["PROJECT_ID"] = PROJECT_ID
    env["REGION"] = REGION
    env["REPO"] = REPO
    env["IMAGE_NAME"] = IMAGE_NAME
    env["BASE_TAG"] = BASE_TAG
    env["GCLOUD_CALL_LOG"] = str(call_log)
    env["GCLOUD_LIST_STDOUT_FILE"] = str(stdout_file)
    env["GCLOUD_LIST_EXIT_CODE"] = str(list_exit_code)
    env["GCLOUD_LIST_STDERR"] = list_stderr

    cmd = [bash_bin, str(BUILD_SCRIPT), "--prune"]
    if extra_args:
        cmd.extend(extra_args)

    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    calls: list[list[str]] = []
    if call_log.is_file():
        for line in call_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                calls.append(json.loads(line))
    return proc, calls


def _calls_by_action(calls: list[list[str]], prefix: list[str]) -> list[list[str]]:
    return [c for c in calls if c[: len(prefix)] == prefix]


def test_prune_valid_case_deletes_exactly_one_untagged_exact_image_and_never_builds(tmp_path):
    """Valid untagged record on the exact configured image issues exactly one
    deletion against full IMAGE_PATH@digest while preserving all tagged digests,
    skipping malformed/unknown-tag/other-image records, and never starting a build."""
    records = [
        # Protected tagged digests (latest, base-cu13, custom, comma-string)
        {"package": IMAGE_PATH, "version": DIGEST_LATEST, "tags": ["latest"]},
        {"package": IMAGE_PATH, "version": DIGEST_BASE, "tags": [BASE_TAG]},
        {"package": IMAGE_PATH, "version": DIGEST_CUSTOM, "tags": ["v1", "prod"]},
        {"package": IMAGE_PATH, "version": DIGEST_CSV_TAG, "tags": "release-2026"},
        # Duplicate digest appearing both untagged and tagged -> must be preserved
        {"package": IMAGE_PATH, "version": DIGEST_DUP_CONFLICT, "tags": []},
        {"package": IMAGE_PATH, "version": DIGEST_DUP_CONFLICT, "tags": ["latest"]},
        # Single valid untagged record eligible for deletion
        {"package": IMAGE_PATH, "version": DIGEST_UNTAGGED, "tags": []},
        # Malformed digests
        {"package": IMAGE_PATH, "version": "", "tags": ["latest"]},
        {"package": IMAGE_PATH, "version": "\tlatest", "tags": []},
        {"package": IMAGE_PATH, "version": "latest", "tags": []},
        {"package": IMAGE_PATH, "version": "sha256:1234abcd", "tags": []},
        {"package": IMAGE_PATH, "version": "sha256:" + "A" * 64, "tags": []},
        # Unknown / ambiguous tag state
        {"package": IMAGE_PATH, "version": DIGEST_UNKNOWN_TAG},
        {"package": IMAGE_PATH, "version": "sha256:" + "a" * 64, "tags": None},
        {"package": IMAGE_PATH, "version": "sha256:" + "b" * 64, "tags": [""]},
        # Another image in the same repo
        {
            "package": f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{REPO}/other-image",
            "version": DIGEST_OTHER_IMG,
            "tags": [],
        },
        {
            "package": f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{REPO}/{IMAGE_NAME}-dev",
            "version": "sha256:" + "c" * 64,
            "tags": [],
        },
    ]

    proc, calls = _run_prune_with_stub(tmp_path, json.dumps(records))
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"

    build_calls = _calls_by_action(calls, ["builds", "submit"])
    list_calls = _calls_by_action(calls, ["artifacts", "docker", "images", "list"])
    delete_calls = _calls_by_action(calls, ["artifacts", "docker", "images", "delete"])

    # Standalone --prune never starts a Cloud Build.
    assert build_calls == []
    assert len(list_calls) == 1
    assert IMAGE_PATH in list_calls[0]
    assert "--include-tags" in list_calls[0]
    assert "--format=json" in list_calls[0]

    # Exactly one deletion against the exact configured image path + sha256 digest.
    assert len(delete_calls) == 1
    assert delete_calls[0] == [
        "artifacts",
        "docker",
        "images",
        "delete",
        f"{IMAGE_PATH}@{DIGEST_UNTAGGED}",
        f"--project={PROJECT_ID}",
        "--quiet",
    ]
    # Never force tag deletion.
    assert all("delete-tags" not in arg for arg in delete_calls[0])


def test_prune_empty_digest_tab_latest_never_deletes_clara_at_latest(tmp_path):
    """Reproduces the legacy empty-first-column + tab + latest failure mode:
    raw tab-delimited stdout aborts on JSON parse failure, and JSON records
    with empty or tab-prefixed digests are skipped without deleting anything."""
    # Case 1: raw "\tlatest\n" output from gcloud (the exact legacy bug output)
    proc_raw, calls_raw = _run_prune_with_stub(tmp_path / "raw", "\tlatest\n")
    assert proc_raw.returncode != 0
    assert _calls_by_action(calls_raw, ["builds", "submit"]) == []
    assert _calls_by_action(calls_raw, ["artifacts", "docker", "images", "delete"]) == []

    # Case 2: JSON records carrying empty digest or "\tlatest"
    records = [
        {"package": IMAGE_PATH, "version": "", "tags": ["latest"]},
        {"package": IMAGE_PATH, "digest": "", "tags": ["latest"]},
        {"package": IMAGE_PATH, "version": "\tlatest", "tags": []},
        {"package": IMAGE_PATH, "version": "", "digest": DIGEST_UNTAGGED, "tags": []},
    ]
    proc_json, calls_json = _run_prune_with_stub(tmp_path / "json_empty", json.dumps(records))
    assert proc_json.returncode == 0, f"stderr={proc_json.stderr}"
    assert _calls_by_action(calls_json, ["builds", "submit"]) == []
    assert _calls_by_action(calls_json, ["artifacts", "docker", "images", "delete"]) == []


def test_prune_skips_malformed_digests_and_unknown_tag_states(tmp_path):
    """Malformed digests and unknown/ambiguous tag states are never deleted."""
    records = [
        # Malformed digests
        {"package": IMAGE_PATH, "version": "sha256:" + "d" * 63, "tags": []},
        {"package": IMAGE_PATH, "version": "sha256:" + "d" * 65, "tags": []},
        {"package": IMAGE_PATH, "version": "sha256:" + "D" * 64, "tags": []},
        {"package": IMAGE_PATH, "version": "sha256:" + "g" * 64, "tags": []},
        {"package": IMAGE_PATH, "version": "md5:" + "a" * 64, "tags": []},
        {"package": IMAGE_PATH, "version": f"{IMAGE_PATH}@{DIGEST_UNTAGGED}", "tags": []},
        {"package": IMAGE_PATH, "version": DIGEST_UNTAGGED, "digest": DIGEST_LATEST, "tags": []},
        {"package": IMAGE_PATH, "tags": []},
        # Unknown tag states on valid digests
        {"package": IMAGE_PATH, "version": "sha256:" + "e" * 64},
        {"package": IMAGE_PATH, "version": "sha256:" + "f" * 64, "tags": None},
        {"package": IMAGE_PATH, "version": "sha256:" + "0" * 64, "tags": "   "},
        {"package": IMAGE_PATH, "version": "sha256:" + "1" * 63 + "a", "tags": [None]},
        {"package": IMAGE_PATH, "version": "sha256:" + "1" * 63 + "b", "tags": {"latest": True}},
        {"package": IMAGE_PATH, "version": "sha256:" + "1" * 63 + "c", "tags": 0},
    ]

    proc, calls = _run_prune_with_stub(tmp_path, json.dumps(records))
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert _calls_by_action(calls, ["builds", "submit"]) == []
    assert _calls_by_action(calls, ["artifacts", "docker", "images", "delete"]) == []


def test_prune_skips_other_images_and_missing_package(tmp_path):
    """Valid untagged digests from another image or missing package are skipped."""
    records = [
        {
            "package": f"{REGION}-docker.pkg.dev/{PROJECT_ID}/{REPO}/other",
            "version": DIGEST_OTHER_IMG,
            "tags": [],
        },
        {
            "package": f"{REGION}-docker.pkg.dev/other-proj/{REPO}/{IMAGE_NAME}",
            "version": "sha256:" + "2" * 63 + "a",
            "tags": [],
        },
        {
            "package": f"{IMAGE_PATH}/nested",
            "version": "sha256:" + "2" * 63 + "b",
            "tags": [],
        },
        {"version": "sha256:" + "2" * 63 + "c", "tags": []},
        {"package": "", "version": "sha256:" + "2" * 63 + "d", "tags": []},
    ]

    proc, calls = _run_prune_with_stub(tmp_path, json.dumps(records))
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert _calls_by_action(calls, ["builds", "submit"]) == []
    assert _calls_by_action(calls, ["artifacts", "docker", "images", "delete"]) == []


@pytest.mark.parametrize(
    "case_name,stdout_text,exit_code",
    [
        (
            "gcloud_nonzero_even_with_valid_json",
            json.dumps([{"package": IMAGE_PATH, "version": DIGEST_UNTAGGED, "tags": []}]),
            1,
        ),
        ("invalid_json", "{not valid json", 0),
        ("non_list_json_object", json.dumps({"package": IMAGE_PATH, "version": DIGEST_UNTAGGED, "tags": []}), 0),
        ("empty_stdout", "", 0),
    ],
)
def test_prune_aborts_on_listing_or_parsing_failure_before_deleting(
    tmp_path, case_name, stdout_text, exit_code
):
    """Listing failure or malformed JSON aborts non-zero with zero deletions."""
    proc, calls = _run_prune_with_stub(
        tmp_path / case_name,
        stdout_text,
        list_exit_code=exit_code,
        list_stderr="simulated gcloud failure\n" if exit_code else "",
    )
    assert proc.returncode != 0
    assert _calls_by_action(calls, ["builds", "submit"]) == []
    assert _calls_by_action(calls, ["artifacts", "docker", "images", "delete"]) == []


def test_prune_handles_empty_string_tags_and_csv_tags(tmp_path):
    """Supports gcloud JSON representations where untagged is empty string ''
    and tagged is comma-separated tag names."""
    records = [
        {"package": IMAGE_PATH, "version": DIGEST_LATEST, "tags": f"latest,{BASE_TAG}"},
        {"package": IMAGE_PATH, "version": DIGEST_EMPTY_STR_TAG, "tags": ""},
    ]

    proc, calls = _run_prune_with_stub(tmp_path, json.dumps(records))
    assert proc.returncode == 0, f"stderr={proc.stderr}"
    assert _calls_by_action(calls, ["builds", "submit"]) == []

    delete_calls = _calls_by_action(calls, ["artifacts", "docker", "images", "delete"])
    assert len(delete_calls) == 1
    assert delete_calls[0][4] == f"{IMAGE_PATH}@{DIGEST_EMPTY_STR_TAG}"


@pytest.mark.parametrize("reverse_order", [False, True])
def test_prune_quarantines_valid_digest_contradicted_by_another_row(tmp_path, reverse_order):
    """A valid untagged digest is quarantined (never deleted) if another row for
    the same package ambiguously contradicts it, including conflicting version
    and digest fields, empty/malformed companion fields, or unknown tag state."""
    d_conflict_a = "sha256:" + "a1" * 32
    d_conflict_b = "sha256:" + "b2" * 32
    d_empty_ver = "sha256:" + "c3" * 32
    d_bad_alt = "sha256:" + "d4" * 32
    d_unknown_dup = "sha256:" + "e5" * 32
    d_clean = "sha256:" + "f6" * 32

    records = [
        # Contradiction 1: conflicting version vs digest on the same package
        {"package": IMAGE_PATH, "version": d_conflict_a, "tags": []},
        {"package": IMAGE_PATH, "version": d_conflict_b, "tags": []},
        {"package": IMAGE_PATH, "version": d_conflict_a, "digest": d_conflict_b, "tags": []},
        # Contradiction 2: empty version alongside valid digest
        {"package": IMAGE_PATH, "version": d_empty_ver, "tags": []},
        {"package": IMAGE_PATH, "version": "", "digest": d_empty_ver, "tags": ["latest"]},
        # Contradiction 3: valid version alongside malformed digest
        {"package": IMAGE_PATH, "version": d_bad_alt, "tags": []},
        {"package": IMAGE_PATH, "version": d_bad_alt, "digest": "latest", "tags": []},
        # Contradiction 4: valid untagged row paired with unknown tag state row
        {"package": IMAGE_PATH, "version": d_unknown_dup, "tags": []},
        {"package": IMAGE_PATH, "version": d_unknown_dup},
        # Uncontradicted valid untagged digest -> the ONLY digest eligible for deletion
        {"package": IMAGE_PATH, "version": d_clean, "tags": []},
    ]
    if reverse_order:
        records = list(reversed(records))

    proc, calls = _run_prune_with_stub(
        tmp_path / ("rev" if reverse_order else "fwd"),
        json.dumps(records),
    )
    assert proc.returncode == 0, f"stderr={proc.stderr}\nstdout={proc.stdout}"
    assert _calls_by_action(calls, ["builds", "submit"]) == []

    delete_calls = _calls_by_action(calls, ["artifacts", "docker", "images", "delete"])
    assert len(delete_calls) == 1
    assert delete_calls[0] == [
        "artifacts",
        "docker",
        "images",
        "delete",
        f"{IMAGE_PATH}@{d_clean}",
        f"--project={PROJECT_ID}",
        "--quiet",
    ]

