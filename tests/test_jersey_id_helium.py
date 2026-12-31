"""Unit tests for CLARA's Vertex AI Gemini Helium jersey OCR & 30s human-review UI."""
from __future__ import annotations

from contextlib import redirect_stdout
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import sys
import threading
import types
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _p in (str(ROOT), str(SRC)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jersey_id as ji  # noqa: E402
import lucia_pipeline  # noqa: E402
import ocr_review_ui as review_ui  # noqa: E402


# ────────────────────────────────────────────────────────────────────────────
# Helpers for synthetic sharp jersey frames & COCO-17 poses
# ────────────────────────────────────────────────────────────────────────────

def _sharp_player_frame(
    jersey_text: str = "44",
    w: int = 640,
    h: int = 480,
    bbox: tuple[int, int, int, int] = (200, 60, 360, 420),
) -> np.ndarray:
    """Create a crisp synthetic BGR frame with high-contrast texture/digits on the torso."""
    frame = np.full((h, w, 3), 30, dtype=np.uint8)
    x1, y1, x2, y2 = bbox
    # Jersey torso region in white with bold dark digits so Laplacian variance is high.
    cv2.rectangle(frame, (x1 + 15, y1 + 70), (x2 - 15, y1 + 240), (235, 235, 235), -1)
    cv2.putText(
        frame,
        jersey_text,
        (x1 + 32, y1 + 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.2,
        (15, 15, 15),
        5,
        cv2.LINE_AA,
    )
    return frame


def _coco_pose(
    *,
    nose: tuple[float, float, float] = (280.0, 95.0, 0.95),
    l_shoulder: tuple[float, float, float] = (235.0, 145.0, 0.95),
    r_shoulder: tuple[float, float, float] = (325.0, 145.0, 0.95),
    l_elbow: tuple[float, float, float] = (208.0, 210.0, 0.90),
    r_elbow: tuple[float, float, float] = (352.0, 210.0, 0.90),
    l_wrist: tuple[float, float, float] = (200.0, 270.0, 0.90),
    r_wrist: tuple[float, float, float] = (360.0, 270.0, 0.90),
    l_hip: tuple[float, float, float] = (245.0, 275.0, 0.95),
    r_hip: tuple[float, float, float] = (315.0, 275.0, 0.95),
) -> dict:
    kp = [[0.0, 0.0] for _ in range(17)]
    sc = [0.0 for _ in range(17)]
    mapping = {
        ji.NOSE: nose,
        ji.L_SHOULDER: l_shoulder,
        ji.R_SHOULDER: r_shoulder,
        ji.L_ELBOW: l_elbow,
        ji.R_ELBOW: r_elbow,
        ji.L_WRIST: l_wrist,
        ji.R_WRIST: r_wrist,
        ji.L_HIP: l_hip,
        ji.R_HIP: r_hip,
    }
    for idx, (x, y, c) in mapping.items():
        kp[idx] = [x, y]
        sc[idx] = c
    return {"kp": kp, "sc": sc}


def _make_helium_response(
    crops: list[ji.PreparedCrop],
    *,
    number: int | None,
    confidence: float = 0.95,
    second_choice: int | None = None,
    mixed_identities: bool = False,
    distinct_numbers: list[int] | None = None,
    per_readings: list[int | None] | None = None,
    reason: str = "Clear jersey digits across frames.",
) -> dict:
    per_image = []
    for i, c in enumerate(crops):
        r = per_readings[i] if (per_readings is not None and i < len(per_readings)) else number
        per_image.append({
            "idx": c.idx,
            "frame": c.frame,
            "reading": r,
            "legible": r is not None,
            "view": "back" if r is not None else "blurry",
        })
    return {
        "per_image": per_image,
        "number": number,
        "second_choice": second_choice,
        "confidence": confidence,
        "mixed_identities": mixed_identities,
        "distinct_numbers": distinct_numbers if distinct_numbers is not None else ([number] if number else []),
        "reason": reason,
    }


# ────────────────────────────────────────────────────────────────────────────
# 1. Full 1-99 range preservation (#2, #19, #44, #60, #99) + Paid-Tier Vertex AI
# ────────────────────────────────────────────────────────────────────────────

def test_full_1_to_99_range_preserved_and_vertex_paid_tier_enforced(monkeypatch, tmp_path):
    """Numbers across the entire 1-99 range (#2, #19, #44, #60, #99) survive intact
    without >=30 filtering or double-digit folding, and Vertex AI paid tier is enforced."""
    # Zero legacy classes/functions exist in jersey_id.
    for retired in ("ParseqEngine", "GlmOcrEngine", "_plegar_dobles"):
        assert not hasattr(ji, retired)

    # Paid-tier enforcement: missing GCP project AND no ADC must fail fast (never Free Tier).
    import google.auth
    for env_k in ("GOOGLE_CLOUD_PROJECT", "GCP_PROJECT", "CLARA_GCP_PROJECT", "GCLOUD_PROJECT"):
        monkeypatch.delenv(env_k, raising=False)
    monkeypatch.setattr(google.auth, "default", lambda *a, **kw: (None, None))
    ident_no_proj = ji.JerseyIdentifier()
    with pytest.raises(ValueError, match="Vertex AI paid tier"):
        ident_no_proj._get_client()

    # Verify ThinkingConfig uses valid ThinkingLevel for gemini-helium and thinking_budget for 2.5.
    from google.genai import types as genai_types
    tc_h1 = ji._build_thinking_config("gemini-helium", pass_num=1)
    tc_h2 = ji._build_thinking_config("gemini-helium", pass_num=2)
    assert tc_h1.thinking_level == genai_types.ThinkingLevel.LOW and tc_h1.thinking_budget is None
    assert tc_h2.thinking_level == genai_types.ThinkingLevel.MEDIUM and tc_h2.thinking_budget is None
    tc_25 = ji._build_thinking_config("gemini-2.5-flash", pass_num=1, thinking_budget=256)
    assert tc_25.thinking_budget == 256 and tc_25.thinking_level is None

    # Verify Vertex AI client initialization passes vertexai=True, project, location="global".
    created_clients = []

    class _FakeModels:
        def __init__(self, handler):
            self._handler = handler

        def generate_content(self, *, model, contents, config):
            return self._handler(model, contents, config)

    class _FakeGenaiClient:
        def __init__(self, **kw):
            created_clients.append(kw)
            self.models = _FakeModels(self._handle)

        def _handle(self, model, contents, config):
            assert model == "gemini-helium"
            assert config.response_mime_type == "application/json"
            assert config.thinking_config.thinking_level == genai_types.ThinkingLevel.LOW
            assert config.thinking_config.thinking_budget is None
            prompt_text = contents[0]
            # Extract which test jersey number we encoded in the frame metadata via roster context.
            # Map image order deterministically by matching the frame index bucket!
            # Tracks 1..5 use frame bases 1000, 2000, 3000, 4000, 5000.
            frame_to_num = {1: 2, 2: 19, 3: 44, 4: 60, 5: 99}
            for k, num in frame_to_num.items():
                if f"frame={k * 1000}" in prompt_text:
                    # Parse manifest lines to mirror indices/frames.
                    lines = [ln for ln in prompt_text.splitlines() if "Image idx=" in ln]
                    per = []
                    for ln in lines:
                        idx = int(ln.split("idx=")[1].split(":")[0])
                        fr = int(ln.split("frame=")[1].split(",")[0])
                        per.append({
                            "idx": idx, "frame": fr, "reading": num,
                            "legible": True, "view": "back",
                        })
                    payload = {
                        "per_image": per,
                        "number": num,
                        "second_choice": None,
                        "confidence": 0.94,
                        "mixed_identities": False,
                        "distinct_numbers": [num],
                        "reason": f"Consistent crisp #{num}",
                    }
                    return types.SimpleNamespace(text=json.dumps(payload))
            raise AssertionError(f"Unexpected prompt: {prompt_text}")

    import google.genai as real_genai
    monkeypatch.setattr(real_genai, "Client", _FakeGenaiClient)

    ident = ji.JerseyIdentifier(
        gcp_project="clara-prod-test",
        gcp_location="global",
        max_workers=4,
    )
    pose = _coco_pose()
    bbox = (200, 60, 360, 420)
    expected = {1: 2, 2: 19, 3: 44, 4: 60, 5: 99}
    tracks_meta = {}
    for tid, num in expected.items():
        frame = _sharp_player_frame(str(num), bbox=bbox)
        base_f = tid * 1000
        for step in range(6):
            ok = ident.observe(tid, frame, bbox, pose=pose, frame_idx=base_f + step * 15)
            assert ok is True
        tracks_meta[tid] = {"side": "A", "frames": set(range(base_f, base_f + 90))}

    crops_dir = tmp_path / "ocr_crops"
    identities, stitch_cands = ident.resolve(
        tracks_meta=tracks_meta,
        crops_out_dir=crops_dir,
        out_root=tmp_path,
        fps=60.0,
    )

    assert created_clients == [{
        "vertexai": True,
        "project": "clara-prod-test",
        "location": "global",
    }]
    assert stitch_cands == []
    for tid, exp_num in expected.items():
        rec = identities[tid]
        assert rec["number"] == exp_num
        assert rec["confidence"] == 0.94
        assert rec["votes"] == 4
        assert rec["weight"] == round(0.94 * 4, 3)
        assert rec["total_crops"] == 4
        assert rec["pass_used"] == 1
        assert rec["engine"] == "gemini-helium"
        assert rec["source"] == "auto_ocr"
        assert rec["mixed_identities"] is False
        assert rec["conflict_note"] is None
        assert len(rec["per_image"]) == 4
        # Saved individual PNG files exist on disk under <out_dir>/ocr_crops/track_<tid>/
        for img_entry in rec["per_image"]:
            saved_p = tmp_path / img_entry["crop_file"]
            assert saved_p.is_file()
            assert saved_p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    roster = ji.build_roster(identities, sides_by_tid={tid: "A" for tid in expected})
    assert [r["number"] for r in roster] == [2, 19, 44, 60, 99]

    # Verify GCP project resolution priority: --gcp-project > GOOGLE_CLOUD_PROJECT > google.auth.default().
    monkeypatch.setattr(google.auth, "default", lambda *a, **kw: (object(), "adc-spot-project"))
    created_clients.clear()
    ident_adc = ji.JerseyIdentifier()  # no explicit arg, no env var -> falls back to ADC!
    ident_adc._get_client()
    assert ident_adc.gcp_project == "adc-spot-project"
    assert created_clients == [{
        "vertexai": True,
        "project": "adc-spot-project",
        "location": "global",
    }]

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "env-gcp-project")
    assert ji._resolve_gcp_project(None, allow_adc=True) == "env-gcp-project"
    assert ji._resolve_gcp_project("cli-gcp-project", allow_adc=True) == "cli-gcp-project"


# ────────────────────────────────────────────────────────────────────────────
# 2. Crop quality filters, clean Lanczos upscale & strict NO-FACE privacy
# ────────────────────────────────────────────────────────────────────────────

def test_crop_privacy_no_faces_and_quality_filters():
    bbox = (200, 60, 360, 420)
    frame = _sharp_player_frame("14", bbox=bbox)

    # A. Privacy: nose keypoint visible -> BOTH tight and wide y1 strictly > nose_y.
    pose_front = _coco_pose(nose=(280.0, 130.0, 0.95))
    ext = ji.extract_torso_variants(frame, bbox, pose=pose_front)
    assert ext is not None
    assert ext.tight_box[1] > 130
    assert ext.wide_box[1] > 130
    # Wide box genuinely gives more horizontal margin than tight box.
    assert (ext.wide_box[2] - ext.wide_box[0]) > (ext.tight_box[2] - ext.tight_box[0])

    # B. Strong side profile (collapsed shoulders) rejected.
    pose_side = _coco_pose(
        l_shoulder=(278.0, 145.0, 0.95),
        r_shoulder=(284.0, 145.0, 0.95),  # width 6px / height 130px = 0.046 < 0.24
    )
    assert ji.extract_torso_variants(frame, bbox, pose=pose_side) is None

    # C. Arm occlusion (wrist & forearm crossing center of chest) rejected.
    pose_occluded = _coco_pose(
        l_elbow=(235.0, 210.0, 0.95),
        l_wrist=(300.0, 195.0, 0.95),
    )
    assert ji.extract_torso_variants(frame, bbox, pose=pose_occluded) is None

    # D. Heavy motion blur (flat / Gaussian-blurred crop) rejected.
    blurry = np.full((480, 640, 3), 128, dtype=np.uint8)
    assert ji.extract_torso_variants(blurry, bbox, pose=pose_front) is None

    # E. Clean Lanczos upscale (min_side >= 224, capped at 4x) & lossless PNG bytes.
    tiny = np.full((70, 90, 3), 200, dtype=np.uint8)
    png_bytes = ji.prepare_crop_png(tiny, min_side=224, max_scale=4.0)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    dec = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert min(dec.shape[:2]) >= 224

    ultra_tiny = np.full((30, 40, 3), 200, dtype=np.uint8)
    png_4x = ji.prepare_crop_png(ultra_tiny, min_side=224, max_scale=4.0)
    dec_4x = cv2.imdecode(np.frombuffer(png_4x, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert dec_4x.shape[:2] == (120, 160)  # strictly capped at 4x (30*4=120, 40*4=160)


# ────────────────────────────────────────────────────────────────────────────
# 3. Post-stitch temporal crop spread + Pass 1 -> Pass 2 escalation
# ────────────────────────────────────────────────────────────────────────────

def test_post_stitch_temporal_spread_and_two_pass_escalation():
    """Candidates from stitched fragments merge BEFORE selecting final 12 crops so
    crops span the entire stitched duration rather than getting trapped in fragment 1."""
    calls: list[tuple[int, int, list[int], list[str]]] = []

    def _mock_call(crops: list[ji.PreparedCrop], pass_num: int, thinking_budget: int) -> dict:
        calls.append((
            pass_num,
            thinking_budget,
            [c.frame for c in crops],
            [c.variant for c in crops],
        ))
        if pass_num == 1:
            # Low confidence on Pass 1 -> must escalate to Pass 2 with up to 12 PNGs!
            return _make_helium_response(
                crops, number=14, confidence=0.72,
                per_readings=[14, None, 14, None],
                reason="Pass 1 uncertain, escalating.",
            )
        return _make_helium_response(
            crops, number=14, confidence=0.93,
            per_readings=[14] * len(crops),
            reason="Pass 2 confirmed #14 across full stitched span.",
        )

    ident = ji.JerseyIdentifier(call_fn=_mock_call, max_workers=1)
    bbox = (200, 60, 360, 420)
    frame = _sharp_player_frame("14", bbox=bbox)
    pose = _coco_pose()

    # 3 raw fragments stitched into survivor track 10:
    #   fragment 10: frames 0..60 (first second)
    #   fragment 20: frames 500..560
    #   fragment 30: frames 1100..1160
    for f in range(0, 60, 12):
        ident.observe(10, frame, bbox, pose=pose, frame_idx=f)
    for f in range(500, 560, 12):
        ident.observe(20, frame, bbox, pose=pose, frame_idx=f)
    for f in range(1100, 1160, 12):
        ident.observe(30, frame, bbox, pose=pose, frame_idx=f)

    aliases = {20: 10, 30: 10}
    tracks_meta = {
        10: {
            "side": "A",
            "frames": set(range(0, 60)) | set(range(500, 560)) | set(range(1100, 1160)),
        }
    }
    identities, _ = ident.resolve(aliases=aliases, tracks_meta=tracks_meta, fps=60.0)

    assert len(calls) == 2
    p1_num, p1_budget, p1_frames, p1_variants = calls[0]
    p2_num, p2_budget, p2_frames, p2_variants = calls[1]

    assert p1_num == 1 and p1_budget == ji.DEFAULT_PASS1_THINKING_BUDGET
    assert len(p1_frames) == 4
    assert p1_variants.count("wide") >= 1 and p1_variants.count("tight") == 3
    # Pass 1 already spans early, mid, and late stitched fragments!
    assert min(p1_frames) < 60 and max(p1_frames) >= 1100
    assert any(500 <= f < 560 for f in p1_frames)

    assert p2_num == 2 and p2_budget == ji.DEFAULT_PASS2_THINKING_BUDGET
    assert len(p2_frames) == 12
    assert p2_variants.count("wide") >= 2
    assert any(0 <= f < 60 for f in p2_frames)
    assert any(500 <= f < 560 for f in p2_frames)
    assert any(1100 <= f < 1160 for f in p2_frames)

    rec = identities[10]
    assert rec["number"] == 14
    assert rec["pass_used"] == 2
    assert rec["total_crops"] == 12
    assert rec["votes"] == 12
    assert rec["confidence"] == 0.93


# ────────────────────────────────────────────────────────────────────────────
# 4. Anti-ID-switch detection (mixed_identities=True with two distinct jerseys)
# ────────────────────────────────────────────────────────────────────────────

def test_anti_id_switch_flags_mixed_identities_without_forcing_consensus():
    """Tracks containing crops from two distinct players (#12 and #67) escalate to
    Pass 2 and resolve with mixed_identities=True, distinct_numbers=[12, 67], number=None."""
    pass_seen = []

    def _mock_mixed(crops: list[ji.PreparedCrop], pass_num: int, thinking_budget: int) -> dict:
        pass_seen.append(pass_num)
        readings = [12 if i < len(crops) // 2 else 67 for i in range(len(crops))]
        # Intentionally return a guessed number=12 + high conf alongside mixed_identities=True
        # to prove auto-OCR forcibly strips guessed numbers on mixed tracks (fail-safe).
        return _make_helium_response(
            crops,
            number=12,
            confidence=0.84,
            mixed_identities=True,
            distinct_numbers=[12, 67],
            per_readings=readings,
            reason="Early frames clearly show #12, later frames clearly show #67 (ID switch).",
        )

    ident = ji.JerseyIdentifier(call_fn=_mock_mixed, max_workers=1)
    bbox = (200, 60, 360, 420)
    pose = _coco_pose()
    f12 = _sharp_player_frame("12", bbox=bbox)
    f67 = _sharp_player_frame("67", bbox=bbox)
    for f in range(0, 72, 12):
        ident.observe(7, f12, bbox, pose=pose, frame_idx=f)
    for f in range(100, 172, 12):
        ident.observe(7, f67, bbox, pose=pose, frame_idx=f)

    identities, stitch_cands = ident.resolve(
        tracks_meta={7: {"side": "B", "frames": set(range(0, 180))}}, fps=60.0
    )
    assert pass_seen == [1, 2]
    rec = identities[7]
    assert rec["mixed_identities"] is True
    assert rec["distinct_numbers"] == [12, 67]
    assert rec["number"] is None
    assert rec["name"] == "desconocida"
    assert rec["votes"] == 0
    assert rec["weight"] == 0.0
    assert len(rec["per_image"]) == 12
    assert "ID switch" in rec["reason"]
    assert stitch_cands == []
    assert ji.build_roster(identities) == []

    # Also test deterministic Python guard even if model forgot to set mixed_identities=True
    # on a 4-vs-4 split of legible readings.
    dummy_crops = [ji.PreparedCrop(i, i * 10, "tight", b"png", 0.9) for i in range(8)]
    forced_raw = _make_helium_response(
        dummy_crops,
        number=12,
        confidence=0.80,
        mixed_identities=False,
        distinct_numbers=[12],
        per_readings=[12, 12, 12, 12, 67, 67, 67, 67],
    )
    norm = ji._normalize_helium_payload(forced_raw, dummy_crops)
    assert norm["mixed_identities"] is True
    assert norm["number"] is None
    assert norm["distinct_numbers"] == [12, 67]


# ────────────────────────────────────────────────────────────────────────────
# 5. Global per-side conflict resolution & post-conflict stitch_candidates
# ────────────────────────────────────────────────────────────────────────────

def test_per_side_conflict_resolution_and_post_conflict_stitch_candidates():
    """Simultaneous overlaps resolve independently for Side A and Side B; stitch_candidates
    run strictly AFTER conflict resolution using final resolved numbers only."""
    # Track configurations:
    #   Side A:
    #     tid 1: #19, conf 0.95, agree 4, frames 0..100       -> WINS #19
    #     tid 2: #19, conf 0.78, agree 2, 2nd=#18, fr 50..150 -> CONFLICTS tid 1 -> falls back to #18
    #     tid 3: #19, conf 0.90, agree 3, frames 250..350     -> NO overlap with tid 1 -> KEEPS #19 (stitch with tid 1!)
    #     tid 4: #19, conf 0.70, agree 2, 2nd=None, fr 20..80 -> CONFLICTS tid 1 -> NULLED (no 2nd choice)
    #     tid 6: #18, conf 0.88, agree 3, frames 260..340     -> NO overlap with tid 2 -> KEEPS #18 (stitch with tid 2!)
    #   Side B:
    #     tid 5: #19, conf 0.92, agree 4, frames 0..100       -> DIFFERENT side -> KEEPS #19 cleanly!
    track_specs = {
        1: dict(number=19, confidence=0.95, second_choice=None, per_readings=[19, 19, 19, 19]),
        2: dict(number=19, confidence=0.78, second_choice=18, per_readings=[19, 19, 18, None]),
        3: dict(number=19, confidence=0.90, second_choice=None, per_readings=[19, 19, 19, None]),
        4: dict(number=19, confidence=0.70, second_choice=None, per_readings=[19, 19, None, None]),
        5: dict(number=19, confidence=0.92, second_choice=None, per_readings=[19, 19, 19, 19]),
        6: dict(number=18, confidence=0.88, second_choice=None, per_readings=[18, 18, 18, None]),
    }

    # Distinguish tracks by their unique starting frame encoded in crops[0].frame.
    start_to_tid = {10: 1, 50: 2, 250: 3, 20: 4, 15: 5, 260: 6}

    def _mock_call(crops: list[ji.PreparedCrop], pass_num: int, thinking_budget: int) -> dict:
        tid = start_to_tid[crops[0].frame]
        spec = track_specs[tid]
        return _make_helium_response(
            crops,
            number=spec["number"],
            confidence=spec["confidence"],
            second_choice=spec["second_choice"],
            per_readings=(spec["per_readings"] + [None] * len(crops))[:len(crops)],
        )

    ident = ji.JerseyIdentifier(call_fn=_mock_call, max_workers=1)
    bbox = (200, 60, 360, 420)
    pose = _coco_pose()
    frame = _sharp_player_frame("19", bbox=bbox)

    for start_f, tid in start_to_tid.items():
        for k in range(4):
            ident.observe(tid, frame, bbox, pose=pose, frame_idx=start_f + k * 12)

    tracks_meta = {
        1: {"side": "A", "frames": set(range(0, 101))},
        2: {"side": "A", "frames": set(range(50, 151))},
        3: {"side": "A", "frames": set(range(250, 351))},
        4: {"side": "A", "frames": set(range(20, 81))},
        5: {"side": "B", "frames": set(range(0, 101))},
        6: {"side": "A", "frames": set(range(260, 341))},
    }
    identities, stitch_cands = ident.resolve(tracks_meta=tracks_meta, fps=50.0)

    # Side A resolution:
    assert identities[1]["number"] == 19 and identities[1]["conflict_note"] is None
    assert identities[3]["number"] == 19 and identities[3]["conflict_note"] is None
    assert identities[2]["number"] == 18 and "second_choice #18" in identities[2]["conflict_note"]
    assert identities[4]["number"] is None and "nulled" in identities[4]["conflict_note"]
    assert identities[6]["number"] == 18 and identities[6]["conflict_note"] is None
    # Side B independent:
    assert identities[5]["number"] == 19 and identities[5]["conflict_note"] is None

    # Post-conflict stitch_candidates use FINAL resolved numbers ONLY:
    #   (A, #18): [2, 6] (gap 260 - 150 = 110f)
    #   (A, #19): [1, 3] (gap 250 - 100 = 150f)
    # Track 4 (nulled) and Track 2 (now #18) MUST NOT appear under #19!
    by_key = {(c["side"], c["number"]): c for c in stitch_cands}
    assert set(by_key.keys()) == {("A", 18), ("A", 19)}
    assert by_key[("A", 19)]["track_ids"] == [1, 3]
    assert by_key[("A", 19)]["gap_frames"] == 150
    assert by_key[("A", 19)]["gap_s"] == 3.0
    assert by_key[("A", 18)]["track_ids"] == [2, 6]
    assert by_key[("A", 18)]["gap_frames"] == 110


# ────────────────────────────────────────────────────────────────────────────
# 6. Human-review UI round-trip save, triage, XSS escaping & path safety
# ────────────────────────────────────────────────────────────────────────────

def test_human_review_ui_triage_roundtrip_save_and_xss_escaping(tmp_path):
    """Triage floats red/yellow above pre-checked green; save persists human_verified
    atomically, preserves auto_identity across repeat saves, updates roster_detected,
    and escapes all dynamic fields in HTML."""
    out_dir = tmp_path / "match_out"
    crops_dir = out_dir / "ocr_crops" / "track_1"
    crops_dir.mkdir(parents=True)
    png_bytes = ji.prepare_crop_png(np.full((60, 60, 3), 210, dtype=np.uint8))
    (crops_dir / "img_00_f10_tight.png").write_bytes(png_bytes)

    xss_payload = '<script>alert("xss")</script>'
    scouting = {
        "video": f"clip_{xss_payload}.mp4",
        "fps": 60.0,
        "id_model": "gemini-helium",
        "tracks": [
            {
                "id": 1,
                "side": "A",
                "samples": 500,
                "seconds_tracked": 8.3,
                "identity": {
                    "number": 19,
                    "name": "#19",
                    "confidence": 0.96,
                    "votes": 4,
                    "weight": 3.84,
                    "total_crops": 4,
                    "second_choice": None,
                    "mixed_identities": False,
                    "distinct_numbers": [19],
                    "conflict_note": None,
                    "per_image": [{
                        "idx": 0, "frame": 10, "reading": 19, "legible": True,
                        "view": "back", "variant": "tight",
                        "crop_file": "ocr_crops/track_1/img_00_f10_tight.png",
                    }],
                    "reason": "Clean #19",
                    "engine": "gemini-helium",
                    "source": "auto_ocr",
                },
            },
            {
                "id": 2,
                "side": "A",
                "samples": 400,
                "seconds_tracked": 6.7,
                "identity": {
                    "number": None,
                    "name": "desconocida",
                    "confidence": 0.40,
                    "votes": 0,
                    "weight": 0.0,
                    "total_crops": 12,
                    "second_choice": None,
                    "mixed_identities": True,
                    "distinct_numbers": [12, 44],
                    "conflict_note": None,
                    "per_image": [],
                    "reason": f"ID switch {xss_payload}",
                    "engine": "gemini-helium",
                    "source": "auto_ocr",
                },
            },
            {
                "id": 3,
                "side": "B",
                "samples": 300,
                "seconds_tracked": 5.0,
                "identity": {
                    "number": 4,
                    "name": "#4",
                    "confidence": 0.72,
                    "votes": 2,
                    "weight": 1.44,
                    "total_crops": 12,
                    "second_choice": 14,
                    "mixed_identities": False,
                    "distinct_numbers": [4, 14],
                    "conflict_note": None,
                    "per_image": [],
                    "reason": "Tight crop clipped leading 1?",
                    "engine": "gemini-helium",
                    "source": "auto_ocr",
                },
            },
            {
                "id": 4,
                "side": "B",
                "samples": 200,
                "seconds_tracked": 3.3,
                "identity": {
                    "number": 32,
                    "name": "#32",
                    "confidence": 0.80,
                    "votes": 2,
                    "weight": 1.6,
                    "total_crops": 8,
                    "second_choice": None,
                    "mixed_identities": False,
                    "distinct_numbers": [32],
                    "conflict_note": f"Conflict {xss_payload}",
                    "per_image": [],
                    "reason": "Overlapped another track",
                    "engine": "gemini-helium",
                    "source": "auto_ocr",
                },
            },
        ],
        "track_samples": [
            {"id": 1, "samples": [{"frame": 10}, {"frame": 50}]},
            {"id": 2, "samples": [{"frame": 60}, {"frame": 90}]},
            {"id": 3, "samples": [{"frame": 100}, {"frame": 140}]},
            {"id": 4, "samples": [{"frame": 200}, {"frame": 240}]},
        ],
        "roster_detected": [],
        "ocr_stitch_candidates": [],
    }
    scouting_path = out_dir / "scouting_data.json"
    scouting_path.write_text(json.dumps(scouting), encoding="utf-8")

    # 1. Verify priority triage order: Red (2, 4) -> Yellow (3) -> Green prechecked (1).
    payload = review_ui.build_ui_payload(out_dir)
    ordered_ids = [t["id"] for t in payload["tracks"]]
    assert ordered_ids == [2, 4, 3, 1]
    by_id = {t["id"]: t for t in payload["tracks"]}
    assert by_id[2]["triage"]["severity"] == "red" and by_id[2]["triage"]["prechecked"] is False
    assert by_id[4]["triage"]["severity"] == "red" and by_id[4]["triage"]["prechecked"] is False
    assert by_id[3]["triage"]["severity"] == "yellow" and by_id[3]["triage"]["prechecked"] is False
    assert by_id[1]["triage"]["severity"] == "green" and by_id[1]["triage"]["prechecked"] is True
    assert by_id[1]["crops"][0]["url"] == "/crops/track_1/img_00_f10_tight.png"

    # 2. Save human decisions atomically.
    decisions = {
        1: {"action": "confirm"},
        2: {"action": "mixed", "note": f"Confirmed switch {xss_payload}"},
        3: {"action": "edit", "number": 99},
        4: {"action": "null"},
    }
    save_res = review_ui.save_reviewed_scouting(out_dir, decisions)
    assert save_res["ok"] is True
    assert save_res["saved_tracks"] == 4

    saved = json.loads(scouting_path.read_text(encoding="utf-8"))
    t_map = {t["id"]: t["identity"] for t in saved["tracks"]}

    assert t_map[1]["source"] == "human_verified"
    assert t_map[1]["number"] == 19
    assert t_map[1]["auto_identity"]["number"] == 19
    assert t_map[1]["auto_identity"]["source"] == "auto_ocr"

    assert t_map[2]["source"] == "human_verified"
    assert t_map[2]["number"] is None
    assert t_map[2]["mixed_identities"] is True
    assert t_map[2]["auto_identity"]["distinct_numbers"] == [12, 44]

    assert t_map[3]["source"] == "human_verified"
    assert t_map[3]["number"] == 99
    assert t_map[3]["name"] == "#99"
    assert t_map[3]["auto_identity"]["number"] == 4
    assert t_map[3]["auto_identity"]["confidence"] == 0.72

    assert t_map[4]["source"] == "human_verified"
    assert t_map[4]["number"] is None
    assert t_map[4]["mixed_identities"] is False
    assert t_map[4]["auto_identity"]["number"] == 32

    # Roster updated cleanly: only #19 and #99 remain.
    assert [r["number"] for r in saved["roster_detected"]] == [19, 99]

    # 3. Repeat save MUST preserve original auto_identity (not overwrite with #99).
    review_ui.save_reviewed_scouting(out_dir, {3: {"action": "edit", "number": 60}})
    saved2 = json.loads(scouting_path.read_text(encoding="utf-8"))
    t3_id = {t["id"]: t["identity"] for t in saved2["tracks"]}[3]
    assert t3_id["number"] == 60
    assert t3_id["auto_identity"]["number"] == 4

    # 4. Invalid jersey number (0 or 100) rejected.
    with pytest.raises(ValueError, match="1-99"):
        review_ui.save_reviewed_scouting(out_dir, {3: {"action": "edit", "number": 100}})

    # 5. Static audit summary HTML exists and escapes all XSS payloads cleanly.
    audit_html = (out_dir / review_ui.AUDIT_SUMMARY_FILENAME).read_text(encoding="utf-8")
    assert xss_payload not in audit_html
    assert "&lt;script&gt;alert(&quot;xss&quot;)&lt;/script&gt;" in audit_html
    assert "#60" in audit_html
    assert "#19" in audit_html

    # 6. SPA frontend explicitly defines escHtml and never embeds raw dynamic data.
    assert "function escHtml(" in review_ui.REVIEW_APP_HTML

    # 7. Live HTTP server round-trip: GET /, /api/data, /crops, traversal block, POST /api/save, GET /audit.
    handler_cls = review_ui.make_review_handler(out_dir)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        with urlopen(f"{base_url}/") as r:
            assert r.status == 200
            assert "CLARA — 30s OCR Human Review" in r.read().decode("utf-8")
        with urlopen(f"{base_url}/api/data") as r:
            api_data = json.loads(r.read().decode("utf-8"))
            assert len(api_data["tracks"]) == 4
        with urlopen(f"{base_url}/crops/track_1/img_00_f10_tight.png") as r:
            assert r.status == 200
            assert r.read()[:8] == b"\x89PNG\r\n\x1a\n"
        with pytest.raises(HTTPError) as exc_info:
            urlopen(f"{base_url}/crops/../../scouting_data.json")
        assert exc_info.value.code == 404

        req = Request(
            f"{base_url}/api/save",
            data=json.dumps({"decisions": {"3": {"action": "edit", "number": 44}}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as r:
            assert r.status == 200
            post_res = json.loads(r.read().decode("utf-8"))
            assert post_res["ok"] is True
            assert [x["number"] for x in post_res["roster_detected"]] == [19, 44]
        with urlopen(f"{base_url}/audit") as r:
            audit_body = r.read().decode("utf-8")
            assert "#44" in audit_body
            assert xss_payload not in audit_body
    finally:
        server.shutdown()
        server.server_close()


# ────────────────────────────────────────────────────────────────────────────
# 7. CLI flags & lucia_pipeline forwarding (zero legacy PARSeq/GLM flags)
# ────────────────────────────────────────────────────────────────────────────

def test_lucia_pipeline_forwards_helium_flags_and_roster_context(tmp_path):
    parser = lucia_pipeline._build_argparser()
    args = parser.parse_args([
        "match.mp4",
        "--identify",
        "--id-model", "gemini-helium",
        "--gcp-project", "proj-123",
        "--gcp-location", "global",
        "--roster", "roster.json",
        "--save-ocr-crops",
        "--id-max-workers", "6",
    ])
    assert args.identify is True
    assert args.id_model == "gemini-helium"
    assert args.gcp_project == "proj-123"
    assert args.gcp_location == "global"
    assert args.roster == "roster.json"
    assert args.save_ocr_crops is True
    assert args.id_max_workers == 6

    # Roster prompt includes team numbers as disambiguation context (not closed-set filter).
    roster_file = tmp_path / "roster.json"
    roster_file.write_text(
        json.dumps({"team": "Chispas", "players": {"10": "Ana", "18": "Luz", "19": "Sofi"}}),
        encoding="utf-8",
    )
    loaded = ji.load_roster(roster_file)
    assert loaded == {10: "Ana", 18: "Luz", 19: "Sofi"}
    crops = [ji.PreparedCrop(0, 100, "tight", b"png", 0.9)]
    prompt = ji._build_ocr_prompt(crops, roster_numbers=sorted(loaded.keys()), pass_num=1)
    assert "[10, 18, 19]" in prompt
    assert "1-99" in prompt
    assert "mixed_identities" in prompt


def test_clara_run_end_to_end_wires_helium_post_stitch_and_saves_crops(tmp_path, monkeypatch):
    """End-to-end verification that clara.run(--identify --save-ocr-crops) harvests
    in-loop without calling Vertex AI, runs Helium post-stitch, and emits the full
    LUCIA evidence contract in scouting_data.json."""
    existing = sys.modules.get("clara")
    if existing is None:
        import clara
    else:
        clara = existing

    # Mini synthetic video (37 frames at 30 fps -> harvests at 0, 12, 24, 36 = 4 samples;
    # 960x720 so bbox height 360/720=50% passes fg_occluder).
    n_frames = 37
    video_p = tmp_path / "mini_id.mp4"
    bbox = (200, 60, 360, 420)
    frame_img = _sharp_player_frame("44", w=960, h=720, bbox=bbox)
    vw = cv2.VideoWriter(str(video_p), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (960, 720))
    assert vw.isOpened()
    for _ in range(n_frames):
        vw.write(frame_img)
    vw.release()

    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"fake-pose-pt")
    vball_onnx = tmp_path / "VballNet.onnx"
    vball_onnx.write_bytes(b"fake-vball-onnx")

    pose = _coco_pose()
    kp_arr = np.array([pose["kp"]], dtype=np.float32)
    sc_arr = np.array([pose["sc"]], dtype=np.float32)

    class _TStub:
        def __init__(self, a):
            self._a = np.asarray(a)
        def int(self):
            return _TStub(self._a.astype(np.int64))
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self._a
        def tolist(self):
            return self._a.tolist()
        def __len__(self):
            return len(self._a)

    tracking_done = {"value": False}
    vertex_calls = []

    class _FakeYOLO:
        task = "pose"
        def __init__(self, path, task=None):
            self.ckpt_path = str(path)
            self.calls = 0
        def to(self, _):
            return self
        def predict(self, *a, **kw):
            return []
        def track(self, frame, **kw):
            self.calls += 1
            if self.calls == n_frames:
                tracking_done["value"] = True
            # Verify NO Vertex AI call happened during the tracking loop!
            assert vertex_calls == []
            boxes = types.SimpleNamespace(
                cls=_TStub([0]),
                xyxy=_TStub([[float(v) for v in bbox]]),
                conf=_TStub([0.95]),
                id=_TStub([7]),
            )
            kp = types.SimpleNamespace(xy=_TStub(kp_arr), conf=_TStub(sc_arr))
            return [types.SimpleNamespace(boxes=boxes, keypoints=kp)]

    class _FakeVball:
        session = types.SimpleNamespace(
            get_providers=lambda: ["CPUExecutionProvider"],
            get_inputs=lambda: [types.SimpleNamespace(type="tensor(float)")],
        )
        def __init__(self, *a, **kw):
            pass
        def update(self, frame, idx):
            return {"frame": idx, "x": 320.0, "y": 150.0, "confidence": 0.9}

    class _FakeClient:
        def __init__(self, **kw):
            assert kw == {"vertexai": True, "project": "test-proj", "location": "global"}
            self.models = types.SimpleNamespace(generate_content=self._gen)

        def _gen(self, *, model, contents, config):
            # Must run strictly AFTER the tracking loop finished!
            assert tracking_done["value"] is True
            vertex_calls.append(model)
            lines = [ln for ln in contents[0].splitlines() if "Image idx=" in ln]
            per = []
            for ln in lines:
                idx = int(ln.split("idx=")[1].split(":")[0])
                fr = int(ln.split("frame=")[1].split(",")[0])
                per.append({"idx": idx, "frame": fr, "reading": 44, "legible": True, "view": "back"})
            return types.SimpleNamespace(text=json.dumps({
                "per_image": per,
                "number": 44,
                "second_choice": None,
                "confidence": 0.96,
                "mixed_identities": False,
                "distinct_numbers": [44],
                "reason": "Crisp #44 on all crops.",
            }))

    import google.genai as real_genai
    monkeypatch.setattr(real_genai, "Client", _FakeClient)
    fake_vb_mod = types.ModuleType("ball_vballnet")
    fake_vb_mod.VballNetPredictor = _FakeVball
    monkeypatch.setitem(sys.modules, "ball_vballnet", fake_vb_mod)
    monkeypatch.setattr(clara, "YOLO", _FakeYOLO)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CPU test")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cpu")
    monkeypatch.setenv("CLARA_GIT_SHA", "cafebabe")

    out_dir = tmp_path / "clara_out"
    metrics = clara.run(
        str(video_p), None, output_dir=str(out_dir),
        stride=1, min_track_samples=4,
        person_model_path=str(pose_pt), person_imgsz=640,
        pose_mode="yolo",
        ball_detector="vballnet", vballnet_model=str(vball_onnx), vballnet_cache=False,
        identify=True, id_model="gemini-helium",
        gcp_project="test-proj", gcp_location="global",
        save_ocr_crops=True, id_max_workers=2,
        allow_uncalibrated=True, annotate=False, save_diagnostic=False,
    )

    assert vertex_calls == ["gemini-helium"]
    assert metrics["identify"] is True
    assert metrics["id_model"] == "gemini-helium"
    assert metrics["run"]["modelos"]["ocr"]["backend"] == "vertex_ai"
    assert metrics["run"]["modelos"]["ocr"]["modelo"] == "gemini-helium"
    assert len(metrics["tracks"]) == 1
    ident = metrics["tracks"][0]["identity"]
    assert ident["number"] == 44
    assert ident["confidence"] == 0.96
    assert ident["votes"] == 4
    assert ident["weight"] == round(0.96 * 4, 3)
    assert ident["total_crops"] == 4
    assert ident["mixed_identities"] is False
    assert ident["engine"] == "gemini-helium"
    assert ident["source"] == "auto_ocr"
    assert [r["number"] for r in metrics["roster_detected"]] == [44]
    assert metrics["ocr_stitch_candidates"] == []
    # Crops persisted under <out_dir>/ocr_crops/track_7/
    saved_pngs = list((out_dir / "ocr_crops" / "track_7").glob("*.png"))
    assert len(saved_pngs) == 4
    # Harvest timing instrumentation emitted with preserved schema.
    assert metrics["timing"]["frames"] == n_frames
    assert metrics["timing"]["ms_per_frame"]["id_harvest"] >= 0.0
    assert metrics["timing"]["total_ms"]["id_harvest"] >= 0.0
    assert metrics["timing"]["calls"] == {
        "yolo_track": n_frames,
        "vballnet": n_frames,
    }
    assert "rtmpose" not in metrics["timing"]["ms_per_frame"]
    saved_prog = json.loads((out_dir / "progress.json").read_text(encoding="utf-8"))
    assert saved_prog["timing_ms_per_frame"]["id_harvest"] >= 0.0


# ────────────────────────────────────────────────────────────────────────────
# 8. Production Trap Regressions: Multi-JSON Sync & Disk-Spill Memory Safety
# ────────────────────────────────────────────────────────────────────────────

def test_human_review_ui_loads_enriched_first_and_propagates_all_scouting_jsons(tmp_path):
    """When scouting_data_enriched.json, scouting_data.json, and scouting_rival.json
    all exist in <out_dir>, ocr_review_ui loads from scouting_data_enriched.json
    and atomically propagates verified identities + roster_detected +
    ocr_stitch_candidates to ALL existing scouting JSON files."""
    out_dir = tmp_path / "match_multi"
    out_dir.mkdir()

    base_scouting = {
        "video": "copa.mp4",
        "fps": 60.0,
        "id_model": "gemini-helium",
        "tracks": [
            {
                "id": 1, "side": "A", "samples": 400, "seconds_tracked": 6.7,
                "identity": {
                    "number": 4, "name": "#4", "confidence": 0.70, "votes": 2,
                    "weight": 1.4, "total_crops": 4, "second_choice": 14,
                    "mixed_identities": False, "distinct_numbers": [4, 14],
                    "conflict_note": None, "per_image": [], "reason": "Ambiguous 4 vs 14",
                    "engine": "gemini-helium", "source": "auto_ocr",
                },
            },
            {
                "id": 2, "side": "A", "samples": 300, "seconds_tracked": 5.0,
                "identity": {
                    "number": 14, "name": "#14", "confidence": 0.94, "votes": 4,
                    "weight": 3.76, "total_crops": 4, "second_choice": None,
                    "mixed_identities": False, "distinct_numbers": [14],
                    "conflict_note": None, "per_image": [], "reason": "Crisp #14",
                    "engine": "gemini-helium", "source": "auto_ocr",
                },
            },
            {
                "id": 3, "side": "B", "samples": 250, "seconds_tracked": 4.2,
                "identity": {
                    "number": 99, "name": "#99", "confidence": 0.92, "votes": 4,
                    "weight": 3.68, "total_crops": 4, "second_choice": None,
                    "mixed_identities": False, "distinct_numbers": [99],
                    "conflict_note": None, "per_image": [], "reason": "Crisp #99",
                    "engine": "gemini-helium", "source": "auto_ocr",
                },
            },
        ],
        "track_samples": [
            {"id": 1, "samples": [{"frame": 10}, {"frame": 100}]},
            {"id": 2, "samples": [{"frame": 250}, {"frame": 400}]},
            {"id": 3, "samples": [{"frame": 20}, {"frame": 200}]},
        ],
        "roster_detected": [{"number": 4, "name": "#4", "tracks": 1, "weight": 1.4, "confidence": 0.7}],
        "ocr_stitch_candidates": [],
    }
    enriched_scouting = json.loads(json.dumps(base_scouting))
    enriched_scouting["touch_machine_version"] = "0.9"
    enriched_scouting["touches"] = [{"frame": 50, "track_id": 1}]
    # Mark a distinct reason on enriched so we prove UI loaded enriched (not base).
    enriched_scouting["tracks"][0]["identity"]["reason"] = "Loaded from enriched!"

    rival_scouting = {
        "mode": "scouting",
        "venue": {"homography_score": 0.95, "forced": False},
        "team_a": {
            "side": "left",
            "metrics_per_player": {
                "1": {"n_samples": 400, "dominant_zone": "A4"},
                "2": {"n_samples": 300, "dominant_zone": "A4"},
            },
        },
        "team_b": {
            "side": "right",
            "metrics_per_player": {
                "3": {"n_samples": 250, "dominant_zone": "B2"},
            },
        },
        "tactical_flags": {"n_rallies": 14},
    }

    (out_dir / "scouting_data.json").write_text(json.dumps(base_scouting), encoding="utf-8")
    (out_dir / "scouting_data_enriched.json").write_text(json.dumps(enriched_scouting), encoding="utf-8")
    (out_dir / "scouting_rival.json").write_text(json.dumps(rival_scouting), encoding="utf-8")

    # 1. UI payload must load from scouting_data_enriched.json (LUCIA's priority file).
    payload = review_ui.build_ui_payload(out_dir)
    assert payload["primary_file"] == "scouting_data_enriched.json"
    t1_ui = next(t for t in payload["tracks"] if t["id"] == 1)
    assert t1_ui["identity"]["reason"] == "Loaded from enriched!"

    # 2. Save human edit: track 1 changed #4 -> #14 (now matches track 2 non-overlapping!).
    res = review_ui.save_reviewed_scouting(
        out_dir,
        {
            1: {"action": "edit", "number": 14},
            2: {"action": "confirm"},
            3: {"action": "confirm"},
        },
    )
    assert res["primary_file"] == "scouting_data_enriched.json"
    assert res["updated_files"] == [
        "scouting_data_enriched.json",
        "scouting_data.json",
        "scouting_rival.json",
    ]

    # 3. Verify ALL THREE files received the human-verified identities + roster + stitch candidates!
    enr_saved = json.loads((out_dir / "scouting_data_enriched.json").read_text(encoding="utf-8"))
    raw_saved = json.loads((out_dir / "scouting_data.json").read_text(encoding="utf-8"))
    riv_saved = json.loads((out_dir / "scouting_rival.json").read_text(encoding="utf-8"))

    # Enriched preserves touch_machine extras while updating identity/roster/stitch.
    assert enr_saved["touch_machine_version"] == "0.9"
    assert enr_saved["touches"] == [{"frame": 50, "track_id": 1}]

    for doc in (enr_saved, raw_saved):
        t_by_id = {t["id"]: t["identity"] for t in doc["tracks"]}
        assert t_by_id[1]["number"] == 14
        assert t_by_id[1]["source"] == "human_verified"
        assert t_by_id[1]["auto_identity"]["number"] == 4
        assert t_by_id[2]["source"] == "human_verified"
        assert t_by_id[3]["number"] == 99 and t_by_id[3]["source"] == "human_verified"
        assert [r["number"] for r in doc["roster_detected"]] == [14, 99]
        assert len(doc["ocr_stitch_candidates"]) == 1
        assert doc["ocr_stitch_candidates"][0]["track_ids"] == [1, 2]
        assert doc["ocr_stitch_candidates"][0]["number"] == 14

    assert riv_saved["team_a"]["metrics_per_player"]["1"]["identity"]["number"] == 14
    assert riv_saved["team_a"]["metrics_per_player"]["1"]["identity"]["source"] == "human_verified"
    assert riv_saved["team_b"]["metrics_per_player"]["3"]["identity"]["number"] == 99
    assert [r["number"] for r in riv_saved["roster_detected"]] == [14, 99]
    assert riv_saved["ocr_stitch_candidates"][0]["track_ids"] == [1, 2]


def test_disk_spill_memory_guard_eviction_and_cleanup_on_resolve(tmp_path):
    """Harvested native crops spill to disk (never kept as PNG bytes in RAM),
    respect max_candidates_per_fragment and max_raw_fragments with immediate
    disk unlinking, and clean up the temp harvest directory after resolve()."""
    def _mock_call(crops, pass_num, thinking_budget):
        return _make_helium_response(crops, number=60, confidence=0.95)

    ident = ji.JerseyIdentifier(
        call_fn=_mock_call,
        max_workers=1,
        max_candidates_per_fragment=6,
        max_raw_fragments=16,
        spill_root=tmp_path,
    )
    bbox = (200, 60, 360, 420)
    pose = _coco_pose()
    frame = _sharp_player_frame("60", bbox=bbox)

    # Push 12 eligible frames into tid=1 -> thinned to 6, native .npy spilled to disk.
    for f in range(0, 144, 12):
        assert ident.observe(1, frame, bbox, pose=pose, frame_idx=f) is True

    hdir = ident._harvest_dir
    assert hdir is not None and hdir.is_dir() and hdir.parent == tmp_path
    assert len(ident._candidates[1]) == 6
    for cand in ident._candidates[1]:
        assert cand.tight_png is None and cand.wide_png is None
        assert cand.tight_file and cand.tight_file.endswith(".npy")
        assert cand.wide_file and cand.wide_file.endswith(".npy")
        assert (hdir / cand.tight_file).is_file()
        assert (hdir / cand.wide_file).is_file()
    # Zero PNGs written during observation; evicted native pairs unlinked (6 * 2 = 12 .npy files).
    assert list(hdir.glob("*.png")) == []
    assert len(list(hdir.glob("*.npy"))) == 12

    # Push 20 distinct raw fragments -> bounded strictly by max_raw_fragments=16.
    for extra_tid in range(2, 22):
        ident.observe(extra_tid, frame, bbox, pose=pose, frame_idx=extra_tid * 12)
    assert len(ident._candidates) == 16
    # Survivor tid=1 (6 candidates) was NOT evicted in favor of 1-candidate fragments!
    assert 1 in ident._candidates

    identities, _ = ident.resolve(
        tracks_meta={1: {"side": "A", "frames": set(range(0, 144))}},
        fps=60.0,
    )
    assert identities[1]["number"] == 60
    # Temp harvest directory cleaned up completely after resolve()!
    assert not hdir.exists()
    assert ident._harvest_dir is None


# ────────────────────────────────────────────────────────────────────────────
# 9. Harvest Gating, Native Crop Round-Trip, Lazy PNG Budget & Timing Output
# ────────────────────────────────────────────────────────────────────────────

def test_harvest_gating_30_60_fps_boundaries_independent_ids_skipped_and_fallback(
    monkeypatch, tmp_path
):
    """Per-raw-ID frame gating checks eligibility BEFORE extract_torso_variants(),
    respects 30/60 fps gap/retry formulas and exact equality boundaries, tracks
    IDs independently, honors original frame indices at stride > 1, and preserves
    the fallback counter when frame_idx is None."""
    orig_extract = ji.extract_torso_variants
    extract_calls: list[int] = []

    def _spy_extract(*args, **kwargs):
        extract_calls.append(1)
        return orig_extract(*args, **kwargs)

    monkeypatch.setattr(ji, "extract_torso_variants", _spy_extract)

    bbox = (200, 60, 360, 420)
    pose = _coco_pose()
    frame = _sharp_player_frame("44", bbox=bbox)

    # A. 30 fps default -> gap=12, retry=3; exact boundary & no extraction on skips.
    ident30 = ji.JerseyIdentifier(fps=30.0, min_harvest_interval_s=0.4, spill_root=tmp_path)
    try:
        assert ident30._harvest_gap_frames == 12
        assert ident30._harvest_retry_frames == 3
        assert ident30.observe(1, frame, bbox, pose=pose, frame_idx=0) is True
        assert len(extract_calls) == 1
        assert ident30._next_eligible_frame[1] == 12
        for skipped_f in range(1, 12):
            assert ident30.observe(1, frame, bbox, pose=pose, frame_idx=skipped_f) is False
        # Skipped calls must neither call extract_torso_variants nor extend deadline.
        assert len(extract_calls) == 1
        assert ident30._next_eligible_frame[1] == 12
        # Equality is eligible.
        assert ident30.observe(1, frame, bbox, pose=pose, frame_idx=12) is True
        assert len(extract_calls) == 2
        assert ident30._next_eligible_frame[1] == 24
        assert ident30.observe(1, frame, bbox, pose=pose, frame_idx=23) is False
        assert len(extract_calls) == 2
        assert ident30.observe(1, frame, bbox, pose=pose, frame_idx=24) is True
        assert len(extract_calls) == 3
    finally:
        ident30.close()

    # B. 60 fps -> gap=24, retry=6; independent IDs & skipped indices (stride > 1).
    extract_calls.clear()
    ident60 = ji.JerseyIdentifier(fps=60.0, min_harvest_interval_s=0.4, spill_root=tmp_path)
    try:
        assert ident60._harvest_gap_frames == 24
        assert ident60._harvest_retry_frames == 6
        assert ident60.observe(1, frame, bbox, pose=pose, frame_idx=0) is True
        assert len(extract_calls) == 1
        for skipped_f in range(1, 24):
            assert ident60.observe(1, frame, bbox, pose=pose, frame_idx=skipped_f) is False
        assert len(extract_calls) == 1
        assert ident60.observe(1, frame, bbox, pose=pose, frame_idx=24) is True
        assert len(extract_calls) == 2

        # Independent ID (tid=2) is immediately eligible while tid=1 is gated.
        assert ident60.observe(2, frame, bbox, pose=pose, frame_idx=1) is True
        assert len(extract_calls) == 3
        assert ident60.observe(1, frame, bbox, pose=pose, frame_idx=25) is False
        assert ident60.observe(2, frame, bbox, pose=pose, frame_idx=24) is False
        assert len(extract_calls) == 3
        assert ident60.observe(2, frame, bbox, pose=pose, frame_idx=25) is True
        assert len(extract_calls) == 4

        # Stride > 1 passing original source frame indices (0, 5, 10, ..., 50).
        extract_calls.clear()
        strided_results = [
            ident60.observe(3, frame, bbox, pose=pose, frame_idx=f)
            for f in (0, 5, 10, 15, 20, 25, 30, 45, 50)
        ]
        assert strided_results == [True, False, False, False, False, True, False, False, True]
        assert len(extract_calls) == 3
        assert [c.frame for c in ident60._candidates[3]] == [0, 25, 50]
    finally:
        ident60.close()

    # C. Minimum clamp (gap >= 3, retry >= 3).
    ident_min = ji.JerseyIdentifier(fps=5.0, min_harvest_interval_s=0.1, spill_root=tmp_path)
    assert ident_min._harvest_gap_frames == 3
    assert ident_min._harvest_retry_frames == 3

    # D. Fallback counter when frame_idx is None (30 fps -> gap=12).
    extract_calls.clear()
    ident_fb = ji.JerseyIdentifier(fps=30.0, min_harvest_interval_s=0.4, spill_root=tmp_path)
    try:
        fb_results = [ident_fb.observe(9, frame, bbox, pose=pose, frame_idx=None) for _ in range(25)]
        assert sum(fb_results) == 3
        assert len(extract_calls) == 3
        assert [c.frame for c in ident_fb._candidates[9]] == [0, 12, 24]
    finally:
        ident_fb.close()


def test_harvest_retry_recovery_rejected_only_bounds_and_eviction_recency(
    monkeypatch, tmp_path
):
    """Rejected extractions set fidx + retry, recover cleanly at the boundary,
    keep eviction recency separate from retry state, bound rejected-only IDs,
    and clear associated state on eviction and close()."""
    orig_extract = ji.extract_torso_variants
    extract_calls: list[int] = []

    def _spy_extract(*args, **kwargs):
        extract_calls.append(1)
        return orig_extract(*args, **kwargs)

    monkeypatch.setattr(ji, "extract_torso_variants", _spy_extract)

    bbox = (200, 60, 360, 420)
    pose = _coco_pose()
    sharp = _sharp_player_frame("44", bbox=bbox)
    blurry = np.full((480, 640, 3), 128, dtype=np.uint8)

    # A. Retry recovery at 60 fps (gap=24, retry=6).
    ident = ji.JerseyIdentifier(fps=60.0, min_harvest_interval_s=0.4, spill_root=tmp_path)
    try:
        assert ident.observe(1, blurry, bbox, pose=pose, frame_idx=0) is False
        assert len(extract_calls) == 1
        assert ident._next_eligible_frame[1] == 6
        assert ident._harvest_dir is None
        assert 1 not in ident._candidates
        assert 1 in ident._rejected_only_order

        # Frames 1..5 are gated even when sharp; deadline must not extend.
        for f in range(1, 6):
            assert ident.observe(1, sharp, bbox, pose=pose, frame_idx=f) is False
        assert len(extract_calls) == 1
        assert ident._next_eligible_frame[1] == 6

        # Frame 6 (equality) retries; still blurry -> deadline becomes 6 + 6 = 12.
        assert ident.observe(1, blurry, bbox, pose=pose, frame_idx=6) is False
        assert len(extract_calls) == 2
        assert ident._next_eligible_frame[1] == 12
        for f in range(7, 12):
            assert ident.observe(1, sharp, bbox, pose=pose, frame_idx=f) is False
        assert len(extract_calls) == 2

        # Frame 12 recovers -> full gap deadline 12 + 24 = 36, removed from rejected-only.
        assert ident.observe(1, sharp, bbox, pose=pose, frame_idx=12) is True
        assert len(extract_calls) == 3
        assert ident._next_eligible_frame[1] == 36
        assert 1 in ident._candidates
        assert 1 not in ident._rejected_only_order

        assert ident.observe(1, sharp, bbox, pose=pose, frame_idx=18) is False
        assert len(extract_calls) == 3
        assert ident.observe(1, sharp, bbox, pose=pose, frame_idx=36) is True
        assert len(extract_calls) == 4
    finally:
        ident.close()

    # B. Eviction recency stays separate from retry state; eviction clears all tid state.
    ident_ev = ji.JerseyIdentifier(
        fps=60.0, max_raw_fragments=16, spill_root=tmp_path
    )
    try:
        assert ident_ev.observe(1, sharp, bbox, pose=pose, frame_idx=0) is True
        for tid in range(2, 17):
            assert ident_ev.observe(tid, sharp, bbox, pose=pose, frame_idx=100 + tid * 10) is True
        assert ident_ev._fragment_last_frame[1] == 0

        # Rejected retry on tid=1 at frame 500 must update retry deadline ONLY,
        # NOT refresh eviction recency (_fragment_last_frame[1] remains 0).
        assert ident_ev.observe(1, blurry, bbox, pose=pose, frame_idx=500) is False
        assert ident_ev._next_eligible_frame[1] == 506
        assert ident_ev._fragment_last_frame[1] == 0

        # Adding tid=17 must evict tid=1 and clear all state associated with tid=1.
        assert ident_ev.observe(17, sharp, bbox, pose=pose, frame_idx=510) is True
        assert len(ident_ev._candidates) == 16
        assert 1 not in ident_ev._candidates
        assert 1 not in ident_ev._fragment_last_frame
        assert 1 not in ident_ev._next_eligible_frame
        assert 1 not in ident_ev._fallback_frame_counter
    finally:
        ident_ev.close()

    # C. Bounded state for rejected-only IDs and complete reset on close().
    ident_rej = ji.JerseyIdentifier(
        fps=60.0, max_raw_fragments=16, spill_root=tmp_path
    )
    for tid in range(100, 150):
        assert ident_rej.observe(tid, blurry, bbox, pose=pose, frame_idx=None) is False
    assert ident_rej._candidates == {}
    assert ident_rej._fragment_last_frame == {}
    assert len(ident_rej._rejected_only_order) == 16
    assert len(ident_rej._next_eligible_frame) == 16
    assert len(ident_rej._fallback_frame_counter) == 16
    assert ident_rej._harvest_dir is None

    ident_rej.close()
    assert ident_rej._candidates == {}
    assert ident_rej._fragment_last_frame == {}
    assert ident_rej._next_eligible_frame == {}
    assert len(ident_rej._rejected_only_order) == 0
    assert ident_rej._fallback_frame_counter == {}


def test_native_crop_pixel_roundtrip_privacy_no_png_during_observe_and_in_memory_png(
    monkeypatch, tmp_path
):
    """observe() spills exact native BGR pixels (.npy, allow_pickle=False) with
    privacy boundary enforced and zero prepare_crop_png() calls; in-memory PNG
    inputs remain supported without re-encoding."""
    orig_prep = ji.prepare_crop_png
    prep_calls: list[int] = []

    def _spy_prep(*args, **kwargs):
        prep_calls.append(1)
        return orig_prep(*args, **kwargs)

    monkeypatch.setattr(ji, "prepare_crop_png", _spy_prep)

    bbox = (200, 60, 360, 420)
    pose_front = _coco_pose(nose=(280.0, 130.0, 0.95))
    frame = _sharp_player_frame("14", bbox=bbox)

    ref_ext = ji.extract_torso_variants(frame, bbox, pose=pose_front)
    assert ref_ext is not None
    assert ref_ext.tight_box[1] > 130
    assert ref_ext.wide_box[1] > 130

    ident = ji.JerseyIdentifier(fps=30.0, spill_root=tmp_path)
    try:
        assert ident.observe(1, frame, bbox, pose=pose_front, frame_idx=0) is True
        # Zero PNG preparation during observe().
        assert prep_calls == []
        hdir = ident._harvest_dir
        assert hdir is not None
        assert list(hdir.glob("*.png")) == []
        assert len(list(hdir.glob("*.npy"))) == 2

        cand = ident._candidates[1][0]
        assert cand.tight_png is None and cand.wide_png is None
        loaded_tight = cand.load_tight_bgr(hdir)
        loaded_wide = cand.load_wide_bgr(hdir)
        # Exact pixel & native-resolution round trip (no resizing during observe).
        assert loaded_tight.dtype == ref_ext.tight_bgr.dtype
        assert loaded_wide.dtype == ref_ext.wide_bgr.dtype
        assert np.array_equal(loaded_tight, ref_ext.tight_bgr)
        assert np.array_equal(loaded_wide, ref_ext.wide_bgr)
        assert loaded_tight.shape[:2] == (
            ref_ext.tight_box[3] - ref_ext.tight_box[1],
            ref_ext.tight_box[2] - ref_ext.tight_box[0],
        )
        assert loaded_wide.shape[:2] == (
            ref_ext.wide_box[3] - ref_ext.wide_box[1],
            ref_ext.wide_box[2] - ref_ext.wide_box[0],
        )
    finally:
        ident.close()

    # Pickle disabled on native .npy loader.
    obj_npy = tmp_path / "object_pickle.npy"
    np.save(obj_npy, np.array([{"unsafe": 1}], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError):
        ji._read_native_crop(obj_npy)

    # Existing in-memory PNG inputs stay supported with zero prepare_crop_png calls.
    in_mem_tight = b"\x89PNG\r\n\x1a\ntight"
    in_mem_wide = b"\x89PNG\r\n\x1a\nwide"
    mem_cand = ji.CropCandidate(
        frame=10,
        quality_score=0.9,
        blur_var=200.0,
        torso_min_side=80,
        shoulder_aspect=0.6,
        pose_used=True,
        tight_png=in_mem_tight,
        wide_png=in_mem_wide,
    )
    p1 = ji.build_pass1_crops([mem_cand])
    p2 = ji.build_pass2_crops([mem_cand], pass1_crops=p1)
    assert len(p1) == 1 and p1[0].png_bytes == in_mem_wide
    assert [(c.variant, c.png_bytes) for c in p2] == [
        ("tight", in_mem_tight),
        ("wide", in_mem_wide),
    ]
    assert prep_calls == []


def test_lazy_png_cross_pass_reuse_no_pass2_without_escalation_and_12_encode_overflow(
    monkeypatch, tmp_path
):
    """Lazy PNG prep inside _resolve_single_track() caches bytes per stitched track,
    skips Pass 2 prep when Pass 1 does not escalate, preserves default Pass 2 when
    union <= 12, enforces the 12-encode cap on overflow without dropping frames,
    and preserves the single-frame two-variant case."""
    orig_prep = ji.prepare_crop_png
    prep_count = {"n": 0}

    def _counting_prep(*args, **kwargs):
        prep_count["n"] += 1
        return orig_prep(*args, **kwargs)

    monkeypatch.setattr(ji, "prepare_crop_png", _counting_prep)

    bbox = (200, 60, 360, 420)
    pose = _coco_pose()
    frame = _sharp_player_frame("44", bbox=bbox)

    # Case 1: Pass 1 succeeds without escalation -> Pass 2 never prepared, ocr_crops reuses cache.
    prep_count["n"] = 0
    ident1 = ji.JerseyIdentifier(
        call_fn=lambda crops, p, b: _make_helium_response(crops, number=44, confidence=0.96),
        fps=30.0,
        max_workers=1,
        spill_root=tmp_path / "case1_spill",
    )
    for k in range(12):
        assert ident1.observe(1, frame, bbox, pose=pose, frame_idx=k * 12) is True
    assert prep_count["n"] == 0
    out1 = tmp_path / "case1_out"
    ids1, _ = ident1.resolve(
        tracks_meta={1: {"side": "A", "frames": set(range(0, 144))}},
        crops_out_dir=out1 / "ocr_crops",
        out_root=out1,
        fps=30.0,
    )
    assert ids1[1]["pass_used"] == 1
    assert prep_count["n"] == 4
    assert len(list((out1 / "ocr_crops" / "track_1").glob("*.png"))) == 4

    # Case 2: n=9 with escalation -> default Pass 2 union fits <= 12, preserves default wide {3, 6}.
    prep_count["n"] = 0
    seen_case2: dict[int, list[ji.PreparedCrop]] = {}

    def _esc_call2(crops, pass_num, thinking_budget):
        seen_case2[pass_num] = list(crops)
        if pass_num == 1:
            return _make_helium_response(crops, number=None, confidence=0.2, per_readings=[None] * len(crops))
        return _make_helium_response(crops, number=44, confidence=0.95)

    ident2 = ji.JerseyIdentifier(
        call_fn=_esc_call2,
        fps=30.0,
        max_workers=1,
        spill_root=tmp_path / "case2_spill",
    )
    for k in range(9):
        assert ident2.observe(1, frame, bbox, pose=pose, frame_idx=k * 12) is True
    assert prep_count["n"] == 0
    out2 = tmp_path / "case2_out"
    ids2, _ = ident2.resolve(
        tracks_meta={1: {"side": "A", "frames": set(range(0, 108))}},
        crops_out_dir=out2 / "ocr_crops",
        out_root=out2,
        fps=30.0,
    )
    assert ids2[1]["pass_used"] == 2
    p1_c2, p2_c2 = seen_case2[1], seen_case2[2]
    assert len(p2_c2) == 9
    assert [c.idx for c in p2_c2 if c.variant == "wide"] == [3, 6]
    union_c2 = {(c.frame, c.variant) for c in p1_c2} | {(c.frame, c.variant) for c in p2_c2}
    assert len(union_c2) <= 12
    assert prep_count["n"] == len(union_c2)
    p1_bytes_c2 = {(c.frame, c.variant): c.png_bytes for c in p1_c2}
    for c in p2_c2:
        if (c.frame, c.variant) in p1_bytes_c2:
            assert c.png_bytes is p1_bytes_c2[(c.frame, c.variant)]

    # Case 3: Overflow regression (n=12 where Pass 1 picks f0=wide, f48/f96/f132=tight,
    # conflicting with default Pass 2 wide indices {4, 8} -> naive union would be 15 > 12).
    prep_count["n"] = 0
    seen_case3: dict[int, list[ji.PreparedCrop]] = {}

    def _esc_call3(crops, pass_num, thinking_budget):
        seen_case3[pass_num] = list(crops)
        if pass_num == 1:
            return _make_helium_response(crops, number=None, confidence=0.1, per_readings=[None] * len(crops))
        return _make_helium_response(crops, number=44, confidence=0.94)

    ident3 = ji.JerseyIdentifier(
        call_fn=_esc_call3,
        fps=30.0,
        max_workers=1,
        spill_root=tmp_path / "case3_spill",
    )
    for k in range(12):
        assert ident3.observe(1, frame, bbox, pose=pose, frame_idx=k * 12) is True
    # Craft deterministic quality scores so Pass 1 picks indices 0 (wide), 4, 8, 11 (tight).
    custom_q = {0: 0.99, 4: 0.95, 8: 0.94, 11: 0.93}
    for idx, cand in enumerate(ident3._candidates[1]):
        cand.quality_score = custom_q.get(idx, 0.70)

    out3 = tmp_path / "case3_out"
    ids3, _ = ident3.resolve(
        tracks_meta={1: {"side": "A", "frames": set(range(0, 144))}},
        crops_out_dir=out3 / "ocr_crops",
        out_root=out3,
        fps=30.0,
    )
    p1_c3, p2_c3 = seen_case3[1], seen_case3[2]
    assert [(c.frame, c.variant) for c in p1_c3] == [
        (0, "wide"),
        (48, "tight"),
        (96, "tight"),
        (132, "tight"),
    ]
    # All 12 frames kept (no dropped frames), >= 2 wide views, shared Pass 1 variants reused,
    # and distinct PNG encodes strictly capped at 12 across both passes + ocr_crops output.
    assert [c.frame for c in p2_c3] == [k * 12 for k in range(12)]
    p2_var_by_frame = {c.frame: c.variant for c in p2_c3}
    assert p2_var_by_frame[0] == "wide"
    assert p2_var_by_frame[48] == "tight"
    assert p2_var_by_frame[96] == "tight"
    assert p2_var_by_frame[132] == "tight"
    assert sum(1 for c in p2_c3 if c.variant == "wide") >= 2
    assert prep_count["n"] == 12
    p1_bytes_c3 = {(c.frame, c.variant): c.png_bytes for c in p1_c3}
    for c in p2_c3:
        if (c.frame, c.variant) in p1_bytes_c3:
            assert c.png_bytes is p1_bytes_c3[(c.frame, c.variant)]

    # Final evidence matches actual Pass 2 images sent (indices, variants, and saved files).
    rec3 = ids3[1]
    assert rec3["pass_used"] == 2
    assert rec3["total_crops"] == 12
    assert len(rec3["per_image"]) == 12
    for entry, sent_crop in zip(rec3["per_image"], p2_c3):
        assert entry["idx"] == sent_crop.idx
        assert entry["frame"] == sent_crop.frame
        assert entry["variant"] == sent_crop.variant
        expected_rel = f"ocr_crops/track_1/img_{sent_crop.idx:02d}_f{sent_crop.frame}_{sent_crop.variant}.png"
        assert entry["crop_file"] == expected_rel
        saved_p = out3 / expected_rel
        assert saved_p.is_file()
        assert saved_p.read_bytes() == sent_crop.png_bytes

    # Case 4: Single-frame two-variant case preserved and Pass 1 wide PNG reused.
    prep_count["n"] = 0
    seen_case4: dict[int, list[ji.PreparedCrop]] = {}

    def _esc_call4(crops, pass_num, thinking_budget):
        seen_case4[pass_num] = list(crops)
        if pass_num == 1:
            return _make_helium_response(crops, number=None, confidence=0.1, per_readings=[None])
        return _make_helium_response(crops, number=44, confidence=0.92)

    ident4 = ji.JerseyIdentifier(
        call_fn=_esc_call4,
        fps=30.0,
        max_workers=1,
        spill_root=tmp_path / "case4_spill",
    )
    assert ident4.observe(1, frame, bbox, pose=pose, frame_idx=0) is True
    ids4, _ = ident4.resolve(
        tracks_meta={1: {"side": "A", "frames": {0}}},
        fps=30.0,
    )
    assert ids4[1]["pass_used"] == 2
    assert [(c.frame, c.variant) for c in seen_case4[1]] == [(0, "wide")]
    assert [(c.frame, c.variant) for c in seen_case4[2]] == [(0, "tight"), (0, "wide")]
    assert seen_case4[2][1].png_bytes is seen_case4[1][0].png_bytes
    assert prep_count["n"] == 2


def test_partial_write_cleanup_and_resolve_failure_idempotent_close(monkeypatch, tmp_path):
    """Partial native pair writes remove both partial files, preserve existing
    candidates, apply a bounded retry cooldown, count failures (including
    repeated failures with frame_idx=None), and recover cleanly; resolve()
    failures still run finally: self.close() idempotently."""
    bbox = (200, 60, 360, 420)
    pose = _coco_pose()
    frame = _sharp_player_frame("44", bbox=bbox)
    real_write = ji._write_native_crop

    # A. Existing candidate at f=0 preserved when second write (wide crop) fails at f=12;
    #    both partial f=12 files removed, cooldown enforced until f=15, then recovers at f=15.
    fail_state = {"fail_on_call": 4, "calls": 0}

    def _fail_on_wide_second_harvest(path: Path, bgr: np.ndarray) -> None:
        fail_state["calls"] += 1
        if fail_state["calls"] == fail_state["fail_on_call"]:
            path.write_bytes(b"partial")
            raise OSError("simulated ENOSPC on wide crop")
        real_write(path, bgr)

    monkeypatch.setattr(ji, "_write_native_crop", _fail_on_wide_second_harvest)
    ident_p = ji.JerseyIdentifier(fps=30.0, spill_root=tmp_path / "partial_2nd")
    try:
        # f=0 succeeds (writes 1 & 2 -> 2 .npy files on disk).
        assert ident_p.observe(1, frame, bbox, pose=pose, frame_idx=0) is True
        assert ident_p._harvest_dir is not None
        f0_files = {p.name for p in ident_p._harvest_dir.iterdir()}
        assert len(f0_files) == 2

        # f=12 fails on wide write (write 4): both f=12 files removed, f=0 intact, cooldown=12+3=15.
        assert ident_p.observe(1, frame, bbox, pose=pose, frame_idx=12) is False
        assert ident_p.spill_write_failures == 1
        assert {p.name for p in ident_p._harvest_dir.iterdir()} == f0_files
        assert [c.frame for c in ident_p._candidates[1]] == [0]
        assert ident_p._fragment_last_frame[1] == 0
        assert ident_p._next_eligible_frame[1] == 15

        # Frames 13..14 gated by cooldown (no write attempted, failure count unchanged).
        calls_before_skip = fail_state["calls"]
        assert ident_p.observe(1, frame, bbox, pose=pose, frame_idx=13) is False
        assert ident_p.observe(1, frame, bbox, pose=pose, frame_idx=14) is False
        assert fail_state["calls"] == calls_before_skip
        assert ident_p.spill_write_failures == 1

        # Frame 15 recovers cleanly alongside preserved f=0 candidate.
        assert ident_p.observe(1, frame, bbox, pose=pose, frame_idx=15) is True
        assert [c.frame for c in ident_p._candidates[1]] == [0, 15]
        assert len(list(ident_p._harvest_dir.glob("*.npy"))) == 4
        assert ident_p._next_eligible_frame[1] == 27
    finally:
        ident_p.close()

    # B. First write fails repeatedly (including frame_idx=None), removes truncated file,
    #    respects cooldown, bounds rejected-only state, and recovers once disk succeeds.
    flaky = {"fail_remaining": 2}

    def _fail_first_twice(path: Path, bgr: np.ndarray) -> None:
        if flaky["fail_remaining"] > 0:
            flaky["fail_remaining"] -= 1
            path.write_bytes(b"trunc")
            raise OSError("simulated ENOSPC on tight crop")
        real_write(path, bgr)

    monkeypatch.setattr(ji, "_write_native_crop", _fail_first_twice)
    ident_p1 = ji.JerseyIdentifier(fps=30.0, max_raw_fragments=16, spill_root=tmp_path / "partial_1st")
    try:
        # Call 0 (fidx=0) fails -> cooldown 0+3=3, zero files on disk.
        assert ident_p1.observe(1, frame, bbox, pose=pose, frame_idx=None) is False
        assert ident_p1.spill_write_failures == 1
        assert ident_p1._harvest_dir is not None
        assert list(ident_p1._harvest_dir.iterdir()) == []
        assert 1 not in ident_p1._candidates
        assert ident_p1._next_eligible_frame[1] == 3

        # Calls 1..2 (fidx=1, 2) gated by cooldown -> failure count stays 1.
        assert ident_p1.observe(1, frame, bbox, pose=pose, frame_idx=None) is False
        assert ident_p1.observe(1, frame, bbox, pose=pose, frame_idx=None) is False
        assert ident_p1.spill_write_failures == 1

        # Call 3 (fidx=3) retries and fails second time -> cooldown 3+3=6.
        assert ident_p1.observe(1, frame, bbox, pose=pose, frame_idx=None) is False
        assert ident_p1.spill_write_failures == 2
        assert list(ident_p1._harvest_dir.iterdir()) == []
        assert ident_p1._next_eligible_frame[1] == 6

        # Calls 4..5 gated; Call 6 (fidx=6) recovers!
        assert ident_p1.observe(1, frame, bbox, pose=pose, frame_idx=None) is False
        assert ident_p1.observe(1, frame, bbox, pose=pose, frame_idx=None) is False
        assert ident_p1.observe(1, frame, bbox, pose=pose, frame_idx=None) is True
        assert [c.frame for c in ident_p1._candidates[1]] == [6]
        assert 1 not in ident_p1._rejected_only_order
        assert len(list(ident_p1._harvest_dir.glob("*.npy"))) == 2

        # Repeated failures across 40 distinct new IDs with frame_idx=None stay bounded.
        flaky["fail_remaining"] = 100
        for extra_tid in range(100, 140):
            assert ident_p1.observe(extra_tid, frame, bbox, pose=pose, frame_idx=None) is False
        assert len(ident_p1._rejected_only_order) == 16
        assert len(ident_p1._next_eligible_frame) <= 17  # 1 harvested + 16 rejected-only
        assert len(ident_p1._fallback_frame_counter) <= 17
    finally:
        ident_p1.close()

    # C. Cleanup on resolve() failure + idempotent close().
    monkeypatch.setattr(ji, "_write_native_crop", real_write)
    ident_err = ji.JerseyIdentifier(
        call_fn=lambda crops, p, b: _make_helium_response(crops, number=44, confidence=0.95),
        fps=30.0,
        max_workers=1,
        spill_root=tmp_path / "resolve_err",
    )
    assert ident_err.observe(1, frame, bbox, pose=pose, frame_idx=0) is True
    hdir = ident_err._harvest_dir
    assert hdir is not None and hdir.is_dir()

    def _boom(*args, **kwargs):
        raise RuntimeError("forced resolve error")

    monkeypatch.setattr(ident_err, "_resolve_single_track", _boom)
    with pytest.raises(RuntimeError, match="forced resolve error"):
        ident_err.resolve(tracks_meta={1: {"side": "A", "frames": {0}}}, fps=30.0)
    assert not hdir.exists()
    assert ident_err._harvest_dir is None
    assert ident_err._candidates == {}
    assert ident_err._next_eligible_frame == {}
    # Calling close() again is idempotent.
    ident_err.close()
    assert ident_err._harvest_dir is None


def test_clara_short_track_and_id_harvest_timing_enabled_and_disabled(tmp_path, monkeypatch):
    """Short 15-frame 30 fps clip resolves cleanly with fewer than 4 crops and
    emits id_harvest timing in _format_timing_summary(), live progress, metrics
    snapshots, and console summary (reporting zero when disabled)."""
    existing = sys.modules.get("clara")
    if existing is None:
        import clara
    else:
        clara = existing

    # Direct unit test of _format_timing_summary() schema & denominator.
    t_enabled = clara._format_timing_summary(
        30, 0.03, 0.30, 0.15, 0.60,
        yolo_calls=30, vball_calls=30,
        t_pose_cpu_s=0.06,
        t_id_harvest_s=0.15,
    )
    assert t_enabled["frames"] == 30
    assert t_enabled["ms_per_frame"]["id_harvest"] == 5.0
    assert t_enabled["total_ms"]["id_harvest"] == 150.0
    assert t_enabled["ms_per_frame"]["pose_cpu"] == 2.0
    assert t_enabled["total_ms"]["pose_cpu"] == 60.0
    assert t_enabled["calls"] == {"yolo_track": 30, "vballnet": 30}
    assert "rtmpose" not in t_enabled["calls"]
    assert "rtmpose" not in t_enabled["ms_per_frame"]
    assert "rtmpose" not in t_enabled["total_ms"]

    t_default = clara._format_timing_summary(
        10, 0.01, 0.10, 0.05, 0.20,
        yolo_calls=10, vball_calls=10,
    )
    assert t_default["ms_per_frame"]["id_harvest"] == 0.0
    assert t_default["total_ms"]["id_harvest"] == 0.0
    assert t_default["ms_per_frame"]["pose_cpu"] == 0.0

    # Short 15-frame 30 fps video (gap=12 -> harvests frames 0 and 12 = 2 crops).
    n_frames = 15
    video_p = tmp_path / "short_track.mp4"
    bbox = (200, 60, 360, 420)
    frame_img = _sharp_player_frame("44", w=960, h=720, bbox=bbox)
    vw = cv2.VideoWriter(str(video_p), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (960, 720))
    assert vw.isOpened()
    for _ in range(n_frames):
        vw.write(frame_img)
    vw.release()

    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"fake-pose-pt")
    vball_onnx = tmp_path / "VballNet.onnx"
    vball_onnx.write_bytes(b"fake-vball-onnx")

    pose = _coco_pose()
    kp_arr = np.array([pose["kp"]], dtype=np.float32)
    sc_arr = np.array([pose["sc"]], dtype=np.float32)

    class _TStub:
        def __init__(self, a):
            self._a = np.asarray(a)
        def int(self):
            return _TStub(self._a.astype(np.int64))
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self._a
        def tolist(self):
            return self._a.tolist()
        def __len__(self):
            return len(self._a)

    class _FakeYOLO:
        task = "pose"
        def __init__(self, path, task=None):
            self.ckpt_path = str(path)
        def to(self, _):
            return self
        def predict(self, *a, **kw):
            return []
        def track(self, frame, **kw):
            boxes = types.SimpleNamespace(
                cls=_TStub([0]),
                xyxy=_TStub([[float(v) for v in bbox]]),
                conf=_TStub([0.95]),
                id=_TStub([7]),
            )
            kp = types.SimpleNamespace(xy=_TStub(kp_arr), conf=_TStub(sc_arr))
            return [types.SimpleNamespace(boxes=boxes, keypoints=kp)]

    class _FakeVball:
        session = types.SimpleNamespace(
            get_providers=lambda: ["CPUExecutionProvider"],
            get_inputs=lambda: [types.SimpleNamespace(type="tensor(float)")],
        )
        def __init__(self, *a, **kw):
            pass
        def update(self, frame, idx):
            return {"frame": idx, "x": 320.0, "y": 150.0, "confidence": 0.9}

    class _FakeClient:
        def __init__(self, **kw):
            self.models = types.SimpleNamespace(generate_content=self._gen)
        def _gen(self, *, model, contents, config):
            lines = [ln for ln in contents[0].splitlines() if "Image idx=" in ln]
            per = []
            for ln in lines:
                idx = int(ln.split("idx=")[1].split(":")[0])
                fr = int(ln.split("frame=")[1].split(",")[0])
                per.append({"idx": idx, "frame": fr, "reading": 44, "legible": True, "view": "back"})
            return types.SimpleNamespace(text=json.dumps({
                "per_image": per,
                "number": 44,
                "second_choice": None,
                "confidence": 0.94,
                "mixed_identities": False,
                "distinct_numbers": [44],
                "reason": "Short track resolved from 2 harvested crops.",
            }))

    import google.genai as real_genai
    monkeypatch.setattr(real_genai, "Client", _FakeClient)
    fake_vb_mod = types.ModuleType("ball_vballnet")
    fake_vb_mod.VballNetPredictor = _FakeVball
    monkeypatch.setitem(sys.modules, "ball_vballnet", fake_vb_mod)
    monkeypatch.setattr(clara, "YOLO", _FakeYOLO)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CPU test")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cpu")
    monkeypatch.setenv("CLARA_GIT_SHA", "cafebabe")

    timing_snapshots: list[dict] = []
    orig_fmt = clara._format_timing_summary

    def _spy_fmt(*args, **kwargs):
        res = orig_fmt(*args, **kwargs)
        timing_snapshots.append(res)
        return res

    monkeypatch.setattr(clara, "_format_timing_summary", _spy_fmt)

    # 1. Enabled short-track run (15 frames @ 30 fps -> 2 crops harvested at f=0, f=12).
    out_on = tmp_path / "short_on"
    buf_on = io.StringIO()
    with redirect_stdout(buf_on):
        metrics_on = clara.run(
            str(video_p), None, output_dir=str(out_on),
            stride=1, min_track_samples=4,
            person_model_path=str(pose_pt), person_imgsz=640,
            pose_mode="yolo",
            ball_detector="vballnet", vballnet_model=str(vball_onnx), vballnet_cache=False,
            identify=True, id_model="gemini-helium",
            gcp_project="test-proj", gcp_location="global",
            save_ocr_crops=True, id_max_workers=1,
            allow_uncalibrated=True, annotate=False, save_diagnostic=False,
        )

    ident_on = metrics_on["tracks"][0]["identity"]
    assert ident_on["number"] == 44
    assert ident_on["total_crops"] == 4
    assert ident_on["votes"] == 4
    assert [e["frame"] for e in ident_on["per_image"]] == [0, 3, 6, 9]
    assert "id_harvest=" in buf_on.getvalue()
    # Live progress + both metrics snapshots all carried id_harvest with preserved schema.
    assert len(timing_snapshots) >= 3
    for snap in timing_snapshots:
        assert "id_harvest" in snap["ms_per_frame"]
        assert "id_harvest" in snap["total_ms"]
        assert set(snap["calls"].keys()) == {"yolo_track", "vballnet"}
        assert "rtmpose" not in snap["ms_per_frame"]
    saved_on = json.loads((out_on / "scouting_data.json").read_text(encoding="utf-8"))
    prog_on = json.loads((out_on / "progress.json").read_text(encoding="utf-8"))
    assert saved_on["timing"]["frames"] == n_frames
    assert saved_on["timing"]["ms_per_frame"]["id_harvest"] >= 0.0
    assert saved_on["timing"]["total_ms"]["id_harvest"] >= 0.0
    assert prog_on["timing_ms_per_frame"]["id_harvest"] >= 0.0
    assert prog_on["timing"]["total_ms"]["id_harvest"] >= 0.0

    # 2. Disabled run (identify=False) -> reports zero for id_harvest everywhere.
    timing_snapshots.clear()
    out_off = tmp_path / "short_off"
    buf_off = io.StringIO()
    with redirect_stdout(buf_off):
        metrics_off = clara.run(
            str(video_p), None, output_dir=str(out_off),
            stride=1, min_track_samples=4,
            person_model_path=str(pose_pt), person_imgsz=640,
            pose_mode="yolo",
            ball_detector="vballnet", vballnet_model=str(vball_onnx), vballnet_cache=False,
            identify=False,
            allow_uncalibrated=True, annotate=False, save_diagnostic=False,
        )

    assert metrics_off["timing"]["ms_per_frame"]["id_harvest"] == 0.0
    assert metrics_off["timing"]["total_ms"]["id_harvest"] == 0.0
    assert "id_harvest=0.00" in buf_off.getvalue()
    prog_off = json.loads((out_off / "progress.json").read_text(encoding="utf-8"))
    assert prog_off["timing_ms_per_frame"]["id_harvest"] == 0.0
    assert prog_off["timing"]["total_ms"]["id_harvest"] == 0.0


# ────────────────────────────────────────────────────────────────────────────
# 10. OCR V8: Per-Track Prep Isolation, Runtime Tracking/Color Stitch,
#     Retained Evidence, Partial-Digit Normalization & Post-OCR Identity Merge
# ────────────────────────────────────────────────────────────────────────────

def _solid_jersey_frame(
    bgr_color: tuple[int, int, int],
    jersey_text: str = "16",
    *,
    w: int = 640,
    h: int = 480,
    bbox: tuple[int, int, int, int] = (200, 60, 360, 420),
) -> np.ndarray:
    """Create a crisp synthetic player frame with a controllable torso BGR color."""
    frame = np.full((h, w, 3), 40, dtype=np.uint8)
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1 + 15, y1 + 70), (x2 - 15, y1 + 240), bgr_color, -1)
    luma = 0.114 * bgr_color[0] + 0.587 * bgr_color[1] + 0.299 * bgr_color[2]
    fg = (15, 15, 15) if luma > 110 else (235, 235, 235)
    cv2.putText(
        frame,
        jersey_text,
        (x1 + 32, y1 + 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.2,
        fg,
        5,
        cv2.LINE_AA,
    )
    return frame


def test_resolve_isolates_corrupt_crops_per_track_preserves_pass1_and_cleans_up(tmp_path):
    """Missing/corrupt native crops on one concurrent track never discard other
    tracks' OCR; usable crops on a partially corrupt track survive; valid Pass 1
    is preserved if Pass 2 escalation prep fails; temp harvest dir is cleaned up."""
    bbox = (200, 60, 360, 420)
    pose = _coco_pose()
    frame = _sharp_player_frame("44", bbox=bbox)

    # A. Two concurrent tracks (max_workers=2): track 1 all corrupt, track 2 valid.
    seen_tids: list[int] = []

    def _call_concurrent(crops, pass_num, thinking_budget):
        seen_tids.append(crops[0].frame)
        return _make_helium_response(crops, number=44, confidence=0.95)

    ident = ji.JerseyIdentifier(
        call_fn=_call_concurrent,
        fps=30.0,
        max_workers=2,
        spill_root=tmp_path / "conc_spill",
    )
    for k in range(4):
        assert ident.observe(1, frame, bbox, pose=pose, frame_idx=100 + k * 12) is True
        assert ident.observe(2, frame, bbox, pose=pose, frame_idx=500 + k * 12) is True

    hdir = ident._harvest_dir
    assert hdir is not None
    # Corrupt every spilled crop belonging to track 1.
    for cand in ident._candidates[1]:
        (hdir / cand.tight_file).write_bytes(b"corrupt-npy")
        (hdir / cand.wide_file).unlink()

    ids, _ = ident.resolve(
        tracks_meta={
            1: {"side": "A", "frames": set(range(100, 160))},
            2: {"side": "A", "frames": set(range(500, 560))},
        },
        fps=30.0,
    )
    assert not hdir.exists()
    assert ids[2]["number"] == 44
    assert ids[2]["confidence"] == 0.95
    assert ids[2]["pass_used"] == 1
    assert ids[1]["number"] is None
    assert ids[1]["pass_used"] == 0
    assert ids[1]["total_crops"] == 0
    assert "Sin evidencia utilizable" in ids[1]["reason"]
    assert seen_tids == [500]  # Track 1 never called OCR with 0 usable images.

    # B. Preserve valid Pass 1 if Pass 2 escalation preparation fails.
    p2_calls = {"n": 0}
    ident_p1 = ji.JerseyIdentifier(
        fps=30.0,
        max_workers=1,
        spill_root=tmp_path / "p1_preserve_spill",
    )
    for k in range(6):
        assert ident_p1.observe(1, frame, bbox, pose=pose, frame_idx=k * 12) is True
    hdir2 = ident_p1._harvest_dir
    assert hdir2 is not None

    def _call_corrupt_before_pass2(crops, pass_num, thinking_budget):
        if pass_num == 1:
            # Wipe all native .npy files on disk after Pass 1 succeeded (cached bytes remain).
            for p in hdir2.glob("*.npy"):
                p.write_bytes(b"corrupted-before-pass2")
            return _make_helium_response(
                crops, number=14, confidence=0.72,
                per_readings=[14, None, 14, None],
                reason="Pass 1 tentative #14.",
            )
        p2_calls["n"] += 1
        return _make_helium_response(crops, number=99, confidence=0.95)

    ident_p1._call_fn = _call_corrupt_before_pass2
    ids_p1, _ = ident_p1.resolve(
        tracks_meta={1: {"side": "A", "frames": set(range(0, 80))}},
        fps=30.0,
    )
    assert not hdir2.exists()
    assert p2_calls["n"] == 0
    assert ids_p1[1]["pass_used"] == 1
    assert ids_p1[1]["number"] == 14
    assert ids_p1[1]["confidence"] == 0.72
    assert "Pass 1 conservado" in ids_p1[1]["reason"]


def test_ocr_runtime_tracker_cfg_conservative_pre_ocr_stitch_and_lab_color_gate(
    tmp_path, monkeypatch
):
    """Verifies OCR-only ByteTrack overrides at 30/60 fps, OCR-off & init-failure
    fallback, 48 vs 49 frame stitch boundary at 60 fps, Lab torso color gate
    (white vs black, changing lighting, missing color, chained tail updates,
    descriptor caching, and identical-uniform teammates)."""
    import yaml

    existing = sys.modules.get("clara")
    clara = existing if existing is not None else __import__("clara")
    base_yaml = SRC / "bytetrack_clara.yaml"

    # A. Runtime tracker config overrides at 30 & 60 fps (OCR on vs off, custom keys intact).
    for fps_val, exp_off, exp_on in ((30.0, 45, 22), (60.0, 90, 45)):
        p_off = Path(clara.build_runtime_tracker_cfg(base_yaml, tmp_path / f"off_{int(fps_val)}", fps_val))
        cfg_off = yaml.safe_load(p_off.read_text(encoding="utf-8"))
        assert cfg_off["track_buffer"] == exp_off
        assert cfg_off["match_thresh"] == pytest.approx(0.80)

        p_on = Path(clara.build_runtime_tracker_cfg(
            base_yaml, tmp_path / f"on_{int(fps_val)}", fps_val,
            buffer_s=0.75, match_thresh=0.75,
        ))
        cfg_on = yaml.safe_load(p_on.read_text(encoding="utf-8"))
        assert cfg_on["track_buffer"] == exp_on
        assert cfg_on["match_thresh"] == pytest.approx(0.75)

    # B. Pre-OCR stitch_tracks() 48 vs 49 frame boundary at 60 fps (max_gap_s=0.8).
    def _seg(start_f, end_f, x, y):
        return [{"frame": f, "court_x": float(x), "court_y": float(y)} for f in range(start_f, end_f + 1)]

    raw_48 = {1: _seg(0, 10, 4.0, 4.0), 2: _seg(58, 70, 4.5, 4.0)}  # gap = 48 frames (0.80 s)
    out_48 = clara.stitch_tracks(raw_48, 60.0, max_gap_s=0.8, max_jump_m=6.0, base_jump_m=0.6, max_speed_mps=4.0)
    assert len(out_48) == 1

    raw_49 = {1: _seg(0, 10, 4.0, 4.0), 2: _seg(59, 70, 4.5, 4.0)}  # gap = 49 frames (0.8167 s)
    out_49 = clara.stitch_tracks(raw_49, 60.0, max_gap_s=0.8, max_jump_m=6.0, base_jump_m=0.6, max_speed_mps=4.0)
    assert len(out_49) == 2

    # C. Lab torso color gate: white vs black, changing lighting, missing color,
    #    identical uniforms, cheap-gate ordering, caching & chained tail updates.
    bbox = (200, 60, 360, 420)
    pose = _coco_pose()
    f_white = _solid_jersey_frame((235, 235, 235), "12", bbox=bbox)
    f_black = _solid_jersey_frame((22, 22, 22), "12", bbox=bbox)
    f_blue_bright = _solid_jersey_frame((220, 90, 45), "14", bbox=bbox)
    f_blue_shaded = _solid_jersey_frame((155, 62, 30), "14", bbox=bbox)

    ident = ji.JerseyIdentifier(fps=60.0, spill_root=tmp_path / "color_spill")
    try:
        assert ident.observe(1, f_white, bbox, pose=pose, frame_idx=0) is True
        assert ident.observe(2, f_black, bbox, pose=pose, frame_idx=30) is True
        assert ident.observe(3, f_blue_bright, bbox, pose=pose, frame_idx=0) is True
        assert ident.observe(4, f_blue_shaded, bbox, pose=pose, frame_idx=30) is True
        # Chained fragments: 10 (white) -> 11 (head white at f=30, tail black at f=80) -> 12 (white at f=110)
        assert ident.observe(10, f_white, bbox, pose=pose, frame_idx=0) is True
        assert ident.observe(11, f_white, bbox, pose=pose, frame_idx=30) is True
        assert ident.observe(11, f_black, bbox, pose=pose, frame_idx=80) is True
        assert ident.observe(12, f_white, bbox, pose=pose, frame_idx=110) is True
        # Two different players in visually identical blue uniforms (tids 20 & 21)
        assert ident.observe(20, f_blue_bright, bbox, pose=pose, frame_idx=0) is True
        assert ident.observe(21, f_blue_bright, bbox, pose=pose, frame_idx=30) is True

        # 1. White vs black rejected by Lab luminance L*.
        st_wb = {}
        out_wb = clara.stitch_tracks(
            {1: _seg(0, 10, 4.0, 4.0), 2: _seg(30, 40, 4.4, 4.0)},
            60.0, max_gap_s=0.8, max_jump_m=6.0, base_jump_m=0.6, max_speed_mps=4.0,
            color_descriptor_fn=ident.compute_fragment_endpoint_color,
            stitch_stats=st_wb,
        )
        assert len(out_wb) == 2
        assert st_wb["color_rejected"] == 1

        # 2. Same blue jersey under changing lighting accepted.
        st_lit = {}
        out_lit = clara.stitch_tracks(
            {3: _seg(0, 10, 4.0, 4.0), 4: _seg(30, 40, 4.4, 4.0)},
            60.0, max_gap_s=0.8, max_jump_m=6.0, base_jump_m=0.6, max_speed_mps=4.0,
            color_descriptor_fn=ident.compute_fragment_endpoint_color,
            stitch_stats=st_lit,
        )
        assert len(out_lit) == 1
        assert st_lit["color_accepted"] == 1

        # 3. Missing color (tid 99 has no crops) is counted as unknown; other gates still govern.
        st_unk = {}
        out_unk = clara.stitch_tracks(
            {3: _seg(0, 10, 4.0, 4.0), 99: _seg(30, 40, 4.4, 4.0)},
            60.0, max_gap_s=0.8, max_jump_m=6.0, base_jump_m=0.6, max_speed_mps=4.0,
            color_descriptor_fn=ident.compute_fragment_endpoint_color,
            stitch_stats=st_unk,
        )
        assert len(out_unk) == 1
        assert st_unk["color_unknown"] == 1

        # 4. Color agreement alone NEVER authorizes a merge across failed spatial/temporal gates,
        #    and color_descriptor_fn is not even called when cheap gates reject!
        color_reads: list[tuple[int, str]] = []

        def _spy_color(raw_tid, end):
            color_reads.append((int(raw_tid), end))
            return ident.compute_fragment_endpoint_color(raw_tid, end, max_samples=1)

        out_far = clara.stitch_tracks(
            {20: _seg(0, 10, 1.0, 2.0), 21: _seg(30, 40, 8.5, 2.0)},  # 7.5 m jump > cap
            60.0, max_gap_s=0.8, max_jump_m=6.0, base_jump_m=0.6, max_speed_mps=4.0,
            color_descriptor_fn=_spy_color,
        )
        assert len(out_far) == 2
        assert color_reads == []  # Zero disk reads when spatial gate already rejected!

        # Visually identical uniforms within spatial/temporal bounds can still merge (residual risk).
        out_same_uni = clara.stitch_tracks(
            {20: _seg(0, 10, 4.0, 4.0), 21: _seg(30, 40, 4.4, 4.0)},
            60.0, max_gap_s=0.8, max_jump_m=6.0, base_jump_m=0.6, max_speed_mps=4.0,
            color_descriptor_fn=_spy_color,
        )
        assert len(out_same_uni) == 1

        # 5. Chained merge updates outgoing tail to fragment 11's black tail (rejecting white 12),
        #    and caches each (raw_tid, end) without repeated disk reads.
        color_reads.clear()
        st_chain = {}
        out_chain = clara.stitch_tracks(
            {
                10: _seg(0, 10, 4.0, 4.0),
                11: _seg(30, 80, 4.3, 4.0),
                12: _seg(110, 130, 4.6, 4.0),
            },
            60.0, max_gap_s=0.8, max_jump_m=6.0, base_jump_m=0.6, max_speed_mps=4.0,
            color_descriptor_fn=_spy_color,
            stitch_stats=st_chain,
        )
        assert set(out_chain.keys()) == {10, 12}  # 10+11 merged; (10+11) tail=black rejected 12 head=white!
        assert st_chain["color_rejected"] >= 1
        # Every (raw_tid, end) descriptor was read at most once (cached across pair evaluations).
        assert len(color_reads) == len(set(color_reads))
    finally:
        ident.close()

    # D. OCR init failure falls back cleanly to non-OCR tracker & stitch defaults.
    video_p = tmp_path / "init_fail.mp4"
    vw = cv2.VideoWriter(str(video_p), cv2.VideoWriter_fourcc(*"mp4v"), 60.0, (640, 480))
    for _ in range(4):
        vw.write(f_white)
    vw.release()
    pt = tmp_path / "yolo26m.pt"
    pt.write_bytes(b"weights")

    seen_bt_kw = {}
    seen_st_kw = {}
    orig_bt = clara.build_runtime_tracker_cfg
    orig_st = clara.stitch_tracks

    def _spy_bt(*a, **kw):
        seen_bt_kw.update(kw)
        return orig_bt(*a, **kw)

    def _spy_st(*a, **kw):
        seen_st_kw.update(kw)
        return orig_st(*a, **kw)

    class _EmptyYOLO:
        def __init__(self, w):
            self.ckpt_path = str(w)
        def to(self, _):
            return self
        def track(self, frame, **kw):
            return [types.SimpleNamespace(boxes=None)]

    monkeypatch.setenv("CLARA_GIT_SHA", "abcdef012345")
    monkeypatch.setattr(clara, "YOLO", _EmptyYOLO)
    monkeypatch.setattr(clara, "build_runtime_tracker_cfg", _spy_bt)
    monkeypatch.setattr(clara, "stitch_tracks", _spy_st)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CPU")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cpu")

    # Missing roster_path causes JerseyIdentifier init to fail -> identifier is None -> non-OCR defaults!
    clara.run(
        str(video_p), None, output_dir=str(tmp_path / "out_init_fail"),
        stride=1, person_model_path=str(pt), pose_mode="none",
        identify=True, roster_path=str(tmp_path / "missing_roster.json"),
        allow_uncalibrated=True, annotate=False, save_diagnostic=False,
    )
    assert seen_bt_kw["buffer_s"] == pytest.approx(1.5)
    assert seen_bt_kw["match_thresh"] is None
    assert seen_st_kw["max_gap_s"] == pytest.approx(8.0)
    assert seen_st_kw["max_jump_m"] == pytest.approx(6.0)
    assert "color_descriptor_fn" not in seen_st_kw


def test_resolve_retained_evidence_empty_survivors_aliases_and_default_workers(
    tmp_path, monkeypatch
):
    """Distinguishes tracks_meta=None vs tracks_meta={}, filters candidates to
    retained frames through aliases, skips OCR when zero usable images remain,
    and defaults max_workers to 12 while honoring explicit overrides."""
    import inspect

    existing = sys.modules.get("clara")
    clara = existing if existing is not None else __import__("clara")

    # Default workers = 12 in identifier, clara.run, and clara CLI.
    assert ji.DEFAULT_MAX_WORKERS == 12
    assert ji.JerseyIdentifier().max_workers == 12
    assert ji.JerseyIdentifier(max_workers=4).max_workers == 4
    assert inspect.signature(clara.run).parameters["id_max_workers"].default == 12

    bbox = (200, 60, 360, 420)
    pose = _coco_pose()
    frame = _sharp_player_frame("44", bbox=bbox)

    # A. tracks_meta={} (zero survivors) -> returns empty immediately, no Vertex client, cleans temp dir.
    client_created = {"n": 0}
    ident_empty = ji.JerseyIdentifier(fps=30.0, spill_root=tmp_path / "empty_surv")
    monkeypatch.setattr(
        ident_empty,
        "_get_client",
        lambda: (_ for _ in ()).throw(AssertionError("_get_client must not be called for empty survivors")),
    )
    assert ident_empty.observe(1, frame, bbox, pose=pose, frame_idx=0) is True
    hdir_empty = ident_empty._harvest_dir
    assert hdir_empty is not None and hdir_empty.is_dir()
    ids_empty, sc_empty = ident_empty.resolve(tracks_meta={}, fps=30.0)
    assert ids_empty == {}
    assert sc_empty == []
    assert client_created["n"] == 0
    assert not hdir_empty.exists()

    # B. tracks_meta=None (legacy unrestricted call) still resolves all raw fragments.
    ident_legacy = ji.JerseyIdentifier(
        call_fn=lambda crops, p, b: _make_helium_response(crops, number=44, confidence=0.95),
        fps=30.0,
        max_workers=1,
        spill_root=tmp_path / "legacy_none",
    )
    assert ident_legacy.observe(1, frame, bbox, pose=pose, frame_idx=0) is True
    assert ident_legacy.observe(1, frame, bbox, pose=pose, frame_idx=12) is True
    ids_leg, _ = ident_legacy.resolve(tracks_meta=None, fps=30.0)
    assert 1 in ids_leg and ids_leg[1]["number"] == 44

    # C. Retained-frame intersection through aliases; rejected frames never sent;
    #    track with zero retained overlap never triggers OCR.
    sent_frames_by_call: list[list[int]] = []

    def _spy_call(crops, pass_num, thinking_budget):
        sent_frames_by_call.append([c.frame for c in crops])
        return _make_helium_response(crops, number=44, confidence=0.95)

    ident_ret = ji.JerseyIdentifier(
        call_fn=_spy_call,
        fps=30.0,
        max_workers=1,
        spill_root=tmp_path / "retained_alias",
    )
    # Fragment 10 has frames 0 (rejected), 12 (retained), 24 (retained).
    # Fragment 20 aliased -> 10 has frames 100 (rejected), 112 (retained), 124 (rejected).
    # Fragment 30 has frames 200, 212, neither retained in tracks_meta[30]["frames"].
    for f in (0, 12, 24):
        assert ident_ret.observe(10, frame, bbox, pose=pose, frame_idx=f) is True
    for f in (100, 112, 124):
        assert ident_ret.observe(20, frame, bbox, pose=pose, frame_idx=f) is True
    for f in (200, 212):
        assert ident_ret.observe(30, frame, bbox, pose=pose, frame_idx=f) is True

    ids_ret, _ = ident_ret.resolve(
        aliases={20: 10},
        tracks_meta={
            10: {"side": "A", "frames": {12, 24, 112}},
            30: {"side": "A", "frames": {999}},
        },
        fps=30.0,
    )
    assert sent_frames_by_call == [[12, 24, 112]]
    assert ids_ret[10]["number"] == 44
    assert ids_ret[30]["number"] is None
    assert ids_ret[30]["pass_used"] == 0
    assert ids_ret[30]["total_crops"] == 0


def test_normalize_helium_partial_digits_switches_conflicts_and_boundaries():
    """Covers T8 interleaved 16/6 & 16/1, sustained 6->16 switch, 3 vs 19,
    14 vs 19, 1 vs 23, distinct_numbers conflict, isolated second_choice,
    explicit MIXED, missing flag, duplicate/invalid indices, single-frame two
    variants, and confidence boundaries at 0.79, 0.80, 0.84, and 0.85."""
    def _crops(frames, variants=None):
        variants = variants or ["tight"] * len(frames)
        return [
            ji.PreparedCrop(i, f, variants[i], b"png", 0.9)
            for i, f in enumerate(frames)
        ]

    # 1. T8-like interleaved 16/6 and 16/1 -> retains #16, preserves original readings.
    c6 = _crops([0, 12, 24, 36, 48, 60])
    raw_t8 = _make_helium_response(
        c6, number=16, confidence=0.88, mixed_identities=False,
        distinct_numbers=[1, 6, 16],
        per_readings=[16, 6, 16, 1, 16, 6],
    )
    res_t8 = ji._normalize_helium_payload(raw_t8, c6)
    assert res_t8["mixed_identities"] is False
    assert res_t8["number"] == 16
    assert res_t8["agree_tiles"] == 3  # Partial digits 6 and 1 are NEVER converted into votes!
    assert [e["reading"] for e in res_t8["per_image"]] == [16, 6, 16, 1, 16, 6]
    assert res_t8["auto_merge_eligible"] is True

    # 2. Real sustained 6-to-16 switch (separate temporal block) -> fail-closed MIXED!
    raw_sw = _make_helium_response(
        c6, number=16, confidence=0.90, mixed_identities=False,
        distinct_numbers=[6, 16],
        per_readings=[6, 6, 6, 16, 16, 16],
    )
    res_sw = ji._normalize_helium_payload(raw_sw, c6)
    assert res_sw["mixed_identities"] is True
    assert res_sw["number"] is None
    assert res_sw["distinct_numbers"] == [6, 16]
    assert res_sw["auto_merge_eligible"] is False

    # Asymmetric sustained 6-to-16 switch (2 frames of 6 followed by 6 frames of 16) -> flagged for review/Pass 2.
    c8 = _crops([0, 12, 24, 36, 48, 60, 72, 84])
    raw_sw_asym = _make_helium_response(
        c8, number=16, confidence=0.91, mixed_identities=False,
        distinct_numbers=[6, 16],
        per_readings=[6, 6, 16, 16, 16, 16, 16, 16],
    )
    res_sw_asym = ji._normalize_helium_payload(raw_sw_asym, c8)
    assert res_sw_asym["needs_review"] is True
    assert res_sw_asym["auto_merge_eligible"] is False
    assert ji._needs_pass2(res_sw_asym) is True

    # 3. Non-substrings & conflicting two-digit identities fail closed (3 vs 19, 14 vs 19, 1 vs 23).
    c4 = _crops([0, 12, 24, 36])
    for main_n, conflict_n in ((19, 3), (19, 14), (23, 1)):
        raw_c = _make_helium_response(
            c4, number=main_n, confidence=0.92, mixed_identities=False,
            distinct_numbers=[conflict_n, main_n],
            per_readings=[main_n, conflict_n, main_n, conflict_n],
        )
        res_c = ji._normalize_helium_payload(raw_c, c4)
        assert res_c["mixed_identities"] is True
        assert res_c["number"] is None
        assert res_c["distinct_numbers"] == sorted([conflict_n, main_n])

    # Conflicting pair reported in distinct_numbers without second_choice -> fail closed.
    raw_dist_c = _make_helium_response(
        c4, number=19, confidence=0.92, mixed_identities=False,
        distinct_numbers=[14, 19],
        per_readings=[19, 19, 19, None],
    )
    res_dist_c = ji._normalize_helium_payload(raw_dist_c, c4)
    assert res_dist_c["mixed_identities"] is True
    assert res_dist_c["number"] is None

    # Isolated dissent explicitly marked as second_choice ([19, 19, 18, None]) stays valid.
    raw_sec = _make_helium_response(
        c4, number=19, second_choice=18, confidence=0.78, mixed_identities=False,
        distinct_numbers=[19],
        per_readings=[19, 19, 18, None],
    )
    res_sec = ji._normalize_helium_payload(raw_sec, c4)
    assert res_sec["mixed_identities"] is False
    assert res_sec["number"] == 19
    assert res_sec["second_choice"] == 18
    assert res_sec["agree_tiles"] == 2

    # 4. Explicit mixed_identities=True is NEVER overridden.
    raw_exp_mix = _make_helium_response(
        c4, number=16, confidence=0.92, mixed_identities=True,
        distinct_numbers=[6, 16],
        per_readings=[16, 6, 16, 6],
    )
    res_exp_mix = ji._normalize_helium_payload(raw_exp_mix, c4)
    assert res_exp_mix["mixed_identities"] is True
    assert res_exp_mix["number"] is None

    # 5. Missing mixed_identities key does NOT activate partial-digit exception.
    raw_missing_flag = _make_helium_response(
        c4, number=16, confidence=0.92, mixed_identities=False,
        distinct_numbers=[6, 16],
        per_readings=[16, 6, 16, 6],
    )
    raw_missing_flag.pop("mixed_identities")
    res_missing = ji._normalize_helium_payload(raw_missing_flag, c4)
    assert res_missing["mixed_identities"] is True
    assert res_missing["number"] is None

    # 6. Duplicate & out-of-range indices rejected; two variants of 1 frame count as 1 support.
    c_two_var = _crops([10, 10], variants=["tight", "wide"])
    raw_dup = {
        "per_image": [
            {"idx": 0, "frame": 10, "reading": 16, "legible": True, "view": "back"},
            {"idx": 0, "frame": 10, "reading": 16, "legible": True, "view": "back"},
            {"idx": 1, "frame": 10, "reading": 16, "legible": True, "view": "back"},
            {"idx": 99, "frame": 999, "reading": 16, "legible": True, "view": "back"},
        ],
        "number": 16,
        "second_choice": None,
        "confidence": 0.92,
        "mixed_identities": False,
        "distinct_numbers": [16],
        "reason": "Single frame two variants + duplicate idx.",
    }
    res_dup = ji._normalize_helium_payload(raw_dup, c_two_var)
    assert len(res_dup["per_image"]) == 2
    assert res_dup["agree_tiles"] == 1  # Distinct source frames only!
    assert res_dup["auto_merge_eligible"] is False

    # Partial-digit with only 1 full-number source frame retained for review, NOT auto-merged.
    raw_1full = _make_helium_response(
        c4, number=16, confidence=0.88, mixed_identities=False,
        distinct_numbers=[6, 16],
        per_readings=[16, 6, None, None],
    )
    res_1full = ji._normalize_helium_payload(raw_1full, c4)
    assert res_1full["mixed_identities"] is False
    assert res_1full["number"] == 16
    assert res_1full["agree_tiles"] == 1
    assert res_1full["needs_review"] is True
    assert res_1full["auto_merge_eligible"] is False

    # 7. Confidence boundaries just below and at 0.80 and 0.85 on interleaved 16/6.
    for conf_val, exp_mixed, exp_num, exp_p2, exp_merge in (
        (0.79, True, None, True, False),
        (0.80, False, 16, True, False),
        (0.84, False, 16, True, False),
        (0.85, False, 16, False, True),
    ):
        raw_b = _make_helium_response(
            c4, number=16, confidence=conf_val, mixed_identities=False,
            distinct_numbers=[6, 16],
            per_readings=[16, 6, 16, 6],
        )
        res_b = ji._normalize_helium_payload(raw_b, c4)
        assert res_b["mixed_identities"] is exp_mixed
        assert res_b["number"] == exp_num
        assert ji._needs_pass2(res_b) is exp_p2
        assert res_b["auto_merge_eligible"] is exp_merge


def test_stitch_tracks_by_identity_scopes_overlaps_90s_gap_provenance_and_review_roundtrip(
    tmp_path
):
    """Verifies deterministic post-OCR identity merging, 10/37/90 s gaps without
    artificial motion, overlap/interleaved/transitive rejection, two teams sharing
    a number, uncalibrated unknowns vs separated teams, conflict fallback rejection,
    crop provenance, roster scoping, and ocr_review_ui.py round-trip compatibility."""
    def _mk_samples(frames, x, y):
        return [{"frame": f, "court_x": float(x), "court_y": float(y)} for f in frames]

    def _mk_ident(tid, num, conf, frames, *, scope="side:A", scope_stable=True,
                  conflict_fallback=False, needs_review=False, mixed=False):
        per_img = [
            {
                "idx": i,
                "frame": f,
                "reading": num,
                "legible": True,
                "view": "back",
                "variant": "wide" if i == 0 else "tight",
                "crop_file": f"ocr_crops/track_{tid}/img_{i:02d}_f{f}_{'wide' if i == 0 else 'tight'}.png",
            }
            for i, f in enumerate(frames)
        ]
        return {
            "number": num,
            "name": f"#{num}" if num else "desconocida",
            "confidence": conf,
            "votes": len(set(frames)),
            "confirmed_frames": len(set(frames)),
            "weight": round(conf * len(set(frames)), 3),
            "total_crops": len(per_img),
            "second_choice": None,
            "mixed_identities": mixed,
            "needs_review": needs_review,
            "ambiguity_note": None,
            "conflict_note": ("fallback" if conflict_fallback else None),
            "conflict_fallback": conflict_fallback,
            "auto_merge_eligible": (not conflict_fallback and not needs_review and not mixed and conf >= 0.85 and len(set(frames)) >= 2),
            "identity_scope": scope,
            "scope_stable": scope_stable,
            "distinct_numbers": [num] if num else [],
            "per_image": per_img,
            "reason": f"Track {tid} confirmed #{num}",
            "pass_used": 1,
            "engine": "gemini-helium",
            "source": "auto_ocr",
        }

    # A. 10 s, 37 s, and 90 s gaps at 60 fps within stable calibrated side A -> merges cleanly!
    #    Zero artificial motion across breaks: each segment is stationary at a different court spot.
    fps = 60.0
    tracks = {
        1: _mk_samples(range(0, 61), 2.0, 3.0),           # 1.0 s, 0.0 m
        2: _mk_samples(range(660, 721), 4.0, 4.0),        # +10 s gap (600f), 1.0 s, 0.0 m
        3: _mk_samples(range(2940, 3001), 6.0, 5.0),      # +37 s gap (2220f), 1.0 s, 0.0 m
        4: _mk_samples(range(8400, 8461), 8.0, 6.0),      # +90 s gap (5400f), 1.0 s, 0.0 m
        # Rival team on Side B wearing the SAME jersey #19 -> MUST NOT merge with Side A!
        5: _mk_samples(range(9000, 9061), 4.0, 14.0),
        # Weak fragment (conf=0.80) on Side A #19 -> MUST NOT merge (max conf never upgrades it)!
        6: _mk_samples(range(9500, 9561), 3.0, 4.0),
        # Conflict fallback with high inherited confidence (0.95) on Side A #19 -> MUST NOT merge!
        7: _mk_samples(range(10000, 10061), 3.0, 4.0),
        # Unstable court orientation (e.g. set boundary / camera cut) -> MUST NOT merge!
        8: _mk_samples(range(10500, 10561), 3.0, 4.0),
    }
    identities = {
        1: _mk_ident(1, 19, 0.90, [0, 24], scope="side:A"),
        2: _mk_ident(2, 19, 0.95, [660, 684], scope="side:A"),
        3: _mk_ident(3, 19, 0.88, [2940, 2964], scope="side:A"),
        4: _mk_ident(4, 19, 0.92, [8400, 8424], scope="side:A"),
        5: _mk_ident(5, 19, 0.94, [9000, 9024], scope="side:B"),
        6: _mk_ident(6, 19, 0.80, [9500, 9524], scope="side:A"),
        7: _mk_ident(7, 19, 0.95, [10000, 10024], scope="side:A", conflict_fallback=True),
        8: _mk_ident(8, 19, 0.95, [10500, 10524], scope=None, scope_stable=False),
    }
    tracks_meta = {
        tid: {
            "side": ("B" if tid == 5 else "A"),
            "identity_scope": identities[tid]["identity_scope"],
            "scope_stable": identities[tid]["scope_stable"],
            "frames": {s["frame"] for s in ss},
        }
        for tid, ss in tracks.items()
    }

    merged = ji.stitch_tracks_by_identity(tracks, identities, tracks_meta=tracks_meta)
    assert set(merged["tracks"].keys()) == {1, 5, 6, 7, 8}
    assert merged["aliases"] == {2: 1, 3: 1, 4: 1}
    assert merged["source_tids"][1] == [1, 2, 3, 4]
    assert merged["segment_ranges"][1] == [[0, 60], [660, 720], [2940, 3000], [8400, 8460]]
    # Observed duration = 4.0 s (NOT 141.0 s overall span); within-segment distance = 0.0 m (NO jump!).
    segs_1 = merged["segments"][1]
    assert len(segs_1) == 4
    obs_dur_s = sum((seg[-1]["frame"] - seg[0]["frame"]) / fps for seg in segs_1)
    overall_span_s = (merged["tracks"][1][-1]["frame"] - merged["tracks"][1][0]["frame"]) / fps
    within_dist_m = sum(
        float(np.sum(np.hypot(
            np.diff([s["court_x"] for s in seg]),
            np.diff([s["court_y"] for s in seg]),
        )))
        for seg in segs_1
    )
    assert obs_dur_s == pytest.approx(4.0)
    assert overall_span_s == pytest.approx(141.0)
    assert within_dist_m == pytest.approx(0.0)
    # Zero interpolated samples: total samples == sum of original 4 * 61 = 244.
    assert len(merged["tracks"][1]) == 244

    # Evidence provenance preserved without duplication.
    id1 = merged["identities"][1]
    assert id1["confidence"] == 0.95
    assert id1["min_member_confidence"] == 0.88
    assert id1["votes"] == 8
    assert id1["total_crops"] == 8
    assert [e["idx"] for e in id1["per_image"]] == list(range(8))
    assert [e["source_track_id"] for e in id1["per_image"]] == [1, 1, 2, 2, 3, 3, 4, 4]
    assert [e["source_idx"] for e in id1["per_image"]] == [0, 1, 0, 1, 0, 1, 0, 1]
    assert id1["per_image"][2]["crop_file"] == "ocr_crops/track_2/img_00_f660_wide.png"

    # B. Overlapping, interleaved, and transitive-overlap intervals never merge into one group.
    ov_tracks = {
        10: _mk_samples([0, 20, 40], 3.0, 4.0),       # interleaved with 11 ([0, 40] vs [10, 50])
        11: _mk_samples([10, 30, 50], 3.0, 4.0),
        20: _mk_samples(range(0, 51), 3.0, 4.0),      # transitive test: 20=[0,50], 21=[100,200], 22=[150,250]
        21: _mk_samples(range(100, 201), 3.0, 4.0),
        22: _mk_samples(range(150, 251), 3.0, 4.0),
    }
    ov_ids = {
        10: _mk_ident(10, 7, 0.95, [0, 20], scope="side:A"),
        11: _mk_ident(11, 7, 0.95, [10, 30], scope="side:A"),
        20: _mk_ident(20, 8, 0.95, [0, 24], scope="side:A"),
        21: _mk_ident(21, 8, 0.95, [100, 124], scope="side:A"),
        22: _mk_ident(22, 8, 0.95, [150, 174], scope="side:A"),
    }
    ov_res = ji.stitch_tracks_by_identity(ov_tracks, ov_ids)
    # Interleaved 10 & 11 remain separate.
    assert 10 in ov_res["tracks"] and 11 in ov_res["tracks"]
    # Transitive overlap prevented: 21 and 22 NEVER end up in the same canonical track.
    assert 22 in ov_res["tracks"] and 22 not in ov_res["source_tids"].get(20, [])

    # C. Uncalibrated unknown scope vs separated team scope & roster scoping.
    unc_tracks = {
        30: _mk_samples(range(0, 40), 0.0, 0.0),
        31: _mk_samples(range(200, 240), 0.0, 0.0),
        40: _mk_samples(range(0, 40), 0.0, 0.0),
        41: _mk_samples(range(200, 240), 0.0, 0.0),
        42: _mk_samples(range(400, 440), 0.0, 0.0),
    }
    unc_ids = {
        30: _mk_ident(30, 5, 0.95, [0, 24], scope=None, scope_stable=False),
        31: _mk_ident(31, 5, 0.95, [200, 224], scope=None, scope_stable=False),
        40: _mk_ident(40, 11, 0.95, [0, 24], scope="team:0", scope_stable=True),
        41: _mk_ident(41, 11, 0.95, [200, 224], scope="team:0", scope_stable=True),
        42: _mk_ident(42, 11, 0.95, [400, 424], scope="team:1", scope_stable=True),
    }
    unc_res = ji.stitch_tracks_by_identity(unc_tracks, unc_ids)
    # Unknown scope tracks 30 & 31 never merge; team:0 (40+41) merges while team:1 (42) stays separate!
    assert 30 in unc_res["tracks"] and 31 in unc_res["tracks"]
    assert unc_res["aliases"] == {41: 40}
    assert 42 in unc_res["tracks"]

    # Roster never collapses rival teams (side:A vs side:B, team:0 vs team:1) or unknown scopes!
    roster_ab = ji.build_roster(
        {1: merged["identities"][1], 5: merged["identities"][5]},
        sides_by_tid={1: "A", 5: "B"},
    )
    assert len(roster_ab) == 2
    assert [(r["number"], r["sides"]) for r in roster_ab] == [(19, ["A"]), (19, ["B"])]

    roster_unc = ji.build_roster(unc_res["identities"])
    # Two unknown-scope #5 entries stay separate, plus team:0 #11 and team:1 #11 stay separate!
    assert [r["number"] for r in roster_unc] == [5, 5, 11, 11]

    # D. Human-review UI round trip (src/ocr_review_ui.py untouched):
    #    cross-track crop links resolve and scoped roster/suggestions stay intact after save!
    out_dir = tmp_path / "review_v8"
    png_stub = ji.prepare_crop_png(np.full((40, 40, 3), 200, dtype=np.uint8))
    for entry in id1["per_image"]:
        p = out_dir / entry["crop_file"]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(png_stub)
    for tid_k in (5, 6):
        for entry in merged["identities"][tid_k]["per_image"]:
            p = out_dir / entry["crop_file"]
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(png_stub)

    scouting_doc = {
        "video": "match_v8.mp4",
        "fps": 60.0,
        "id_model": "gemini-helium",
        "tracks": [
            {"id": 1, "side": "A", "samples": 244, "seconds_tracked": 4.0, "identity": id1},
            {"id": 5, "side": "B", "samples": 61, "seconds_tracked": 1.0, "identity": merged["identities"][5]},
            {"id": 6, "side": "A", "samples": 61, "seconds_tracked": 1.0, "identity": merged["identities"][6]},
            {"id": 30, "side": None, "samples": 40, "seconds_tracked": 0.7, "identity": unc_ids[30]},
            {"id": 31, "side": None, "samples": 40, "seconds_tracked": 0.7, "identity": unc_ids[31]},
        ],
        "track_samples": [
            {"id": 1, "samples": [{"frame": 0}, {"frame": 8460}]},
            {"id": 5, "samples": [{"frame": 9000}, {"frame": 9060}]},
            {"id": 6, "samples": [{"frame": 9500}, {"frame": 9560}]},
            {"id": 30, "samples": [{"frame": 0}, {"frame": 39}]},
            {"id": 31, "samples": [{"frame": 200}, {"frame": 239}]},
        ],
        "roster_detected": [],
        "ocr_stitch_candidates": [],
    }
    (out_dir / "scouting_data.json").write_text(json.dumps(scouting_doc), encoding="utf-8")

    ui_payload = review_ui.build_ui_payload(out_dir)
    t1_ui = next(t for t in ui_payload["tracks"] if t["id"] == 1)
    # Cross-track crop URLs from source tracks 1, 2, 3, 4 all resolve in review UI!
    assert len(t1_ui["crops"]) == 8
    assert all(c["url"] is not None for c in t1_ui["crops"])
    assert any("/crops/track_2/" in c["url"] for c in t1_ui["crops"])

    save_res = review_ui.save_reviewed_scouting(
        out_dir,
        {1: {"action": "confirm"}, 5: {"action": "confirm"}, 6: {"action": "confirm"}},
    )
    assert save_res["ok"] is True
    saved = json.loads((out_dir / "scouting_data.json").read_text(encoding="utf-8"))
    # Roster keeps Side A #19, Side B #19, and the two unknown-scope #5 tracks separate.
    roster_nums = [(r["number"], r.get("scope")) for r in saved["roster_detected"]]
    assert (19, "side:A") in roster_nums
    assert (19, "side:B") in roster_nums
    assert sum(1 for n, sc in roster_nums if n == 5 and sc is None) == 2
    # Stitch suggestions pair ONLY same-scope non-overlapping (1, 6) on Side A — never Side B #5 or unknown #30/#31!
    assert len(saved["ocr_stitch_candidates"]) == 1
    assert saved["ocr_stitch_candidates"][0]["track_ids"] == [1, 6]
    assert saved["ocr_stitch_candidates"][0]["side"] == "A"


@pytest.mark.parametrize("human_review", [False, True])
def test_clara_run_v8_end_to_end_conservative_stitch_and_post_ocr_merge_without_jump(
    tmp_path, monkeypatch, human_review
):
    """End-to-end calibrated clara.run() with --identify: pre-OCR conservative
    stitch keeps a 1.33 s gap separate, OCR resolves both fragments to #44 on
    Side A, post-OCR stitch_tracks_by_identity() merges them without adding a
    straight-line distance jump or counting the missing gap as tracked time, and
    reports physical vs final quality scores separately."""
    existing = sys.modules.get("clara")
    clara = existing if existing is not None else __import__("clara")

    W, H_img = 960, 720
    fps = 30.0
    n_frames = 90
    bbox1 = (200, 60, 360, 320)
    bbox2 = (500, 60, 660, 320)
    img1 = _sharp_player_frame("44", w=W, h=H_img, bbox=bbox1)
    img2 = _sharp_player_frame("44", w=W, h=H_img, bbox=bbox2)
    blank = np.full((H_img, W, 3), 30, dtype=np.uint8)

    video_p = tmp_path / "v8_merge.mp4"
    vw = cv2.VideoWriter(str(video_p), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H_img))
    assert vw.isOpened()
    for f in range(n_frames):
        if f <= 24:
            vw.write(img1)
        elif f >= 65:
            vw.write(img2)
        else:
            vw.write(blank)
    vw.release()

    ppm = 40.0
    src_pts = np.array([[100, 50], [860, 50], [860, 670], [100, 670]], dtype=np.float64)
    dst_pts = np.array([[0, 0], [9 * ppm, 0], [9 * ppm, 18 * ppm], [0, 18 * ppm]], dtype=np.float64)
    H_mat, _ = cv2.findHomography(src_pts, dst_pts, 0)
    cal_p = tmp_path / "cal_v8.json"
    cal_p.write_text(json.dumps({
        "homography_matrix": H_mat.tolist(),
        "court_size_m": [9.0, 18.0],
        "pixels_per_meter": ppm,
        "half_court": False,
        "net_y": 9.0,
        "pixel_corners": src_pts.tolist(),
    }), encoding="utf-8")

    pose_pt = tmp_path / "yolo26x-pose.pt"
    pose_pt.write_bytes(b"fake-pose-pt")
    vball_onnx = tmp_path / "VballNet.onnx"
    vball_onnx.write_bytes(b"fake-vball-onnx")

    def _pose_for_box(bb):
        x1, y1, x2, _y2 = bb
        cx = 0.5 * (x1 + x2)
        return _coco_pose(
            nose=(cx, y1 + 35.0, 0.95),
            l_shoulder=(x1 + 35.0, y1 + 85.0, 0.95),
            r_shoulder=(x2 - 35.0, y1 + 85.0, 0.95),
            l_elbow=(x1 + 8.0, y1 + 145.0, 0.90),
            r_elbow=(x2 - 8.0, y1 + 145.0, 0.90),
            l_wrist=(x1 + 4.0, y1 + 200.0, 0.90),
            r_wrist=(x2 - 4.0, y1 + 200.0, 0.90),
            l_hip=(x1 + 45.0, y1 + 205.0, 0.95),
            r_hip=(x2 - 45.0, y1 + 205.0, 0.95),
        )

    p1 = _pose_for_box(bbox1)
    p2 = _pose_for_box(bbox2)

    class _TStub:
        def __init__(self, a):
            self._a = np.asarray(a)
        def int(self):
            return _TStub(self._a.astype(np.int64))
        def detach(self):
            return self
        def cpu(self):
            return self
        def numpy(self):
            return self._a
        def tolist(self):
            return self._a.tolist()
        def __len__(self):
            return len(self._a)

    class _FakeYOLO:
        task = "pose"
        def __init__(self, path, task=None):
            self.ckpt_path = str(path)
            self.calls = 0
        def to(self, _):
            return self
        def predict(self, *a, **kw):
            return []
        def track(self, frame, **kw):
            fidx = self.calls
            self.calls += 1
            if fidx <= 24:
                bb, tid, po = bbox1, 1, p1
            elif fidx >= 65:
                bb, tid, po = bbox2, 2, p2
            else:
                return [types.SimpleNamespace(boxes=None, keypoints=None)]
            boxes = types.SimpleNamespace(
                cls=_TStub([0]),
                xyxy=_TStub([[float(v) for v in bb]]),
                conf=_TStub([0.95]),
                id=_TStub([tid]),
            )
            kp = types.SimpleNamespace(
                xy=_TStub(np.array([po["kp"]], dtype=np.float32)),
                conf=_TStub(np.array([po["sc"]], dtype=np.float32)),
            )
            return [types.SimpleNamespace(boxes=boxes, keypoints=kp)]

    class _FakeVball:
        session = types.SimpleNamespace(
            get_providers=lambda: ["CPUExecutionProvider"],
            get_inputs=lambda: [types.SimpleNamespace(type="tensor(float)")],
        )
        def __init__(self, *a, **kw):
            pass
        def update(self, frame, idx):
            return {"frame": idx, "x": 320.0, "y": 150.0, "confidence": 0.9}

    class _FakeClient:
        def __init__(self, **kw):
            self.models = types.SimpleNamespace(generate_content=self._gen)
        def _gen(self, *, model, contents, config):
            lines = [ln for ln in contents[0].splitlines() if "Image idx=" in ln]
            per = []
            for ln in lines:
                idx = int(ln.split("idx=")[1].split(":")[0])
                fr = int(ln.split("frame=")[1].split(",")[0])
                per.append({"idx": idx, "frame": fr, "reading": 44, "legible": True, "view": "back"})
            return types.SimpleNamespace(text=json.dumps({
                "per_image": per,
                "number": 44,
                "second_choice": None,
                "confidence": 0.95,
                "mixed_identities": False,
                "distinct_numbers": [44],
                "reason": "Confirmed #44.",
            }))

    import google.genai as real_genai
    monkeypatch.setattr(real_genai, "Client", _FakeClient)
    fake_vb_mod = types.ModuleType("ball_vballnet")
    fake_vb_mod.VballNetPredictor = _FakeVball
    monkeypatch.setitem(sys.modules, "ball_vballnet", fake_vb_mod)
    monkeypatch.setattr(clara, "YOLO", _FakeYOLO)
    monkeypatch.setattr(clara.device_utils, "require_acceleration", lambda: None)
    monkeypatch.setattr(clara.device_utils, "describe", lambda: "CPU test")
    monkeypatch.setattr(clara.device_utils, "pick_torch_device", lambda: "cpu")
    monkeypatch.setattr(clara.device_utils, "free_torch_memory", lambda: None)
    monkeypatch.setenv("CLARA_GIT_SHA", "cafebabe")

    out_dir = tmp_path / "clara_v8_out"
    metrics = clara.run(
        str(video_p), str(cal_p), output_dir=str(out_dir),
        stride=1, min_track_samples=4,
        person_model_path=str(pose_pt), person_imgsz=640,
        pose_mode="yolo",
        ball_detector="vballnet", vballnet_model=str(vball_onnx), vballnet_cache=False,
        identify=True, human_review=human_review, id_model="gemini-helium",
        gcp_project="test-proj", gcp_location="global",
        save_ocr_crops=True,
        annotate=False, save_diagnostic=False,
    )

    assert (out_dir / "revision.html").exists() == human_review
    if human_review:
        assert metrics["human_review"]["pending_ids"] == []
        assert metrics["roster_detected"][0]["number"] == 44

    # Pre-OCR conservative stitch kept the 1.33s gap separate (2 tracks -> 1 after identity merge).
    assert metrics["id_max_workers"] == 12
    assert metrics["tracks_after_stitch"] == 2
    assert metrics["tracks_before_identity_merge"] == 2
    assert metrics["filtered_tracks"] == 1
    assert metrics["identity_merges"] == 1
    assert metrics["identity_merge_aliases"] == {"2": 1}
    assert "physical_quality_score" in metrics
    assert "physical_quality_breakdown" in metrics
    assert metrics["ocr_stitch_candidates"] == []

    tr = metrics["tracks"][0]
    assert tr["id"] == 1
    assert tr["segments"] == [[0, 24], [65, 89]]
    assert tr["source_track_ids"] == [1, 2]
    assert tr["seconds_tracked"] == pytest.approx(1.6, abs=0.1)
    assert tr["overall_span_s"] == pytest.approx(3.0, abs=0.1)
    assert tr["distance_m"] == 0.0  # Stationary in each segment; zero cross-gap jump!
    assert tr["identity"]["number"] == 44
    assert tr["identity"]["votes"] == 8
    assert [e["source_track_id"] for e in tr["identity"]["per_image"]] == [1, 1, 1, 1, 2, 2, 2, 2]





