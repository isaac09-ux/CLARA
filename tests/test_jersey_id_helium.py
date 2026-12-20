"""Unit tests for CLARA's Vertex AI Gemini Helium jersey OCR & 30s human-review UI."""
from __future__ import annotations

from http.server import ThreadingHTTPServer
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
            ok = ident.observe(tid, frame, bbox, pose=pose, frame_idx=base_f + step * 10)
            assert ok is True
        tracks_meta[tid] = {"side": "A", "frames": set(range(base_f, base_f + 60))}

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
    for f in range(0, 60, 5):
        ident.observe(10, frame, bbox, pose=pose, frame_idx=f)
    for f in range(500, 560, 5):
        ident.observe(20, frame, bbox, pose=pose, frame_idx=f)
    for f in range(1100, 1160, 5):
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
    for f in range(0, 60, 10):
        ident.observe(7, f12, bbox, pose=pose, frame_idx=f)
    for f in range(100, 160, 10):
        ident.observe(7, f67, bbox, pose=pose, frame_idx=f)

    identities, stitch_cands = ident.resolve(
        tracks_meta={7: {"side": "B", "frames": set(range(0, 160))}}, fps=60.0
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
            ident.observe(tid, frame, bbox, pose=pose, frame_idx=start_f + k * 5)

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

    # Mini synthetic video (15 frames, 960x720 so bbox height 360/720=50% passes fg_occluder).
    video_p = tmp_path / "mini_id.mp4"
    bbox = (200, 60, 360, 420)
    frame_img = _sharp_player_frame("44", w=960, h=720, bbox=bbox)
    vw = cv2.VideoWriter(str(video_p), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (960, 720))
    assert vw.isOpened()
    for _ in range(15):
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
            if self.calls == 15:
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
    """Harvested PNGs spill to disk (never kept as bytes in RAM), respect
    max_candidates_per_fragment and max_raw_fragments with disk unlinking, and
    clean up the temp harvest directory automatically after resolve()."""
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

    # Push 12 frames into tid=1 -> thinned to 6, PNG bytes spilled to disk (None in RAM).
    for f in range(0, 120, 10):
        assert ident.observe(1, frame, bbox, pose=pose, frame_idx=f) is True

    hdir = ident._harvest_dir
    assert hdir is not None and hdir.is_dir() and hdir.parent == tmp_path
    assert len(ident._candidates[1]) == 6
    for cand in ident._candidates[1]:
        assert cand.tight_png is None and cand.wide_png is None
        assert cand.tight_file and (hdir / cand.tight_file).is_file()
        assert cand.wide_file and (hdir / cand.wide_file).is_file()
    # Evicted PNG pairs must have been unlinked (exactly 6 * 2 = 12 PNG files on disk).
    assert len(list(hdir.glob("*.png"))) == 12

    # Push 20 distinct raw fragments -> bounded strictly by max_raw_fragments=16.
    for extra_tid in range(2, 22):
        ident.observe(extra_tid, frame, bbox, pose=pose, frame_idx=extra_tid * 10)
    assert len(ident._candidates) == 16
    # Survivor tid=1 (6 candidates) was NOT evicted in favor of 1-candidate fragments!
    assert 1 in ident._candidates

    identities, _ = ident.resolve(
        tracks_meta={1: {"side": "A", "frames": set(range(0, 120))}},
        fps=60.0,
    )
    assert identities[1]["number"] == 60
    # Temp harvest directory cleaned up completely after resolve()!
    assert not hdir.exists()
    assert ident._harvest_dir is None


