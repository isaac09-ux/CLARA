"""Tests for clara_report.py (`src/clara_report.py`).

These tests verify the HTML report generation from scouting JSON data,
covering happy paths, edge cases, and failure modes.
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Add src to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import clara_report as rep  # noqa: E402


class TestClaraReport(unittest.TestCase):
    def setUp(self):
        # Create a temporary directory for test output files
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_dir_path = Path(self.tmp_dir.name)

        # Standard minimal scouting data
        self.base_scouting_data = {
            "clara_version": "0.8",
            "video": "test_match.mp4",
            "duration_min": 10.0,
            "stride": 2,
            "samples_processed": 500,
            "filtered_tracks": 8,
            "raw_tracks": 15,
            "ball_detections_oncourt": 100,
            "ball_detector": "vballnet",
            "court_size_m": [9.0, 18.0],
            "half_court": False,
            "quality_score": 85,
            "ball_detection_rate": 0.5,
            "zone_visits_total": {
                "A4": 20, "A3": 15, "A2": 10, "A5": 5, "A6": 8, "A1": 12,
                "B4": 18, "B3": 14, "B2": 9, "B5": 4, "B6": 7, "B1": 11
            },
            "zone_visits_first_half": {"A4": 10, "A3": 5, "B2": 4},
            "zone_visits_second_half": {"A4": 10, "A3": 10, "B2": 5},
            "play_summary": {
                "n_rallies": 5,
                "n_serves": 6,
                "avg_rally_s": 12.5,
                "longest_rally_s": 22.0,
                "total_play_s": 62.5,
                "serves_by_side": {"A": 3, "B": 3}
            },
            "tracks": [
                {
                    "id": 1,
                    "seconds_tracked": 120.0,
                    "reliability": "alta",
                    "dominant_zone": "A4",
                    "zone_profile_pct": {"A4": 70, "A3": 30},
                    "distance_m": 150.0,
                    "avg_speed_m_per_s": 1.25,
                    "identity": {"name": "Capitana"}
                },
                {
                    "id": 2,
                    "seconds_tracked": 95.0,
                    "reliability": "media",
                    "dominant_zone": "B2",
                    "zone_profile_pct": {"B2": 80, "B3": 20},
                    "distance_m": 110.0,
                    "avg_speed_m_per_s": 1.15,
                    "identity": None
                }
            ]
        }

    def tearDown(self):
        self.tmp_dir.cleanup()

    def _write_json(self, data):
        path = self.tmp_dir_path / "scouting_data.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_happy_path_generation(self):
        """Verify successful generation of HTML report with standard input."""
        json_path = self._write_json(self.base_scouting_data)
        out_path = self.tmp_dir_path / "custom_report.html"

        # Create dummy topdown image
        topdown_path = self.tmp_dir_path / "topdown.png"
        topdown_path.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15c4\x00\x00\x00\nIDATx\x9cc`\x00\x00\x00\x02\x00\x01H\xaf\xa4q\x00\x00\x00\x00IEND\xaeB`\x82")

        res_path = rep.generate_report(json_path, topdown_path=topdown_path, output_path=out_path)

        self.assertEqual(res_path, out_path)
        self.assertTrue(out_path.exists())

        # Inspect content
        html_content = out_path.read_text(encoding="utf-8")
        self.assertIn("CLARA · TENTACULO DE LUCIA", html_content)
        self.assertIn("test_match.mp4", html_content)
        self.assertIn("Capitana", html_content)
        self.assertIn("#2", html_content)
        self.assertIn("data:image/png;base64", html_content)  # Embedded topdown image
        self.assertIn("Excelente", html_content)  # Quality verdict label

    def test_default_output_path(self):
        """Verify report is generated at the default path if output_path is not specified."""
        json_path = self._write_json(self.base_scouting_data)
        expected_out_path = self.tmp_dir_path / "scouting_report.html"

        res_path = rep.generate_report(json_path)

        self.assertEqual(res_path, expected_out_path)
        self.assertTrue(expected_out_path.exists())

    def test_edge_case_empty_dict(self):
        """Test with an empty JSON object to see how it handles missing values."""
        json_path = self._write_json({})
        out_path = self.tmp_dir_path / "empty_report.html"

        res_path = rep.generate_report(json_path, output_path=out_path)
        self.assertTrue(out_path.exists())

        html_content = out_path.read_text(encoding="utf-8")
        self.assertIn("Sin rallies detectados", html_content)
        self.assertIn("0 × 0 m", html_content)  # court size default [0, 0]

    def test_edge_case_half_court(self):
        """Verify the report adapts when half_court is True."""
        data = dict(self.base_scouting_data)
        data["half_court"] = True
        json_path = self._write_json(data)
        out_path = self.tmp_dir_path / "half_court_report.html"

        rep.generate_report(json_path, output_path=out_path)
        html_content = out_path.read_text(encoding="utf-8")

        self.assertIn("Media cancha: solo se ve el lado A", html_content)
        self.assertIn("se esperan ~6", html_content)  # expected players caveat

    def test_quality_verdicts(self):
        """Test the quality score translation across tiers."""
        self.assertEqual(rep.quality_verdict(85)[0], "excelente")
        self.assertEqual(rep.quality_verdict(70)[0], "bueno")
        self.assertEqual(rep.quality_verdict(50)[0], "regular")
        self.assertEqual(rep.quality_verdict(20)[0], "bajo")

    def test_ball_warning_zero_detections(self):
        """Test warning banner output when ball detections are zero."""
        data = dict(self.base_scouting_data)
        data["ball_detections_oncourt"] = 0
        json_path = self._write_json(data)
        out_path = self.tmp_dir_path / "no_ball_report.html"

        rep.generate_report(json_path, output_path=out_path)
        html_content = out_path.read_text(encoding="utf-8")

        self.assertIn("Cero detecciones de balón", html_content)

    def test_ball_warning_low_detection_rate(self):
        """Test warning banner output when ball detection rate is very low."""
        data = dict(self.base_scouting_data)
        data["ball_detections_oncourt"] = 5
        data["ball_detection_rate"] = 0.10
        json_path = self._write_json(data)
        out_path = self.tmp_dir_path / "low_ball_rate_report.html"

        rep.generate_report(json_path, output_path=out_path)
        html_content = out_path.read_text(encoding="utf-8")

        self.assertIn("Detección de balón baja (10%)", html_content)

    def test_fmt_secs(self):
        """Test seconds formatting utility."""
        self.assertEqual(rep.fmt_secs(125.4), "2m 05s")
        self.assertEqual(rep.fmt_secs(45), "45s")
        self.assertEqual(rep.fmt_secs(None), "0s")

    def test_failure_missing_json_file(self):
        """Verify FileNotFoundError occurs when json_path is missing."""
        with self.assertRaises(FileNotFoundError):
            rep.generate_report(self.tmp_dir_path / "does_not_exist.json")

    def test_failure_malformed_json_file(self):
        """Verify json.JSONDecodeError is raised with invalid JSON syntax."""
        bad_json = self.tmp_dir_path / "bad.json"
        bad_json.write_text("{invalid json", encoding="utf-8")
        with self.assertRaises(json.JSONDecodeError):
            rep.generate_report(bad_json)

    def test_failure_court_size_m_none(self):
        """Test edge case where court_size_m key is present but is None."""
        data = dict(self.base_scouting_data)
        data["court_size_m"] = None
        json_path = self._write_json(data)

        # In clara_report.py line 528: court_w=data.get("court_size_m", [0, 0])[0]
        # Since data["court_size_m"] is None, data.get("court_size_m", [0, 0]) returns None,
        # which will raise a TypeError when subscripts are accessed: None[0].
        # We expect a TypeError here due to a bug/limitation in the source code validation.
        with self.assertRaises(TypeError):
            rep.generate_report(json_path)

    def test_failure_track_missing_id(self):
        """Un track sin 'id' ni identidad se renderiza graciosamente (#?) sin
        romper el reporte (antes reventaba con KeyError: 'id'; el plan pidió
        acceso defensivo t.get('id'))."""
        data = dict(self.base_scouting_data)
        # Track sin 'id'
        data["tracks"] = [{"seconds_tracked": 10.0, "identity": None}]
        json_path = self._write_json(data)
        # No debe lanzar; el track sin id cae a "#?".
        rep.generate_report(json_path)


if __name__ == "__main__":
    unittest.main()
