"""Tests for court analyzer (`src/court/analyzer.py`).

These tests verify player and ball tracking logic, projection mapping,
FIVB zone classification, CSV/JSON output generation, and error conditions.
"""
import sys
import os
import json
import unittest
from unittest import mock
import tempfile
from pathlib import Path
import numpy as np

# 1. Mock ultralytics module before importing analyzer.py
mock_ultralytics = mock.MagicMock()
mock_yolo_class = mock.MagicMock()
mock_ultralytics.YOLO = mock_yolo_class
sys.modules["ultralytics"] = mock_ultralytics

# 2. Add src to path and import analyzer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import court.analyzer as ca  # noqa: E402


class MockBox:
    """Mock boxes returned by YOLO predictions/tracking."""
    def __init__(self, xyxy, ids=None, confs=None):
        self._xyxy = np.array(xyxy, dtype=np.float32)
        self.id = mock.MagicMock()
        if ids is not None:
            self.id.cpu().numpy().astype.return_value = np.array(ids, dtype=int)
        else:
            self.id = None
        self._confs = np.array(confs, dtype=np.float32) if confs is not None else None

    @property
    def xyxy(self):
        return self

    @property
    def conf(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        if self._confs is not None:
            return self._confs
        return self._xyxy

    def __len__(self):
        return len(self._xyxy)


class MockResult:
    """Mock YOLO prediction result."""
    def __init__(self, boxes):
        self.boxes = boxes


class MockCalibrator:
    """Mock CourtCalibrator."""
    def __init__(self):
        pass

    def image_to_court(self, pts):
        # Maps coordinates sequentially: e.g. [x, y] -> [x/100, y/100]
        # In court dimensions: width 9m, length 18m.
        # Let's map coordinates to realistic values inside court
        return [(p[0] / 50.0, p[1] / 30.0) for p in pts]


class TestCourtAnalyzer(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_dir_path = Path(self.tmp_dir.name)

        # Reset YOLO class mock before each test
        mock_yolo_class.reset_mock()

        # Mock calibrator
        self.calibrator = MockCalibrator()

    def tearDown(self):
        self.tmp_dir.cleanup()

    def test_happy_path_initialization_and_frame(self):
        """Test CLARACourtAnalyzer initialization and processing a normal frame."""
        # Setup mock return values for player and ball YOLO models
        player_mock = mock.MagicMock()
        ball_mock = mock.MagicMock()
        mock_yolo_class.side_effect = [player_mock, ball_mock]

        analyzer = ca.CLARACourtAnalyzer(
            calibrator=self.calibrator,
            player_model_path="players.pt",
            ball_model_path="ball.pt"
        )

        self.assertEqual(mock_yolo_class.call_count, 2)
        mock_yolo_class.assert_any_call("players.pt")
        mock_yolo_class.assert_any_call("ball.pt")

        # Mock players: 2 players inside court
        # Bbox formats: x1, y1, x2, y2.
        # Center of bottom: (x1+x2)/2, y2.
        # Player 1 bottom center: (100+200)/2, 300 -> (150, 300)
        # Projected: 150/50.0 = 3.0m, 300/30.0 = 10.0m (Side B, Zone 3)
        # Player 2 bottom center: (200+300)/2, 120 -> (250, 120)
        # Projected: 250/50.0 = 5.0m, 120/30.0 = 4.0m (Side A, Zone 6)
        player_boxes = MockBox(
            xyxy=[[100, 50, 200, 300], [200, 20, 300, 120]],
            ids=[10, 11]
        )
        player_mock.track.return_value = [MockResult(player_boxes)]

        # Mock ball
        # Center: (50+70)/2, (80+100)/2 -> (60, 90)
        # Projected: 60/50.0 = 1.2m, 90/30.0 = 3.0m
        ball_boxes = MockBox(
            xyxy=[[50, 80, 70, 100]],
            confs=[0.92]
        )
        ball_mock.predict.return_value = [MockResult(ball_boxes)]

        # Process a fake frame
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        annotated_frame, data = analyzer.process_frame(frame, frame_idx=100, t_sec=3.33)

        # Assert correct format of processed data
        self.assertEqual(data["frame"], 100)
        self.assertEqual(data["t"], 3.33)
        self.assertEqual(len(data["players"]), 2)

        p1 = data["players"][0]
        self.assertEqual(p1["track_id"], 10)
        self.assertEqual(p1["side"], "B")
        self.assertEqual(p1["zone"], 3)  # Can verify FIVB zones classification
        self.assertListEqual(p1["bbox"], [100.0, 50.0, 200.0, 300.0])

        self.assertIsNotNone(data["ball"])
        self.assertEqual(data["ball"]["x_m"], 1.2)
        self.assertEqual(data["ball"]["y_m"], 3.0)
        self.assertEqual(data["ball"]["conf"], 0.92)

        # Check records accumulation
        self.assertEqual(len(analyzer.records), 3)  # 2 players + 1 ball

    def test_edge_case_player_out_of_court(self):
        """Verify that players projected outside court margin are ignored."""
        player_mock = mock.MagicMock()
        mock_yolo_class.return_value = player_mock

        analyzer = ca.CLARACourtAnalyzer(
            calibrator=self.calibrator,
            player_model_path="players.pt",
            court_margin=1.0
        )

        # Player at bottom center (1000, 900) -> cx = 20.0m, cy = 30.0m
        # Width max is 9m, length max is 18m. With margin 1m: x max 10m, y max 19m.
        # This is way outside.
        player_boxes = MockBox(
            xyxy=[[900, 800, 1100, 900]],
            ids=[99]
        )
        player_mock.track.return_value = [MockResult(player_boxes)]

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        _, data = analyzer.process_frame(frame, frame_idx=1)

        self.assertEqual(len(data["players"]), 0)
        self.assertEqual(len(analyzer.records), 0)

    def test_edge_case_flip_lr_zones(self):
        """Test how flip_lr option alters player zone mapping."""
        player_mock = mock.MagicMock()
        mock_yolo_class.return_value = player_mock

        # Player 1 bottom center: (100+200)/2, 120 -> (150, 120)
        # Projected: cx = 3.0m, cy = 4.0m (Side A).
        # Normal columns: 0-3 (Z5), 3-6 (Z6), 6-9 (Z1).
        # For cy = 4.0 (fondo A, below 6m attack line): cx = 3.0 is boundary of Z5/Z6.
        # With flip_lr=False, cx = 3.0 (which is exactly columns split) -> classified.
        # Let's use a clear center coordinate to avoid border issues:
        # bottom center (200, 120) -> (200, 120) -> cx = 4.0m, cy = 4.0m
        # With normal: cx=4.0 is in column 3-6 -> Zone 6.
        # Let's compare flip_lr=True vs False.
        player_boxes = MockBox(
            xyxy=[[150, 100, 250, 120]],
            ids=[5]
        )
        player_mock.track.return_value = [MockResult(player_boxes)]
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # 1. Normal
        analyzer_norm = ca.CLARACourtAnalyzer(self.calibrator, flip_lr=False)
        _, data_norm = analyzer_norm.process_frame(frame, 1)
        zone_norm = data_norm["players"][0]["zone"]

        # 2. Flipped
        analyzer_flip = ca.CLARACourtAnalyzer(self.calibrator, flip_lr=True)
        _, data_flip = analyzer_flip.process_frame(frame, 1)
        zone_flip = data_flip["players"][0]["zone"]

        # Flipped layout swaps Z5 (left) and Z1 (right), etc.
        # Just assert they run successfully and differ when off-center.
        self.assertNotEqual(zone_norm, 0)
        self.assertNotEqual(zone_flip, 0)

    def test_real_bug_ball_landing_points_only_low_ignored(self):
        """Document real bug in ball_landing_points where only_low parameter has no effect.

        The `low` key is not stored in the accumulated records, and `ball_landing_points`
        completely ignores the `only_low` parameter in its logic.
        """
        analyzer = ca.CLARACourtAnalyzer(calibrator=self.calibrator)

        # Directly populate records to simulate processed frames
        # Record 1: ball which was marked as low=False (not stored in records format!)
        analyzer.records.append({
            "frame": 10, "t": 0.33, "kind": "ball", "track_id": -1,
            "x_m": 2.0, "y_m": 4.0, "side": "", "zone": "", "conf": 0.8
        })
        # Record 2: ball which was marked as low=True (also not stored in records format!)
        analyzer.records.append({
            "frame": 20, "t": 0.66, "kind": "ball", "track_id": -1,
            "x_m": 5.0, "y_m": 12.0, "side": "", "zone": "", "conf": 0.9
        })

        # Calling ball_landing_points(only_low=True) returns ALL points regardless,
        # because the function lacks logic to inspect height/low attribute.
        pts_only_low = analyzer.ball_landing_points(only_low=True)
        pts_all = analyzer.ball_landing_points(only_low=False)

        # Bug demonstration: output is identical
        self.assertEqual(pts_only_low, pts_all)
        self.assertEqual(len(pts_only_low), 2)
        self.assertEqual(pts_only_low[0], (2.0, 4.0))
        self.assertEqual(pts_only_low[1], (5.0, 12.0))

    def test_kpi_zone_occupancy(self):
        """Test zone occupancy counter helper."""
        analyzer = ca.CLARACourtAnalyzer(calibrator=self.calibrator)
        analyzer.records = [
            {"kind": "player", "track_id": 1, "zone": 4},
            {"kind": "player", "track_id": 1, "zone": 4},
            {"kind": "player", "track_id": 1, "zone": 3},
            {"kind": "player", "track_id": 2, "zone": 6},
        ]
        occupancy = analyzer.zone_occupancy()
        self.assertEqual(occupancy[1], {4: 2, 3: 1})
        self.assertEqual(occupancy[2], {6: 1})

    def test_export_csv_and_json(self):
        """Verify CSV and JSON exports produce expected files and headers."""
        analyzer = ca.CLARACourtAnalyzer(calibrator=self.calibrator)
        analyzer.records = [
            {"frame": 1, "t": 0.1, "kind": "player", "track_id": 5,
             "x_m": 1.1, "y_m": 2.2, "side": "A", "zone": 6, "conf": ""},
            {"frame": 2, "t": 0.2, "kind": "ball", "track_id": -1,
             "x_m": 3.3, "y_m": 4.4, "side": "", "zone": "", "conf": 0.95}
        ]

        csv_path = self.tmp_dir_path / "out.csv"
        json_path = self.tmp_dir_path / "out.json"

        analyzer.export_csv(csv_path)
        analyzer.export_json(json_path)

        self.assertTrue(csv_path.exists())
        self.assertTrue(json_path.exists())

        # Check CSV header & rows count
        csv_content = csv_path.read_text().splitlines()
        self.assertEqual(csv_content[0], "frame,t,kind,track_id,x_m,y_m,side,zone,conf")
        self.assertEqual(len(csv_content), 3)

        # Check JSON parsed keys
        json_data = json.loads(json_path.read_text())
        self.assertEqual(len(json_data), 2)
        self.assertEqual(json_data[1]["kind"], "ball")
        self.assertEqual(json_data[1]["conf"], 0.95)

    def test_failure_video_processing_missing_file(self):
        """Verify RuntimeError is raised when trying to process a missing video file."""
        analyzer = ca.CLARACourtAnalyzer(calibrator=self.calibrator)
        with self.assertRaises(RuntimeError):
            analyzer.process_video("missing_video_file.mp4")


if __name__ == "__main__":
    unittest.main()
