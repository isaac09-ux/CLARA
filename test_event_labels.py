import json
import os
from pathlib import Path

def create_mock_scouting():
    data = {
        "video": "test_match.mp4",
        "fps": 60.0,
        "duration_s": 10.0,
        "touches": [
            {"frame": 60, "track_id": 1, "rally_id": 0, "seq_in_rally": 0},
            {"frame": 120, "track_id": 5, "rally_id": 0, "seq_in_rally": 1},
            {"frame": 180, "track_id": 3, "rally_id": 0, "seq_in_rally": 2},
            {"frame": 240, "track_id": 7, "rally_id": 0, "seq_in_rally": 3},
            {"frame": 500, "track_id": 2, "rally_id": 1, "seq_in_rally": 0},
            {"frame": 560, "track_id": 6, "rally_id": 1, "seq_in_rally": 1}
        ]
    }
    path = Path("mock_scouting_enriched.json")
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
    return path

if __name__ == "__main__":
    p = create_mock_scouting()
    print(f"Mock created: {p}")
    os.system(f"python src/event_labels.py {p} --colab")
