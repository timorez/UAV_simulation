import csv
import json
import tempfile
import unittest
from pathlib import Path

from tools.report_recording import analyze_recording, render_report


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


class RecordingReportTests(unittest.TestCase):
    def test_summarizes_available_recording_outputs(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recording_dir = Path(temp_dir)
            stream_dir = recording_dir / "drones" / "quad0"
            stream_dir.mkdir(parents=True)
            write_jsonl(stream_dir / "frames.jsonl", [
                {"time_s": 1.0},
                {"time_s": 2.0},
            ])
            write_jsonl(stream_dir / "states.jsonl", [
                [
                    {"id": 3, "observation": "used", "status": "INITIALIZATION"},
                    {"id": 4, "observation": "not_detected", "status": "WAITING"},
                ],
                [{"id": 3, "observation": "used", "status": "OBSERVED"}],
            ])
            write_jsonl(recording_dir / "detections.jsonl", [{
                "stream": "quad0",
                "detections": [
                    {"class_name": "target", "confidence": 0.9},
                ],
            }])
            write_jsonl(recording_dir / "ins_states.jsonl", [
                {"stream": "quad0", "sample_time_s": 1.0, "logged_at_s": 1.1},
                {"stream": "quad0", "sample_time_s": 1.0, "logged_at_s": 1.2},
                {"stream": "quad0", "sample_time_s": 2.0, "logged_at_s": 2.1},
            ])
            write_jsonl(recording_dir / "events.jsonl", [
                {"sender": "quad0", "state": "MOVING"},
            ])
            comparison_path = recording_dir / "distance_comparison.csv"
            with comparison_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=[
                    "observer_stream",
                    "target_stream",
                    "visual_camera_to_target_center_m",
                    "simulator_ground_truth_body_to_body_m",
                    "ground_truth_minus_height_corrected_visual_m",
                    "sim_corrected_ins_minus_height_corrected_visual_m",
                    "imu_body_to_body_m",
                ])
                writer.writeheader()
                writer.writerow({
                    "observer_stream": "quad0",
                    "target_stream": "quad1",
                    "visual_camera_to_target_center_m": 2.0,
                    "simulator_ground_truth_body_to_body_m": 2.1,
                    "ground_truth_minus_height_corrected_visual_m": 0.1,
                    "sim_corrected_ins_minus_height_corrected_visual_m": 0.5,
                    "imu_body_to_body_m": 50.0,
                })

            report = render_report(analyze_recording(recording_dir))

        self.assertIn("quad0", report)
        self.assertIn("target (1)", report)
        self.assertIn("Уникальных sample_time", report)
        self.assertIn("quad0 -> quad1", report)
        self.assertIn("0.100", report)

    def test_reports_missing_optional_result_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            (Path(temp_dir) / "drones" / "quad0").mkdir(parents=True)
            report = render_report(analyze_recording(Path(temp_dir)))

        self.assertIn("detections.jsonl` отсутствует", report)
        self.assertIn("ins_states.jsonl` отсутствует", report)
        self.assertIn("distance_comparison.csv` отсутствует", report)


if __name__ == "__main__":
    unittest.main()
