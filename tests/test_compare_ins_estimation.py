import csv
import json
import tempfile
import unittest
from pathlib import Path

from integrations.uav_estimation.compare_ins_estimation import (
    compare_recording,
    interpolate_position,
    write_comparison_csv,
)


class CompareInsEstimationTests(unittest.TestCase):
    def test_interpolates_between_samples_and_rejects_large_gaps(self):
        samples = [
            {"sample_time_s": 1.0, "position_m": [0.0, 0.0, 0.0]},
            {"sample_time_s": 2.0, "position_m": [2.0, 4.0, 6.0]},
        ]

        self.assertEqual(
            interpolate_position(samples, "position_m", 1.5, max_gap_s=1.0),
            (1.0, 2.0, 3.0),
        )
        self.assertIsNone(
            interpolate_position(samples, "position_m", 1.5, max_gap_s=0.5)
        )
        self.assertIsNone(
            interpolate_position(samples, "position_m", 0.5, max_gap_s=1.0)
        )

    def test_matches_estimator_range_to_interpolated_ins_body_ranges(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recording_dir = Path(temp_dir)
            drones_dir = recording_dir / "drones"
            for stream, offset in (("quad0", 0.0), ("quad1", 3.0)):
                stream_dir = drones_dir / stream
                stream_dir.mkdir(parents=True)
                state_fields = {
                    "imu_integrated_position_m": [offset, 0.0, 0.0],
                    "sim_corrected_ins_position_m": [offset, 0.0, 0.0],
                    "simulator_ground_truth_position_m": [offset, 0.0, 0.0],
                }
                with (recording_dir / "ins_states.jsonl").open("a", encoding="utf-8") as file:
                    for time_s in (1.0, 2.0):
                        file.write(json.dumps({
                            "stream": stream,
                            "frame_id": "coppelia_world",
                            "sample_time_s": time_s,
                            **state_fields,
                        }) + "\n")
                if stream == "quad0":
                    (stream_dir / "frames.jsonl").write_text(
                        json.dumps({
                            "time_s": 1.5,
                            "camera_matrix": [
                                1.0, 0.0, 0.0, 0.0,
                                0.0, 1.0, 0.0, 0.0,
                                0.0, 0.0, 1.0, 0.0,
                            ],
                        }) + "\n",
                        encoding="utf-8",
                    )
                    (stream_dir / "states.jsonl").write_text(
                        json.dumps([{
                            "id": 4,
                            "time_s": 1.5,
                            "frame_id": "coppelia_world",
                            "observation": "used",
                            "distance_m": 5 ** 0.5,
                            "position_m": [1.0, 0.0, 2.0],
                        }]) + "\n",
                        encoding="utf-8",
                    )
                else:
                    (stream_dir / "frames.jsonl").write_text("", encoding="utf-8")
                    (stream_dir / "states.jsonl").write_text("[]\n", encoding="utf-8")

            observations, counts = compare_recording(recording_dir)
            output_path = recording_dir / "distance_comparison.csv"
            write_comparison_csv(output_path, observations)
            with output_path.open("r", encoding="utf-8", newline="") as file:
                csv_rows = list(csv.DictReader(file))

        self.assertEqual(counts["matched"], 1)
        self.assertEqual(observations[0]["target_stream"], "quad1")
        self.assertEqual(observations[0]["imu_body_to_body_m"], 3.0)
        self.assertAlmostEqual(observations[0]["imu_minus_visual_m"], 3.0 - 5 ** 0.5)
        self.assertAlmostEqual(
            observations[0]["visual_camera_to_target_center_m"],
            (1.0 + 1.5 ** 2) ** 0.5,
        )
        self.assertEqual(
            float(csv_rows[0]["visual_camera_to_marker_m"]), 5 ** 0.5
        )
        self.assertAlmostEqual(
            float(csv_rows[0]["visual_camera_to_target_center_m"]),
            (1.0 + 1.5 ** 2) ** 0.5,
        )


if __name__ == "__main__":
    unittest.main()
