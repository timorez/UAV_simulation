import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from tools.add_aruco_markers import make_marker_image
from integrations.uav_estimation.replay_estimation import (
    coppelia_frame_to_opencv,
    load_calibration,
    replay,
    restore_recorded_frame_orientation,
)


class ReplayCalibrationTests(unittest.TestCase):
    def test_replay_configures_requested_track_gap(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recording_dir = Path(temp_dir) / "recording"
            frames_dir = recording_dir / "drones" / "quad0" / "frames"
            frames_dir.mkdir(parents=True)
            Image.fromarray(np.zeros((256, 256, 3), dtype=np.uint8)).save(
                frames_dir / "000000.png"
            )
            (recording_dir / "recording.json").write_text(
                json.dumps({"image_transform": None}), encoding="utf-8"
            )
            (recording_dir / "drones" / "quad0" / "frames.jsonl").write_text(
                json.dumps({
                    "time_s": 1.0,
                    "pose_time_s": 0.9,
                    "image": "drones/quad0/frames/000000.png",
                    "camera_matrix": [
                        1, 0, 0, 0,
                        0, 1, 0, 0,
                        0, 0, 1, 0,
                    ],
                }) + "\n",
                encoding="utf-8",
            )
            calibration = {
                "image_size": [256, 256],
                "camera_matrix": [[200, 0, 128], [0, 200, 128], [0, 0, 1]],
                "distortion": [0, 0, 0, 0, 0],
                "dictionary": "DICT_4X4_50",
                "marker_sizes_m": {"0": 0.12},
                "camera_to_sensor_rotation": np.eye(3).tolist(),
                "optical_center_in_sensor_m": [0, 0, 0],
            }
            calibration_path = recording_dir / "calibration.json"
            calibration_path.write_text(json.dumps(calibration), encoding="utf-8")
            output_path = recording_dir / "drones" / "quad0" / "states.jsonl"

            with patch(
                "integrations.uav_estimation.estimator_core.state_estimator."
                "NeighborStateEstimator"
            ) as estimator_class:
                estimator_class.return_value.update.return_value = ()
                replay(
                    recording_dir,
                    "quad0",
                    calibration_path,
                    "coppelia_world",
                    output_path,
                    max_gap_s=2.0,
                )

        self.assertEqual(estimator_class.call_args.kwargs["max_gap_s"], 2.0)

    def test_converts_coppelia_horizontal_axis_for_aruco_detection(self):
        marker_id = 17
        image = make_marker_image(marker_id)
        coppelia_frame = cv2.flip(image, 1)
        converted = coppelia_frame_to_opencv(coppelia_frame)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        _, ids, _ = detector.detectMarkers(converted)

        self.assertIsNotNone(ids)
        self.assertEqual(ids.ravel().tolist(), [marker_id])

    def test_restores_recorded_image_for_pose_replay(self):
        raw_frame = np.arange(4 * 6, dtype=np.uint8).reshape((4, 6))
        recorded_frame = np.rot90(np.flip(raw_frame, axis=0), k=1)

        restored = restore_recorded_frame_orientation(
            recorded_frame, "flip_vertical_then_rotate_90_ccw"
        )

        np.testing.assert_array_equal(restored, raw_frame)
        np.testing.assert_array_equal(
            restore_recorded_frame_orientation(raw_frame, None), raw_frame
        )

    def test_restores_clockwise_rotated_recording_for_pose_replay(self):
        raw_frame = np.arange(4 * 6, dtype=np.uint8).reshape((4, 6))
        recorded_frame = np.rot90(raw_frame, k=-1)

        restored = restore_recorded_frame_orientation(recorded_frame, "rotate_90_cw")

        np.testing.assert_array_equal(restored, raw_frame)

    def test_restores_180_degree_recording_for_pose_replay(self):
        raw_frame = np.arange(4 * 6, dtype=np.uint8).reshape((4, 6))
        recorded_frame = np.rot90(raw_frame, k=2)

        restored = restore_recorded_frame_orientation(recorded_frame, "rotate_180")

        np.testing.assert_array_equal(restored, raw_frame)

    def test_loads_camera_and_marker_calibration(self):
        calibration_data = {
            "image_size": [640, 480],
            "camera_matrix": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
            "distortion": [0, 0, 0, 0, 0],
            "marker_sizes_m": {"7": 0.2},
            "camera_to_sensor_rotation": np.eye(3).tolist(),
            "optical_center_in_sensor_m": [0.1, 0.0, 0.0],
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "camera.json"
            path.write_text(json.dumps(calibration_data), encoding="utf-8")
            calibration, marker_sizes, rotation, optical_center = load_calibration(path)

        self.assertEqual(calibration["image_size"], [640, 480])
        self.assertEqual(marker_sizes, {7: 0.2})
        np.testing.assert_array_equal(rotation, np.eye(3))
        np.testing.assert_array_equal(optical_center, [0.1, 0.0, 0.0])

    def test_requires_extrinsics_for_camera_pose(self):
        calibration_data = {
            "image_size": [640, 480],
            "camera_matrix": [[500, 0, 320], [0, 500, 240], [0, 0, 1]],
            "distortion": [0, 0, 0, 0, 0],
            "marker_sizes_m": {"7": 0.2},
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "camera.json"
            path.write_text(json.dumps(calibration_data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "camera_to_sensor_rotation"):
                load_calibration(path)


if __name__ == "__main__":
    unittest.main()
