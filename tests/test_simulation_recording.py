import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from time import monotonic

import numpy as np
from PIL import Image

from modules.quadcopter import Quadcopter, State
from modules.simulation_recording import SimulationRecorder


class SimulationRecorderTests(unittest.TestCase):
    def test_records_imu_integrated_and_simulator_corrected_positions(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recording_dir = Path(temp_dir) / "recording"
            recorder = SimulationRecorder(recording_dir)
            sample_time = recorder.started_at
            state = {
                "sample_time_monotonic": sample_time,
                "imu_integrated_position_m": [1.0, 2.0, 3.0],
                "imu_integrated_velocity_m_s": [0.1, 0.2, 0.3],
                "sim_corrected_ins_position_m": [1.1, 2.1, 3.1],
                "sim_corrected_ins_velocity_m_s": [0.0, 0.0, 0.0],
                "simulator_ground_truth_position_m": [1.2, 2.2, 3.2],
                "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            }
            try:
                recorder.record_ins_state("quad0", state)
            finally:
                recorder.close()

            ins_record = json.loads(
                (recording_dir / "ins_states.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual(ins_record["stream"], "quad0")
            self.assertEqual(ins_record["frame_id"], "coppelia_world")
            self.assertAlmostEqual(ins_record["sample_time_s"], 0.0)
            self.assertGreaterEqual(ins_record["logged_at_s"], ins_record["sample_time_s"])
            self.assertEqual(ins_record["imu_integrated_position_m"], [1.0, 2.0, 3.0])
            self.assertEqual(
                ins_record["sim_corrected_ins_position_m"], [1.1, 2.1, 3.1]
            )
            self.assertEqual(
                ins_record["simulator_ground_truth_position_m"], [1.2, 2.2, 3.2]
            )

    def test_ins_state_keeps_raw_integration_separate_from_simulator_correction(self):
        class FakeSim:
            handle_world = 0

            def __init__(self):
                self.position_reads = 0

            def getFloatSignal(self, name):
                return {"accelX": 0.0, "accelY": 0.0, "accelZ": 9.81,
                        "gyroX": 0.0, "gyroY": 0.0, "gyroZ": 0.0}[name]

            def getObjectPosition(self, _handle, _relative_to):
                self.position_reads += 1
                return [10.0, 0.0, 0.0]

        async def async_sim_call(function, *args):
            return function(*args)

        drone = Quadcopter.__new__(Quadcopter)
        drone.sim = FakeSim()
        drone.handle = 1
        drone.async_sim_call = async_sim_call
        drone._sim_lock = asyncio.Lock()
        drone.step_time = 0.005
        drone.accel_bias = [0.0, 0.0, 0.0]
        drone.gyro_bias = [0.0, 0.0, 0.0]
        drone.gravity = [0.0, 0.0, -9.81]
        drone.ins_pos = [0.0, 0.0, 0.0]
        drone.ins_vel = [0.0, 0.0, 0.0]
        drone.ins_quat = [0.0, 0.0, 0.0, 1.0]
        drone.imu_integrated_pos = [0.0, 0.0, 0.0]
        drone.imu_integrated_vel = [0.0, 0.0, 0.0]
        drone.simulator_position = [0.0, 0.0, 0.0]
        drone.ins_sample_time = monotonic()

        asyncio.run(drone.update_ins())
        state = drone.get_ins_state()

        self.assertEqual(state["imu_integrated_position_m"], [0.0, 0.0, 0.0])
        self.assertEqual(state["sim_corrected_ins_position_m"], [3.0, 0.0, 0.0])
        self.assertEqual(state["simulator_ground_truth_position_m"], [10.0, 0.0, 0.0])
        self.assertEqual(drone.sim.position_reads, 1)

    def test_camera_image_is_rotated_90_degrees_clockwise(self):
        frame = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)

        class FakeSim:
            def getVisionSensorCharImage(self, _camera):
                return frame.tobytes(), frame.shape[1], frame.shape[0]

        async def async_sim_call(function, *args):
            return function(*args)

        drone = Quadcopter.__new__(Quadcopter)
        drone.async_sim_call = async_sim_call
        drone.sim = FakeSim()
        drone.front_camera = 1
        drone.handle = "test"

        result = asyncio.run(drone.get_camera_image())

        np.testing.assert_array_equal(result, [[4, 1], [5, 2], [6, 3]])
        self.assertTrue(result.flags.c_contiguous)

    def test_records_frame_pose_and_ping_event(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recording_dir = Path(temp_dir) / "recording"
            recorder = SimulationRecorder(recording_dir)
            frame = np.full((4, 6, 3), 127, dtype=np.uint8)
            camera_frame = np.ascontiguousarray(np.rot90(frame, k=-1))
            try:
                recorder.record_frame(
                    "quad0",
                    camera_frame,
                    [1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3],
                    recorder.started_at,
                )
                recorder.record_message({
                    "timestamp": recorder.started_at,
                    "sender": 10,
                    "state": State.IDLE,
                    "position": [1.0, 2.0, 3.0],
                    "claimed_tgt": None,
                })
            finally:
                recorder.close()

            stream_dir = recording_dir / "drones" / "quad0"
            frame_record = json.loads((stream_dir / "frames.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(frame_record["image_size"], [6, 4])
            self.assertGreaterEqual(frame_record["time_s"], frame_record["pose_time_s"])
            self.assertEqual(len(frame_record["camera_matrix"]), 12)
            with Image.open(recording_dir / frame_record["image"]) as image:
                self.assertEqual(image.size, (6, 4))

            event = json.loads((recording_dir / "events.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(event["event"], "ping_created")
            self.assertEqual(event["sender"], 10)
            self.assertEqual(event["position_m"], [1.0, 2.0, 3.0])
            self.assertGreaterEqual(event["time_s"], event["message_timestamp_s"])

    def test_records_frame_detections_as_jsonl(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recording_dir = Path(temp_dir) / "recording"
            recorder = SimulationRecorder(recording_dir)
            try:
                frame_record = recorder.record_frame(
                    "quad0", np.zeros((4, 4, 3), dtype=np.uint8),
                    [1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3],
                    recorder.started_at,
                )
                recorder.record_detections(
                    "quad0",
                    frame_record,
                    [{
                        "class_id": 3,
                        "class_name": "target",
                        "confidence": 0.875,
                        "bbox_xyxy": [10.0, 20.0, 100.0, 120.0],
                    }],
                    "D:/Downloads/best.pt",
                    0.25,
                    640,
                )
                recorder.record_detections(
                    "quad0", frame_record, [], "D:/Downloads/best.pt", 0.25, 640
                )
            finally:
                recorder.close()

            lines = (recording_dir / "detections.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(len(lines), 2)
            record = json.loads(lines[0])
            self.assertEqual(record["stream"], "quad0")
            self.assertEqual(record["frame_index"], frame_record["frame_index"])
            self.assertEqual(record["image"], frame_record["image"])
            self.assertEqual(record["detections"][0]["class_name"], "target")
            self.assertEqual(record["confidence_threshold"], 0.25)
            self.assertEqual(record["imgsz"], 640)
            self.assertEqual(json.loads(lines[1])["detections"], [])

    def test_saves_camera_frame_with_sky_above_ground(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recording_dir = Path(temp_dir) / "recording"
            recorder = SimulationRecorder(recording_dir)
            camera_frame = np.zeros((4, 4), dtype=np.uint8)
            camera_frame[:, 2:] = 200
            try:
                recorder.record_frame(
                    "quad0", camera_frame,
                    [1, 0, 0, 1, 0, 1, 0, 2, 0, 0, 1, 3],
                    recorder.started_at,
                )
            finally:
                recorder.close()

            frame_path = recording_dir / "drones" / "quad0" / "frames" / "000000.png"
            with Image.open(frame_path) as image:
                saved_frame = np.asarray(image)
            expected_frame = np.rot90(camera_frame, k=-1)
            np.testing.assert_array_equal(saved_frame, expected_frame)
            self.assertLess(saved_frame[:2].mean(), saved_frame[2:].mean())

            manifest = json.loads((recording_dir / "recording.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["image_transform"], "rotate_180")

    def test_rejects_malformed_camera_matrix(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            recorder = SimulationRecorder(Path(temp_dir) / "recording")
            try:
                with self.assertRaises(ValueError):
                    recorder.record_frame(
                        "quad0", np.zeros((2, 2, 3), dtype=np.uint8), [0] * 11,
                        recorder.started_at,
                    )
            finally:
                recorder.close()


if __name__ == "__main__":
    unittest.main()
