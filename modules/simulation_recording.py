"""Persist simulation camera frames, poses, and outgoing ping messages."""

import json
import math
from pathlib import Path
import re
from time import monotonic

import numpy as np
from PIL import Image


class SimulationRecorder:
    """Write one replayable camera stream per observer and a shared ping log."""

    def __init__(self, recording_dir):
        self.root = Path(recording_dir)
        self.root.mkdir(parents=True, exist_ok=False)
        self.started_at = monotonic()
        self._frame_counts = {}
        self._pose_files = {}
        self._detections_file = None
        self._events_file = (self.root / "events.jsonl").open("w", encoding="utf-8")
        self._ins_states_file = (self.root / "ins_states.jsonl").open(
            "w", encoding="utf-8"
        )
        manifest = {
            "format_version": 1,
            "time_basis": "seconds since recorder start, from time.monotonic",
            "camera_matrix_layout": "row-major 3x4 CoppeliaSim object matrix",
            "image_transform": "rotate_180",
            "frame_time": "time.monotonic sampled after retrieving the image",
            "pose_time": "time.monotonic sampled after retrieving the camera matrix",
            "ins_log": {
                "file": "ins_states.jsonl",
                "frame_id": "coppelia_world",
                "imu_integrated_position_m": "IMU integration without simulator position correction",
                "sim_corrected_ins_position_m": "existing INS position corrected using simulator ground truth",
                "simulator_ground_truth_position_m": "simulator position used for the correction",
            },
        }
        (self.root / "recording.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    def record_message(self, message):
        timestamp = float(message["timestamp"])
        event = {
            "event": "ping_created",
            "time_s": monotonic() - self.started_at,
            "sender": message["sender"],
            "state": message["state"].name,
            "position_m": list(message["position"]),
            "claimed_tgt": message["claimed_tgt"],
            "message_timestamp_s": timestamp - self.started_at,
        }
        self._write_json_line(self._events_file, event)

    def record_ins_state(self, stream_name, state):
        if not isinstance(stream_name, str) or re.fullmatch(r"[A-Za-z0-9_-]+", stream_name) is None:
            raise ValueError("stream_name must contain only letters, digits, '_' or '-'.")

        sample_time = float(state["sample_time_monotonic"])
        logged_at = monotonic()
        if not math.isfinite(sample_time) or sample_time > logged_at:
            raise ValueError("INS sample time must be finite and no later than its log time.")

        record = {
            "stream": stream_name,
            "frame_id": "coppelia_world",
            "sample_time_s": sample_time - self.started_at,
            "logged_at_s": logged_at - self.started_at,
        }
        vector_fields = (
            ("imu_integrated_position_m", 3),
            ("imu_integrated_velocity_m_s", 3),
            ("sim_corrected_ins_position_m", 3),
            ("sim_corrected_ins_velocity_m_s", 3),
            ("simulator_ground_truth_position_m", 3),
            ("orientation_xyzw", 4),
        )
        for field, length in vector_fields:
            vector = np.asarray(state[field], dtype=float)
            if vector.shape != (length,) or not np.isfinite(vector).all():
                raise ValueError(f"{field} must contain {length} finite values.")
            record[field] = vector.tolist()
        self._write_json_line(self._ins_states_file, record)

    def record_frame(self, stream_name, frame, camera_matrix, pose_time):
        if not isinstance(stream_name, str) or re.fullmatch(r"[A-Za-z0-9_-]+", stream_name) is None:
            raise ValueError("stream_name must contain only letters, digits, '_' or '-'.")
        image = self.prepare_frame(frame)

        matrix = np.asarray(camera_matrix, dtype=float)
        if matrix.shape != (12,) or not np.isfinite(matrix).all():
            raise ValueError("Camera matrix must contain 12 finite values.")
        pose_time = float(pose_time)
        frame_time = monotonic()
        if not math.isfinite(pose_time) or pose_time > frame_time:
            raise ValueError("Camera pose time must be finite and no later than frame time.")

        stream_dir = self.root / "drones" / stream_name
        frames_dir = stream_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        frame_index = self._frame_counts.get(stream_name, 0)
        image_path = frames_dir / f"{frame_index:06d}.png"
        Image.fromarray(image).save(image_path)

        relative_image = image_path.relative_to(self.root).as_posix()
        record = {
            "frame_index": frame_index,
            "time_s": frame_time - self.started_at,
            "pose_time_s": pose_time - self.started_at,
            "image": relative_image,
            "camera_matrix": matrix.tolist(),
            "image_size": [int(image.shape[1]), int(image.shape[0])],
        }
        pose_file = self._pose_files.get(stream_name)
        if pose_file is None:
            pose_file = (stream_dir / "frames.jsonl").open("w", encoding="utf-8")
            self._pose_files[stream_name] = pose_file
        self._write_json_line(pose_file, record)
        self._frame_counts[stream_name] = frame_index + 1
        return record

    @staticmethod
    def prepare_frame(frame):
        image = np.asarray(frame)
        if (image.dtype != np.uint8 or image.ndim not in (2, 3)
                or image.size == 0 or (image.ndim == 3 and image.shape[2] != 3)):
            raise ValueError("Camera frame must be a non-empty uint8 grayscale or RGB image.")
        return np.ascontiguousarray(np.rot90(image, k=-1))

    def record_detections(
        self, stream_name, frame_record, detections, model_path, confidence, image_size
    ):
        if self._detections_file is None:
            self._detections_file = (self.root / "detections.jsonl").open(
                "w", encoding="utf-8"
            )
        record = {
            "stream": stream_name,
            "frame_index": frame_record["frame_index"],
            "time_s": frame_record["time_s"],
            "image": frame_record["image"],
            "model": model_path,
            "confidence_threshold": confidence,
            "imgsz": image_size,
            "detections": detections,
        }
        self._write_json_line(self._detections_file, record)

    @staticmethod
    def _write_json_line(file, record):
        file.write(json.dumps(record, allow_nan=False) + "\n")
        file.flush()

    def close(self):
        for pose_file in self._pose_files.values():
            pose_file.close()
        if self._detections_file is not None:
            self._detections_file.close()
        self._ins_states_file.close()
        self._events_file.close()
