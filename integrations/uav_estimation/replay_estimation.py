"""Replay a recorded camera stream through the bundled state estimator."""

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SIMULATION_DIR = Path(__file__).resolve().parents[2]
if str(SIMULATION_DIR) not in sys.path:
    sys.path.insert(0, str(SIMULATION_DIR))

from integrations.uav_estimation.estimator_core.geometry import validate_camera_pose


def coppelia_frame_to_opencv(frame):
    """Convert the Coppelia image's horizontal axis to the OpenCV camera frame."""
    return np.ascontiguousarray(frame[:, ::-1])


def restore_recorded_frame_orientation(frame, image_transform):
    """Undo the display-oriented transform applied to newly recorded PNGs."""
    if image_transform is None:
        return frame
    if image_transform == "rotate_90_cw":
        return np.ascontiguousarray(np.rot90(frame, k=1))
    if image_transform == "rotate_180":
        return np.ascontiguousarray(np.rot90(frame, k=2))
    if image_transform == "flip_vertical_then_rotate_90_ccw":
        return np.ascontiguousarray(np.flip(np.rot90(frame, k=3), axis=0))
    raise ValueError(f"Unsupported recording image transform: {image_transform}")


def load_calibration(path):
    calibration = json.loads(path.read_text(encoding="utf-8"))
    try:
        marker_sizes = {
            int(marker_id): size
            for marker_id, size in calibration.pop("marker_sizes_m").items()
        }
        camera_to_sensor = calibration.pop("camera_to_sensor_rotation")
        optical_center_in_sensor_m = calibration.pop("optical_center_in_sensor_m")
    except (KeyError, AttributeError) as error:
        raise ValueError(
            "Calibration must define marker_sizes_m, camera_to_sensor_rotation, "
            "and optical_center_in_sensor_m."
        ) from error
    rotation, _ = validate_camera_pose(camera_to_sensor, [0.0, 0.0, 0.0])
    optical_center_in_sensor = np.asarray(optical_center_in_sensor_m, dtype=float)
    if optical_center_in_sensor.shape != (3,) or not np.isfinite(optical_center_in_sensor).all():
        raise ValueError("optical_center_in_sensor_m must contain three finite coordinates.")
    return calibration, marker_sizes, rotation, optical_center_in_sensor


def replay(recording_dir, stream_name, calibration_path, frame_id, output_path, max_gap_s=0.5):
    if re.fullmatch(r"[A-Za-z0-9_-]+", stream_name) is None:
        raise ValueError("drone stream name must contain only letters, digits, '_' or '-'.")
    if not math.isfinite(max_gap_s) or max_gap_s < 0:
        raise ValueError("max_gap_s must be finite and non-negative.")
    calibration, marker_sizes, camera_to_sensor, optical_center_in_sensor = load_calibration(
        calibration_path
    )
    stream_dir = recording_dir / "drones" / stream_name
    frames_path = stream_dir / "frames.jsonl"
    if not frames_path.is_file():
        raise FileNotFoundError(f"Camera stream not found: {frames_path}")
    manifest_path = recording_dir / "recording.json"
    image_transform = None
    if manifest_path.is_file():
        image_transform = json.loads(manifest_path.read_text(encoding="utf-8")).get(
            "image_transform"
        )
    if image_transform not in (
        None, "rotate_90_cw", "rotate_180", "flip_vertical_then_rotate_90_ccw"
    ):
        raise ValueError(f"Unsupported recording image transform: {image_transform}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    from integrations.uav_estimation.estimator_core.state_estimator import (
        CameraPose,
        NeighborStateEstimator,
    )

    estimator = NeighborStateEstimator(
        calibration, marker_sizes, frame_id=frame_id, max_gap_s=max_gap_s
    )
    previous_time = -float("inf")
    with frames_path.open("r", encoding="utf-8") as frame_file, \
            output_path.open("w", encoding="utf-8") as output_file:
        for line_number, line in enumerate(frame_file, 1):
            record = json.loads(line)
            frame_time = float(record["time_s"])
            pose_time = float(record["pose_time_s"])
            if frame_time <= previous_time:
                raise ValueError(f"Non-increasing frame time at {frames_path}:{line_number}.")
            previous_time = frame_time

            image_path = (recording_dir / record["image"]).resolve()
            try:
                image_path.relative_to(recording_dir.resolve())
            except ValueError as error:
                raise ValueError(f"Frame path escapes recording directory: {record['image']}") from error
            with Image.open(image_path) as image:
                frame = np.asarray(image.convert("RGB"))[:, :, ::-1].copy()
            frame = restore_recorded_frame_orientation(frame, image_transform)
            frame = coppelia_frame_to_opencv(frame)

            matrix = np.asarray(record["camera_matrix"], dtype=float)
            if matrix.shape != (12,) or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid camera matrix at {frames_path}:{line_number}.")
            transform = matrix.reshape(3, 4)
            rotation_world_sensor = transform[:, :3]
            camera_position_world = (
                transform[:, 3] + rotation_world_sensor @ optical_center_in_sensor
            )
            rotation_world_camera = rotation_world_sensor @ camera_to_sensor
            pose = CameraPose(
                pose_time,
                rotation_world_camera,
                camera_position_world,
            )
            states = estimator.update(frame, frame_time, pose)
            output_file.write(json.dumps(
                [state.to_dict() for state in states], allow_nan=False
            ) + "\n")
        output_file.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording-dir", type=Path, required=True)
    parser.add_argument("--drone", required=True, help="Stream name, for example quad0.")
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--frame-id", default="coppelia_world")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--max-gap-s",
        type=float,
        default=0.5,
        help="Maximum time without a marker before its track is restarted.",
    )
    args = parser.parse_args()
    if not math.isfinite(args.max_gap_s) or args.max_gap_s < 0:
        parser.error("--max-gap-s must be finite and non-negative.")

    recording_dir = args.recording_dir.resolve()
    output_path = args.output or recording_dir / "drones" / args.drone / "states.jsonl"
    replay(
        recording_dir,
        args.drone,
        args.calibration.resolve(),
        args.frame_id,
        output_path,
        args.max_gap_s,
    )
    print(f"Saved visual estimates to {output_path}")


if __name__ == "__main__":
    main()
