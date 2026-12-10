"""Compare INS body ranges with marker-height-corrected visual ranges."""

import argparse
import csv
import json
import math
from collections import defaultdict
from numbers import Integral
from pathlib import Path


INS_POSITION_FIELDS = (
    "imu_integrated_position_m",
    "sim_corrected_ins_position_m",
    "simulator_ground_truth_position_m",
)
DEFAULT_CALIBRATION = (
    Path(__file__).resolve().with_name("camera-coppelia-256-024-4drones.json")
)
CSV_FIELDS = (
    "time_s",
    "observer_stream",
    "target_stream",
    "marker_id",
    "visual_camera_to_marker_m",
    "visual_camera_to_target_center_m",
    "marker_height_offset_m",
    "imu_body_to_body_m",
    "sim_corrected_ins_body_to_body_m",
    "simulator_ground_truth_body_to_body_m",
    "imu_minus_visual_m",
    "sim_corrected_ins_minus_visual_m",
    "ground_truth_minus_visual_m",
    "imu_minus_height_corrected_visual_m",
    "sim_corrected_ins_minus_height_corrected_visual_m",
    "ground_truth_minus_height_corrected_visual_m",
)


def _read_jsonl(path):
    with path.open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def _distance(left, right):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def load_optical_center(calibration_path):
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    optical_center = calibration.get("optical_center_in_sensor_m")
    if (not isinstance(optical_center, list) or len(optical_center) != 3
            or not all(math.isfinite(float(value)) for value in optical_center)):
        raise ValueError(
            "Calibration optical_center_in_sensor_m must contain three finite coordinates."
        )
    return tuple(float(value) for value in optical_center)


def load_camera_positions(frames_path, optical_center_in_sensor):
    positions = {}
    for frame in _read_jsonl(frames_path):
        time_s = float(frame["time_s"])
        matrix = frame["camera_matrix"]
        if (not math.isfinite(time_s) or len(matrix) != 12
                or not all(math.isfinite(float(value)) for value in matrix)):
            raise ValueError(f"Invalid frame pose in {frames_path}.")
        # camera_matrix is a row-major 3x4 sensor-to-world transform.
        positions[time_s] = tuple(
            float(matrix[row * 4 + 3]) + sum(
                float(matrix[row * 4 + column]) * optical_center_in_sensor[column]
                for column in range(3)
            )
            for row in range(3)
        )
    return positions


def interpolate_position(samples, field, time_s, max_gap_s):
    """Interpolate a position only when two timestamped samples bracket the query."""
    by_time = {}
    for sample in samples:
        sample_time = float(sample["sample_time_s"])
        if not math.isfinite(sample_time):
            raise ValueError("INS sample_time_s must be finite.")
        position = sample[field]
        if (len(position) != 3
                or not all(math.isfinite(float(value)) for value in position)):
            raise ValueError(f"{field} must contain three finite coordinates.")
        by_time[sample_time] = tuple(float(value) for value in position)

    times = sorted(by_time)
    if not times or time_s < times[0] or time_s > times[-1]:
        return None

    right_index = next(
        (index for index, sample_time in enumerate(times) if sample_time >= time_s),
        None,
    )
    if right_index is None:
        return None
    right_time = times[right_index]
    if right_time == time_s:
        return by_time[right_time]
    if right_index == 0:
        return None

    left_time = times[right_index - 1]
    gap = right_time - left_time
    if gap <= 0 or gap > max_gap_s:
        return None
    fraction = (time_s - left_time) / gap
    left_position = by_time[left_time]
    right_position = by_time[right_time]
    return tuple(
        left + fraction * (right - left)
        for left, right in zip(left_position, right_position)
    )


def compare_recording(
    recording_dir,
    max_ins_gap_s=2.0,
    markers_per_drone=4,
    marker_height_offset_m=0.5,
    calibration_path=DEFAULT_CALIBRATION,
):
    """Return matched visual observations and counts of unmatched cases."""
    if not math.isfinite(max_ins_gap_s) or max_ins_gap_s <= 0:
        raise ValueError("max_ins_gap_s must be finite and positive.")
    if not math.isfinite(marker_height_offset_m) or marker_height_offset_m < 0:
        raise ValueError("marker_height_offset_m must be finite and non-negative.")
    if (isinstance(markers_per_drone, bool)
            or not isinstance(markers_per_drone, Integral)
            or markers_per_drone <= 0):
        raise ValueError("markers_per_drone must be a positive integer.")

    ins_path = recording_dir / "ins_states.jsonl"
    if not ins_path.is_file():
        raise FileNotFoundError(f"INS log not found: {ins_path}")

    ins_by_stream = defaultdict(list)
    for sample in _read_jsonl(ins_path):
        if sample.get("frame_id") != "coppelia_world":
            raise ValueError(
                f"Unsupported INS frame in {ins_path}: {sample.get('frame_id')!r}"
            )
        ins_by_stream[sample["stream"]].append(sample)
    optical_center_in_sensor = load_optical_center(calibration_path)

    observations = []
    counts = {
        "visual_observations": 0,
        "matched": 0,
        "skipped_self_marker": 0,
        "skipped_missing_target_stream": 0,
        "skipped_ins_coverage": 0,
    }

    for observer_dir in sorted((recording_dir / "drones").glob("quad*")):
        states_path = observer_dir / "states.jsonl"
        if not states_path.is_file():
            continue
        observer_stream = observer_dir.name
        frames_path = observer_dir / "frames.jsonl"
        if not frames_path.is_file():
            raise FileNotFoundError(f"Camera frames not found: {frames_path}")
        camera_positions = load_camera_positions(
            frames_path, optical_center_in_sensor
        )
        for frame_states in _read_jsonl(states_path):
            for state in frame_states:
                if state.get("observation") != "used" or state.get("distance_m") is None:
                    continue
                if state.get("frame_id") != "coppelia_world":
                    raise ValueError(
                        f"Unsupported estimator frame: {state.get('frame_id')!r}"
                    )
                counts["visual_observations"] += 1
                marker_id = int(state["id"])
                target_stream = f"quad{marker_id // markers_per_drone}"
                if target_stream == observer_stream:
                    counts["skipped_self_marker"] += 1
                    continue
                if target_stream not in ins_by_stream:
                    counts["skipped_missing_target_stream"] += 1
                    continue

                time_s = float(state["time_s"])
                if not math.isfinite(time_s):
                    raise ValueError("Estimator state time_s must be finite.")
                camera_position = camera_positions.get(time_s)
                if camera_position is None:
                    raise ValueError(
                        f"No camera pose matches estimator state at {time_s} s "
                        f"in {frames_path}."
                    )
                marker_position = state["position_m"]
                if (not isinstance(marker_position, list) or len(marker_position) != 3
                        or not all(math.isfinite(float(value)) for value in marker_position)):
                    raise ValueError(
                        f"Invalid marker world position at {time_s} s."
                    )
                target_center_position = (
                    float(marker_position[0]),
                    float(marker_position[1]),
                    float(marker_position[2]) - marker_height_offset_m,
                )
                corrected_visual_distance = _distance(
                    camera_position, target_center_position
                )
                observer_samples = ins_by_stream.get(observer_stream, ())
                target_samples = ins_by_stream[target_stream]
                positions = {}
                for field in INS_POSITION_FIELDS:
                    observer_position = interpolate_position(
                        observer_samples, field, time_s, max_ins_gap_s
                    )
                    target_position = interpolate_position(
                        target_samples, field, time_s, max_ins_gap_s
                    )
                    if observer_position is None or target_position is None:
                        break
                    positions[field] = _distance(observer_position, target_position)
                if len(positions) != len(INS_POSITION_FIELDS):
                    counts["skipped_ins_coverage"] += 1
                    continue

                visual_distance = float(state["distance_m"])
                if not math.isfinite(visual_distance) or visual_distance < 0:
                    raise ValueError(
                        f"Invalid visual distance for marker {marker_id} at {time_s} s."
                    )
                observations.append({
                    "time_s": time_s,
                    "observer_stream": observer_stream,
                    "target_stream": target_stream,
                    "marker_id": marker_id,
                    "visual_camera_to_marker_m": visual_distance,
                    "visual_camera_to_target_center_m": corrected_visual_distance,
                    "marker_height_offset_m": marker_height_offset_m,
                    "imu_body_to_body_m": positions["imu_integrated_position_m"],
                    "sim_corrected_ins_body_to_body_m": positions[
                        "sim_corrected_ins_position_m"
                    ],
                    "simulator_ground_truth_body_to_body_m": positions[
                        "simulator_ground_truth_position_m"
                    ],
                    "imu_minus_visual_m": (
                        positions["imu_integrated_position_m"] - visual_distance
                    ),
                    "sim_corrected_ins_minus_visual_m": (
                        positions["sim_corrected_ins_position_m"] - visual_distance
                    ),
                    "ground_truth_minus_visual_m": (
                        positions["simulator_ground_truth_position_m"] - visual_distance
                    ),
                    "imu_minus_height_corrected_visual_m": (
                        positions["imu_integrated_position_m"] - corrected_visual_distance
                    ),
                    "sim_corrected_ins_minus_height_corrected_visual_m": (
                        positions["sim_corrected_ins_position_m"] - corrected_visual_distance
                    ),
                    "ground_truth_minus_height_corrected_visual_m": (
                        positions["simulator_ground_truth_position_m"] - corrected_visual_distance
                    ),
                })
                counts["matched"] += 1

    if not any((recording_dir / "drones").glob("quad*/states.jsonl")):
        raise FileNotFoundError(f"No estimator states.jsonl files found in {recording_dir}.")
    return observations, counts


def write_comparison_csv(path, observations):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(observations)


def print_summary(observations, counts, output_path):
    print(f"Saved comparison rows: {len(observations)} -> {output_path}")
    print(
        "Visual observations: {visual_observations}; matched: {matched}; "
        "skipped (self ID): {skipped_self_marker}; skipped (no target INS): "
        "{skipped_missing_target_stream}; skipped (INS time coverage): "
        "{skipped_ins_coverage}".format(**counts)
    )
    if not observations:
        return

    groups = defaultdict(list)
    for row in observations:
        groups[(row["observer_stream"], row["target_stream"])].append(row)
    for (observer, target), rows in sorted(groups.items()):
        visual_mean = sum(
            row["visual_camera_to_marker_m"] for row in rows
        ) / len(rows)
        corrected_visual_mean = sum(
            row["visual_camera_to_target_center_m"] for row in rows
        ) / len(rows)
        imu_mae = sum(
            abs(row["imu_minus_height_corrected_visual_m"]) for row in rows
        ) / len(rows)
        corrected_mae = sum(
            abs(row["sim_corrected_ins_minus_height_corrected_visual_m"])
            for row in rows
        ) / len(rows)
        ground_truth_mae = sum(
            abs(row["ground_truth_minus_height_corrected_visual_m"])
            for row in rows
        ) / len(rows)
        print(
            f"{observer} -> {target}: n={len(rows)}, visual camera-marker="
            f"{visual_mean:.3f} m, height-corrected camera-target-center="
            f"{corrected_visual_mean:.3f} m; "
            f"raw IMU body-body="
            f"{sum(row['imu_body_to_body_m'] for row in rows) / len(rows):.3f} m "
            f"(mean delta vs corrected visual "
            f"{sum(row['imu_minus_height_corrected_visual_m'] for row in rows) / len(rows):+.3f} m); "
            f"corrected INS body-body="
            f"{sum(row['sim_corrected_ins_body_to_body_m'] for row in rows) / len(rows):.3f} m "
            f"(mean delta vs corrected visual "
            f"{sum(row['sim_corrected_ins_minus_height_corrected_visual_m'] for row in rows) / len(rows):+.3f} m); "
            f"simulator truth body-body="
            f"{sum(row['simulator_ground_truth_body_to_body_m'] for row in rows) / len(rows):.3f} m "
            f"(mean delta vs corrected visual "
            f"{sum(row['ground_truth_minus_height_corrected_visual_m'] for row in rows) / len(rows):+.3f} m, "
            f"mean absolute delta {ground_truth_mae:.3f} m); "
            f"mean absolute deltas IMU/corrected INS="
            f"{imu_mae:.3f}/{corrected_mae:.3f} m"
        )
    print(
        "Note: height-corrected visual ranges are camera optical center -> target "
        "drone center (marker world Z minus the configured offset); INS ranges are "
        "drone body origin -> body origin, so the observer camera offset remains."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="CSV output path (default: <recording-dir>/distance_comparison.csv).",
    )
    parser.add_argument(
        "--max-ins-gap-s",
        type=float,
        default=2.0,
        help="Largest INS sample interval allowed for interpolation.",
    )
    parser.add_argument(
        "--markers-per-drone",
        type=int,
        default=4,
        help="Marker ID mapping is drone_index * this value + face_index.",
    )
    parser.add_argument(
        "--marker-height-offset-m",
        type=float,
        default=0.5,
        help="Marker height above the target drone center along world +Z (default: 0.5).",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION,
        help="Calibration JSON used to locate the camera optical center.",
    )
    args = parser.parse_args()

    recording_dir = args.recording_dir.resolve()
    output_path = args.output.resolve() if args.output else recording_dir / "distance_comparison.csv"
    observations, counts = compare_recording(
        recording_dir,
        args.max_ins_gap_s,
        args.markers_per_drone,
        args.marker_height_offset_m,
        args.calibration.resolve(),
    )
    write_comparison_csv(output_path, observations)
    print_summary(observations, counts, output_path)


if __name__ == "__main__":
    main()
