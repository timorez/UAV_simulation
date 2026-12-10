"""№6–7: известная собственная поза камеры и независимые треки по ArUco ID."""

import numpy as np

from .geometry import camera_to_world, validate_camera_pose, world_to_camera
from .tracking import PositionVelocityFilter
from .vision import detect_markers, estimate_marker_pose, marker_object_points, validate_camera


class WorldMarkerTracker:
    """Вход: кадр, время и синхронная собственная поза камеры R_wc, c_w.

    Нет входа с истинными положениями соседей. Собственная поза считается
    точной и заданной отдельно; оценка собственной навигации здесь не решается.
    """

    def __init__(self, calibration, marker_sizes, max_gap=0.5):
        self.matrix, self.distortion = validate_camera(calibration["camera_matrix"], calibration["distortion"])
        self.image_size = list(calibration["image_size"])
        if calibration["dictionary"] != "DICT_4X4_50":
            raise ValueError("Нужен словарь DICT_4X4_50.")
        if not marker_sizes:
            raise ValueError("Задайте ID и физические размеры маркеров.")
        for marker_id, side in marker_sizes.items():
            if not isinstance(marker_id, int) or not 0 <= marker_id < 50:
                raise ValueError("ID должен быть целым от 0 до 49.")
            marker_object_points(side)
        if not np.isfinite(max_gap) or max_gap < 0:
            raise ValueError("max_gap должен быть конечным и >= 0.")
        self.marker_sizes = dict(marker_sizes)
        self.max_gap = max_gap
        self.last_time = None
        self.tracks = {marker_id: {"filter": PositionVelocityFilter(0.01, 0.03),
                                  "last_seen": None, "segment": 0} for marker_id in marker_sizes}

    def update(self, frame, time_s, rotation_world_camera, camera_position_world, *, accept_measurement=None):
        """accept_measurement, если задан, решает по дальности, использовать ли PnP."""
        rotation, camera_position = validate_camera_pose(rotation_world_camera, camera_position_world)
        if not np.isfinite(time_s) or (self.last_time is not None and time_s <= self.last_time):
            raise ValueError("Время должно строго возрастать.")
        dt = time_s - self.last_time if self.last_time is not None else 0
        if not np.isfinite(dt):
            raise ValueError("Интервал между кадрами должен быть конечным.")
        if not isinstance(frame, np.ndarray) or list(frame.shape[1::-1]) != self.image_size:
            raise ValueError("Разрешение кадра не совпадает с калибровкой.")
        found, duplicates = detect_markers(frame)
        measurements, world_measurements, reasons = {}, {}, {}
        for marker_id, side in self.marker_sizes.items():
            if marker_id not in found:
                reasons[marker_id] = "duplicate_id" if marker_id in duplicates else "not_detected"
                continue
            try:
                pose = estimate_marker_pose(found[marker_id], side, self.matrix, self.distortion)
            except ValueError:
                reasons[marker_id] = "pnp_failed"
                continue
            measurements[marker_id] = pose
            if accept_measurement is not None and not accept_measurement(pose["distance_m"]):
                reasons[marker_id] = "camera_pose_rejected"
                continue
            world_measurements[marker_id] = camera_to_world(pose["tvec_m"], rotation, camera_position)
            reasons[marker_id] = "used"

        results = {}
        for marker_id, track in self.tracks.items():
            pose = measurements.get(marker_id)
            measured_camera = pose["tvec_m"] if pose else None
            measured_world = world_measurements.get(marker_id)
            age = time_s - track["last_seen"] if track["last_seen"] is not None else None
            if age is not None and age > self.max_gap + 1e-9:
                track["filter"] = PositionVelocityFilter(0.01, 0.03)
            starting = track["filter"].state is None
            state = track["filter"].step(measured_world, dt)
            if measured_world is not None:
                if starting:
                    track["segment"] += 1
                    mode = "INITIALIZATION" if track["segment"] == 1 else "REINITIALIZED"
                else:
                    mode = "OBSERVED"
                track["last_seen"], age = time_s, 0.0
            elif state is not None:
                mode = "PREDICTED"
            else:
                mode = "WAITING" if track["last_seen"] is None else "LOST"
            estimated_camera = world_to_camera(state[:3], rotation, camera_position) if state is not None else None
            results[marker_id] = {
                "mode": mode, "age_s": age, "segment": track["segment"],
                "state_world": state.copy() if state is not None else None,
                "estimated_camera_m": estimated_camera,
                "distance_m": float(np.linalg.norm(estimated_camera)) if state is not None else None,
                "measured_camera_m": measured_camera, "measured_world_m": measured_world,
                "corners": found.get(marker_id) if pose else None,
                "ambiguous_id": marker_id in duplicates,
                "observation_reason": reasons[marker_id],
            }
        self.last_time = time_s
        return results
