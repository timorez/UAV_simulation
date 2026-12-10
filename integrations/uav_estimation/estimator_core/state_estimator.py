"""№8–11: покадровый интерфейс оценки соседей без ввода-вывода."""

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import isfinite, pi, radians, sin
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike

from .geometry import validate_camera_pose
from .swarm_tracker import WorldMarkerTracker


def _number(value, name, *, nonnegative=False):
    if (isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value)
            or (nonnegative and value < 0)):
        requirement = "конечным числом >= 0" if nonnegative else "конечным числом"
        raise ValueError(f"{name} должно быть {requirement}.")
    return float(value)


@dataclass(frozen=True)
class CameraPose:
    """Поза оптического центра, время выборки и границы ошибок в момент выборки."""

    time_s: float
    rotation_world_camera: ArrayLike
    position_world_m: ArrayLike
    position_error_bound_m: float | None = None
    orientation_error_bound_deg: float | None = None


@dataclass(frozen=True)
class PoseQualityLimits:
    """Бюджет ошибки положения от своей позы и границы движения камеры."""

    position_budget_m: float
    camera_speed_bound_m_s: float
    camera_angular_speed_bound_deg_s: float

    def __post_init__(self):
        for name in ("position_budget_m", "camera_speed_bound_m_s", "camera_angular_speed_bound_deg_s"):
            value = _number(getattr(self, name), name, nonnegative=True)
            object.__setattr__(self, name, value)

    def error_bound_m(self, range_m, age_s, position_error_m, orientation_error_deg):
        angle = min(pi, radians(orientation_error_deg + self.camera_angular_speed_bound_deg_s * age_s))
        translation = position_error_m + self.camera_speed_bound_m_s * age_s
        return translation + 2 * range_m * sin(angle / 2)


@dataclass(frozen=True)
class NeighborState:
    """Состояние центра ArUco-маркера на время текущего кадра."""

    id: int
    time_s: float
    frame_id: str
    status: str
    position_m: tuple[float, float, float] | None
    distance_m: float | None
    velocity_m_s: tuple[float, float, float] | None
    observation_age_s: float | None
    segment: int
    observation: str
    pose_age_s: float
    pose_quality: str
    pose_error_bound_m: float | None

    def to_dict(self):
        """Запись для JSON. Отсутствующие значения сериализуются как null."""
        return asdict(self)


class NeighborStateEstimator:
    """Один экземпляр на один поток кадров и одну неподвижную систему координат."""

    def __init__(self, calibration, marker_sizes_m, *, frame_id, max_gap_s=0.5, pose_limits=None):
        if not isinstance(frame_id, str) or not frame_id.strip():
            raise ValueError("frame_id должен именовать неподвижную систему координат.")
        if not isinstance(calibration, Mapping):
            raise ValueError("Калибровка должна быть словарём параметров камеры.")
        if not isinstance(marker_sizes_m, Mapping):
            raise ValueError("Размеры маркеров задаются словарём ID → сторона в метрах.")
        if pose_limits is not None and not isinstance(pose_limits, PoseQualityLimits):
            raise ValueError("pose_limits должен быть PoseQualityLimits или None.")
        sizes = {}
        for marker_id, side in marker_sizes_m.items():
            if isinstance(marker_id, bool) or not isinstance(marker_id, Integral) or not 0 <= marker_id < 50:
                raise ValueError("ID должен быть целым от 0 до 49.")
            sizes[int(marker_id)] = _number(side, "Сторона маркера", nonnegative=True)
        try:
            width, height = calibration["image_size"]
            if any(isinstance(value, bool) or not isinstance(value, Integral) or value <= 0
                   for value in (width, height)):
                raise ValueError("image_size должно содержать положительные целые [ширина, высота].")
            self._tracker = WorldMarkerTracker(calibration, dict(sorted(sizes.items())),
                                               _number(max_gap_s, "max_gap_s", nonnegative=True))
        except KeyError as error:
            raise ValueError(f"В калибровке отсутствует {error.args[0]}.") from error
        except TypeError as error:
            raise ValueError("Некорректный формат калибровки.") from error
        self._tracker.matrix = self._tracker.matrix.copy()
        self._tracker.distortion = self._tracker.distortion.copy()
        self._frame_id = frame_id
        self._pose_limits = pose_limits

    def update(self, frame, time_s, camera_pose):
        """Вернуть tuple[NeighborState, ...], по одной записи на заданный ID."""
        time_s = _number(time_s, "Время кадра")
        if not isinstance(camera_pose, CameraPose):
            raise ValueError("Нужна собственная поза камеры CameraPose.")
        pose_age = time_s - _number(camera_pose.time_s, "Время позы")
        if not isfinite(pose_age) or pose_age < 0:
            raise ValueError("Время позы должно совпадать со временем кадра или предшествовать ему.")
        try:
            rotation, position = validate_camera_pose(camera_pose.rotation_world_camera, camera_pose.position_world_m)
        except TypeError as error:
            raise ValueError("Координаты и поворот камеры должны быть числами.") from error
        position_error = camera_pose.position_error_bound_m
        orientation_error = camera_pose.orientation_error_bound_deg
        if position_error is not None:
            position_error = _number(position_error, "Граница ошибки положения камеры", nonnegative=True)
        if orientation_error is not None:
            orientation_error = _number(orientation_error, "Граница ошибки ориентации камеры", nonnegative=True)

        def check_pose(range_m):
            if self._pose_limits is None:
                return "unchecked", None
            if position_error is None or orientation_error is None:
                return "unknown", None
            if range_m is None:
                return "no_range", None
            bound = self._pose_limits.error_bound_m(range_m, pose_age, position_error, orientation_error)
            if not isfinite(bound):
                return "exceeds_budget", None
            status = "within_budget" if bound <= self._pose_limits.position_budget_m else "exceeds_budget"
            return status, bound

        def accept_measurement(range_m):
            return check_pose(range_m)[0] == "within_budget"

        results = self._tracker.update(
            frame, time_s, rotation, position,
            accept_measurement=accept_measurement if self._pose_limits is not None else None,
        )
        neighbors = []
        for marker_id, result in results.items():
            state = result["state_world"]
            distance = result["distance_m"]
            raw_position = result["measured_camera_m"]
            raw_range = float(np.linalg.norm(raw_position)) if raw_position is not None else distance
            quality, bound = check_pose(raw_range)
            if (distance is not None and self._pose_limits is not None
                    and check_pose(distance)[0] != "within_budget"):
                distance = None
            neighbors.append(NeighborState(
                id=marker_id, time_s=time_s, frame_id=self._frame_id, status=result["mode"],
                position_m=tuple(map(float, state[:3])) if state is not None else None,
                distance_m=distance,
                velocity_m_s=tuple(map(float, state[3:])) if state is not None else None,
                observation_age_s=result["age_s"], segment=result["segment"],
                observation=result["observation_reason"], pose_age_s=pose_age,
                pose_quality=quality, pose_error_bound_m=bound,
            ))
        return tuple(neighbors)
