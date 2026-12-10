"""№6: преобразования между камерой и неподвижной мировой системой."""

import numpy as np


def validate_camera_pose(rotation_world_camera, camera_position_world):
    """R_wc вращает векторы ИЗ камеры В мир; c_w — оптический центр в мире."""
    rotation = np.asarray(rotation_world_camera, dtype=float)
    position = np.asarray(camera_position_world, dtype=float)
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(rotation), 1, atol=1e-7)):
        raise ValueError("R_wc должна быть конечной матрицей поворота 3 × 3, det=+1.")
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("c_w должен быть конечным вектором (3,) в метрах.")
    return rotation, position


def _points(points):
    points = np.asarray(points, dtype=float)
    if points.ndim not in (1, 2) or points.shape[-1] != 3 or not np.isfinite(points).all():
        raise ValueError("Нужны конечные точки (3,) или (N, 3).")
    return points


def camera_to_world(points_camera, rotation_world_camera, camera_position_world):
    """p_w = R_wc @ p_c + c_w. Массив точек хранится по строкам."""
    rotation, position = validate_camera_pose(rotation_world_camera, camera_position_world)
    return _points(points_camera) @ rotation.T + position


def world_to_camera(points_world, rotation_world_camera, camera_position_world):
    """p_c = R_wc.T @ (p_w - c_w)."""
    rotation, position = validate_camera_pose(rotation_world_camera, camera_position_world)
    return (_points(points_world) - position) @ rotation
