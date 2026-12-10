"""Задачи №3–4: обнаружение ArUco и положение центра маркера в системе камеры."""

import cv2
import numpy as np


DICTIONARY_ID = cv2.aruco.DICT_4X4_50


def marker_object_points(marker_size_m):
    """Углы внешней чёрной границы квадрата в метрах, центр — начало координат."""
    if not np.isfinite(marker_size_m) or marker_size_m <= 0:
        raise ValueError("Сторона маркера должна быть конечной и > 0 метров.")
    half = marker_size_m / 2
    # Порядок для IPPE_SQUARE: верхний левый, верхний правый, нижний правый, нижний левый.
    return np.array([[-half, half, 0], [half, half, 0],
                     [half, -half, 0], [-half, -half, 0]], dtype=np.float64)


def validate_camera(camera_matrix, distortion):
    camera_matrix = np.asarray(camera_matrix, dtype=np.float64)
    distortion = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if (camera_matrix.shape != (3, 3) or not np.isfinite(camera_matrix).all()
            or not np.allclose(camera_matrix[2], [0, 0, 1])
            or camera_matrix[0, 0] <= 0 or camera_matrix[1, 1] <= 0
            or not np.isclose(camera_matrix[0, 1], 0)
            or not np.isclose(camera_matrix[1, 0], 0)):
        raise ValueError("Нужна матрица камеры 3 × 3 с положительными fx, fy и нулевым skew.")
    if distortion.size not in (4, 5, 8, 12, 14) or not np.isfinite(distortion).all():
        raise ValueError("Нужны 4, 5, 8, 12 или 14 конечных коэффициентов дисторсии.")
    return camera_matrix, distortion


def detect_markers(image):
    """Все уникальные ID и набор дублированных ID; неоднозначные ID исключены."""
    if image is None or image.dtype != np.uint8 or image.ndim not in (2, 3):
        raise ValueError("Нужно непустое изображение uint8 в оттенках серого или BGR.")
    if image.size == 0 or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError("Нужно изображение с одним или тремя каналами.")
    dictionary = cv2.aruco.getPredefinedDictionary(DICTIONARY_ID)
    parameters = cv2.aruco.DetectorParameters()
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(image)
    found, duplicates = {}, set()
    if ids is not None:
        for marker_id, points in zip(ids.ravel(), corners):
            marker_id = int(marker_id)
            if marker_id in found:
                duplicates.add(marker_id)
            found[marker_id] = points.reshape(4, 2).astype(np.float64)
    for marker_id in duplicates:
        found.pop(marker_id)
    return found, duplicates


def detect_marker(image, marker_id=7):
    """Найти заданный ID из DICT_4X4_50. Вернуть углы (4, 2) или None.

    Это обнаружение маркера на соседе, а не распознавание силуэта БПЛА.
    Привязку ID к конкретному аппарату задаёт экспериментатор.
    """
    if not isinstance(marker_id, (int, np.integer)) or not 0 <= marker_id < 50:
        raise ValueError("ID для DICT_4X4_50 должен быть целым от 0 до 49.")
    found, duplicates = detect_markers(image)
    if marker_id in duplicates:
        raise ValueError("В кадре несколько одинаковых ID: нельзя однозначно выбрать соседа.")
    return found.get(marker_id)


def estimate_marker_pose(corners, marker_size_m, camera_matrix, distortion):
    """Оценить преобразование из системы маркера в систему камеры.

    Камера: x вправо, y вниз, z вперёд. tvec — положение ЦЕНТРА МАРКЕРА
    в метрах относительно оптического центра камеры. Расстояние = ||tvec||,
    а tvec[2] — глубина. Истинное положение на вход не подаётся.
    """
    object_points = marker_object_points(marker_size_m)
    camera_matrix, distortion = validate_camera(camera_matrix, distortion)
    corners = np.asarray(corners, dtype=np.float64)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        raise ValueError("Нужны четыре конечные пары пиксельных координат (4, 2).")
    contour = corners.astype(np.float32)
    if not cv2.isContourConvex(contour) or cv2.contourArea(contour) < 4:
        raise ValueError("Углы должны образовывать невырожденный выпуклый четырёхугольник.")

    # Плоский квадрат может давать два решения. Выбираем физически допустимое
    # с наименьшей ошибкой обратной проекции; это не устраняет неоднозначность
    # ориентации на шумных почти фронтальных кадрах.
    count, rotations, translations, _ = cv2.solvePnPGeneric(
        object_points, corners, camera_matrix, distortion,
        flags=cv2.SOLVEPNP_IPPE_SQUARE,
    )
    candidates = []
    for rvec, tvec in zip(rotations, translations):
        if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            continue
        rotation, _ = cv2.Rodrigues(rvec)
        camera_points = object_points @ rotation.T + tvec.reshape(3)
        if (camera_points[:, 2] <= 0).any():
            continue
        projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, distortion)
        error = float(np.sqrt(np.mean(np.sum((projected.reshape(4, 2) - corners)**2, axis=1))))
        candidates.append((error, rvec.reshape(3), tvec.reshape(3)))
    if not count or not candidates:
        raise ValueError("Не удалось получить положение маркера перед камерой.")
    candidates.sort(key=lambda candidate: candidate[0])
    error, rvec, tvec = candidates[0]
    return {
        "rvec": rvec, "tvec_m": tvec,
        "distance_m": float(np.linalg.norm(tvec)),
        "reprojection_rmse_px": error,
    }
