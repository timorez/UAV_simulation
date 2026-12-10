"""Подготовка к задаче №5: движение и оценка состояния на численных данных."""

import numpy as np


def _validate_times(times):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size < 2 or not np.isfinite(times).all():
        raise ValueError("Нужно хотя бы два конечных момента времени в массиве (T,).")
    if (np.diff(times) <= 0).any():
        raise ValueError("Моменты времени должны строго возрастать.")
    return times


def simulate_motion(initial_position, velocity, times):
    """Истинная траектория (T, 3): p(t) = p0 + v * (t - times[0]).

    Положение — в метрах, скорость — в м/с, время — в секундах.
    Оси системы координат неподвижны. Эти данные нужны для эксперимента
    и проверки качества; фильтр не получает истинные положение и скорость.
    """
    times = _validate_times(times)
    initial_position = np.asarray(initial_position, dtype=float)
    velocity = np.asarray(velocity, dtype=float)
    for vector in (initial_position, velocity):
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError("Положение и скорость должны быть конечными векторами (3,).")
    return initial_position + (times - times[0])[:, None] * velocity


def estimate_velocity(positions, times):
    """Средняя скорость на каждом интервале: (p[k] - p[k-1]) / dt.

    Результат имеет форму (T-1, 3). Для первой точки пары ещё нет.
    """
    times = _validate_times(times)
    positions = np.asarray(positions, dtype=float)
    if positions.shape != (times.size, 3) or not np.isfinite(positions).all():
        raise ValueError("Нужны конечные положения формы (T, 3).")
    return np.diff(positions, axis=0) / np.diff(times)[:, None]


def make_measurements(true_positions, noise_std=0.8, missing_indices=(), seed=42):
    """Добавить независимый нормальный шум к x, y, z; пропуски — строки NaN.

    noise_std — стандартное отклонение ошибки одной координаты в метрах.
    seed фиксирует случайные числа для воспроизводимости опыта.
    """
    true_positions = np.asarray(true_positions, dtype=float)
    if true_positions.ndim != 2 or true_positions.shape[1] != 3:
        raise ValueError("Траектория должна иметь форму (T, 3).")
    if not np.isfinite(true_positions).all():
        raise ValueError("Истинные координаты должны быть конечными.")
    if not np.isfinite(noise_std) or noise_std < 0:
        raise ValueError("Стандартное отклонение шума должно быть конечным и >= 0.")
    indices = np.asarray(list(missing_indices))
    if indices.size and (
        indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
        or (indices < 0).any() or (indices >= len(true_positions)).any()
    ):
        raise ValueError("Индексы пропусков должны указывать на строки траектории.")
    rng = np.random.default_rng(seed)
    measurements = true_positions + rng.normal(0, noise_std, true_positions.shape)
    if indices.size:
        measurements[indices] = np.nan
    return measurements


class PositionVelocityFilter:
    """Тот же Калман, но по одному наблюдению: подходит для чтения видео потоком."""

    def __init__(self, measurement_std=0.8, acceleration_std=0.15):
        if not np.isfinite(measurement_std) or measurement_std <= 0:
            raise ValueError("measurement_std должен быть конечным и > 0.")
        if not np.isfinite(acceleration_std) or acceleration_std < 0:
            raise ValueError("acceleration_std должен быть конечным и >= 0.")
        self.measurement_std = measurement_std
        self.acceleration_std = acceleration_std
        self.H = np.hstack((np.eye(3), np.zeros((3, 3))))
        self.R = np.eye(3) * measurement_std**2
        self.state = None
        self.P = None

    def step(self, measurement, dt):
        """measurement — вектор (3,) или None. Без первой точки оценки ещё нет."""
        if not np.isfinite(dt) or dt < 0 or (self.state is not None and dt == 0):
            raise ValueError("Интервал времени должен быть положительным после инициализации.")
        if measurement is not None:
            measurement = np.asarray(measurement, dtype=float)
            if measurement.shape != (3,) or not np.isfinite(measurement).all():
                raise ValueError("Нужны три конечные координаты или None.")
        if self.state is None:
            if measurement is not None:
                self.state = np.concatenate((measurement, np.zeros(3)))
                self.P = np.diag([self.measurement_std**2] * 3 + [5.0**2] * 3)
            return self.state

        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        G = np.vstack((np.eye(3) * dt**2 / 2, np.eye(3) * dt))
        Q = self.acceleration_std**2 * G @ G.T
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q
        if measurement is not None:
            innovation = measurement - self.H @ self.state
            S = self.H @ self.P @ self.H.T + self.R
            K = np.linalg.solve(S, self.H @ self.P).T
            self.state = self.state + K @ innovation
            correction = np.eye(6) - K @ self.H
            self.P = correction @ self.P @ correction.T + K @ self.R @ K.T
            self.P = (self.P + self.P.T) / 2
        return self.state


def kalman_filter(measurements, times, measurement_std=0.8, acceleration_std=0.15):
    """Оценить состояние [x, y, z, vx, vy, vz] только по измерениям и времени.

    Вернуть состояния (T, 6) и ковариации (T, 6, 6). Начальное положение
    берётся из первого наблюдения, скорость — нулевая с большой неопределённостью.
    До первого наблюдения результаты NaN. Полностью пропущенное наблюдение
    (три NaN) обрабатывается только прогнозом. Частичные пропуски запрещены.

    measurement_std (м) задаёт шум датчика. acceleration_std (м/с²) задаёт
    неопределённость модели: случайное постоянное ускорение на каждом интервале.
    Это причинный фильтр: будущие наблюдения не используются.
    """
    times = _validate_times(times)
    measurements = np.asarray(measurements, dtype=float)
    if measurements.shape != (times.size, 3):
        raise ValueError("Измерения должны иметь форму (T, 3).")
    valid = np.isfinite(measurements).all(axis=1)
    missing = np.isnan(measurements).all(axis=1)
    if not (valid | missing).all():
        raise ValueError("Наблюдение должно содержать три конечных числа или три NaN.")
    filter_state = PositionVelocityFilter(measurement_std, acceleration_std)
    states = np.full((len(times), 6), np.nan)
    covariances = np.full((len(times), 6, 6), np.nan)
    for k in range(len(times)):
        dt = times[k] - times[k - 1] if k else 0
        state = filter_state.step(measurements[k] if valid[k] else None, dt)
        if state is not None:
            states[k] = state
            covariances[k] = filter_state.P
    return states, covariances
