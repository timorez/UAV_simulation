"""Summarize simulation recordings as Markdown tables."""

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def _read_jsonl(path):
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{line_number}.") from error
    return rows


def _number(value, description):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{description} must be a finite number.") from error
    if not math.isfinite(number):
        raise ValueError(f"{description} must be a finite number.")
    return number


def _new_stream_summary():
    return {
        "frame_times": [],
        "state_frames": 0,
        "used": 0,
        "not_detected": 0,
        "predicted": 0,
        "lost": 0,
        "marker_ids": set(),
        "yolo_frames": 0,
        "yolo_objects": 0,
        "ins_log_rows": 0,
        "ins_sample_times": [],
        "ins_cache_ages": [],
        "messages": 0,
        "message_states": Counter(),
    }


def _csv_rows(path):
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def analyze_recording(recording_dir):
    """Collect compact counts and metrics from the available run output files."""
    recording_dir = Path(recording_dir)
    if not recording_dir.is_dir():
        raise FileNotFoundError(f"Recording directory not found: {recording_dir}")

    drone_dirs = sorted((recording_dir / "drones").glob("quad*"))
    if not drone_dirs:
        raise FileNotFoundError(
            f"No camera streams found under {recording_dir / 'drones'}."
        )

    streams = defaultdict(_new_stream_summary)
    for drone_dir in drone_dirs:
        stream_name = drone_dir.name
        summary = streams[stream_name]
        frame_path = drone_dir / "frames.jsonl"
        for row in _read_jsonl(frame_path):
            summary["frame_times"].append(
                _number(row.get("time_s"), f"{frame_path}: time_s")
            )

        states_path = drone_dir / "states.jsonl"
        for frame_states in _read_jsonl(states_path):
            if not isinstance(frame_states, list):
                raise ValueError(f"Expected a list of states in {states_path}.")
            summary["state_frames"] += 1
            for state in frame_states:
                if not isinstance(state, dict):
                    raise ValueError(f"Expected state objects in {states_path}.")
                observation = state.get("observation")
                status = state.get("status")
                if observation == "used":
                    summary["used"] += 1
                if observation == "not_detected":
                    summary["not_detected"] += 1
                if status == "PREDICTED":
                    summary["predicted"] += 1
                if status == "LOST":
                    summary["lost"] += 1
                if observation == "used" and state.get("id") is not None:
                    summary["marker_ids"].add(str(state["id"]))

    class_counts = Counter()
    class_confidences = defaultdict(list)
    class_stream_counts = defaultdict(Counter)
    yolo_settings = Counter()
    detections_path = recording_dir / "detections.jsonl"
    for row in _read_jsonl(detections_path):
        stream_name = str(row.get("stream", "unknown"))
        summary = streams[stream_name]
        summary["yolo_frames"] += 1
        model_name = str(row.get("model", "unknown")).replace("\\", "/").rsplit("/", 1)[-1]
        yolo_settings[(
            model_name,
            str(row.get("confidence_threshold", "-")),
            str(row.get("imgsz", "-")),
        )] += 1
        detections = row.get("detections", [])
        if not isinstance(detections, list):
            raise ValueError(f"Expected a detections list in {detections_path}.")
        for detection in detections:
            if not isinstance(detection, dict):
                raise ValueError(f"Expected detection objects in {detections_path}.")
            class_name = detection.get("class_name")
            if class_name is None:
                class_name = f"class_{detection.get('class_id', 'unknown')}"
            class_name = str(class_name)
            class_counts[class_name] += 1
            class_stream_counts[class_name][stream_name] += 1
            summary["yolo_objects"] += 1
            if detection.get("confidence") is not None:
                class_confidences[class_name].append(
                    _number(detection["confidence"], "YOLO confidence")
                )

    ins_path = recording_dir / "ins_states.jsonl"
    for row in _read_jsonl(ins_path):
        stream_name = str(row.get("stream", "unknown"))
        summary = streams[stream_name]
        summary["ins_log_rows"] += 1
        sample_time = _number(row.get("sample_time_s"), f"{ins_path}: sample_time_s")
        summary["ins_sample_times"].append(sample_time)
        if row.get("logged_at_s") is not None:
            logged_at = _number(row["logged_at_s"], f"{ins_path}: logged_at_s")
            summary["ins_cache_ages"].append(logged_at - sample_time)

    event_counts = Counter()
    event_states = defaultdict(Counter)
    events_path = recording_dir / "events.jsonl"
    for row in _read_jsonl(events_path):
        sender = str(row.get("sender", "unknown"))
        event_counts[sender] += 1
        event_states[sender][str(row.get("state", "unknown"))] += 1

    distance_path = recording_dir / "distance_comparison.csv"
    distance_groups = defaultdict(list)
    for row in _csv_rows(distance_path):
        key = (row.get("observer_stream", "unknown"), row.get("target_stream", "unknown"))
        distance_groups[key].append(row)

    return {
        "recording_dir": recording_dir.resolve(),
        "manifest_path": recording_dir / "recording.json",
        "manifest": (
            json.loads((recording_dir / "recording.json").read_text(encoding="utf-8"))
            if (recording_dir / "recording.json").is_file()
            else {}
        ),
        "streams": streams,
        "class_counts": class_counts,
        "class_confidences": class_confidences,
        "class_stream_counts": class_stream_counts,
        "yolo_settings": yolo_settings,
        "detections_file_found": detections_path.is_file(),
        "ins_file_found": ins_path.is_file(),
        "events_file_found": events_path.is_file(),
        "distance_file_found": distance_path.is_file(),
        "event_counts": event_counts,
        "event_states": event_states,
        "distance_groups": distance_groups,
    }


def _format_number(value, digits=2):
    if value is None:
        return "-"
    return f"{value:.{digits}f}"


def _markdown_table(headers, rows):
    if not rows:
        return "_Нет данных._"

    def cell(value):
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend(
        "| " + " | ".join(cell(value) for value in row) + " |"
        for row in rows
    )
    return "\n".join(lines)


def _mean(values):
    return statistics.mean(values) if values else None


def _median(values):
    return statistics.median(values) if values else None


def _distance_value(row, fields):
    for field in fields:
        if row.get(field) not in (None, ""):
            return _number(row[field], f"distance_comparison.csv: {field}")
    return None


def render_report(summary):
    streams = summary["streams"]
    output = [
        "# Отчёт по прогону",
        "",
        f"Каталог: `{summary['recording_dir']}`",
    ]
    manifest = summary["manifest"]
    if manifest:
        output.append(
            f"Формат записи: `{manifest.get('format_version', 'не указан')}`; "
            f"база времени: `{manifest.get('time_basis', 'не указана')}`."
        )

    camera_rows = []
    state_rows = []
    for name, data in sorted(streams.items()):
        frame_times = sorted(set(data["frame_times"]))
        frame_intervals = [
            right - left for left, right in zip(frame_times, frame_times[1:])
            if right > left
        ]
        median_interval = _median(frame_intervals)
        estimated_rate = 1.0 / median_interval if median_interval else None
        top_classes = sorted(
            (
                (class_name, count)
                for class_name, count in summary["class_counts"].items()
                if summary["class_stream_counts"][class_name][name]
            ),
            key=lambda item: (-summary["class_stream_counts"][item[0]][name], item[0]),
        )[:3]
        class_list = ", ".join(
            f"{class_name} ({summary['class_stream_counts'][class_name][name]})"
            for class_name, _ in top_classes
        ) or "-"
        camera_rows.append((
            name,
            len(data["frame_times"]),
            _format_number(median_interval),
            _format_number(estimated_rate),
            data["yolo_frames"],
            data["yolo_objects"],
            class_list,
        ))
        state_rows.append((
            name,
            data["state_frames"],
            len(data["marker_ids"]),
            data["used"],
            data["not_detected"],
            data["predicted"],
            data["lost"],
        ))

    output.extend([
        "",
        "## Камеры и YOLO по потокам",
        "",
        _markdown_table(
            ("Поток", "Кадры", "Медианный интервал, с", "Частота, Гц",
             "YOLO-кадры", "YOLO-объекты", "Частые классы"),
            camera_rows,
        ),
        "",
        "## ArUco replay по потокам",
        "",
        _markdown_table(
            ("Поток", "Replay-кадры", "Уникальных ID с наблюдением",
             "Использовано", "Не обнаружено", "Предсказано", "Потеряно"),
            state_rows,
        ),
    ])

    class_rows = []
    for class_name, count in sorted(
        summary["class_counts"].items(), key=lambda item: (-item[1], item[0])
    ):
        confidence = summary["class_confidences"][class_name]
        per_stream = ", ".join(
            f"{stream}: {amount}"
            for stream, amount in sorted(summary["class_stream_counts"][class_name].items())
        )
        class_rows.append((
            class_name,
            count,
            _format_number(_mean(confidence)),
            per_stream,
        ))
    output.extend([
        "",
        "## Детекции YOLO",
        "",
        (
            "\n".join((
                _markdown_table(
                    ("Модель", "Порог", "Размер inference", "Кадров"),
                    [
                        (model, confidence, image_size, frames)
                        for (model, confidence, image_size), frames
                        in sorted(summary["yolo_settings"].items())
                    ],
                ),
                "",
                _markdown_table(
                    ("Класс", "Количество", "Средняя уверенность", "По потокам"),
                    class_rows,
                ),
            ))
            if summary["detections_file_found"]
            else "`detections.jsonl` отсутствует — YOLO не записывался."
        ),
    ])

    ins_rows = []
    for name, data in sorted(streams.items()):
        times = sorted(set(data["ins_sample_times"]))
        intervals = [
            right - left for left, right in zip(times, times[1:]) if right > left
        ]
        time_span = f"{_format_number(times[0])} - {_format_number(times[-1])}" if times else "-"
        ins_rows.append((
            name,
            data["ins_log_rows"],
            len(times),
            data["ins_log_rows"] - len(times),
            time_span,
            _format_number(_median(intervals)),
            _format_number(_median(data["ins_cache_ages"])),
        ))
    output.extend([
        "",
        "## Записи ИНС",
        "",
        (
            _markdown_table(
                ("Поток", "Строк лога", "Уникальных sample_time", "Повторных снимков",
                 "Диапазон времени, с", "Медианный интервал, с",
                 "Медианный возраст кэша, с"),
                ins_rows,
            )
            if summary["ins_file_found"]
            else "`ins_states.jsonl` отсутствует."
        ),
    ])

    event_rows = [
        (
            sender,
            count,
            ", ".join(
                f"{state}: {amount}"
                for state, amount in sorted(summary["event_states"][sender].items())
            ),
        )
        for sender, count in sorted(summary["event_counts"].items())
    ]
    output.extend([
        "",
        "## Сообщения",
        "",
        (
            _markdown_table(("Handle отправителя", "Сообщений", "Состояния"), event_rows)
            if summary["events_file_found"]
            else "`events.jsonl` отсутствует."
        ),
    ])

    distance_rows = []
    for (observer, target), rows in sorted(summary["distance_groups"].items()):
        corrected_visual = [
            value for row in rows
            if (value := _distance_value(
                row, ("visual_camera_to_target_center_m", "visual_camera_to_marker_m")
            )) is not None
        ]
        ground_truth = [
            value for row in rows
            if (value := _distance_value(
                row, ("simulator_ground_truth_body_to_body_m",)
            )) is not None
        ]
        ground_truth_delta = [
            value for row in rows
            if (value := _distance_value(
                row,
                ("ground_truth_minus_height_corrected_visual_m",
                 "ground_truth_minus_visual_m"),
            )) is not None
        ]
        corrected_ins_delta = [
            value for row in rows
            if (value := _distance_value(
                row,
                ("sim_corrected_ins_minus_height_corrected_visual_m",
                 "sim_corrected_ins_minus_visual_m"),
            )) is not None
        ]
        raw_imu = [
            value for row in rows
            if (value := _distance_value(row, ("imu_body_to_body_m",))) is not None
        ]
        distance_rows.append((
            f"{observer} -> {target}",
            len(rows),
            _format_number(_mean(corrected_visual)),
            _format_number(_mean(ground_truth)),
            _format_number(_mean(ground_truth_delta), 3),
            _format_number(_mean([abs(value) for value in ground_truth_delta]), 3),
            _format_number(_mean([abs(value) for value in corrected_ins_delta]), 3),
            _format_number(_median(raw_imu)),
        ))
    output.extend([
        "",
        "## Сравнение дальностей",
        "",
        (
            _markdown_table(
                ("Пара", "Наблюдений", "Visual, м", "Ground truth, м",
                 "GT - visual, м", "GT MAE, м", "Коррект. INS MAE, м",
                 "Медиана raw IMU, м"),
                distance_rows,
            )
            if summary["distance_file_found"]
            else "`distance_comparison.csv` отсутствует — сравнение ещё не запускалось."
        ),
        "",
        "## Как читать результаты",
        "",
        "- `Использовано оценщиком` — состояния маркеров с `observation=used`; это не число кадров.",
        "- Повторные снимки ИНС — строки лога с уже существующим `sample_time_s`, а не новые измерения.",
        "- В сравнении дальностей visual начинается в оптическом центре камеры, а INS/ground truth — в начале координат корпуса; их разность включает смещение камеры.",
        "- `sim_corrected_ins_position_m` использует истинную позицию симулятора и не является независимой ИНС.",
        "- Для корректной интерпретации учитывайте, что средняя уверенность YOLO не равна точности классификации.",
    ])
    return "\n".join(output)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="Markdown report path (default: <recording-dir>/recording_report.md).",
    )
    args = parser.parse_args()

    recording_dir = args.recording_dir.resolve()
    output_path = (
        args.output.resolve()
        if args.output
        else recording_dir / "recording_report.md"
    )
    report = render_report(analyze_recording(recording_dir))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f"\nОтчёт сохранён: {output_path}")


if __name__ == "__main__":
    main()
