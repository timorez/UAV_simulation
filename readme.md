# UAV swarm simulation

Проект запускает рой коптеров в CoppeliaSim, записывает данные симуляции и
позволяет отдельно обработать камеры оценщиком из смежного проекта
`UAV_estimation`.

## Структура

- `main.py` — точка запуска симуляции.
- `modules/` — класс коптера, обнаружение объектов и запись данных.
- `tools/` — генерация сцен, тест сенсоров и добавление ArUco-маяков.
- `integrations/uav_estimation/` — адаптер replay, локальная копия runtime-кода
  оценщика, сравнение дальностей и профили калибровки.
- `tests/` — модульные тесты.
- `scenes/`, `models/` — сцены и модели CoppeliaSim.
- `recordings/` — локальные записи прогонов; не включаются в Git.

Replay и сравнение результатов работают из этой папки самостоятельно.
Необходимые модули оценщика находятся в
`integrations/uav_estimation/estimator_core/`; отдельный проект
`UAV_estimation` для запуска replay не требуется.

## Подготовка и запуск

Нужны Python, CoppeliaSim с включённым ZeroMQ Remote API Server и открытая
сессия симулятора. Из PowerShell в каталоге `uni_simulation` создайте окружение
и установите зависимости:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Запустите симуляцию:

```powershell
.\.venv\Scripts\python.exe .\main.py `
  --recording-dir recordings\aruco_cube_test `
  --recording-rate 5 --ins-recording-rate 10 --duration 180
```

При запросе сцены укажите путь относительно каталога проекта без расширения,
например `scenes\integration_test_aruco_cubes_024`. Каталог записи должен быть
новым. `--recording-rate` задаёт темп обхода камер, а не гарантированную
частоту каждого потока. `--ins-recording-rate` задаёт частоту записи
закэшированного состояния ИНС; новые измерения датчиков этим параметром не
создаются.

Запись содержит `recording.json`, `events.jsonl`, `ins_states.jsonl` и папку
`drones\quadN` с кадрами и матрицами камер. Если выполнить replay, там же
появится `states.jsonl`.

Для включения YOLO укажите файл весов:

```powershell
.\.venv\Scripts\python.exe .\main.py `
  --recording-dir recordings\yolo_run `
  --model D:\models\best.pt --confidence 0.25 --imgsz 640
```

Результаты YOLO записываются в `detections.jsonl`. Без `--model` обнаружение
объектов выключено.

## Сцены и маркеры

Чтобы добавить четыре видимых сбоку маркера на каждый коптер, откройте нужную
сцену в CoppeliaSim, остановите симуляцию и запустите из корня проекта:

```powershell
.\.venv\Scripts\python.exe -m tools.add_aruco_cubes `
  --marker-size 0.24 --height 0.5 `
  --save-as .\scenes\my_aruco_scene.ttt
```

Скрипт сохраняет новую сцену и не перезаписывает существующий файл. Высота
`--height` задаёт положение центра маяка над началом координат коптера. Для
плоских панелей вместо куба используйте `tools.add_aruco_markers`. Для генерации
сцены с препятствиями предназначен `tools.scene_generator`; он работает с
текущей сценой CoppeliaSim.

## Replay ArUco-оценщика

Replay запускается из окружения `uni_simulation`. Например, для четырёх
потоков:

```powershell
$recording = 'recordings\aruco_cube_test'
$calibration = '.\integrations\uav_estimation\camera-coppelia-256-024-4drones.json'
foreach ($drone in 'quad0', 'quad1', 'quad2', 'quad3') {
  & '.\.venv\Scripts\python.exe' `
    '.\integrations\uav_estimation\replay_estimation.py' `
    --recording-dir $recording --drone $drone --calibration $calibration
}
```

Встроенные калибровки рассчитаны на кадр 256×256. Файлы `camera-coppelia-256`
и `camera-coppelia-256-012` рассчитаны на ID 0–7, варианты `*-4drones` — на
ID 0–15. Профили `*-012*` соответствуют маркерам 0,12 м, остальные —
0,24 м. Для другой камеры, разрешения, модели или размера маркера требуется
подходящая калибровка. Параметры `camera_to_sensor_rotation` и
`optical_center_in_sensor_m` должны соответствовать реальной конфигурации
сенсора.

`--max-gap-s` позволяет сохранять трек при более длинном перерыве между
наблюдениями, но не создаёт новых измерений и может ухудшить оценку скорости.
Оценщик распознаёт ArUco, а не выходы YOLO; для replay необходимы видимые
маркеры.

## Сравнение дальностей

После replay выполните:

```powershell
.\.venv\Scripts\python.exe `
  .\integrations\uav_estimation\compare_ins_estimation.py `
  --recording-dir recordings\aruco_cube_test
```

CSV `distance_comparison.csv` создаётся в каталоге записи. По умолчанию скрипт
учитывает, что маркер находится на 0,5 м выше центра целевого коптера:
корректирует мировую координату маркера по оси Z и заново вычисляет дальность.
Для другой высоты используйте `--marker-height-offset-m`; для другой камеры —
`--calibration`.

Скорректированная визуальная дальность всё ещё измеряется от оптического
центра камеры наблюдателя, тогда как INS сравнивает начала координат корпусов.
Кроме того, `sim_corrected_ins_position_m` использует истинную позицию
симулятора и не является независимой оценкой навигации. Учитывайте эти
ограничения при интерпретации CSV.

## Сводный отчёт по записи

Чтобы свести доступные результаты прогона в Markdown-таблицы, выполните:

```powershell
.\.venv\Scripts\python.exe .\tools\report_recording.py `
  --recording-dir recordings\aruco_cube_test
```

Скрипт собирает статистику кадров, состояний ArUco-оценщика, детекций YOLO,
сэмплов ИНС, сообщений и сравнения дальностей. Отсутствующие необязательные
файлы отмечаются в отчёте; сами кадры и JSONL-файлы не изменяются.
`recording_report.md` сохраняется в каталоге прогона. Другой путь можно задать
через `--output`.

## Тесты

Из корня проекта запустите:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -t .
```

Тесты не требуют подключения к CoppeliaSim.
