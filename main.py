from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import os
import asyncio
import argparse
from datetime import datetime
import math
from pathlib import Path
import re
from time import monotonic

from modules import quadcopter
from modules import utils as utl
from modules.object_detector import YoloObjectDetector
from modules.simulation_recording import SimulationRecorder


client = RemoteAPIClient()
sim = client.require('sim')


def get_poi_positions():
    """Возвращает позиции POI в порядке их числовых индексов."""
    pois = []
    handles = sim.getObjectsInTree(sim.handle_scene, sim.object_shape_type, 0)
    for handle in handles:
        alias = sim.getObjectAlias(handle, 1).rsplit('/', 1)[-1]
        if not alias.startswith('POI_'):
            continue
        try:
            index = int(alias.split('_')[-1])
        except ValueError:
            continue
        pois.append((index, sim.getObjectPosition(handle, sim.handle_world)))
    return sorted(pois, key=lambda poi: poi[0])


def get_quadcopter_paths():
    """Return scene paths for root objects named Quadcopter or Quadcopter[index]."""
    handles = sim.getObjectsInTree(sim.handle_scene, sim.handle_all, 0)
    drones = []
    for handle in handles:
        alias = sim.getObjectAlias(handle, 1)
        name = alias.rsplit('/', 1)[-1]
        match = re.fullmatch(r'Quadcopter(?:\[(\d+)\])?', name)
        if match:
            index = int(match.group(1)) if match.group(1) is not None else -1
            drones.append((index, alias))
    return [alias for _, alias in sorted(drones)]


async def main():
    parser = argparse.ArgumentParser(description="Run the swarm simulation and record sensor data.")
    parser.add_argument("--recording-dir", type=Path)
    parser.add_argument(
        "--recording-rate",
        type=float,
        default=5.0,
        help="Target camera polling-cycle rate in Hz; actual per-camera rate depends on capture time.",
    )
    parser.add_argument(
        "--ins-recording-rate",
        type=float,
        default=10.0,
        help="Cached INS state log rate per drone in Hz.",
    )
    parser.add_argument("--duration", type=float, default=180.0, help="Simulation duration in seconds.")
    parser.add_argument("--model", type=Path, help="Optional Ultralytics YOLO .pt model.")
    parser.add_argument("--confidence", type=float, default=0.25, help="Minimum detection confidence.")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO inference image size.")
    args = parser.parse_args()
    if (not math.isfinite(args.recording_rate) or args.recording_rate <= 0
            or not math.isfinite(args.ins_recording_rate) or args.ins_recording_rate <= 0
            or not math.isfinite(args.duration) or args.duration <= 0
            or not math.isfinite(args.confidence) or not 0 <= args.confidence <= 1
            or args.imgsz <= 0):
        parser.error(
            "--recording-rate, --ins-recording-rate, and --duration must be finite and positive; "
            "--confidence must be between 0 and 1; --imgsz must be positive."
        )

    detector = YoloObjectDetector(
        args.model, confidence=args.confidence, image_size=args.imgsz
    ) if args.model is not None else None

    name = input('Введите имя сцены для загрузки: ')
    path = os.path.join(os.getcwd(), f'{name}.ttt')

    try:
        await utl.async_sim_call(sim.stopSimulation)
    except Exception:
        pass

    while await utl.async_sim_call(sim.getSimulationState) != sim.simulation_stopped:
         await asyncio.sleep(0.1)
         
    await utl.async_sim_call(sim.loadScene, path)

    targets_pool = [quadcopter.POI(_) for _ in await utl.async_sim_call(get_poi_positions)]
    drone_paths = await utl.async_sim_call(get_quadcopter_paths)
    if not drone_paths:
        raise RuntimeError("В загруженной сцене не найдено объектов Quadcopter.")
    all_drones = [
        quadcopter.Quadcopter(
            drone_path, targets_pool, sim, utl.async_sim_call, speed=25, rotation_speed=10
        )
        for drone_path in drone_paths
    ]
    for quad in all_drones:
        quad.set_network(all_drones)

    recording_dir = args.recording_dir
    if recording_dir is None:
        recording_dir = Path(__file__).with_name("recordings") / datetime.now().strftime("run-%Y%m%d-%H%M%S")
    recorder = SimulationRecorder(recording_dir)
    for quad in all_drones:
        quad.message_observer = recorder.record_message

    recording_task = None
    ins_recording_task = None
    started_drones = []
    try:
        await utl.async_sim_call(sim.startSimulation)
        for quad in all_drones:
            await quad.start()
            started_drones.append(quad)

        recording_task = asyncio.create_task(
            record_camera_streams(all_drones, recorder, args.recording_rate, detector),
            name="record-camera-streams",
        )
        ins_recording_task = asyncio.create_task(
            record_ins_states(all_drones, recorder, args.ins_recording_rate),
            name="record-ins-states",
        )
        completed, _ = await asyncio.wait(
            {recording_task, ins_recording_task},
            timeout=args.duration,
            return_when=asyncio.FIRST_EXCEPTION,
        )
        for task in completed:
            task.result()

    finally:
        try:
            recording_tasks = [
                task for task in (recording_task, ins_recording_task)
                if task is not None
            ]
            for task in recording_tasks:
                if not task.done():
                    task.cancel()
            if recording_tasks:
                await asyncio.gather(*recording_tasks, return_exceptions=True)
            await asyncio.gather(*(quad.stop() for quad in started_drones))
            await utl.async_sim_call(sim.stopSimulation)
        finally:
            recorder.close()


async def record_camera_streams(drones, recorder, rate_hz, detector=None):
    """Capture each camera and its world pose using one monotonic time base."""
    interval = 1.0 / rate_hz
    while True:
        cycle_started = monotonic()
        for index, drone in enumerate(drones):
            camera_matrix = await utl.async_sim_call(
                sim.getObjectMatrix, drone.front_camera, sim.handle_world
            )
            pose_time = monotonic()
            frame = await drone.get_camera_image()
            if frame is None:
                raise RuntimeError(f"Could not capture camera frame for drone {drone.handle}.")
            stream_name = f"quad{index}"
            frame_write_task = asyncio.create_task(
                asyncio.to_thread(
                    recorder.record_frame, stream_name, frame, camera_matrix, pose_time
                )
            )
            try:
                frame_record = await asyncio.shield(frame_write_task)
            except asyncio.CancelledError:
                await frame_write_task
                raise
            if detector is not None:
                detection_frame = recorder.prepare_frame(frame)
                detections = await asyncio.to_thread(detector.detect, detection_frame)
                recorder.record_detections(
                    stream_name,
                    frame_record,
                    detections,
                    detector.model_path,
                    detector.confidence,
                    detector.image_size,
                )
        await asyncio.sleep(max(0.0, interval - (monotonic() - cycle_started)))


async def record_ins_states(drones, recorder, rate_hz):
    """Log cached INS states without adding CoppeliaSim API calls."""
    interval = 1.0 / rate_hz
    while True:
        cycle_started = monotonic()
        for index, drone in enumerate(drones):
            recorder.record_ins_state(f"quad{index}", drone.get_ins_state())
        await asyncio.sleep(max(0.0, interval - (monotonic() - cycle_started)))


if __name__ == '__main__':
    asyncio.run(main())   