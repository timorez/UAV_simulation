"""Attach a four-sided ArUco beacon cube above every Quadcopter in the scene."""

import argparse
import math
import re
import tempfile
from pathlib import Path

from coppeliasim_zmqremoteapi_client import RemoteAPIClient

from tools.add_aruco_markers import (
    PANEL_THICKNESS_M,
    PANEL_SCALE,
    _write_png,
    discover_drones,
    face_marker_ids,
    face_poses,
    make_marker_image,
)


BEACON_CUBE_ALIAS = "ArucoBeaconCube"
MARKER_ALIAS = re.compile(r"Aruco(?:Cube)?Marker_\d+")
FACE_CLEARANCE_M = 0.001


def cubical_beacon_poses(camera_quaternion, cube_side_m, drone_index):
    """Return cube orientation and four marker face poses in drone-local axes."""
    if not math.isfinite(cube_side_m) or cube_side_m <= 0:
        raise ValueError("cube_side_m must be finite and positive.")

    marker_ids = face_marker_ids(drone_index)
    camera_faces = face_poses(camera_quaternion, cube_side_m)
    front_position = camera_faces[0][1]
    front_norm = math.hypot(front_position[0], front_position[1])
    front_x = front_position[0] / front_norm
    front_y = front_position[1] / front_norm

    # Align the cube's local Y axis with the front camera's horizontal direction.
    cube_yaw = math.atan2(front_y, front_x) - math.pi / 2
    cube_quaternion = [
        0.0,
        0.0,
        math.sin(cube_yaw / 2),
        math.cos(cube_yaw / 2),
    ]
    face_offset = cube_side_m / 2 + PANEL_THICKNESS_M / 2 + FACE_CLEARANCE_M

    marker_faces = []
    for (face_name, marker_id), (_, direction, orientation) in zip(
        marker_ids, camera_faces
    ):
        norm = math.hypot(direction[0], direction[1])
        position = [
            float(direction[0] / norm * face_offset),
            float(direction[1] / norm * face_offset),
            0.0,
        ]
        marker_faces.append((face_name, marker_id, position, orientation))

    return cube_quaternion, marker_faces


def add_marker_cubes(sim, marker_size_m, height_m):
    """Create one cube body and four unique, textured marker faces per drone."""
    drone_entries = discover_drones(sim)
    scene_objects = sim.getObjectsInTree(sim.handle_scene, sim.handle_all, 0)
    panel_size_m = marker_size_m * PANEL_SCALE
    plans = []

    for drone_path, drone_index in drone_entries:
        drone_handle = sim.getObject(drone_path)
        camera_handle = sim.getObject(f"{drone_path}/visionSensor")
        camera_quaternion = sim.getObjectQuaternion(camera_handle, drone_handle)
        cube_quaternion, marker_faces = cubical_beacon_poses(
            camera_quaternion, panel_size_m, drone_index
        )
        plans.append(
            (drone_path, drone_handle, cube_quaternion, marker_faces)
        )

    drone_paths = {path for path, _ in drone_entries}
    old_objects = []
    for handle in scene_objects:
        alias = sim.getObjectAlias(handle, 1)
        parent_path, _, name = alias.rpartition("/")
        if parent_path in drone_paths and (
            name == BEACON_CUBE_ALIAS or MARKER_ALIAS.fullmatch(name)
            or re.fullmatch(r"ArucoMarker_\d+", name)
        ):
            old_objects.append(handle)

    created = []
    with tempfile.TemporaryDirectory(prefix="coppelia_aruco_cube_") as temp_dir:
        image_paths = {}
        for _, _, _, marker_faces in plans:
            for _, marker_id, _, _ in marker_faces:
                image_path = Path(temp_dir) / f"aruco_{marker_id}.png"
                _write_png(image_path, make_marker_image(marker_id))
                image_paths[marker_id] = image_path

        if old_objects:
            sim.removeObjects(old_objects)

        for drone_path, drone_handle, cube_quaternion, marker_faces in plans:
            cube = sim.createPrimitiveShape(
                sim.primitiveshape_cuboid,
                [panel_size_m, panel_size_m, panel_size_m],
                0,
            )
            sim.setObjectAlias(cube, BEACON_CUBE_ALIAS)
            sim.setObjectInt32Param(cube, sim.shapeintparam_respondable, 0)
            sim.setObjectParent(cube, drone_handle, True)
            sim.setObjectPosition(cube, drone_handle, [0.0, 0.0, height_m])
            sim.setObjectQuaternion(cube, drone_handle, cube_quaternion)

            for face_name, marker_id, position, orientation in marker_faces:
                marker, _, _ = sim.createTexture(
                    str(image_paths[marker_id]),
                    1 + 2,
                    [panel_size_m, panel_size_m],
                    None,
                    None,
                    0,
                    None,
                )
                sim.setObjectAlias(marker, f"ArucoCubeMarker_{marker_id}")
                sim.setObjectInt32Param(marker, sim.shapeintparam_respondable, 0)
                sim.setObjectParent(marker, drone_handle, True)
                sim.setObjectPosition(
                    marker,
                    drone_handle,
                    [position[0], position[1], height_m],
                )
                sim.setObjectQuaternion(marker, drone_handle, orientation)
                created.append((drone_path, face_name, marker_id))

    return created, len(old_objects)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--marker-size",
        type=float,
        default=0.24,
        help="Physical side of the black ArUco square in meters (default: 0.24).",
    )
    parser.add_argument(
        "--height",
        type=float,
        default=0.45,
        help="Beacon center height above the drone origin, in meters (default: 0.45).",
    )
    parser.add_argument(
        "--save-as",
        type=Path,
        help="Save the modified scene to a new file without overwriting existing files.",
    )
    args = parser.parse_args()
    if not math.isfinite(args.marker_size) or args.marker_size <= 0:
        parser.error("--marker-size must be finite and positive.")
    if not math.isfinite(args.height) or args.height <= 0:
        parser.error("--height must be finite and positive.")

    save_path = None
    if args.save_as is not None:
        save_path = args.save_as.resolve()
        if save_path.exists():
            raise FileExistsError(f"Refusing to overwrite existing scene: {save_path}")
        if not save_path.parent.is_dir():
            raise FileNotFoundError(f"Output directory does not exist: {save_path.parent}")

    sim = RemoteAPIClient().require("sim")
    if sim.getSimulationState() != sim.simulation_stopped:
        raise RuntimeError("Stop the CoppeliaSim simulation before adding marker cubes.")

    created, replaced = add_marker_cubes(sim, args.marker_size, args.height)
    for drone_path, face_name, marker_id in created:
        print(f"Created {face_name} face ID {marker_id} on {drone_path}.")
    if replaced:
        print(f"Replaced {replaced} existing marker cube/panel object(s).")

    if save_path is not None:
        sim.saveScene(str(save_path))
        print(f"Saved scene to {save_path}")
    elif created:
        print("Marker cubes exist in the open scene only; use --save-as to persist a scene copy.")


if __name__ == "__main__":
    main()
