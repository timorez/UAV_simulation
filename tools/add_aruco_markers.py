"""Attach unique, camera-facing ArUco panels above Quadcopter objects."""

import argparse
import math
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
from coppeliasim_zmqremoteapi_client import RemoteAPIClient


DRONE_NAME = re.compile(r"Quadcopter(?:\[(\d+)\])?")
MARKER_PIXELS = 600
QUIET_ZONE_PIXELS = 60
PANEL_SCALE = (MARKER_PIXELS + 2 * QUIET_ZONE_PIXELS) / MARKER_PIXELS
PANEL_THICKNESS_M = 0.002
FACE_NAMES = ("front", "right", "back", "left")


def discover_drones(sim):
    """Return (scene path, drone index) pairs, using indexed aliases when present."""
    indexed = []
    unindexed = []
    for handle in sim.getObjectsInTree(sim.handle_scene, sim.handle_all, 0):
        path = sim.getObjectAlias(handle, 1)
        match = DRONE_NAME.fullmatch(path.rsplit("/", 1)[-1])
        if match is None:
            continue
        if match.group(1) is None:
            unindexed.append(path)
        else:
            drone_index = int(match.group(1))
            if drone_index >= 12:
                raise ValueError(
                    f"{path}: four distinct face IDs require a drone index from 0 to 11."
                )
            indexed.append((path, drone_index))

    used_indices = {drone_index for _, drone_index in indexed}
    if len(used_indices) != len(indexed):
        raise ValueError("Several Quadcopter objects map to the same scene index.")

    for path in sorted(unindexed):
        drone_index = next(
            (candidate for candidate in range(12) if candidate not in used_indices), None
        )
        if drone_index is None:
            raise ValueError("DICT_4X4_50 supports at most 12 four-sided drone markers.")
        indexed.append((path, drone_index))
        used_indices.add(drone_index)

    if not indexed:
        raise RuntimeError("No scene objects named Quadcopter or Quadcopter[index] were found.")
    return sorted(indexed, key=lambda item: item[1])


def face_marker_ids(drone_index):
    """Assign a unique ArUco ID to each of the four vertical faces."""
    first_id = drone_index * len(FACE_NAMES)
    ids = tuple(first_id + offset for offset in range(len(FACE_NAMES)))
    if ids[-1] >= 50:
        raise ValueError("Four face IDs per drone exceed the DICT_4X4_50 ID range.")
    return tuple(zip(FACE_NAMES, ids))


def _quaternion_multiply(left, right):
    lx, ly, lz, lw = left
    rx, ry, rz, rw = right
    return np.array([
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
        lw * rw - lx * rx - ly * ry - lz * rz,
    ])


def _rotate_vector(quaternion, vector):
    q = np.asarray(quaternion, dtype=float)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise ValueError("Camera quaternion must contain four finite values.")
    norm = np.linalg.norm(q)
    if norm <= 0:
        raise ValueError("Camera quaternion must be non-zero.")
    q = q / norm
    vector_q = np.array([*vector, 0.0])
    conjugate = np.array([-q[0], -q[1], -q[2], q[3]])
    return _quaternion_multiply(_quaternion_multiply(q, vector_q), conjugate)[:3]


def face_poses(camera_quaternion, panel_size_m):
    """Return each face's radial position and orientation in drone-local axes."""
    forward = _rotate_vector(camera_quaternion, [0.0, 0.0, 1.0])
    forward[2] = 0.0
    forward_norm = np.linalg.norm(forward)
    if forward_norm < 1e-6:
        raise ValueError("The front camera must point horizontally to orient side markers.")
    forward /= forward_norm
    right = np.array([-forward[1], forward[0], 0.0])
    directions = (forward, right, -forward, -right)
    radius = panel_size_m / 2 + PANEL_THICKNESS_M / 2 + 0.005
    poses = []
    for face_index, (name, direction) in enumerate(zip(FACE_NAMES, directions)):
        angle = face_index * math.pi / 2
        yaw = np.array([0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)])
        orientation = _quaternion_multiply(yaw, camera_quaternion).tolist()
        position = [float(radius * direction[0]), float(radius * direction[1]), 0.0]
        poses.append((name, position, orientation))
    return poses


def make_marker_image(marker_id):
    """Return an ArUco image with a white quiet zone around the measured square."""
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("This OpenCV build has no ArUco module; install opencv-contrib-python.")
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, MARKER_PIXELS)
    image = np.full(
        (MARKER_PIXELS + 2 * QUIET_ZONE_PIXELS,) * 2, 255, dtype=np.uint8
    )
    image[
        QUIET_ZONE_PIXELS:QUIET_ZONE_PIXELS + MARKER_PIXELS,
        QUIET_ZONE_PIXELS:QUIET_ZONE_PIXELS + MARKER_PIXELS,
    ] = marker
    return image


def _write_png(path, image):
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise OSError(f"Could not encode ArUco marker image: {path}")
    path.write_bytes(encoded.tobytes())


def add_markers(sim, marker_size_m, height_m):
    """Create four uniquely identified vertical marker panels around each drone."""
    drone_entries = discover_drones(sim)
    scene_objects = sim.getObjectsInTree(sim.handle_scene, sim.handle_all, 0)
    panel_size_m = marker_size_m * PANEL_SCALE
    created = []

    plans = []
    for drone_path, drone_index in drone_entries:
        drone_handle = sim.getObject(drone_path)
        camera_handle = sim.getObject(f"{drone_path}/visionSensor")
        camera_quaternion = sim.getObjectQuaternion(camera_handle, drone_handle)
        poses = face_poses(camera_quaternion, panel_size_m)
        for (face_name, marker_id), (_, position, orientation) in zip(
            face_marker_ids(drone_index), poses
        ):
            plans.append(
                (drone_path, drone_handle, face_name, marker_id, position, orientation)
            )

    drone_paths = {path for path, _ in drone_entries}
    old_markers = []
    for handle in scene_objects:
        alias = sim.getObjectAlias(handle, 1)
        parent_path, _, name = alias.rpartition("/")
        if parent_path in drone_paths and re.fullmatch(r"ArucoMarker_\d+", name):
            old_markers.append(handle)

    with tempfile.TemporaryDirectory(prefix="coppelia_aruco_") as temp_dir:
        image_paths = {}
        for _, _, _, marker_id, _, _ in plans:
            image_path = Path(temp_dir) / f"aruco_{marker_id}.png"
            _write_png(image_path, make_marker_image(marker_id))
            image_paths[marker_id] = image_path

        if old_markers:
            sim.removeObjects(old_markers)

        for drone_path, drone_handle, face_name, marker_id, position, orientation in plans:
            marker_shape, _, _ = sim.createTexture(
                str(image_paths[marker_id]),
                1 + 2,
                [panel_size_m, panel_size_m],
                None,
                None,
                0,
                None,
            )
            sim.setObjectAlias(marker_shape, f"ArucoMarker_{marker_id}")
            sim.setObjectInt32Param(marker_shape, sim.shapeintparam_respondable, 0)
            sim.setObjectParent(marker_shape, drone_handle, True)
            sim.setObjectPosition(
                marker_shape, drone_handle, [position[0], position[1], height_m]
            )
            sim.setObjectQuaternion(marker_shape, drone_handle, orientation)
            created.append((drone_path, face_name, marker_id, marker_size_m, height_m))

    return created, len(old_markers)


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
        default=0.25,
        help="Panel center height above the drone origin in its local Z axis, meters.",
    )
    parser.add_argument(
        "--save-as",
        type=Path,
        help="Save the modified scene to a new file; existing files are not overwritten.",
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

    client = RemoteAPIClient()
    sim = client.require("sim")
    if sim.getSimulationState() != sim.simulation_stopped:
        raise RuntimeError("Stop the CoppeliaSim simulation before adding marker geometry.")

    created, replaced = add_markers(sim, args.marker_size, args.height)
    for drone_path, face_name, marker_id, marker_size, height in created:
        print(
            f"Created {face_name} face ID {marker_id} on {drone_path}: "
            f"marker={marker_size:.3f} m, center height={height:.3f} m."
        )
    if replaced:
        print(f"Replaced {replaced} existing ArUco marker panel(s).")

    if save_path is not None:
        sim.saveScene(str(save_path))
        print(f"Saved scene to {save_path}")
    elif created:
        print("Markers exist in the open scene only; use --save-as to persist a scene copy.")


if __name__ == "__main__":
    main()
