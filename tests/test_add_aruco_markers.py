import unittest

import cv2
import numpy as np

from tools.add_aruco_markers import (
    _rotate_vector,
    discover_drones,
    face_marker_ids,
    face_poses,
    make_marker_image,
)


class FakeSim:
    handle_scene = 1
    handle_all = 2

    def __init__(self, aliases):
        self.aliases = aliases

    def getObjectsInTree(self, root, object_type, options):
        return list(self.aliases)

    def getObjectAlias(self, handle, options):
        return self.aliases[handle]


class AddArucoMarkerTests(unittest.TestCase):
    def test_discovers_scene_indices_and_assigns_unindexed_drone(self):
        sim = FakeSim({
            1: "/Quadcopter[2]",
            2: "/Quadcopter",
            3: "/Quadcopter[0]",
            4: "/Quadcopter[1]/visionSensor",
        })

        self.assertEqual(
            discover_drones(sim),
            [("/Quadcopter[0]", 0), ("/Quadcopter", 1), ("/Quadcopter[2]", 2)],
        )

    def test_generated_marker_is_detectable_with_matching_id(self):
        marker_id = 17
        image = make_marker_image(marker_id)
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        detector = cv2.aruco.ArucoDetector(dictionary, cv2.aruco.DetectorParameters())
        _, ids, _ = detector.detectMarkers(image)

        self.assertIsNotNone(ids)
        self.assertEqual(ids.ravel().tolist(), [marker_id])

    def test_rejects_ids_outside_dictionary(self):
        with self.assertRaisesRegex(ValueError, "index from 0 to 11"):
            discover_drones(FakeSim({1: "/Quadcopter[50]"}))

    def test_face_ids_are_unique_and_fit_dictionary(self):
        faces = face_marker_ids(1)
        self.assertEqual(faces, (("front", 4), ("right", 5), ("back", 6), ("left", 7)))
        self.assertEqual(len({marker_id for _, marker_id in faces}), 4)
        with self.assertRaisesRegex(ValueError, "exceed"):
            face_marker_ids(12)

    def test_side_faces_point_around_drone(self):
        poses = face_poses([0.0, 0.70710678, 0.0, 0.70710678], 0.144)
        expected = ([1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0])
        for (_, position, quaternion), direction in zip(poses, expected):
            self.assertAlmostEqual(position[2], 0.0)
            self.assertIsInstance(position, list)
            self.assertIsInstance(quaternion, list)
            self.assertTrue(all(type(value) is float for value in position + quaternion))
            np.testing.assert_allclose(
                _rotate_vector(quaternion, [0, 0, 1]), direction, atol=1e-6
            )


if __name__ == "__main__":
    unittest.main()
