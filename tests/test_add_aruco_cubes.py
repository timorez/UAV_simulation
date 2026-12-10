import unittest

import numpy as np

from tools.add_aruco_cubes import cubical_beacon_poses
from tools.add_aruco_markers import _rotate_vector


class CubicalBeaconPoseTests(unittest.TestCase):
    def test_returns_four_unique_marker_faces_around_cube(self):
        camera_quaternion = [0.0, 0.70710678, 0.0, 0.70710678]
        cube_side = 0.144

        cube_quaternion, faces = cubical_beacon_poses(
            camera_quaternion, cube_side, drone_index=2
        )

        self.assertEqual(
            [face[0] for face in faces], ["front", "right", "back", "left"]
        )
        self.assertEqual([face[1] for face in faces], [8, 9, 10, 11])
        self.assertEqual(len({face[1] for face in faces}), 4)
        self.assertTrue(all(type(value) is float for value in cube_quaternion))
        np.testing.assert_allclose(
            [face[2] for face in faces],
            [
                [0.074, 0.0, 0.0],
                [0.0, 0.074, 0.0],
                [-0.074, 0.0, 0.0],
                [0.0, -0.074, 0.0],
            ],
            atol=1e-6,
        )
        expected_normals = ([1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0])
        for (_, _, _, orientation), expected in zip(faces, expected_normals):
            np.testing.assert_allclose(
                _rotate_vector(orientation, [0, 0, 1]), expected, atol=1e-6
            )

    def test_rejects_non_positive_cube_side(self):
        with self.assertRaisesRegex(ValueError, "finite and positive"):
            cubical_beacon_poses([0.0, 0.0, 0.0, 1.0], 0.0, drone_index=0)

    def test_rejects_marker_ids_beyond_dictionary(self):
        with self.assertRaisesRegex(ValueError, "exceed"):
            cubical_beacon_poses([0.0, 0.0, 0.0, 1.0], 0.144, drone_index=12)


if __name__ == "__main__":
    unittest.main()
