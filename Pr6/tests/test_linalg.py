import math
import random
import unittest

import numpy as np

from linalg import (
    Mat4,
    identity,
    look_at,
    normalize,
    orthographic,
    perspective,
    rotation_axis_composition,
    rotation_axis_rodrigues,
    rotation_x,
    rotation_y,
    rotation_z,
    scaling,
    translation,
)


def arr(m):
    return np.array(m.m)


class MatrixTests(unittest.TestCase):
    def test_multiplication_matches_reference(self):
        rnd = random.Random(1)
        for _ in range(50):
            a = Mat4([[rnd.uniform(-5, 5) for _ in range(4)] for _ in range(4)])
            b = Mat4([[rnd.uniform(-5, 5) for _ in range(4)] for _ in range(4)])
            self.assertTrue(np.allclose(arr(a @ b), arr(a) @ arr(b)))

    def test_apply_matches_reference(self):
        rnd = random.Random(2)
        for _ in range(50):
            a = Mat4([[rnd.uniform(-5, 5) for _ in range(4)] for _ in range(4)])
            v = [rnd.uniform(-9, 9) for _ in range(4)]
            self.assertTrue(np.allclose(a.apply(*v), arr(a) @ np.array(v)))

    def test_identity(self):
        a = translation(1, 2, 3) @ rotation_x(30)
        self.assertTrue((a @ identity()).is_close(a))
        self.assertTrue((identity() @ a).is_close(a))

    def test_basic_transformations(self):
        self.assertEqual(translation(1, 2, 3).apply_point((1, 1, 1)), (2.0, 3.0, 4.0))
        self.assertEqual(scaling(2, -1, 3).apply_point((1, 1, 1)), (2.0, -1.0, 3.0))
        x = rotation_z(90).apply_point((1, 0, 0))
        self.assertAlmostEqual(x[0], 0.0)
        self.assertAlmostEqual(x[1], 1.0)
        y = rotation_x(90).apply_point((0, 1, 0))
        self.assertAlmostEqual(y[2], 1.0)
        z = rotation_y(90).apply_point((0, 0, 1))
        self.assertAlmostEqual(z[0], 1.0)

    def test_rotations_are_orthogonal_with_unit_determinant(self):
        for m in (rotation_x(33), rotation_y(-71), rotation_z(122)):
            r = arr(m)[:3, :3]
            self.assertTrue(np.allclose(r @ r.T, np.eye(3)))
            self.assertAlmostEqual(m.det3(), 1.0)

    def test_negative_scale_flips_determinant(self):
        self.assertLess(scaling(-1, 1, 1).det3(), 0.0)
        self.assertGreater(scaling(-1, -1, 1).det3(), 0.0)

    def test_non_commutativity(self):
        a = translation(50, 0, 0) @ rotation_z(90)
        b = rotation_z(90) @ translation(50, 0, 0)
        self.assertFalse(a.is_close(b))
        self.assertNotEqual(
            tuple(round(v, 6) for v in a.apply_point((0, 0, 0))),
            tuple(round(v, 6) for v in b.apply_point((0, 0, 0))),
        )
        c = rotation_x(40) @ rotation_y(40)
        d = rotation_y(40) @ rotation_x(40)
        self.assertFalse(c.is_close(d))


class AxisRotationTests(unittest.TestCase):
    def setUp(self):
        self.p1 = (60.0, -40.0, 10.0)
        self.p2 = (-30.0, 80.0, 70.0)

    def test_both_constructions_agree(self):
        for angle in (-170, -45, 0, 15, 90, 123, 360):
            a = rotation_axis_rodrigues(self.p1, self.p2, angle)
            b = rotation_axis_composition(self.p1, self.p2, angle)
            self.assertTrue(a.is_close(b, 1e-9), angle)

    def test_axis_points_are_fixed(self):
        m = rotation_axis_rodrigues(self.p1, self.p2, 77)
        for p in (self.p1, self.p2):
            q = m.apply_point(p)
            for u, v in zip(p, q):
                self.assertAlmostEqual(u, v, places=9)

    def test_points_on_axis_fixed_and_distance_preserved(self):
        m = rotation_axis_composition(self.p1, self.p2, 33)
        mid = tuple((a + b) / 2 for a, b in zip(self.p1, self.p2))
        q = m.apply_point(mid)
        for u, v in zip(mid, q):
            self.assertAlmostEqual(u, v, places=9)
        p = (10.0, 20.0, -5.0)
        q = m.apply_point(p)

        def dist_to_axis(pt):
            u = normalize(tuple(b - a for a, b in zip(self.p1, self.p2)))
            w = tuple(c - a for a, c in zip(self.p1, pt))
            t = sum(x * y for x, y in zip(u, w))
            return math.sqrt(sum((w[i] - t * u[i]) ** 2 for i in range(3)))

        self.assertAlmostEqual(dist_to_axis(p), dist_to_axis(q), places=9)

    def test_full_turn_is_identity_and_inverse(self):
        full = rotation_axis_rodrigues(self.p1, self.p2, 360)
        self.assertTrue(full.is_close(identity(), 1e-9))
        a = rotation_axis_rodrigues(self.p1, self.p2, 40)
        b = rotation_axis_rodrigues(self.p1, self.p2, -40)
        self.assertTrue((a @ b).is_close(identity(), 1e-9))

    def test_axes_parallel_to_coordinate_axes(self):
        for p2 in ((10, 0, 0), (0, 10, 0), (0, 0, 10), (-10, 0, 0)):
            a = rotation_axis_rodrigues((1, 2, 3), (1 + p2[0], 2 + p2[1], 3 + p2[2]), 50)
            b = rotation_axis_composition((1, 2, 3), (1 + p2[0], 2 + p2[1], 3 + p2[2]), 50)
            self.assertTrue(a.is_close(b, 1e-9), p2)

    def test_degenerate_axis_rejected(self):
        with self.assertRaises(ValueError):
            rotation_axis_rodrigues((1, 1, 1), (1, 1, 1), 10)


class CameraTests(unittest.TestCase):
    def test_look_at_maps_target_to_negative_z(self):
        view = look_at((10.0, 20.0, 30.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        x, y, z = view.apply_point((0.0, 0.0, 0.0))
        self.assertAlmostEqual(x, 0.0)
        self.assertAlmostEqual(y, 0.0)
        self.assertAlmostEqual(z, -math.sqrt(100 + 400 + 900))
        e = view.apply_point((10.0, 20.0, 30.0))
        for v in e:
            self.assertAlmostEqual(v, 0.0)

    def test_look_at_rotation_is_orthonormal(self):
        view = look_at((3.0, -4.0, 5.0), (1.0, 2.0, 0.5), (0.0, 0.0, 1.0))
        r = arr(view)[:3, :3]
        self.assertTrue(np.allclose(r @ r.T, np.eye(3)))
        self.assertAlmostEqual(view.det3(), 1.0)

    def test_perspective_ndc_range_and_w(self):
        near, far = 2.0, 100.0
        p = perspective(60.0, 1.5, near, far)
        x, y, z, w = p.apply(0.0, 0.0, -near)
        self.assertAlmostEqual(z / w, -1.0)
        x, y, z, w = p.apply(0.0, 0.0, -far)
        self.assertAlmostEqual(z / w, 1.0)
        x, y, z, w = p.apply(0.0, 0.0, -10.0)
        self.assertAlmostEqual(w, 10.0)
        half = math.tan(math.radians(30.0))
        x, y, z, w = p.apply(10.0 * half * 1.5, 0.0, -10.0)
        self.assertAlmostEqual(x / w, 1.0)

    def test_orthographic_projections(self):
        self.assertEqual(orthographic("xy").apply(1.0, 2.0, 3.0), (1.0, 2.0, 0.0, 1.0))
        self.assertEqual(orthographic("xz").apply(1.0, 2.0, 3.0), (1.0, 3.0, 0.0, 1.0))
        self.assertEqual(orthographic("yz").apply(1.0, 2.0, 3.0), (2.0, 3.0, 0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
