import math
import unittest

from linalg import identity, rotation_z, scaling, translation
from part_generator import (
    build_mesh,
    center_of_mass,
    euler_characteristic,
    extract_params,
    generate_part,
    is_closed_oriented,
    point_in_polygon,
    signed_volume,
    star_points,
    surface_area,
    transformed_vertices,
    unique_edges,
)


class ParameterTests(unittest.TestCase):
    def test_ranges_for_many_seeds(self):
        for seed in range(0, 2000):
            p = extract_params(seed)
            self.assertIn(p.n, (5, 6, 7, 8))
            self.assertIn(p.m, (3, 4, 5, 6))
            self.assertEqual(p.r_out, 100.0)
            self.assertTrue(55.0 <= p.r_in <= 75.0)
            self.assertLess(p.r_hole, 0.6 * p.r_in)
            self.assertTrue(40.0 <= p.height <= 80.0)
            self.assertTrue(15.0 <= p.twist_deg <= 45.0)
            self.assertTrue(0.75 <= p.taper <= 0.95)

    def test_determinism(self):
        a = generate_part(12345, 3)
        b = generate_part(12345, 3)
        self.assertEqual(a.vertices, b.vertices)
        self.assertEqual(a.triangles, b.triangles)
        c = generate_part(12346, 3)
        self.assertNotEqual(a.vertices, c.vertices)

    def test_topology_changes_with_seed(self):
        counts = {(extract_params(s).n, extract_params(s).m) for s in range(200)}
        self.assertEqual(len(counts), 16)

    def test_hole_inside_outer_contour_with_margin(self):
        for seed in range(0, 1500):
            p = extract_params(seed)
            outer = star_points(p.n, p.r_out, p.r_in)
            mesh = build_mesh(p, 1)
            for j in (0, 1):
                base = j * (mesh.outer_count + mesh.hole_count)
                outer_pts = [(mesh.vertices[base + i][0], mesh.vertices[base + i][1]) for i in range(mesh.outer_count)]
                for k in range(mesh.hole_count):
                    v = mesh.vertices[base + mesh.outer_count + k]
                    self.assertTrue(point_in_polygon(v[0], v[1], outer_pts), (seed, j, k))
            self.assertGreater(p.clearance - math.hypot(p.dx, p.dy) - p.r_hole, 4.9)


class MeshTests(unittest.TestCase):
    def test_euler_poincare_for_many_seeds_and_layers(self):
        for seed in range(0, 1500):
            for layers in (1, 2, 5):
                mesh = generate_part(seed, layers)
                self.assertEqual(euler_characteristic(mesh), 0, (seed, layers))

    def test_counts_match_formula(self):
        for seed in (1, 7, 99, 2024):
            for layers in (1, 4, 9):
                mesh = generate_part(seed, layers)
                n = mesh.outer_count + mesh.hole_count
                self.assertEqual(len(mesh.vertices), (layers + 1) * n)
                self.assertEqual(len(mesh.triangles), (2 * layers + 2) * n)
                self.assertEqual(len(mesh.edges), 3 * (layers + 1) * n)

    def test_closed_consistently_oriented_surface(self):
        for seed in range(0, 800):
            mesh = generate_part(seed, 2)
            self.assertTrue(is_closed_oriented(mesh.triangles), seed)

    def test_outward_orientation_positive_volume(self):
        for seed in range(0, 800):
            mesh = generate_part(seed, 1)
            self.assertGreater(signed_volume(mesh.vertices, mesh.triangles), 0.0, seed)

    def test_hole_walls_face_axis(self):
        mesh = generate_part(5, 1)
        n_out = mesh.outer_count
        per = n_out + mesh.hole_count
        hole_center = [0.0, 0.0]
        for k in range(mesh.hole_count):
            v = mesh.vertices[n_out + k]
            hole_center[0] += v[0] / mesh.hole_count
            hole_center[1] += v[1] / mesh.hole_count
        wall_start = 2 * n_out
        for t in range(wall_start, wall_start + 2 * mesh.hole_count):
            a, b, c = (mesh.vertices[i] for i in mesh.triangles[t])
            ux, uy = b[0] - a[0], b[1] - a[1]
            vx, vy = c[0] - a[0], c[1] - a[1]
            nx = uy * (c[2] - a[2]) - (b[2] - a[2]) * vy
            ny = (b[2] - a[2]) * vx - ux * (c[2] - a[2])
            cx = (a[0] + b[0] + c[0]) / 3 - hole_center[0]
            cy = (a[1] + b[1] + c[1]) / 3 - hole_center[1]
            self.assertLess(nx * cx + ny * cy, 0.0)

    def test_vertices_unique_and_homogeneous(self):
        mesh = generate_part(77, 3)
        seen = set()
        for v in mesh.vertices:
            self.assertEqual(len(v), 4)
            self.assertEqual(v[3], 1.0)
            key = (round(v[0], 9), round(v[1], 9), round(v[2], 9))
            self.assertNotIn(key, seen)
            seen.add(key)
        for tri in mesh.triangles:
            self.assertEqual(len(set(tri)), 3)
            self.assertTrue(all(0 <= i < len(mesh.vertices) for i in tri))

    def test_edges_are_unique_sorted_pairs(self):
        mesh = generate_part(3, 2)
        self.assertEqual(mesh.edges, unique_edges(mesh.triangles))
        self.assertEqual(len(set(mesh.edges)), len(mesh.edges))

    def test_back_face_is_twisted_and_scaled(self):
        mesh = generate_part(11, 1)
        p = mesh.params
        n = mesh.outer_count + mesh.hole_count
        f = mesh.vertices[0]
        b = mesh.vertices[n]
        self.assertAlmostEqual(math.hypot(b[0], b[1]), p.taper * math.hypot(f[0], f[1]))
        angle = math.degrees(math.atan2(b[1], b[0]) - math.atan2(f[1], f[0]))
        self.assertAlmostEqual(angle % 360.0, p.twist_deg)
        self.assertAlmostEqual(b[2], p.height)

    def test_cap_triangulation_area(self):
        for seed in range(0, 300):
            mesh = generate_part(seed, 1)
            n_out = mesh.outer_count
            n = n_out + mesh.hole_count
            outer = [(mesh.vertices[i][0], mesh.vertices[i][1]) for i in range(n_out)]
            hole = [(mesh.vertices[i][0], mesh.vertices[i][1]) for i in range(n_out, n)]

            def area(pts):
                return abs(sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts))) / 2)

            cap_tris = mesh.triangles[2 * n_out + 2 * mesh.hole_count :]
            front = cap_tris[0::2]
            total = 0.0
            for a, b, c in front:
                pa, pb, pc = mesh.vertices[a], mesh.vertices[b], mesh.vertices[c]
                total += abs((pb[0] - pa[0]) * (pc[1] - pa[1]) - (pc[0] - pa[0]) * (pb[1] - pa[1])) / 2
            self.assertAlmostEqual(total, area(outer) - area(hole), places=6, msg=str(seed))


class TransformStatsTests(unittest.TestCase):
    def test_center_and_area_after_transform(self):
        mesh = generate_part(9, 2)
        base = transformed_vertices(mesh, identity())
        c0 = center_of_mass(base)
        a0 = surface_area(base, mesh.triangles)
        moved = transformed_vertices(mesh, translation(10, -5, 3))
        c1 = center_of_mass(moved)
        self.assertAlmostEqual(c1[0] - c0[0], 10.0)
        self.assertAlmostEqual(c1[1] - c0[1], -5.0)
        self.assertAlmostEqual(c1[2] - c0[2], 3.0)
        self.assertAlmostEqual(surface_area(moved, mesh.triangles), a0)
        rotated = transformed_vertices(mesh, rotation_z(77))
        self.assertAlmostEqual(surface_area(rotated, mesh.triangles), a0)
        scaled = transformed_vertices(mesh, scaling(2, 2, 2))
        self.assertAlmostEqual(surface_area(scaled, mesh.triangles), 4 * a0)


if __name__ == "__main__":
    unittest.main()
