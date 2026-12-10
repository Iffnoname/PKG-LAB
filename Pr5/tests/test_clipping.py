import math
import random
import unittest

import numpy as np

from dataset import generate_segments, read_segments_file, write_segments_file
from geometry import EPS, Rect, intersect_segments, is_convex, locate, signed_area
from polygon_clip import normalize_rings, split_self_intersections, total_area, weiler_atherton
from quadtree import SegmentQuadtree
from segment_clip import ConvexWindow, OpCounter, cohen_sutherland, cyrus_beck, liang_barsky
from test_cases import POLYGON_CASES, SEGMENT_CASES, WINDOW
from vector_clip import clip_arrays, outcodes


def same_segment(a, b, tol=1e-6):
    if a is None or b is None:
        return a is None and b is None
    return all(abs(p - q) <= tol for p, q in zip(a, b))


def run(name, seg):
    if name == "cs":
        return cohen_sutherland(*seg, WINDOW)
    if name == "lb":
        return liang_barsky(*seg, WINDOW)
    return cyrus_beck(*seg, ConvexWindow.from_rect(WINDOW))


class SegmentCaseTests(unittest.TestCase):
    def test_all_cases_all_algorithms(self):
        for marker, title, seg, expected in SEGMENT_CASES:
            for name in ("cs", "lb", "cb"):
                got = run(name, seg)
                self.assertTrue(same_segment(got, expected), f"{name}: {marker}: {title}: {got} != {expected}")


class SegmentRandomTests(unittest.TestCase):
    def test_algorithms_agree_in_all_octants(self):
        rnd = random.Random(7)
        cb = ConvexWindow.from_rect(WINDOW)
        for _ in range(4000):
            seg = tuple(rnd.uniform(-20, 30) for _ in range(4))
            a = cohen_sutherland(*seg, WINDOW)
            b = liang_barsky(*seg, WINDOW)
            c = cyrus_beck(*seg, cb)
            self.assertTrue(same_segment(a, b, 1e-6), (seg, a, b))
            self.assertTrue(same_segment(b, c, 1e-6), (seg, b, c))

    def test_result_inside_window_and_on_line(self):
        rnd = random.Random(8)
        for _ in range(2000):
            x1, y1, x2, y2 = (rnd.uniform(-20, 30) for _ in range(4))
            res = liang_barsky(x1, y1, x2, y2, WINDOW)
            if res is None:
                continue
            for x, y in ((res[0], res[1]), (res[2], res[3])):
                self.assertTrue(WINDOW.contains(x, y))
            length = math.hypot(x2 - x1, y2 - y1)
            for x, y in ((res[0], res[1]), (res[2], res[3])):
                dist = abs((x2 - x1) * (y1 - y) - (x1 - x) * (y2 - y1)) / length
                self.assertLessEqual(dist, 1e-6)

    def test_vectorized_matches_scalar(self):
        rnd = np.random.default_rng(3)
        x1, y1, x2, y2 = (rnd.uniform(-20, 30, 3000) for _ in range(4))
        (cx1, cy1, cx2, cy2), _ = clip_arrays(x1, y1, x2, y2, WINDOW)
        scalar = [liang_barsky(a, b, c, d, WINDOW) for a, b, c, d in zip(x1, y1, x2, y2)]
        scalar = [s for s in scalar if s is not None]
        self.assertEqual(len(scalar), cx1.shape[0])
        got = sorted(zip(cx1.round(6), cy1.round(6), cx2.round(6), cy2.round(6)))
        want = sorted(tuple(round(v, 6) for v in s) for s in scalar)
        for g, w in zip(got, want):
            self.assertTrue(same_segment(g, w, 1e-5))

    def test_outcodes_bitmask(self):
        x = np.array([-1.0, 5.0, 11.0, 5.0, 5.0])
        y = np.array([5.0, 5.0, 5.0, -1.0, 11.0])
        self.assertEqual(outcodes(x, y, WINDOW).tolist(), [1, 0, 2, 4, 8])

    def test_operation_counters(self):
        stats_cs = OpCounter()
        stats_lb = OpCounter()
        for _, _, seg, _ in SEGMENT_CASES:
            cohen_sutherland(*seg, WINDOW, stats_cs)
            liang_barsky(*seg, WINDOW, stats_lb)
        self.assertGreater(stats_cs.total(), 0)
        self.assertGreater(stats_lb.div, 0)

    def test_convex_window_polygon(self):
        window = ConvexWindow([(0, 0), (8, 0), (10, 5), (5, 10), (-2, 6)])
        self.assertIsNone(cyrus_beck(20, 20, 30, 30, window))
        res = cyrus_beck(-10, 5, 20, 5, window)
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res[1], 5.0)
        with self.assertRaises(ValueError):
            ConvexWindow([(0, 0), (10, 0), (5, 1), (10, 10), (0, 10)])


class QuadtreeTests(unittest.TestCase):
    def test_query_equals_bruteforce(self):
        x1, y1, x2, y2 = generate_segments(30000, 1000.0, 60.0, seed=5)
        rnd = random.Random(1)
        for depth in (0, 1, 4, 7, 10):
            tree = SegmentQuadtree(x1, y1, x2, y2, depth, 16, (0, 0, 1000, 1000))
            for _ in range(12):
                x = rnd.uniform(-100, 900)
                y = rnd.uniform(-100, 900)
                win = Rect(x, y, x + rnd.uniform(1, 400), y + rnd.uniform(1, 400))
                got, _ = tree.query(win)
                want, _ = clip_arrays(x1, y1, x2, y2, win)
                a = sorted(zip(*(arr.round(6) for arr in got)))
                b = sorted(zip(*(arr.round(6) for arr in want)))
                self.assertEqual(len(a), len(b))
                for p, q in zip(a, b):
                    self.assertTrue(same_segment(p, q, 1e-5))

    def test_window_covering_everything(self):
        x1, y1, x2, y2 = generate_segments(2000, 100.0, 10.0, seed=2)
        tree = SegmentQuadtree(x1, y1, x2, y2, 6, 8)
        out, info = tree.query(Rect(-10, -10, 110, 110))
        self.assertEqual(out[0].shape[0], 2000)
        self.assertEqual(info["whole"], 2000)


class PolygonCaseTests(unittest.TestCase):
    def test_all_cases(self):
        for marker, title, rings, clip, area, pieces in POLYGON_CASES:
            result = weiler_atherton(rings, clip.corners())
            self.assertAlmostEqual(total_area(result), area, places=6, msg=f"{marker}: {title}")
            self.assertEqual(len(result), pieces, f"{marker}: {title}: {len(result)} rings")

    def test_hole_orientation(self):
        rings = [[(-5, -5), (15, -5), (15, 15), (-5, 15)], [(3, 3), (7, 3), (7, 7), (3, 7)]]
        result = weiler_atherton(rings, WINDOW.corners())
        areas = sorted(signed_area(r) for r in result)
        self.assertAlmostEqual(areas[0], -16.0)
        self.assertAlmostEqual(areas[1], 100.0)

    def test_split_self_intersections(self):
        loops = split_self_intersections([(0, 0), (10, 10), (10, 0), (0, 10)])
        self.assertEqual(len(loops), 2)
        self.assertEqual(len(normalize_rings([[(0, 0), (10, 10), (10, 0), (0, 10)]])), 2)


def star_polygon(rnd, cx, cy, n, r_min, r_max):
    angles = sorted(rnd.uniform(0, 2 * math.pi) for _ in range(n))
    return [(cx + rnd.uniform(r_min, r_max) * math.cos(a), cy + rnd.uniform(r_min, r_max) * math.sin(a)) for a in angles]


def distance_to_rings(x, y, rings):
    best = 1e18
    for ring in rings:
        n = len(ring)
        for i in range(n):
            ax, ay = ring[i]
            bx, by = ring[(i + 1) % n]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
            best = min(best, math.hypot(x - ax - t * dx, y - ay - t * dy))
    return best


def in_region(x, y, rings):
    return sum(1 for ring in rings if locate(x, y, ring) > 0) % 2 == 1


class PolygonPropertyTests(unittest.TestCase):
    def check(self, subject, clip_ring, rnd, samples=1500):
        result = weiler_atherton(subject, clip_ring)
        for _ in range(samples):
            x = rnd.uniform(-5, 25)
            y = rnd.uniform(-5, 25)
            if distance_to_rings(x, y, list(subject) + [clip_ring] + result) < 1e-3:
                continue
            expected = in_region(x, y, subject) and in_region(x, y, [clip_ring])
            self.assertEqual(in_region(x, y, result), expected, (x, y))

    def test_random_concave_polygons(self):
        rnd = random.Random(11)
        clip_ring = [(5, 5), (15, 5), (15, 15), (5, 15)]
        for _ in range(60):
            poly = star_polygon(rnd, rnd.uniform(5, 15), rnd.uniform(5, 15), rnd.randint(5, 14), 2, 11)
            self.check([poly], clip_ring, rnd)

    def test_random_convex_clip(self):
        rnd = random.Random(12)
        clip_ring = [(4, 8), (10, 3), (17, 7), (16, 15), (8, 17)]
        for _ in range(40):
            poly = star_polygon(rnd, rnd.uniform(5, 15), rnd.uniform(5, 15), rnd.randint(5, 12), 2, 11)
            self.check([poly], clip_ring, rnd)

    def test_random_concave_clip(self):
        rnd = random.Random(13)
        clip_ring = [(3, 3), (18, 3), (18, 18), (11, 9), (3, 18)]
        for _ in range(40):
            poly = star_polygon(rnd, rnd.uniform(5, 15), rnd.uniform(5, 15), rnd.randint(5, 12), 2, 11)
            self.check([poly], clip_ring, rnd)

    def test_polygon_with_hole(self):
        rnd = random.Random(14)
        clip_ring = [(5, 5), (15, 5), (15, 15), (5, 15)]
        for _ in range(30):
            cx, cy = rnd.uniform(8, 12), rnd.uniform(8, 12)
            outer = [(cx + 9 * math.cos(a), cy + 9 * math.sin(a)) for a in [i * math.pi / 6 for i in range(12)]]
            hole = star_polygon(rnd, cx + rnd.uniform(-2, 2), cy + rnd.uniform(-2, 2), 6, 1.5, 4)
            self.check([outer, hole], clip_ring, rnd)


class GeometryTests(unittest.TestCase):
    def test_intersection_snapping(self):
        t, u = intersect_segments((0, 0), (10, 10), (0, 10), (10, 0))
        self.assertAlmostEqual(t, 0.5)
        self.assertAlmostEqual(u, 0.5)
        self.assertIsNone(intersect_segments((0, 0), (1, 0), (0, 1), (1, 1)))
        hit = intersect_segments((0, 0), (10, 0), (10 + 5e-8, -5), (10 + 5e-8, 5))
        self.assertIsNotNone(hit)

    def test_is_convex(self):
        self.assertTrue(is_convex([(0, 0), (4, 0), (4, 4), (0, 4)]))
        self.assertFalse(is_convex([(0, 0), (4, 0), (2, 1), (4, 4), (0, 4)]))


class FileTests(unittest.TestCase):
    def test_round_trip(self):
        import os
        import tempfile

        segments = [(0.0, 1.0, 2.0, 3.0), (-1.0, -2.0, 5.5, 6.5)]
        win = Rect(0, 0, 4, 4)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "in.txt")
            write_segments_file(path, segments, win)
            got, rect = read_segments_file(path)
        self.assertEqual(got, segments)
        self.assertEqual((rect.xmin, rect.ymin, rect.xmax, rect.ymax), (0, 0, 4, 4))

    def test_commented_format(self):
        import os
        import tempfile

        text = "2 *число отрезков*\n0 0 5 5\n1 1 2 2\n0 0 4 4 *окно*\n"
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "in.txt")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write(text)
            got, rect = read_segments_file(path)
        self.assertEqual(len(got), 2)
        self.assertEqual(rect.xmax, 4)


if __name__ == "__main__":
    unittest.main()
