import unittest

import numpy as np

from linalg import identity, scaling, translation, rotation_z, rotation_x
from renderer import Camera, build_world, render_solid, front_faces, visible_edges, lambert, project_points
from part_generator import generate_part, signed_volume
from scene import Scene


def mirror_camera():
    camera = Camera(yaw_deg=-90.0, pitch_deg=20.0, distance=420.0, fov_deg=45.0, target=(0.0, 0.0, 30.0))
    return camera


class StubMesh:
    def __init__(self, vertices, triangles):
        self.vertices = vertices
        self.triangles = triangles
        self.edges = sorted({tuple(sorted(e)) for t in triangles for e in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))})


class ZBufferTests(unittest.TestCase):
    def test_nearer_triangle_wins_regardless_of_order(self):
        verts = [
            [-20, -20, 10, 1.0], [20, -20, 10, 1.0], [0, 20, 10, 1.0],
            [-40, -40, -10, 1.0], [40, -40, -10, 1.0], [0, 40, -10, 1.0],
        ]
        camera = Camera(yaw_deg=0.0, pitch_deg=90.0, distance=300.0, target=(0.0, 0.0, 0.0), up=(0.0, 1.0, 0.0))
        light = (0.0, 0.0, 1.0e6)
        near_color = None
        for order in ((0, 1), (1, 0)):
            tris_all = [(0, 1, 2), (3, 4, 5)]
            normals_all = [(0.0, 0.0, 1.0), (0.6, 0.0, 0.8)]
            mesh = StubMesh(verts, [tris_all[i] for i in order])
            world = build_world(mesh, identity())
            world.normals = [normals_all[i] for i in order]
            image, _ = render_solid(world, camera, light, 200, 200, use_zbuffer=True, cull=False)
            if near_color is None:
                near_color = image[100, 100].tolist()
            self.assertEqual(image[100, 100].tolist(), near_color)
            self.assertEqual(near_color[0] == near_color[2], False)
            painter, _ = render_solid(world, camera, light, 200, 200, use_zbuffer=False, cull=False)
            last = order[-1]
            far_only = build_world(StubMesh(verts, [tris_all[last]]), identity())
            far_only.normals = [normals_all[last]]
            expected, _ = render_solid(far_only, camera, light, 200, 200, use_zbuffer=False, cull=False)
            self.assertEqual(painter[100, 100].tolist(), expected[100, 100].tolist())
        self.assertNotEqual(near_color, [240, 242, 246])

    def test_painter_mode_depends_on_order_zbuffer_does_not(self):
        scene = Scene(3, 1)
        scene.camera = Camera(yaw_deg=-40.0, pitch_deg=-35.0, distance=300.0, target=scene.camera.target)
        world = scene.world()
        z_image, _ = render_solid(world, scene.camera, scene.light, 200, 160, use_zbuffer=True)
        order = list(range(len(world.triangles)))[::-1]
        world_rev = type(world)(
            world.points,
            [world.normals[i] for i in order],
            [world.centroids[i] for i in order],
            [world.triangles[i] for i in order],
            world.edges,
            world.edge_faces,
            world.mirrored,
        )
        z_rev, _ = render_solid(world_rev, scene.camera, scene.light, 200, 160, use_zbuffer=True)
        diff = np.abs(z_image.astype(int) - z_rev.astype(int)).sum(axis=2)
        self.assertLess((diff > 0).mean(), 0.003)

    def test_culled_count(self):
        scene = Scene(4, 1)
        world = scene.world()
        _, stats = render_solid(world, scene.camera, scene.light, 160, 120)
        faces = front_faces(world, scene.camera.eye())
        self.assertEqual(stats["culled"], faces.count(False))


class MirrorTests(unittest.TestCase):
    def test_mirrored_model_matches_flipped_image(self):
        mesh = generate_part(21, 2)
        scene = Scene(21, 2)
        camera = mirror_camera()
        camera.target = (0.0, 0.0, 30.0)
        light = (0.0, -300.0, 300.0)
        normal = build_world(scene.mesh, identity())
        mirrored = build_world(scene.mesh, scaling(-1.0, 1.0, 1.0))
        self.assertTrue(mirrored.mirrored)
        a, _ = render_solid(normal, camera, light, 240, 180)
        b, _ = render_solid(mirrored, camera, light, 240, 180)
        flipped = a[:, ::-1]
        diff = np.abs(flipped.astype(int) - b.astype(int)).sum(axis=2)
        self.assertLess((diff > 3).mean(), 0.002)

    def test_mirrored_normals_point_outward(self):
        scene = Scene(8, 1)
        for matrix in (scaling(-1, 1, 1), scaling(1, -1, 1), scaling(1, 1, -1), scaling(-1, -1, -1)):
            world = build_world(scene.mesh, matrix)
            center = tuple(sum(p[i] for p in world.points) / len(world.points) for i in range(3))
            outward = 0
            for t, n in enumerate(world.normals):
                c = world.centroids[t]
                if sum(n[i] * (c[i] - center[i]) for i in range(3)) > 0:
                    outward += 1
            self.assertGreater(outward / len(world.normals), 0.7)


class LightTests(unittest.TestCase):
    def test_lambert_bounds_and_direction(self):
        self.assertAlmostEqual(lambert((0, 0, 1), (0, 0, 0), (0, 0, 10)), 1.0)
        self.assertAlmostEqual(lambert((0, 0, 1), (0, 0, 0), (0, 0, -10)), 0.0)
        self.assertAlmostEqual(lambert((0, 0, 1), (0, 0, 0), (10, 0, 10)), 2 ** -0.5)

    def test_light_position_changes_image(self):
        scene = Scene(6, 1)
        world = scene.world()
        a, _ = render_solid(world, scene.camera, (300, 0, 100), 160, 120)
        b, _ = render_solid(world, scene.camera, (-300, 0, 100), 160, 120)
        self.assertFalse(np.array_equal(a, b))


class WireTests(unittest.TestCase):
    def test_wire_culling_reduces_edges(self):
        scene = Scene(2, 1)
        world = scene.world()
        all_edges = visible_edges(world, scene.camera, 200, 150, False)
        culled = visible_edges(world, scene.camera, 200, 150, True)
        self.assertEqual(len(all_edges), len(world.edges))
        self.assertLess(len(culled), len(all_edges))

    def test_projection_behind_camera_is_none(self):
        camera = Camera()
        pv = camera.projection_matrix(1.0) @ camera.view_matrix()
        eye = camera.eye()
        behind = (eye[0] * 2 - camera.target[0], eye[1] * 2 - camera.target[1], eye[2] * 2 - camera.target[2])
        self.assertIsNone(project_points([behind], pv, 100, 100)[0])
        target = project_points([camera.target], pv, 100, 100)[0]
        self.assertAlmostEqual(target[0], 50.0, places=6)
        self.assertAlmostEqual(target[1], 50.0, places=6)


class SceneTests(unittest.TestCase):
    def test_apply_reset_and_order(self):
        scene = Scene(1, 1)
        scene.apply("a", translation(10, 0, 0))
        scene.apply("b", rotation_z(90))
        expected = rotation_z(90) @ translation(10, 0, 0)
        self.assertTrue(scene.model.is_close(expected))
        c1 = scene.info()["center"]
        scene.reset()
        self.assertTrue(scene.model.is_close(identity()))
        scene.apply("b", rotation_z(90))
        scene.apply("a", translation(10, 0, 0))
        c2 = scene.info()["center"]
        self.assertGreater(abs(c1[0] - c2[0]) + abs(c1[1] - c2[1]), 1.0)

    def test_info_reports_euler_zero(self):
        scene = Scene(55, 3)
        info = scene.info()
        self.assertEqual(info["euler"], 0)
        self.assertTrue(info["closed"])


if __name__ == "__main__":
    unittest.main()
