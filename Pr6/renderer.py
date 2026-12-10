from dataclasses import dataclass, field
from math import cos, floor, ceil, radians, sin

import numpy as np

from linalg import Mat4, cross, dot, look_at, normalize, perspective, sub, add

BASE_COLOR = (96, 160, 224)
BACKGROUND = (240, 242, 246)
AMBIENT = 0.18
FILL_TOLERANCE = 1e-5


@dataclass
class Camera:
    yaw_deg: float = -50.0
    pitch_deg: float = 28.0
    distance: float = 480.0
    fov_deg: float = 45.0
    target: tuple = (0.0, 0.0, 30.0)
    up: tuple = (0.0, 0.0, 1.0)
    near: float = 5.0
    far: float = 4000.0

    def eye(self):
        yaw = radians(self.yaw_deg)
        pitch = radians(self.pitch_deg)
        return (
            self.target[0] + self.distance * cos(pitch) * cos(yaw),
            self.target[1] + self.distance * cos(pitch) * sin(yaw),
            self.target[2] + self.distance * sin(pitch),
        )

    def view_matrix(self):
        return look_at(self.eye(), self.target, self.up)

    def projection_matrix(self, aspect):
        return perspective(self.fov_deg, aspect, self.near, self.far)


@dataclass
class WorldMesh:
    points: list
    normals: list
    centroids: list
    triangles: list
    edges: list
    edge_faces: dict = field(default_factory=dict)
    mirrored: bool = False


def build_edge_faces(triangles):
    faces = {}
    for t, (a, b, c) in enumerate(triangles):
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            faces.setdefault(key, []).append(t)
    return faces


def build_world(mesh, model, edge_faces=None):
    points = [model.apply_point((v[0], v[1], v[2])) for v in mesh.vertices]
    sign = 1.0 if model.det3() >= 0.0 else -1.0
    normals = []
    centroids = []
    for a, b, c in mesh.triangles:
        pa, pb, pc = points[a], points[b], points[c]
        n = cross(sub(pb, pa), sub(pc, pa))
        ln = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) ** 0.5
        if ln > 1e-12:
            n = (sign * n[0] / ln, sign * n[1] / ln, sign * n[2] / ln)
        else:
            n = (0.0, 0.0, 0.0)
        normals.append(n)
        centroids.append(((pa[0] + pb[0] + pc[0]) / 3.0, (pa[1] + pb[1] + pc[1]) / 3.0, (pa[2] + pb[2] + pc[2]) / 3.0))
    if edge_faces is None:
        edge_faces = build_edge_faces(mesh.triangles)
    return WorldMesh(points, normals, centroids, mesh.triangles, mesh.edges, edge_faces, sign < 0)


def front_faces(world, eye):
    flags = []
    for n, c in zip(world.normals, world.centroids):
        flags.append(n[0] * (eye[0] - c[0]) + n[1] * (eye[1] - c[1]) + n[2] * (eye[2] - c[2]) > 0.0)
    return flags


def project_points(points, pv, width, height):
    out = []
    half_w = width * 0.5
    half_h = height * 0.5
    m = pv.m
    for x, y, z in points:
        cx = m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3]
        cy = m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3]
        cz = m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3]
        cw = m[3][0] * x + m[3][1] * y + m[3][2] * z + m[3][3]
        if cw <= 1e-6:
            out.append(None)
            continue
        inv = 1.0 / cw
        out.append(((cx * inv + 1.0) * half_w, (1.0 - cy * inv) * half_h, cz * inv))
    return out


def project_single(point, pv, width, height):
    return project_points([point], pv, width, height)[0]


def lambert(normal, centroid, light):
    lx = light[0] - centroid[0]
    ly = light[1] - centroid[1]
    lz = light[2] - centroid[2]
    ln = (lx * lx + ly * ly + lz * lz) ** 0.5
    if ln <= 1e-12:
        return 0.0
    value = (normal[0] * lx + normal[1] * ly + normal[2] * lz) / ln
    return value if value > 0.0 else 0.0


def shade_color(intensity):
    k = AMBIENT + (1.0 - AMBIENT) * intensity
    return (BASE_COLOR[0] * k, BASE_COLOR[1] * k, BASE_COLOR[2] * k)


def render_solid(world, camera, light, width, height, use_zbuffer=True, cull=True):
    image = np.empty((height, width, 3), dtype=np.uint8)
    image[:, :] = BACKGROUND
    zbuffer = np.full((height, width), np.inf, dtype=np.float32)
    aspect = width / float(height)
    pv = camera.projection_matrix(aspect) @ camera.view_matrix()
    screen = project_points(world.points, pv, width, height)
    eye = camera.eye()
    drawn = 0
    culled = 0
    for t, (ia, ib, ic) in enumerate(world.triangles):
        n = world.normals[t]
        c = world.centroids[t]
        facing = n[0] * (eye[0] - c[0]) + n[1] * (eye[1] - c[1]) + n[2] * (eye[2] - c[2]) > 0.0
        if cull and not facing:
            culled += 1
            continue
        pa, pb, pc = screen[ia], screen[ib], screen[ic]
        if pa is None or pb is None or pc is None:
            continue
        if not facing:
            n = (-n[0], -n[1], -n[2])
        color = shade_color(lambert(n, c, light))
        if _fill_triangle(image, zbuffer, pa, pb, pc, color, use_zbuffer):
            drawn += 1
    return image, {"drawn": drawn, "culled": culled}


def _fill_triangle(image, zbuffer, pa, pb, pc, color, use_zbuffer):
    height, width = zbuffer.shape
    x0, y0, z0 = pa
    x1, y1, z1 = pb
    x2, y2, z2 = pc
    min_x = max(0, int(floor(min(x0, x1, x2))))
    max_x = min(width - 1, int(ceil(max(x0, x1, x2))))
    min_y = max(0, int(floor(min(y0, y1, y2))))
    max_y = min(height - 1, int(ceil(max(y0, y1, y2))))
    if min_x > max_x or min_y > max_y:
        return False
    area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    if abs(area) < 1e-9:
        return False
    inv = 1.0 / area
    px = (np.arange(min_x, max_x + 1, dtype=np.float64) + 0.5)[None, :]
    py = (np.arange(min_y, max_y + 1, dtype=np.float64) + 0.5)[:, None]
    w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv
    w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv
    w2 = 1.0 - w0 - w1
    inside = (w0 >= -FILL_TOLERANCE) & (w1 >= -FILL_TOLERANCE) & (w2 >= -FILL_TOLERANCE)
    if not inside.any():
        return False
    depth = w0 * z0 + w1 * z1 + w2 * z2
    view_z = zbuffer[min_y : max_y + 1, min_x : max_x + 1]
    view_img = image[min_y : max_y + 1, min_x : max_x + 1]
    if use_zbuffer:
        write = inside & (depth < view_z)
        if not write.any():
            return True
        view_z[write] = depth[write]
    else:
        write = inside
    view_img[write] = color
    return True


def visible_edges(world, camera, width, height, cull):
    aspect = width / float(height)
    pv = camera.projection_matrix(aspect) @ camera.view_matrix()
    screen = project_points(world.points, pv, width, height)
    eye = camera.eye()
    facing = front_faces(world, eye) if cull else None
    lines = []
    for edge in world.edges:
        if cull:
            faces = world.edge_faces[edge]
            if not any(facing[f] for f in faces):
                continue
        pa = screen[edge[0]]
        pb = screen[edge[1]]
        if pa is None or pb is None:
            continue
        lines.append((pa[0], pa[1], pb[0], pb[1]))
    return lines
