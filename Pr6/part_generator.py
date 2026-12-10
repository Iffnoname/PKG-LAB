import random
from dataclasses import dataclass, field
from math import atan2, cos, hypot, pi, radians, sin

from linalg import Mat4, cross, length, sub

AREA_EPS = 1e-9
HOLE_MARGIN = 5.0
OUTER_MARGIN = 10.0


@dataclass
class PartParams:
    seed: int
    n: int
    m: int
    r_out: float
    r_in: float
    r_hole: float
    dx: float
    dy: float
    height: float
    twist_deg: float
    taper: float
    hole_phase: float
    clearance: float


@dataclass
class Mesh:
    params: PartParams
    layers: int
    vertices: list = field(default_factory=list)
    triangles: list = field(default_factory=list)
    edges: list = field(default_factory=list)
    outer_count: int = 0
    hole_count: int = 0


def star_points(n, r_out, r_in):
    points = []
    for i in range(2 * n):
        angle = pi * i / n
        radius = r_out if i % 2 == 0 else r_in
        points.append((radius * cos(angle), radius * sin(angle)))
    return points


def hole_points(m, r_hole, dx, dy, phase):
    return [
        (dx + r_hole * cos(phase + 2.0 * pi * k / m), dy + r_hole * sin(phase + 2.0 * pi * k / m))
        for k in range(m)
    ]


def distance_to_segment(px, py, ax, ay, bx, by):
    ex = bx - ax
    ey = by - ay
    l2 = ex * ex + ey * ey
    t = 0.0 if l2 == 0.0 else max(0.0, min(1.0, ((px - ax) * ex + (py - ay) * ey) / l2))
    return hypot(px - (ax + t * ex), py - (ay + t * ey))


def star_clearance(n, r_out, r_in):
    pts = star_points(n, r_out, r_in)
    return min(
        distance_to_segment(0.0, 0.0, pts[i][0], pts[i][1], pts[(i + 1) % len(pts)][0], pts[(i + 1) % len(pts)][1])
        for i in range(len(pts))
    )


def extract_params(seed):
    rng = random.Random(seed)
    n = rng.choice((5, 6, 7, 8))
    m = rng.choice((3, 4, 5, 6))
    r_out = 100.0
    r_in = rng.uniform(55.0, 75.0)
    height = rng.uniform(40.0, 80.0)
    twist = rng.uniform(15.0, 45.0)
    taper = rng.uniform(0.75, 0.95)
    clearance = star_clearance(n, r_out, r_in)
    r_hole = min(rng.uniform(0.3, 0.59) * r_in, clearance - OUTER_MARGIN)
    phase = rng.uniform(0.0, 2.0 * pi / m)
    shift_angle = rng.uniform(0.0, 2.0 * pi)
    shift = rng.uniform(0.3, 1.0) * (clearance - r_hole - HOLE_MARGIN)
    return PartParams(
        seed=seed,
        n=n,
        m=m,
        r_out=r_out,
        r_in=r_in,
        r_hole=r_hole,
        dx=shift * cos(shift_angle),
        dy=shift * sin(shift_angle),
        height=height,
        twist_deg=twist,
        taper=taper,
        hole_phase=phase,
        clearance=clearance,
    )


def poly_area(pts):
    total = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        total += x1 * y2 - x2 * y1
    return total / 2.0


def point_in_polygon(px, py, pts):
    inside = False
    n = len(pts)
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        if (ay > py) != (by > py):
            x_cross = ax + (py - ay) * (bx - ax) / (by - ay)
            if x_cross > px:
                inside = not inside
    return inside


def segments_cross(a, b, c, d):
    def orient(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    d1 = orient(a, b, c)
    d2 = orient(a, b, d)
    d3 = orient(c, d, a)
    d4 = orient(c, d, b)
    return d1 * d2 < 0 and d3 * d4 < 0


def point_in_triangle(p, a, b, c):
    def side(p1, p2, p3):
        return (p1[0] - p3[0]) * (p2[1] - p3[1]) - (p2[0] - p3[0]) * (p1[1] - p3[1])

    d1 = side(p, a, b)
    d2 = side(p, b, c)
    d3 = side(p, c, a)
    has_neg = d1 < -AREA_EPS or d2 < -AREA_EPS or d3 < -AREA_EPS
    has_pos = d1 > AREA_EPS or d2 > AREA_EPS or d3 > AREA_EPS
    return not (has_neg and has_pos)


def ear_clip(indices, pts):
    ring = list(indices)
    triangles = []
    while len(ring) > 3:
        n = len(ring)
        chosen = None
        best = None
        for i in range(n):
            a = ring[i - 1]
            b = ring[i]
            c = ring[(i + 1) % n]
            pa, pb, pc = pts[a], pts[b], pts[c]
            turn = (pb[0] - pa[0]) * (pc[1] - pb[1]) - (pb[1] - pa[1]) * (pc[0] - pb[0])
            if turn <= AREA_EPS:
                continue
            if best is None or turn > best[0]:
                best = (turn, i)
            blocked = False
            for q in ring:
                if q == a or q == b or q == c:
                    continue
                if point_in_triangle(pts[q], pa, pb, pc):
                    blocked = True
                    break
            if not blocked:
                chosen = i
                break
        if chosen is None:
            if best is None:
                raise ValueError("ear clipping failed")
            chosen = best[1]
        n = len(ring)
        triangles.append((ring[chosen - 1], ring[chosen], ring[(chosen + 1) % n]))
        del ring[chosen]
    triangles.append((ring[0], ring[1], ring[2]))
    return triangles


def find_bridge(outer_idx, hole_idx, pts):
    outer_pts = [pts[i] for i in outer_idx]
    hole_pts = [pts[i] for i in hole_idx]
    candidates = []
    for oi, o in enumerate(outer_idx):
        for hi, h in enumerate(hole_idx):
            po = pts[o]
            ph = pts[h]
            candidates.append(((po[0] - ph[0]) ** 2 + (po[1] - ph[1]) ** 2, oi, hi))
    candidates.sort()
    for _, oi, hi in candidates:
        a = pts[outer_idx[oi]]
        b = pts[hole_idx[hi]]
        mid = ((a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0)
        if not point_in_polygon(mid[0], mid[1], outer_pts) or point_in_polygon(mid[0], mid[1], hole_pts):
            continue
        crossed = False
        for ring in (outer_pts, hole_pts):
            for k in range(len(ring)):
                if segments_cross(a, b, ring[k], ring[(k + 1) % len(ring)]):
                    crossed = True
                    break
            if crossed:
                break
        if not crossed:
            return oi, hi
    raise ValueError("no bridge found")


def triangulate_annulus(outer_idx, hole_idx, pts):
    outer = list(outer_idx)
    hole = list(reversed(hole_idx))
    oi, hi_rev = find_bridge(outer, list(hole_idx), pts)
    hole_vertex = list(hole_idx)[hi_rev]
    start = hole.index(hole_vertex)
    hole_loop = hole[start:] + hole[:start]
    merged = outer[: oi + 1] + hole_loop + [hole_loop[0], outer[oi]] + outer[oi + 1 :]
    return ear_clip(merged, pts)


def layer_ring(points, t, params):
    angle = radians(params.twist_deg) * t
    s = 1.0 + (params.taper - 1.0) * t
    c = cos(angle)
    sn = sin(angle)
    return [(s * (x * c - y * sn), s * (x * sn + y * c)) for x, y in points]


def build_mesh(params, layers=1):
    if layers < 1:
        raise ValueError("layers must be positive")
    outer = star_points(params.n, params.r_out, params.r_in)
    hole = hole_points(params.m, params.r_hole, params.dx, params.dy, params.hole_phase)
    n_out = len(outer)
    n_hole = len(hole)
    per_layer = n_out + n_hole
    mesh = Mesh(params=params, layers=layers, outer_count=n_out, hole_count=n_hole)
    for j in range(layers + 1):
        t = j / layers
        z = params.height * t
        for x, y in layer_ring(outer, t, params) + layer_ring(hole, t, params):
            mesh.vertices.append([x, y, z, 1.0])
    for j in range(layers):
        base = j * per_layer
        nxt = base + per_layer
        for i in range(n_out):
            i2 = (i + 1) % n_out
            a, b, c, d = base + i, base + i2, nxt + i2, nxt + i
            mesh.triangles.append((a, b, c))
            mesh.triangles.append((a, c, d))
        for k in range(n_hole):
            k2 = (k + 1) % n_hole
            a, b, c, d = base + n_out + k, base + n_out + k2, nxt + n_out + k2, nxt + n_out + k
            mesh.triangles.append((a, c, b))
            mesh.triangles.append((a, d, c))
    pts = {i: (mesh.vertices[i][0], mesh.vertices[i][1]) for i in range(per_layer)}
    cap = triangulate_annulus(list(range(n_out)), list(range(n_out, per_layer)), pts)
    back = layers * per_layer
    for a, b, c in cap:
        mesh.triangles.append((a, c, b))
        mesh.triangles.append((back + a, back + b, back + c))
    mesh.edges = unique_edges(mesh.triangles)
    return mesh


def generate_part(seed, layers=1):
    return build_mesh(extract_params(seed), layers)


def unique_edges(triangles):
    seen = set()
    for a, b, c in triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            seen.add((u, v) if u < v else (v, u))
    return sorted(seen)


def euler_characteristic(mesh):
    return len(mesh.vertices) - len(mesh.edges) + len(mesh.triangles)


def is_closed_oriented(triangles):
    directed = {}
    for a, b, c in triangles:
        for u, v in ((a, b), (b, c), (c, a)):
            directed[(u, v)] = directed.get((u, v), 0) + 1
    if any(count != 1 for count in directed.values()):
        return False
    return all((v, u) in directed for (u, v) in directed)


def signed_volume(vertices, triangles):
    total = 0.0
    for a, b, c in triangles:
        va, vb, vc = vertices[a], vertices[b], vertices[c]
        cx = vb[1] * vc[2] - vb[2] * vc[1]
        cy = vb[2] * vc[0] - vb[0] * vc[2]
        cz = vb[0] * vc[1] - vb[1] * vc[0]
        total += va[0] * cx + va[1] * cy + va[2] * cz
    return total / 6.0


def transformed_vertices(mesh, model):
    return [model.apply_point((v[0], v[1], v[2])) for v in mesh.vertices]


def center_of_mass(points):
    n = len(points)
    return (
        sum(p[0] for p in points) / n,
        sum(p[1] for p in points) / n,
        sum(p[2] for p in points) / n,
    )


def surface_area(points, triangles):
    total = 0.0
    for a, b, c in triangles:
        n = cross(sub(points[b], points[a]), sub(points[c], points[a]))
        total += length(n) / 2.0
    return total
