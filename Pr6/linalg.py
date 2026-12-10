from math import cos, radians, sin, sqrt, tan

EPS = 1e-12


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def scale(a, k):
    return (a[0] * k, a[1] * k, a[2] * k)


def length(a):
    return sqrt(dot(a, a))


def normalize(a):
    n = length(a)
    if n <= EPS:
        raise ValueError("zero-length vector")
    return (a[0] / n, a[1] / n, a[2] / n)


class Mat4:
    __slots__ = ("m",)

    def __init__(self, rows=None):
        if rows is None:
            self.m = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
        else:
            self.m = [[float(rows[i][j]) for j in range(4)] for i in range(4)]

    def __matmul__(self, other):
        a = self.m
        b = other.m
        out = [[0.0] * 4 for _ in range(4)]
        for i in range(4):
            for j in range(4):
                total = 0.0
                for k in range(4):
                    total += a[i][k] * b[k][j]
                out[i][j] = total
        return Mat4(out)

    def apply(self, x, y, z, w=1.0):
        m = self.m
        return (
            m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3] * w,
            m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3] * w,
            m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3] * w,
            m[3][0] * x + m[3][1] * y + m[3][2] * z + m[3][3] * w,
        )

    def apply_point(self, p):
        r = self.apply(p[0], p[1], p[2], 1.0)
        return (r[0], r[1], r[2])

    def det3(self):
        m = self.m
        return (
            m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
        )

    def transposed(self):
        return Mat4([[self.m[j][i] for j in range(4)] for i in range(4)])

    def is_close(self, other, tol=1e-9):
        return all(abs(self.m[i][j] - other.m[i][j]) <= tol for i in range(4) for j in range(4))

    def rows(self):
        return [list(r) for r in self.m]

    def __repr__(self):
        return "Mat4(" + repr(self.m) + ")"


def identity():
    return Mat4()


def translation(dx, dy, dz):
    return Mat4([[1, 0, 0, dx], [0, 1, 0, dy], [0, 0, 1, dz], [0, 0, 0, 1]])


def scaling(sx, sy, sz):
    return Mat4([[sx, 0, 0, 0], [0, sy, 0, 0], [0, 0, sz, 0], [0, 0, 0, 1]])


def rot_x_cs(c, s):
    return Mat4([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]])


def rot_y_cs(c, s):
    return Mat4([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]])


def rot_z_cs(c, s):
    return Mat4([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def rotation_x(angle_deg):
    a = radians(angle_deg)
    return rot_x_cs(cos(a), sin(a))


def rotation_y(angle_deg):
    a = radians(angle_deg)
    return rot_y_cs(cos(a), sin(a))


def rotation_z(angle_deg):
    a = radians(angle_deg)
    return rot_z_cs(cos(a), sin(a))


def axis_direction(p1, p2):
    return normalize(sub(p2, p1))


def rotation_axis_rodrigues(p1, p2, angle_deg):
    ux, uy, uz = axis_direction(p1, p2)
    a = radians(angle_deg)
    c = cos(a)
    s = sin(a)
    t = 1.0 - c
    r = Mat4(
        [
            [t * ux * ux + c, t * ux * uy - s * uz, t * ux * uz + s * uy, 0],
            [t * ux * uy + s * uz, t * uy * uy + c, t * uy * uz - s * ux, 0],
            [t * ux * uz - s * uy, t * uy * uz + s * ux, t * uz * uz + c, 0],
            [0, 0, 0, 1],
        ]
    )
    return translation(p1[0], p1[1], p1[2]) @ r @ translation(-p1[0], -p1[1], -p1[2])


def rotation_axis_composition(p1, p2, angle_deg):
    ux, uy, uz = axis_direction(p1, p2)
    d = sqrt(uy * uy + uz * uz)
    if d < 1e-12:
        to_plane = identity()
        from_plane = identity()
        c1, s1 = 1.0, 0.0
    else:
        c1, s1 = uz / d, uy / d
        to_plane = rot_x_cs(c1, s1)
        from_plane = rot_x_cs(c1, -s1)
    to_z = rot_y_cs(d, -ux)
    from_z = rot_y_cs(d, ux)
    a = radians(angle_deg)
    spin = rot_z_cs(cos(a), sin(a))
    return (
        translation(p1[0], p1[1], p1[2])
        @ from_plane
        @ from_z
        @ spin
        @ to_z
        @ to_plane
        @ translation(-p1[0], -p1[1], -p1[2])
    )


def look_at(eye, target, up):
    f = normalize(sub(target, eye))
    r = normalize(cross(f, up))
    u = cross(r, f)
    return Mat4(
        [
            [r[0], r[1], r[2], -dot(r, eye)],
            [u[0], u[1], u[2], -dot(u, eye)],
            [-f[0], -f[1], -f[2], dot(f, eye)],
            [0, 0, 0, 1],
        ]
    )


def perspective(fov_deg, aspect, near, far):
    f = 1.0 / tan(radians(fov_deg) / 2.0)
    return Mat4(
        [
            [f / aspect, 0, 0, 0],
            [0, f, 0, 0],
            [0, 0, (far + near) / (near - far), 2.0 * far * near / (near - far)],
            [0, 0, -1, 0],
        ]
    )


ORTHO_PLANES = {
    "xy": Mat4([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [0, 0, 0, 1]]),
    "xz": Mat4([[1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 1]]),
    "yz": Mat4([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 1]]),
}


def orthographic(plane):
    return ORTHO_PLANES[plane]
