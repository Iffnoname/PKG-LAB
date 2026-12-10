from dataclasses import dataclass

from linalg import Mat4, identity
from part_generator import (
    center_of_mass,
    euler_characteristic,
    generate_part,
    is_closed_oriented,
    surface_area,
    transformed_vertices,
)
from renderer import Camera, build_edge_faces, build_world

DEFAULT_P1 = (60.0, -40.0, 10.0)
DEFAULT_P2 = (-30.0, 80.0, 70.0)
DEFAULT_LIGHT = (250.0, -200.0, 300.0)


class Scene:
    def __init__(self, seed=1, layers=1):
        self.camera = Camera()
        self.light = DEFAULT_LIGHT
        self.show_axis = True
        self.axis_p1 = DEFAULT_P1
        self.axis_p2 = DEFAULT_P2
        self.model = identity()
        self.history = []
        self.mesh = None
        self._edge_faces = None
        self._world = None
        self.generate(seed, layers)

    def generate(self, seed, layers):
        self.seed = seed
        self.layers = layers
        self.mesh = generate_part(seed, layers)
        self._edge_faces = build_edge_faces(self.mesh.triangles)
        pts = [(v[0], v[1], v[2]) for v in self.mesh.vertices]
        self.camera.target = center_of_mass(pts)
        self.reset()

    def reset(self):
        self.model = identity()
        self.history = []
        self._world = None

    def apply(self, label, matrix):
        self.model = matrix @ self.model
        self.history.append((label, matrix))
        self._world = None

    def world(self):
        if self._world is None:
            self._world = build_world(self.mesh, self.model, self._edge_faces)
        return self._world

    def info(self):
        points = self.world().points
        triangles = self.mesh.triangles
        return {
            "vertices": len(self.mesh.vertices),
            "edges": len(self.mesh.edges),
            "faces": len(triangles),
            "euler": euler_characteristic(self.mesh),
            "closed": is_closed_oriented(triangles),
            "center": center_of_mass(points),
            "area": surface_area(points, triangles),
            "params": self.mesh.params,
        }
