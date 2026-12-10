import argparse
import csv
import gc
from time import perf_counter

from linalg import rotation_axis_rodrigues
from part_generator import generate_part
from renderer import build_edge_faces, build_world, render_solid, visible_edges
from scene import DEFAULT_LIGHT, DEFAULT_P1, DEFAULT_P2, Scene

LAYER_STEPS = (1, 2, 4, 8, 16, 32, 64)
RESOLUTIONS = ((640, 480), (320, 240))


def best(repeats, function):
    result = None
    for _ in range(repeats):
        t0 = perf_counter()
        function()
        elapsed = perf_counter() - t0
        result = elapsed if result is None else min(result, elapsed)
    return result * 1000.0


def measure(seed=42, repeats=5):
    rows = []
    gc.disable()
    try:
        for layers in LAYER_STEPS:
            scene = Scene(seed, layers)
            mesh = scene.mesh
            edge_faces = build_edge_faces(mesh.triangles)
            model = rotation_axis_rodrigues(DEFAULT_P1, DEFAULT_P2, 37.0)
            row = {
                "layers": layers,
                "vertices": len(mesh.vertices),
                "triangles": len(mesh.triangles),
                "generate_ms": best(repeats, lambda: generate_part(seed, layers)),
                "world_ms": best(repeats, lambda: build_world(mesh, model, edge_faces)),
            }
            world = build_world(mesh, model, edge_faces)
            for width, height in RESOLUTIONS:
                row[f"solid_{width}_ms"] = best(
                    repeats, lambda: render_solid(world, scene.camera, DEFAULT_LIGHT, width, height, True, True)
                )
            row["wire_ms"] = best(repeats, lambda: visible_edges(world, scene.camera, 640, 480, True))
            rows.append(row)
    finally:
        gc.enable()
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--csv", default="")
    args = parser.parse_args()
    rows = measure(args.seed, args.repeats)
    header = list(rows[0])
    print(" | ".join(header))
    for row in rows:
        print(" | ".join(f"{row[k]:.2f}" if isinstance(row[k], float) else str(row[k]) for k in header))
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.writer(handle, delimiter=";")
            writer.writerow(header)
            for row in rows:
                writer.writerow([f"{row[k]:.3f}" if isinstance(row[k], float) else row[k] for k in header])


if __name__ == "__main__":
    main()
