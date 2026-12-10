def read_polygons(path: str):
    with open(path, "r", encoding="utf-8") as handle:
        tokens = handle.read().replace(",", ".").split()
    values = [float(token) for token in tokens]
    pos = 0
    count = int(values[pos])
    pos += 1
    rings = []
    for _ in range(count + 1):
        m = int(values[pos])
        pos += 1
        ring = [(values[pos + 2 * i], values[pos + 2 * i + 1]) for i in range(m)]
        pos += 2 * m
        rings.append(ring)
    return rings[:-1], rings[-1]


def write_polygons(path: str, subject: list, clip: list) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(f"{len(subject)}\n")
        for ring in subject + [clip]:
            handle.write(f"{len(ring)} " + " ".join(f"{x:g} {y:g}" for x, y in ring) + "\n")
