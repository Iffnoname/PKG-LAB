from geometry import EPS, ensure_ccw, ensure_cw, intersect_segments, locate, signed_area


class Node:
    __slots__ = ("x", "y", "next", "prev", "twin", "crossing", "entering", "visited", "ring")

    def __init__(self, x: float, y: float, ring: int = 0) -> None:
        self.x = x
        self.y = y
        self.next = None
        self.prev = None
        self.twin = None
        self.crossing = False
        self.entering = False
        self.visited = False
        self.ring = ring


def _key(point) -> tuple:
    return round(point[0] * 1e6), round(point[1] * 1e6)


def clean_ring(ring: list) -> list:
    out = []
    for point in ring:
        if not out or abs(point[0] - out[-1][0]) > EPS or abs(point[1] - out[-1][1]) > EPS:
            out.append((float(point[0]), float(point[1])))
    while len(out) > 1 and abs(out[0][0] - out[-1][0]) <= EPS and abs(out[0][1] - out[-1][1]) <= EPS:
        out.pop()
    return out


def split_self_intersections(ring: list) -> list:
    ring = clean_ring(ring)
    n = len(ring)
    if n < 3:
        return []
    inserts = [[] for _ in range(n)]
    for i in range(n):
        a = ring[i]
        b = ring[(i + 1) % n]
        for j in range(i + 1, n):
            if j == i + 1 or (i == 0 and j == n - 1):
                continue
            c = ring[j]
            d = ring[(j + 1) % n]
            hit = intersect_segments(a, b, c, d)
            if hit is None:
                continue
            t, u = hit
            point = (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]))
            inserts[i].append((t, point))
            inserts[j].append((u, point))
    points = []
    for i in range(n):
        points.append(ring[i])
        for _, point in sorted(inserts[i], key=lambda item: item[0]):
            points.append(point)
    stack = []
    index = {}
    loops = []
    for point in points:
        k = _key(point)
        if k in index:
            at = index[k]
            loops.append(stack[at:])
            for removed in stack[at + 1 :]:
                index.pop(_key(removed), None)
            del stack[at + 1 :]
        else:
            index[k] = len(stack)
            stack.append(point)
    loops.append(stack)
    result = []
    for loop in loops:
        loop = clean_ring(loop)
        if len(loop) >= 3 and abs(signed_area(loop)) > EPS:
            result.append(loop)
    return result


def normalize_rings(rings: list) -> list:
    simple = []
    for ring in rings:
        simple.extend(split_self_intersections(ring))
    out = []
    for i, ring in enumerate(simple):
        probe = ((ring[0][0] + ring[1][0]) / 2.0, (ring[0][1] + ring[1][1]) / 2.0)
        depth = 0
        for j, other in enumerate(simple):
            if i != j and locate(probe[0], probe[1], other) > 0:
                depth += 1
        out.append(ensure_ccw(ring) if depth % 2 == 0 else ensure_cw(ring))
    return out


def _build_list(ring: list, ring_id: int) -> list:
    nodes = [Node(x, y, ring_id) for x, y in ring]
    n = len(nodes)
    for i in range(n):
        nodes[i].next = nodes[(i + 1) % n]
        nodes[i].prev = nodes[(i - 1) % n]
    return nodes


def _splice(after: Node, node: Node) -> None:
    node.prev = after
    node.next = after.next
    after.next.prev = node
    after.next = node


def _classify(node: Node, clip: list) -> None:
    before = ((node.x + node.prev.x) / 2.0, (node.y + node.prev.y) / 2.0)
    after = ((node.x + node.next.x) / 2.0, (node.y + node.next.y) / 2.0)
    before_in = locate(before[0], before[1], clip) >= 0
    after_in = locate(after[0], after[1], clip) >= 0
    if before_in == after_in:
        node.crossing = False
        node.twin.crossing = False
    else:
        node.entering = after_in


def _ring_state(ring: list, other: list) -> int:
    for x, y in ring:
        state = locate(x, y, other)
        if state != 0:
            return state
    return 1


def weiler_atherton(subject_rings: list, clip_ring: list) -> list:
    subject = normalize_rings(subject_rings)
    clip_pts = clean_ring(clip_ring)
    if len(clip_pts) < 3 or abs(signed_area(clip_pts)) <= EPS or not subject:
        return []
    clip_pts = ensure_ccw(clip_pts)
    s_lists = [_build_list(ring, r) for r, ring in enumerate(subject)]
    c_nodes = _build_list(clip_pts, -1)
    s_inserts = {}
    c_inserts = {}
    pairs = []
    for r, ring in enumerate(subject):
        n = len(ring)
        for i in range(n):
            a = ring[i]
            b = ring[(i + 1) % n]
            for j in range(len(clip_pts)):
                c = clip_pts[j]
                d = clip_pts[(j + 1) % len(clip_pts)]
                hit = intersect_segments(a, b, c, d)
                if hit is None:
                    continue
                t, u = hit
                x = a[0] + t * (b[0] - a[0])
                y = a[1] + t * (b[1] - a[1])
                if t == 0.0:
                    s_node = s_lists[r][i]
                elif t == 1.0:
                    s_node = s_lists[r][(i + 1) % n]
                else:
                    s_node = None
                    for known_t, known in s_inserts.get((r, i), []):
                        if abs(known_t - t) * ((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2) ** 0.5 <= EPS:
                            s_node = known
                            break
                    if s_node is None:
                        s_node = Node(x, y, r)
                        s_inserts.setdefault((r, i), []).append((t, s_node))
                if u == 0.0:
                    c_node = c_nodes[j]
                elif u == 1.0:
                    c_node = c_nodes[(j + 1) % len(clip_pts)]
                else:
                    c_node = None
                    for known_u, known in c_inserts.get(j, []):
                        if abs(known_u - u) * ((d[0] - c[0]) ** 2 + (d[1] - c[1]) ** 2) ** 0.5 <= EPS:
                            c_node = known
                            break
                    if c_node is None:
                        c_node = Node(x, y, -1)
                        c_inserts.setdefault(j, []).append((u, c_node))
                pairs.append((s_node, c_node))
    for (r, i), items in s_inserts.items():
        after = s_lists[r][i]
        for _, node in sorted(items, key=lambda item: item[0]):
            _splice(after, node)
            after = node
    for j, items in c_inserts.items():
        after = c_nodes[j]
        for _, node in sorted(items, key=lambda item: item[0]):
            _splice(after, node)
            after = node
    crossing_nodes = []
    for s_node, c_node in pairs:
        if s_node.twin is None and c_node.twin is None:
            s_node.twin = c_node
            c_node.twin = s_node
            s_node.crossing = True
            c_node.crossing = True
            crossing_nodes.append(s_node)
    for node in crossing_nodes:
        _classify(node, clip_pts)
    entering = [node for node in crossing_nodes if node.crossing and node.entering]
    result = []
    limit = 8 * (sum(len(r) for r in subject) + len(clip_pts) + 2 * len(pairs) + 8)
    for start in entering:
        if start.visited:
            continue
        ring = []
        cur = start
        steps = 0
        ok = True
        while True:
            cur.visited = True
            cur.twin.visited = True
            ring.append((cur.x, cur.y))
            cur = cur.next
            while not cur.crossing:
                ring.append((cur.x, cur.y))
                cur = cur.next
                steps += 1
                if steps > limit:
                    ok = False
                    break
            if not ok:
                break
            cur.visited = True
            cur.twin.visited = True
            ring.append((cur.x, cur.y))
            cur = cur.twin.next
            while not cur.crossing:
                ring.append((cur.x, cur.y))
                cur = cur.next
                steps += 1
                if steps > limit:
                    ok = False
                    break
            if not ok:
                break
            cur = cur.twin
            if cur is start or cur.visited:
                break
            steps += 1
            if steps > limit:
                ok = False
                break
        if ok:
            ring = clean_ring(ring)
            if len(ring) >= 3 and abs(signed_area(ring)) > EPS:
                result.append(ring)
    crossings_per_ring = {}
    for node in crossing_nodes:
        if node.crossing:
            crossings_per_ring[node.ring] = crossings_per_ring.get(node.ring, 0) + 1
    for r, ring in enumerate(subject):
        if crossings_per_ring.get(r, 0) == 0 and _ring_state(ring, clip_pts) > 0:
            result.append(list(ring))
    if not crossings_per_ring:
        probes = list(clip_pts)
        probes += [
            ((clip_pts[i][0] + clip_pts[(i + 1) % len(clip_pts)][0]) / 2.0, (clip_pts[i][1] + clip_pts[(i + 1) % len(clip_pts)][1]) / 2.0)
            for i in range(len(clip_pts))
        ]
        clip_inside = False
        for x, y in probes:
            states = [locate(x, y, ring) for ring in subject]
            if all(state != 0 for state in states):
                clip_inside = sum(1 for state in states if state > 0) % 2 == 1
                break
        if clip_inside:
            result.append(list(clip_pts))
    return result


def total_area(rings: list) -> float:
    return sum(signed_area(ring) for ring in rings)
