import numpy as np

from geometry import Rect
from vector_clip import clip_arrays


class SegmentQuadtree:
    def __init__(self, x1, y1, x2, y2, max_depth: int = 8, leaf_size: int = 32, bounds=None) -> None:
        self.max_depth = max_depth
        self.leaf_size = leaf_size
        min_x = np.minimum(x1, x2)
        max_x = np.maximum(x1, x2)
        min_y = np.minimum(y1, y2)
        max_y = np.maximum(y1, y2)
        if bounds is None:
            bounds = (float(min_x.min()), float(min_y.min()), float(max_x.max()), float(max_y.max()))
        self.bounds = bounds
        self.region = []
        self.start = []
        self.own_end = []
        self.end = []
        self.children = []
        self._chunks = []
        self._offset = 0
        self._build(np.arange(x1.shape[0]), bounds, 0, min_x, min_y, max_x, max_y)
        order = np.concatenate(self._chunks)
        self._chunks = []
        self.x1 = x1[order]
        self.y1 = y1[order]
        self.x2 = x2[order]
        self.y2 = y2[order]
        self.node_count = len(self.region)

    def _build(self, idx, region, depth, min_x, min_y, max_x, max_y) -> int:
        node = len(self.region)
        self.region.append(region)
        self.start.append(self._offset)
        self.children.append(None)
        self.own_end.append(0)
        self.end.append(0)
        x0, y0, xe, ye = region
        if depth >= self.max_depth or idx.size <= self.leaf_size:
            self._chunks.append(idx)
            self._offset += idx.size
            self.own_end[node] = self._offset
            self.end[node] = self._offset
            return node
        cx = (x0 + xe) / 2.0
        cy = (y0 + ye) / 2.0
        qx = np.where(max_x[idx] <= cx, 0, np.where(min_x[idx] >= cx, 1, -1))
        qy = np.where(max_y[idx] <= cy, 0, np.where(min_y[idx] >= cy, 1, -1))
        own = (qx < 0) | (qy < 0)
        own_idx = idx[own]
        self._chunks.append(own_idx)
        self._offset += own_idx.size
        self.own_end[node] = self._offset
        rest = idx[~own]
        quadrant = (qx + 2 * qy)[~own]
        kids = []
        for k in range(4):
            sub = rest[quadrant == k]
            if sub.size:
                child_region = (
                    cx if k & 1 else x0,
                    cy if k >> 1 else y0,
                    xe if k & 1 else cx,
                    ye if k >> 1 else cy,
                )
                kids.append(self._build(sub, child_region, depth + 1, min_x, min_y, max_x, max_y))
        self.children[node] = kids
        self.end[node] = self._offset
        return node

    def query(self, win: Rect):
        accepted = []
        tested = []
        stack = [0]
        visited = 0
        while stack:
            node = stack.pop()
            visited += 1
            x0, y0, xe, ye = self.region[node]
            if xe < win.lx or x0 > win.hx or ye < win.ly or y0 > win.hy:
                continue
            if x0 >= win.lx and xe <= win.hx and y0 >= win.ly and ye <= win.hy:
                accepted.append((self.start[node], self.end[node]))
                continue
            if self.own_end[node] > self.start[node]:
                tested.append((self.start[node], self.own_end[node]))
            kids = self.children[node]
            if kids:
                stack.extend(kids)
        parts = [
            tuple(arr[s:e] for arr in (self.x1, self.y1, self.x2, self.y2)) for s, e in accepted
        ]
        whole = sum(e - s for s, e in accepted)
        candidates = sum(e - s for s, e in tested)
        info = {"nodes": visited, "whole": whole, "candidates": candidates, "rejected": 0, "clipped": 0}
        if tested:
            cand = tuple(np.concatenate([arr[s:e] for s, e in tested]) for arr in (self.x1, self.y1, self.x2, self.y2))
            clipped, sub = clip_arrays(cand[0], cand[1], cand[2], cand[3], win)
            parts.append(clipped)
            info["rejected"] = sub["rejected"]
            info["clipped"] = sub["clipped"]
        if parts:
            out = tuple(np.concatenate([part[i] for part in parts]) for i in range(4))
        else:
            empty = np.empty(0)
            out = (empty, empty, empty, empty)
        info["visible"] = int(out[0].shape[0])
        return out, info
