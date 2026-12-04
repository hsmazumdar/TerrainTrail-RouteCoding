"""Natural-terrain canvases and their trail networks (design section: Worlds).

A canvas is an N x N grid. Height comes from fractal value noise shaped per terrain family,
followed by thermal erosion. Entering a cell costs effort = 0.2 + A_SLOPE*slope + B_ROUGH*rough.

Trails follow the terrain's own structure (v3, 3 Dec 2026): drainage lines (cells with a large upslope
area under D8 water flow over the depression-filled height) and ridge crests (the same computed on the
inverted height). Separate pieces are joined once by a minimum spanning set of single connector paths.
There is no repeated walking and no wear. The network is thinned to one cell wide and turned into a trail
graph whose nodes are forks (3+ branches) and dead ends, and whose edges are the cell runs between them.
The earlier generator (v2) is kept as generate_canvas_v2 for reference only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

FAMILIES = ["valley", "ridges", "mesa", "hills", "floodplain"]
GRADES = ["E", "M", "H"]          # Easy, Moderate, Hard (prior knowledge)
A_SLOPE = 14.0
B_ROUGH = 2.0
N_SEEDS = 48
N_PAIRS = 320
N_ROUNDS = 3
T_USE = 2
MIN_SPUR = 4
MERGE_LEN = 2

# 8 directions, index 0 = north, clockwise (y grows downward)
DX = (0, 1, 1, 1, 0, -1, -1, -1)
DY = (-1, -1, 0, 1, 1, 1, 0, -1)


# ----------------------------------------------------------------------------- noise
def value_noise(n: int, rng: np.random.Generator, cells: int) -> np.ndarray:
    """Smooth noise: random (cells+4)^2 grid, cubic upsampled by n/cells, centre n x n crop."""
    g = rng.random((cells + 4, cells + 4))
    z = ndimage.zoom(g, n / cells, order=3)
    off = (z.shape[0] - n) // 2
    return z[off:off + n, off:off + n]


def fbm(n: int, rng: np.random.Generator, base: int = 3, octaves: int = 5, gain: float = 0.5) -> np.ndarray:
    total = np.zeros((n, n))
    amp, norm, cells = 1.0, 0.0, base
    for _ in range(octaves):
        total += amp * value_noise(n, rng, max(2, cells))
        norm += amp
        amp *= gain
        cells *= 2
        if cells > n // 2:
            break
    t = total / norm
    return (t - t.min()) / (t.max() - t.min() + 1e-12)


def thermal_erosion(h: np.ndarray, iters: int = 30, talus: float = 0.012, k: float = 0.25) -> np.ndarray:
    h = h.copy()
    for _ in range(iters):
        lap = np.zeros_like(h)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = np.roll(np.roll(h, dy, 0), dx, 1)
            d = h - nb
            move = np.where(d > talus, (d - talus) * k / 4, 0.0)
            lap -= move
            lap += np.roll(np.roll(move, -dy, 0), -dx, 1)
        h += lap
    return h


# ----------------------------------------------------------------------------- families
def shape_family(family: str, n: int, rng: np.random.Generator):
    """Return (height in [0,1], wetness in [0,1]). Feature sizes stay constant in cells as n grows."""
    yy, xx = np.mgrid[0:n, 0:n] / n
    sc = n / 128.0
    base = fbm(n, rng, base=max(2, int(3 * sc)), octaves=5)
    wet = np.zeros((n, n))
    if family == "valley":
        # meandering main valley plus two tributaries
        ph, amp = rng.random() * 6.28, 0.08 + 0.06 * rng.random()
        horizontal = rng.random() < 0.5
        u, v = (xx, yy) if horizontal else (yy, xx)
        centre = 0.5 + amp * np.sin(2 * math.pi * 1.5 * sc * u + ph)
        d = np.abs(v - centre)
        h = 0.45 * base + 0.9 * np.clip(d / 0.35, 0, 1) ** 0.8
        for _ in range(2):
            p0 = rng.random()
            dt = np.abs(u - p0 - 0.15 * (v - centre))
            h -= 0.18 * np.exp(-(dt / 0.04) ** 2) * (d > 0.04)
        wet = np.exp(-(d / 0.03) ** 2)
    elif family == "ridges":
        r = 1.0 - np.abs(2 * fbm(n, rng, base=max(2, int(2 * sc)), octaves=5) - 1)
        h = 0.75 * r ** 2.2 + 0.25 * base
    elif family == "mesa":
        levels = 4
        t = np.floor(base * levels) / levels
        h = 0.8 * ndimage.uniform_filter(t, 3) + 0.2 * fbm(n, rng, base=max(2, int(6 * sc)), octaves=3)
    elif family == "hills":
        h = fbm(n, rng, base=max(2, int(2 * sc)), octaves=3, gain=0.4)
        h = 0.6 * h
    elif family == "floodplain":
        h = 0.15 * fbm(n, rng, base=max(2, int(2 * sc)), octaves=2)
        ch = fbm(n, rng, base=max(2, int(4 * sc)), octaves=3)
        ch2 = fbm(n, rng, base=max(2, int(5 * sc)), octaves=3)
        wet = np.clip(1 - np.minimum(np.abs(ch - 0.5), np.abs(ch2 - 0.5)) / 0.06, 0, 1)
        h = h - 0.05 * wet
    else:
        raise ValueError(family)
    h = (h - h.min()) / (h.max() - h.min() + 1e-12)
    return h, wet


# ----------------------------------------------------------------------------- canvas
@dataclass
class Edge:
    a: int                      # node id at start of cells
    b: int                      # node id at end of cells
    cells: list                 # list of (x, y) from node a's cell (exclusive) to node b's cell (exclusive)


@dataclass
class Canvas:
    name: str
    family: str
    n: int
    height: np.ndarray
    effort: np.ndarray
    trail: np.ndarray           # bool mask, one cell wide
    grade: np.ndarray           # int 0/1/2 on trail cells, -1 elsewhere
    node_cell: list = field(default_factory=list)   # node id -> representative (x, y)
    node_kind: list = field(default_factory=list)   # 'fork' or 'end'
    edges: list = field(default_factory=list)       # Edge objects
    adj: dict = field(default_factory=dict)         # node -> list of (edge_id, other_node, forward: bool)

    # ---- helpers used by robot / encoder
    def edge_cells_from(self, eid: int, start_node: int):
        e = self.edges[eid]
        return e.cells if start_node == e.a else list(reversed(e.cells))

    def edge_cost_from(self, eid: int, start_node: int) -> float:
        e = self.edges[eid]
        end = e.b if start_node == e.a else e.a
        cx, cy = self.node_cell[end]
        return float(sum(self.effort[y, x] for x, y in e.cells) + self.effort[cy, cx])

    def degree(self, node: int) -> int:
        return len(self.adj.get(node, []))


def grade_thresholds(efforts: np.ndarray):
    return float(np.percentile(efforts, 33)), float(np.percentile(efforts, 67))


def _grid_graph(cost: np.ndarray) -> csr_matrix:
    n = cost.shape[0]
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, w = [], [], []
    for d in range(8):
        dx, dy = DX[d], DY[d]
        ys = slice(max(0, -dy), n - max(0, dy))
        xs = slice(max(0, -dx), n - max(0, dx))
        yt = slice(max(0, dy), n - max(0, -dy))
        xt = slice(max(0, dx), n - max(0, -dx))
        rows.append(idx[ys, xs].ravel())
        cols.append(idx[yt, xt].ravel())
        w.append(cost[yt, xt].ravel() * (math.sqrt(2.0) if dx and dy else 1.0))
    return csr_matrix((np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n))


def _path(pred_row: np.ndarray, src: int, dst: int):
    out, cur = [], dst
    while cur != src and cur >= 0:
        out.append(cur)
        cur = pred_row[cur]
    if cur != src:
        return None
    out.append(src)
    return out[::-1]


def _zhang_suen(mask: np.ndarray) -> np.ndarray:
    img = np.pad(mask.astype(np.uint8), 1)
    changed = True
    while changed:
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]; p3 = img[:-2, 2:]; p4 = img[1:-1, 2:]; p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]; p7 = img[2:, :-2]; p8 = img[1:-1, :-2]; p9 = img[:-2, :-2]
            c = img[1:-1, 1:-1]
            nbrs = [p2, p3, p4, p5, p6, p7, p8, p9]
            b = sum(x.astype(int) for x in nbrs)
            seq = nbrs + [p2]
            a = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(int) for i in range(8))
            if step == 0:
                m = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                m = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            rem = (c == 1) & (b >= 2) & (b <= 6) & (a == 1) & m
            if rem.any():
                img[1:-1, 1:-1][rem] = 0
                changed = True
    return img[1:-1, 1:-1].astype(bool)


def _prune_spurs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Remove dead-end spurs shorter than min_len cells (thinning artefacts)."""
    m = mask.copy()
    n = m.shape[0]
    for _ in range(3):
        ends = [(x, y) for y, x in np.argwhere(m) if len(_ring_branches(m, x, y)) == 1]
        for x, y in ends:
            path, cur, prev = [(x, y)], (x, y), None
            while len(path) <= min_len:
                nbs = [(cur[0] + DX[d], cur[1] + DY[d]) for d in range(8)
                       if 0 <= cur[0] + DX[d] < n and 0 <= cur[1] + DY[d] < n and m[cur[1] + DY[d], cur[0] + DX[d]]
                       and (cur[0] + DX[d], cur[1] + DY[d]) not in path]
                if len(_ring_branches(m, *cur)) >= 3 and len(path) > 1:
                    path.pop()  # keep the junction cell
                    for px, py in path:
                        m[py, px] = False
                    break
                if len(nbs) != 1 and not (len(path) == 1 and len(nbs) >= 1):
                    break
                prev, cur = cur, nbs[0]
                path.append(cur)
    return m


def _ring_branches(mask: np.ndarray, x: int, y: int):
    """Groups of 8-adjacent trail neighbours around (x, y) that are connected among themselves."""
    n = mask.shape[0]
    nb = [d for d in range(8) if 0 <= x + DX[d] < n and 0 <= y + DY[d] < n and mask[y + DY[d], x + DX[d]]]
    groups, seen = [], set()
    for d in nb:
        if d in seen:
            continue
        stack, g = [d], []
        seen.add(d)
        while stack:
            k = stack.pop()
            g.append(k)
            for k2 in nb:
                if k2 in seen:
                    continue
                ax, ay = x + DX[k], y + DY[k]
                bx, by = x + DX[k2], y + DY[k2]
                if max(abs(ax - bx), abs(ay - by)) == 1:
                    seen.add(k2)
                    stack.append(k2)
        groups.append(g)
    return groups


def m_neighbours(mask: np.ndarray, x: int, y: int):
    """m-adjacency: orthogonal trail neighbours, plus diagonal ones not already linked through a shared
    orthogonal trail neighbour (removes the triangles that make staircases look like forks)."""
    n = mask.shape[0]
    def on(a, b):
        return 0 <= a < n and 0 <= b < n and mask[b, a]
    out = []
    for d in range(8):
        x1, y1 = x + DX[d], y + DY[d]
        if not on(x1, y1):
            continue
        if DX[d] and DY[d] and (on(x + DX[d], y) or on(x, y + DY[d])):
            continue
        out.append((x1, y1))
    return out


def build_trail_graph(cv: Canvas):
    mask, n = cv.trail, cv.n
    deg = np.zeros((n, n), int)
    ys, xs = np.nonzero(mask)
    nbr = {}
    for x, y in zip(xs.tolist(), ys.tolist()):
        nb = m_neighbours(mask, x, y)
        nbr[(x, y)] = nb
        deg[y, x] = len(nb)
    junction = mask & (deg >= 3)
    lab, nl = ndimage.label(junction, structure=np.ones((3, 3)))
    node_of = -np.ones((n, n), int)
    node_cell, node_kind = [], []
    for k in range(1, nl + 1):
        pts = np.argwhere(lab == k)
        c = pts.mean(0)
        j = int(np.argmin(((pts - c) ** 2).sum(1)))
        node_cell.append((int(pts[j][1]), int(pts[j][0])))
        node_kind.append("fork")
        node_of[lab == k] = len(node_cell) - 1
    for (x, y), nb in nbr.items():
        if len(nb) == 1:
            node_of[y, x] = len(node_cell)
            node_cell.append((int(x), int(y)))
            node_kind.append("end")
    edges, seen = [], set()
    for (x0, y0), nb0 in nbr.items():
        nid = node_of[y0, x0]
        if nid < 0:
            continue
        for start in nb0:
            if node_of[start[1], start[0]] == nid:
                continue
            path, prev, cur = [], (x0, y0), start
            while node_of[cur[1], cur[0]] < 0:
                path.append(cur)
                nxt = [c for c in nbr[cur] if c != prev]
                if len(nxt) != 1:
                    break
                prev, cur = cur, nxt[0]
            other = int(node_of[cur[1], cur[0]])
            if other < 0:
                continue
            key = (min(nid, other), max(nid, other), tuple(sorted(path)))
            if key in seen:
                continue
            seen.add(key)
            edges.append(Edge(int(nid), other, path))
    # contract very short edges between forks (one junction split in two)
    parent = list(range(len(node_cell)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for e in edges:
        if len(e.cells) <= MERGE_LEN and node_kind[e.a] == "fork" and node_kind[e.b] == "fork":
            parent[find(e.a)] = find(e.b)
    groups = {}
    for i in range(len(node_cell)):
        groups.setdefault(find(i), []).append(i)
    remap, new_cells, new_kind = {}, [], []
    for members in groups.values():
        pts = np.array([node_cell[m] for m in members], float)
        best = members[int(np.argmin(((pts - pts.mean(0)) ** 2).sum(1)))]
        for m in members:
            remap[m] = len(new_cells)
        new_cells.append(node_cell[best])
        new_kind.append(node_kind[best])
    edges = [Edge(remap[e.a], remap[e.b], e.cells) for e in edges if remap[e.a] != remap[e.b]]
    adj = {i: [] for i in range(len(new_cells))}
    for eid, e in enumerate(edges):
        adj[e.a].append((eid, e.b, True))
        adj[e.b].append((eid, e.a, False))
    cv.node_cell, cv.edges, cv.adj = new_cells, edges, adj
    cv.node_kind = ["end" if len(adj[i]) == 1 else ("fork" if len(adj[i]) >= 3 else "pass")
                    for i in range(len(new_cells))]
    return cv


# ----------------------------------------------------------------------------- drainage and ridge network (v3)
FLOW_AREA = 60          # upslope cells (at 128x128) needed to call a cell part of a drainage or ridge line
MIN_PIECE = 12          # pieces of the network smaller than this many cells are dropped before joining


def priority_flood(h: np.ndarray) -> np.ndarray:
    """Depression filling (Barnes et al. 2014 style): every cell drains to the border along non-ascending paths."""
    import heapq as _hq
    n = h.shape[0]
    out = h.copy()
    done = np.zeros((n, n), bool)
    pq = []
    for x in range(n):
        for y in (0, n - 1):
            _hq.heappush(pq, (out[y, x], y, x)); done[y, x] = True
    for y in range(1, n - 1):
        for x in (0, n - 1):
            _hq.heappush(pq, (out[y, x], y, x)); done[y, x] = True
    eps = 1e-7
    while pq:
        z, y, x = _hq.heappop(pq)
        for d in range(8):
            yy, xx = y + DY[d], x + DX[d]
            if 0 <= yy < n and 0 <= xx < n and not done[yy, xx]:
                done[yy, xx] = True
                if out[yy, xx] <= z:
                    out[yy, xx] = z + eps
                _hq.heappush(pq, (out[yy, xx], yy, xx))
    return out


def flow_accumulation(h: np.ndarray) -> np.ndarray:
    """D8 upslope area: cells are visited from high to low and pass their area to the steepest lower neighbour."""
    n = h.shape[0]
    acc = np.ones(n * n)
    flat = h.ravel()
    order = np.argsort(-flat, kind="stable")
    for c in order:
        y, x = divmod(int(c), n)
        best, bd = -1, 0.0
        for d in range(8):
            yy, xx = y + DY[d], x + DX[d]
            if 0 <= yy < n and 0 <= xx < n:
                drop = (flat[c] - flat[yy * n + xx]) / (1.4142 if DX[d] and DY[d] else 1.0)
                if drop > bd:
                    bd, best = drop, yy * n + xx
        if best >= 0:
            acc[best] += acc[c]
    return acc.reshape(n, n)


def drainage_ridge_network(h: np.ndarray, effort: np.ndarray, area: float) -> np.ndarray:
    """Union of drainage lines and ridge crests, small pieces dropped, pieces joined by single connector paths
    (a minimum spanning set over pieces, each connector the least-effort path between the two pieces)."""
    n = h.shape[0]
    thr = FLOW_AREA * area ** 0.5            # line density stays similar in cells as the canvas grows
    drain = flow_accumulation(priority_flood(h)) >= thr
    ridge = flow_accumulation(priority_flood(1.0 - h)) >= thr
    net = drain | ridge
    m = 3                                     # keep lines off the border, where D8 lines pile up
    net[:m, :] = net[-m:, :] = False
    net[:, :m] = net[:, -m:] = False
    lab, nl = ndimage.label(net, structure=np.ones((3, 3)))
    if nl == 0:
        return net
    sizes = ndimage.sum(net, lab, range(1, nl + 1))
    keep = [k + 1 for k in range(nl) if sizes[k] >= MIN_PIECE * area ** 0.5]
    net = np.isin(lab, keep)
    lab, nl = ndimage.label(net, structure=np.ones((3, 3)))
    if nl <= 1:
        return net
    # Join pieces: repeatedly connect the piece holding the main network to its cheapest-to-reach other piece.
    g = _grid_graph(effort)
    joined = lab == 1
    remaining = set(range(2, nl + 1))
    while remaining:
        src = np.flatnonzero(joined.ravel())
        dist, pred, srcs = dijkstra(g, directed=True, indices=src, return_predecessors=True, min_only=True)
        best_k, best_c, best_d = None, None, np.inf
        for k in remaining:
            cells = np.flatnonzero((lab == k).ravel())
            j = cells[int(np.argmin(dist[cells]))]
            if dist[j] < best_d:
                best_k, best_c, best_d = k, int(j), float(dist[j])
        if best_k is None or not np.isfinite(best_d):
            break
        cur, flat = best_c, joined.ravel().copy()
        while cur >= 0 and not flat[cur]:
            flat[cur] = True
            cur = int(pred[cur])
        joined = flat.reshape(n, n) | (lab == best_k)
        remaining.discard(best_k)
    return joined


LOOPS = 0               # E15: extra loop-closing connectors per 128x128 of area (0 = tree-like v3 networks)


def add_loops(trail: np.ndarray, effort: np.ndarray, n_loops: int, rng: np.random.Generator, n: int) -> np.ndarray:
    """Close loops: join pairs of trail cells that are near in the plane but far apart along the trail, each by its
    least-effort connector path. Gives networks with cycles and more forks, like real path networks."""
    from collections import deque
    trail = trail.copy()
    g = _grid_graph(effort)
    rmin, rmax = 6 * n / 128, 18 * n / 128
    for _ in range(n_loops * 6):
        if n_loops <= 0:
            break
        cells = np.argwhere(trail)
        a = cells[rng.integers(len(cells))]
        d = np.hypot(*(cells - a).T)
        cand = cells[(d >= rmin) & (d <= rmax)]
        if len(cand) == 0:
            continue
        # trail distance from a (BFS on the trail mask, 8-connected), limited to 4 * rmax
        lim = int(4 * rmax)
        dist = {tuple(a): 0}
        q = deque([tuple(a)])
        while q:
            y, x = q.popleft()
            if dist[(y, x)] >= lim:
                continue
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    yy, xx = y + dy, x + dx
                    if (dy or dx) and 0 <= yy < n and 0 <= xx < n and trail[yy, xx] and (yy, xx) not in dist:
                        dist[(yy, xx)] = dist[(y, x)] + 1
                        q.append((yy, xx))
        far = [c for c in cand if tuple(c) not in dist]
        if not far:
            continue
        b = far[rng.integers(len(far))]
        src, dst = int(a[0] * n + a[1]), int(b[0] * n + b[1])
        _, pred = dijkstra(g, directed=True, indices=src, return_predecessors=True)
        cur = dst
        while cur >= 0 and cur != src:
            trail.flat[cur] = True
            cur = int(pred[cur])
        n_loops -= 1
    return trail


def generate_canvas(family: str, seed: int, n: int = 128, thresholds=None, name: str | None = None) -> Canvas:
    """v3 canvas: trails follow drainage lines and ridge crests (see module docstring)."""
    rng = np.random.default_rng(seed)
    h, wet = shape_family(family, n, rng)
    h = thermal_erosion(h)
    gy, gx = np.gradient(h * n / 8.0)
    slope = np.hypot(gx, gy)
    rough = 0.6 * fbm(n, rng, base=int(12 * n / 128), octaves=3) + 0.8 * wet
    effort = 0.2 + A_SLOPE * slope / 8.0 + B_ROUGH * rough
    area = (n / 128.0) ** 2
    trail = drainage_ridge_network(h, effort, area)
    if LOOPS > 0:
        trail = add_loops(trail, effort, int(round(LOOPS * area)), np.random.default_rng(seed + 7919), n)
    trail = ndimage.binary_closing(ndimage.binary_dilation(trail, np.ones((3, 3))), np.ones((3, 3)))
    trail = _zhang_suen(trail)
    trail = _prune_spurs(trail, MIN_SPUR)
    lab, nl = ndimage.label(trail, structure=np.ones((3, 3)))
    if nl > 1:
        sizes = ndimage.sum(trail, lab, range(1, nl + 1))
        trail = lab == (1 + int(np.argmax(sizes)))
    grade = -np.ones((n, n), int)
    lo, hi = thresholds if thresholds else grade_thresholds(effort[trail])
    grade[trail] = np.where(effort[trail] <= lo, 0, np.where(effort[trail] <= hi, 1, 2))
    cv = Canvas(name or f"{family}-{seed}", family, n, h, effort, trail, grade)
    return build_trail_graph(cv)


def generate_canvas_v2(family: str, seed: int, n: int = 128, thresholds=None, name: str | None = None) -> Canvas:
    """v2 generator (worn least-effort trails). Kept for reference only; not used by the v3 study."""
    rng = np.random.default_rng(seed)
    h, wet = shape_family(family, n, rng)
    h = thermal_erosion(h)
    gy, gx = np.gradient(h * n / 8.0)          # slope in height-units per cell, scaled
    slope = np.hypot(gx, gy)
    rough = 0.6 * fbm(n, rng, base=int(12 * n / 128), octaves=3) + 0.8 * wet
    effort = 0.2 + A_SLOPE * slope / 8.0 + B_ROUGH * rough
    # emergent trails
    flat_score = slope + 0.3 * rough + 0.05 * rng.random((n, n))
    cand = np.argwhere(flat_score < np.percentile(flat_score, 25))
    margin = 4
    cand = cand[(cand[:, 0] > margin) & (cand[:, 0] < n - margin) & (cand[:, 1] > margin) & (cand[:, 1] < n - margin)]
    area = (n / 128.0) ** 2
    n_seeds, n_pairs = int(N_SEEDS * area ** 0.75), int(N_PAIRS * area ** 0.75)
    pick = rng.choice(len(cand), size=min(n_seeds, len(cand)), replace=False)
    seeds = [int(cand[i][0] * n + cand[i][1]) for i in pick]
    use = np.zeros((n, n))
    for _ in range(N_ROUNDS):
        disc = 0.35 + 0.65 * np.exp(-use / 2.0)
        g = _grid_graph(effort * disc)
        dist, pred = dijkstra(g, directed=True, indices=seeds, return_predecessors=True)
        round_use = np.zeros(n * n)
        for _ in range(n_pairs):
            i, j = rng.choice(len(seeds), 2, replace=False)
            p = _path(pred[i], seeds[i], seeds[j])
            if p:
                round_use[p] += 1
        use += round_use.reshape(n, n)
    trail = use >= T_USE
    trail = ndimage.binary_closing(ndimage.binary_dilation(trail, np.ones((3, 3))), np.ones((3, 3)))
    trail = _zhang_suen(trail)
    trail = _prune_spurs(trail, MIN_SPUR)
    lab, nl = ndimage.label(trail, structure=np.ones((3, 3)))
    if nl > 1:
        sizes = ndimage.sum(trail, lab, range(1, nl + 1))
        trail = lab == (1 + int(np.argmax(sizes)))
    grade = -np.ones((n, n), int)
    lo, hi = thresholds if thresholds else grade_thresholds(effort[trail])
    grade[trail] = np.where(effort[trail] <= lo, 0, np.where(effort[trail] <= hi, 1, 2))
    cv = Canvas(name or f"{family}-{seed}", family, n, h, effort, trail, grade)
    return build_trail_graph(cv)


def canvas_summary(cv: Canvas) -> dict:
    kinds = cv.node_kind
    return {"name": cv.name, "family": cv.family, "trail_frac": float(cv.trail.mean()),
            "nodes": len(kinds), "forks": kinds.count("fork"), "ends": kinds.count("end"),
            "passes": kinds.count("pass"), "edges": len(cv.edges)}
