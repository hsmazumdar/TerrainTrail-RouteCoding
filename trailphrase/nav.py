"""What the robot can perceive on the trail graph (design: Robot sensing, default rule, tokens).

The robot's state is (node, incoming edge). From that it knows its heading (direction of the last few
cells walked), the outgoing branches ordered left to right, each branch's grade, and the grade and length
of the edge it just walked. It has no coordinates and no compass; every decision is relative.
"""
from __future__ import annotations

import heapq
import math
import zlib

from .terrain import Canvas

BASE_TOKENS = ["D", "A1", "A2", "A3", "A4"]   # default, then alternatives ranked by smallest turn
SEP = "|"
LOOK = 3            # cells used to estimate a direction


def _vec(a, b):
    return (b[0] - a[0], -(b[1] - a[1]))        # y up


def _angle(v):
    return math.atan2(v[1], v[0])


def incoming_heading(cv: Canvas, node: int, in_eid: int):
    """Unit-free heading vector of arrival at node along in_eid."""
    e = cv.edges[in_eid]
    cells = e.cells if e.b == node else list(reversed(e.cells))   # ordered toward node
    here = cv.node_cell[node]
    if not cells:
        other = e.a if e.b == node else e.b
        return _vec(cv.node_cell[other], here)
    back = cells[-min(LOOK, len(cells))]
    return _vec(back, here)


def branch_vector(cv: Canvas, node: int, eid: int):
    cells = cv.edge_cells_from(eid, node)
    here = cv.node_cell[node]
    if not cells:
        e = cv.edges[eid]
        other = e.b if e.a == node else e.a
        return _vec(here, cv.node_cell[other])
    return _vec(here, cells[min(LOOK, len(cells)) - 1])


def outgoing(cv: Canvas, node: int, in_eid: int | None):
    """Branches at node excluding the incoming edge, ordered left -> right relative to the heading.
    Returns list of (eid, other_node, signed_turn_radians) ; positive turn = left. Cached per canvas."""
    cache = cv.__dict__.setdefault("_out_cache", {})
    key = (node, in_eid)
    if key not in cache:
        cache[key] = _outgoing(cv, node, in_eid)
    return cache[key]


def _outgoing(cv: Canvas, node: int, in_eid: int | None):
    opts = [(eid, other) for eid, other, _ in cv.adj[node] if eid != in_eid]
    if in_eid is None:
        h = (0.0, 1.0)
    else:
        h = incoming_heading(cv, node, in_eid)
    ha = _angle(h)
    out = []
    for eid, other in opts:
        a = _angle(branch_vector(cv, node, eid)) - ha
        a = (a + math.pi) % (2 * math.pi) - math.pi
        out.append((eid, other, a))
    out.sort(key=lambda t: -t[2])           # most left first
    return out


def branch_grade(cv: Canvas, node: int, eid: int) -> int:
    cells = cv.edge_cells_from(eid, node)[:LOOK]
    if not cells:
        e = cv.edges[eid]
        other = e.b if e.a == node else e.a
        x, y = cv.node_cell[other]
        return int(cv.grade[y, x])
    gs = [int(cv.grade[y, x]) for x, y in cells]
    return max(set(gs), key=gs.count)


def arrival_grade(cv: Canvas, node: int, in_eid: int) -> int:
    e = cv.edges[in_eid]
    cells = e.cells if e.b == node else list(reversed(e.cells))
    if not cells:
        x, y = cv.node_cell[node]
    else:
        x, y = cells[-1]
    return int(cv.grade[y, x])


def len_bin(ncells: int) -> int:
    return 0 if ncells <= 8 else (1 if ncells <= 20 else 2)


def tokens_for_options(n_out: int):
    if n_out <= 0:
        return []
    if n_out == 1:
        return ["S"]
    if n_out == 2:
        return ["L", "R"]
    if n_out == 3:
        return ["L", "S", "R"]
    return ["L"] + [f"S{i}" for i in range(1, n_out - 1)] + ["R"]


def default_index(cv: Canvas, node: int, in_eid: int | None, outs) -> int:
    """Shared prior rule: keep the same grade with the smallest turn; ties -> straightest, then left."""
    g_now = arrival_grade(cv, node, in_eid) if in_eid is not None else None
    same = [i for i, (eid, _, _) in enumerate(outs) if g_now is not None and branch_grade(cv, node, eid) == g_now]
    pool = same if same else list(range(len(outs)))
    return min(pool, key=lambda i: (abs(outs[i][2]), -outs[i][2]))


RANKER = None             # learned shared prior (trailphrase.ranker.Ranker); None = fixed rules


def set_ranker(r):
    global RANKER
    RANKER = r


# Segment level (hierarchy.py). SEG_CODE: 'sep' = v2 separator symbol; 'len' = learned segment-length code;
# 'len+pat' = learned segment patterns with escape to length + decisions (v3 final).
SEG_CODE = "len+pat"
SEGCODE = None           # hierarchy.SegmentCode, set from the shared prior


def set_segcode(c):
    global SEGCODE
    SEGCODE = c


def _learned_order(cv, node, in_eid, outs, bearing):
    from .ranker import branch_features
    s = RANKER.scores(branch_features(cv, node, in_eid, outs, bearing), bearing is not None)
    return sorted(range(len(outs)), key=lambda i: (-round(float(s[i]), 9), -outs[i][2]))


def ranked(cv: Canvas, node: int, in_eid: int | None, outs):
    """Branch indices in rank order. With a learned ranker: by its score. Otherwise the fixed default rule first,
    then the others by smallest turn, ties left first."""
    if RANKER is not None:
        return _learned_order(cv, node, in_eid, outs, None)
    d = default_index(cv, node, in_eid, outs)
    rest = sorted((i for i in range(len(outs)) if i != d), key=lambda i: (abs(outs[i][2]), -outs[i][2]))
    return [d] + rest


def decision_token(cv: Canvas, node: int, in_eid: int | None, out_eid: int) -> str:
    outs = outgoing(cv, node, in_eid)
    order = ranked(cv, node, in_eid, outs)
    r = order.index([o[0] for o in outs].index(out_eid))
    return "D" if r == 0 else f"A{r}"


def apply_token(cv: Canvas, node: int, in_eid: int | None, tok: str):
    """Robot side: which branch a decision token selects. Returns (eid, other) or None if impossible.
    A rank beyond the branches available falls back to the last-ranked branch."""
    outs = outgoing(cv, node, in_eid)
    if not outs:
        return None
    order = ranked(cv, node, in_eid, outs)
    r = 0 if tok == "D" else int(tok[1:])
    i = order[min(r, len(order) - 1)]
    return outs[i][0], outs[i][1]


def trace_items(cv: Canvas, steps, start_in, noticed=None, level: int = 2):
    """The robot's own record of what it did over one segment, from its steps alone (no place recognition).
    steps   : list of (from_node, eid) walked, in order
    noticed : per step, whether the robot noticed the fork it left from (step 0, the checkpoint, always is);
              None = every fork noticed (the guide's view of the true route)
    level 1 : one item per decision: (branches it saw, index of the branch it took, left to right)
    level 2 : level 1 + one item per stretch walked between noticed forks: (majority grade, length in ~15% log bins,
              i.e. the robot's own step count at odometry resolution)
    level 3 : level 2 with coarse length bins (<=8, <=20, longer cells); ablation only (E7)
    A missed fork merges two stretches into one, so a miss changes the record even when the turn count agrees."""
    items, run, ein = [], [], start_in
    for i, (a, e) in enumerate(steps):
        if noticed is None or noticed[i] or i == 0:
            if level >= 2 and i > 0:
                items.append(("e", _majority(run), _stretch_len(len(run), level == 3)))
            run = []
            outs = outgoing(cv, a, ein)
            idx = next((k for k, o in enumerate(outs) if o[0] == e), -1)
            items.append(("d", len(outs), idx))
        cells = cv.edge_cells_from(e, a)
        run.extend(_cell_grade(cv, c) for c in cells)
        run.append(-1)                                   # the node cell at the end of the edge
        ein = e
    if level >= 2 and steps:
        items.append(("e", _majority(run), _stretch_len(len(run), level == 3)))
    return tuple(items)


LEN_BASE = 1.15          # width of the log length bins (1.15 = about 15 %)
TRACE_LEN = "log"        # how the robot records a stretch length: 'log' (~15% bins, final), 'bins3' (<=8, <=20, longer;
                         # first v3 run: too coarse, a missed fork often left the record unchanged), 'exact'


def _stretch_len(n: int, coarse: bool = False):
    if coarse:
        return len_bin(n)
    if TRACE_LEN == "exact":
        return n
    if TRACE_LEN == "log":
        return int(round(math.log(max(1, n)) / math.log(LEN_BASE)))
    return len_bin(n)


def _cell_grade(cv: Canvas, c):
    x, y = c
    return int(cv.grade[y, x])


def _majority(run):
    vals = [g for g in run if g >= 0]
    if not vals:
        return 0
    return max(range(3), key=lambda g: (vals.count(g), -g))


CHECK_LEVEL = 2          # default check: decisions + stretches walked (final design)
CHECK_HASH_BITS = 6      # bits of checksum sent per checkpoint


def check_bits(level: int | None = None, hbits: int | None = None) -> float:
    level = CHECK_LEVEL if level is None else level
    if level <= 0:
        return 0.0
    return float(CHECK_HASH_BITS if hbits is None else hbits)


def trace_check(cv: Canvas, steps, start_in, noticed=None, level: int | None = None, hbits: int | None = None):
    """k-bit error-detecting checksum (CRC-32, low k bits) of the robot's own trace over one segment."""
    level = CHECK_LEVEL if level is None else level
    if level <= 0:
        return 0
    k = CHECK_HASH_BITS if hbits is None else hbits
    return zlib.crc32(repr(trace_items(cv, steps, start_in, noticed, level)).encode()) & ((1 << k) - 1)


def trace_raw(cv: Canvas, steps, start_in, noticed=None):
    """As trace_items(level 2) but with each stretch's true length in cells: [("d", n, idx) | ("s", grade, ncells)]."""
    items, run, ein = [], [], start_in
    for i, (a, e) in enumerate(steps):
        if noticed is None or noticed[i] or i == 0:
            if i > 0:
                items.append(("s", _majority(run), len(run)))
            run = []
            outs = outgoing(cv, a, ein)
            idx = next((k for k, o in enumerate(outs) if o[0] == e), -1)
            items.append(("d", len(outs), idx))
        run.extend(_cell_grade(cv, c) for c in cv.edge_cells_from(e, a))
        run.append(-1)
        ein = e
    if steps:
        items.append(("s", _majority(run), len(run)))
    return items


TOL = 0.2      # tolerant check: a measured log-length within TOL bins of a bin boundary may be read either way


def measured_records(cv: Canvas, steps, start_in, noticed, rng, len_noise=0.0, grade_noise=0.0, tolerant=False,
                     max_ambiguous=3):
    """The robot's record with sensing errors (level 2, log length bins): each stretch length is measured as
    n * (1 + N(0, len_noise)) and each stretch grade is misread with probability grade_noise.
    Returns a list of candidate records: one, or with tolerant=True every combination of the two nearest bins for
    up to max_ambiguous stretches whose measured length lies near a bin boundary."""
    import itertools
    base, amb = [], []
    lg = math.log(LEN_BASE)
    for it in trace_raw(cv, steps, start_in, noticed):
        if it[0] == "d":
            base.append(it)
            continue
        g, n = it[1], it[2]
        if grade_noise > 0 and rng.random() < grade_noise:
            g = rng.choice([x for x in range(3) if x != g])
        nm = max(1.0, n * (1.0 + rng.gauss(0.0, len_noise))) if len_noise > 0 else float(max(1, n))
        x = math.log(nm) / lg
        b = int(round(x))
        if tolerant and len(amb) < max_ambiguous and abs(x - b) > 0.5 - TOL:
            alt = b + (1 if x > b else -1)
            amb.append((len(base), (b, alt)))
        base.append(("e", g, b))
    if not amb:
        return [tuple(base)]
    out = []
    for combo in itertools.product(*[opts for _, opts in amb]):
        rec = list(base)
        for (pos, _), b in zip(amb, combo):
            rec[pos] = ("e", rec[pos][1], b)
        out.append(tuple(rec))
    return out


def record_check(rec, hbits: int | None = None):
    k = CHECK_HASH_BITS if hbits is None else hbits
    return zlib.crc32(repr(rec).encode()) & ((1 << k) - 1)


# ----------------------------------------------------------------------------- routes (guide side)
def route(cv: Canvas, start: int, goal: int, start_in: int | None = None):
    """Least-effort route over the trail graph from start to goal; returns (nodes, edges, cost).
    A move straight back along the arrival edge at start is not allowed."""
    best = {(start, start_in): 0.0}
    prev = {}
    pq = [(0.0, start, start_in)]
    while pq:
        d, u, ein = heapq.heappop(pq)
        if d > best.get((u, ein), 1e18):
            continue
        if u == goal:
            nodes, edges, key = [u], [], (u, ein)
            while key in prev:
                pkey, eid = prev[key]
                edges.append(eid)
                nodes.append(pkey[0])
                key = pkey
            return nodes[::-1], edges[::-1], d
        for eid, other, _ in cv.adj[u]:
            if eid == ein:
                continue
            if cv.node_kind[u] == "end" and ein is not None:
                continue
            nd = d + cv.edge_cost_from(eid, u)
            k = (other, eid)
            if nd < best.get(k, 1e18):
                best[k] = nd
                prev[k] = ((u, ein), eid)
                heapq.heappush(pq, (nd, other, eid))
    return None


def route_tokens(cv: Canvas, nodes, edges, start_in):
    toks, ein = [], start_in
    for i in range(len(edges)):
        toks.append(decision_token(cv, nodes[i], ein, edges[i]))
        ein = edges[i]
    return toks


def route_cells(cv: Canvas, nodes, edges):
    """Every cell walked along the route, with any gap inside a merged junction filled by straight steps."""
    raw = [cv.node_cell[nodes[0]]]
    for i, eid in enumerate(edges):
        raw += cv.edge_cells_from(eid, nodes[i])
        raw.append(cv.node_cell[nodes[i + 1]])
    raw = [(int(c[0]), int(c[1])) for c in raw]
    cells = [raw[0]]
    for c in raw[1:]:
        x, y = cells[-1]
        while (x, y) != tuple(c):
            x += (c[0] > x) - (c[0] < x)
            y += (c[1] > y) - (c[1] < y)
            cells.append((x, y))
    return cells


def home_approach(cv: Canvas, home: int, first_eid: int | None):
    """Pick the edge the robot is taken to have arrived along at home (any edge but the first route edge)."""
    for eid, _, _ in cv.adj[home]:
        if eid != first_eid:
            return eid
    return None


# ----------------------------------------------------------------------------- sub-goal vectors (per segment)
# A segment carries a coarse vector from its start node to its checkpoint, expressed in the robot's own frame
# (the arrival heading at the segment start). The robot tracks its displacement since the segment start by
# counting its own steps and turns (path integration), and at each fork defaults to the branch pointing most
# toward its estimate of the checkpoint. Bearing: QB bits (2^QB sectors). Distance: QD bits, geometric bins.
QB, QD = 4, 4
D_MIN, D_MAX = 3.0, 400.0


def heading_angle(cv: Canvas, node: int, in_eid):
    return _angle(incoming_heading(cv, node, in_eid)) if in_eid is not None else math.pi / 2


def quantize_vector(dx: float, dy_up: float, frame: float, qb: int = QB, qd: int = QD):
    """World vector (x right, y up) -> (bearing bin, distance bin) relative to frame angle."""
    ang = (math.atan2(dy_up, dx) - frame) % (2 * math.pi)
    nb = 2 ** qb
    b = int(round(ang / (2 * math.pi) * nb)) % nb
    dist = max(D_MIN, min(D_MAX, math.hypot(dx, dy_up)))
    nd = 2 ** qd
    k = int(round((math.log(dist) - math.log(D_MIN)) / (math.log(D_MAX) - math.log(D_MIN)) * (nd - 1)))
    return b, k


def dequantize_vector(b: int, k: int, frame: float, qb: int = QB, qd: int = QD):
    ang = frame + b / (2 ** qb) * 2 * math.pi
    dist = math.exp(math.log(D_MIN) + k / (2 ** qd - 1) * (math.log(D_MAX) - math.log(D_MIN)))
    return dist * math.cos(ang), dist * math.sin(ang)


def goal_ranked(cv: Canvas, node: int, in_eid, outs, bearing):
    """Branch indices ranked by angular distance to the bearing (x right, y up); ties: same grade, then left.
    With a learned ranker: by its goal-model score."""
    if RANKER is not None:
        return _learned_order(cv, node, in_eid, outs, bearing)
    ba = math.atan2(bearing[1], bearing[0])
    g_now = arrival_grade(cv, node, in_eid) if in_eid is not None else None

    def key(i):
        v = branch_vector(cv, node, outs[i][0])
        a = abs((math.atan2(v[1], v[0]) - ba + math.pi) % (2 * math.pi) - math.pi)
        same = 0 if (g_now is not None and branch_grade(cv, node, outs[i][0]) == g_now) else 1
        return (round(a, 3), same, -outs[i][2])
    return sorted(range(len(outs)), key=key)


def decision_token_goal(cv: Canvas, node: int, in_eid, out_eid: int, bearing) -> str:
    outs = outgoing(cv, node, in_eid)
    order = goal_ranked(cv, node, in_eid, outs, bearing)
    r = order.index([o[0] for o in outs].index(out_eid))
    return "D" if r == 0 else f"A{r}"


def apply_token_goal(cv: Canvas, node: int, in_eid, tok: str, bearing):
    outs = outgoing(cv, node, in_eid)
    if not outs:
        return None
    order = goal_ranked(cv, node, in_eid, outs, bearing)
    r = 0 if tok == "D" else int(tok[1:])
    i = order[min(r, len(order) - 1)]
    return outs[i][0], outs[i][1]


def world_xy(cv: Canvas, cell):
    """Cell (x, y-down) -> world (x right, y up)."""
    return float(cell[0]), float(-cell[1])


def segment_vector(cv: Canvas, nodes, edges, start_in, i: int, j: int):
    """Quantised vector for the segment from route node i to route node j, and the robot's decoded target
    (world coordinates) assuming exact path integration."""
    ein = start_in if i == 0 else edges[i - 1]
    frame = heading_angle(cv, nodes[i], ein)
    sx, sy = world_xy(cv, cv.node_cell[nodes[i]])
    gx, gy = world_xy(cv, cv.node_cell[nodes[j]])
    b, k = quantize_vector(gx - sx, gy - sy, frame)
    dx, dy = dequantize_vector(b, k, frame)
    return (b, k), (sx + dx, sy + dy)


def segment_tokens_goal(cv: Canvas, nodes, edges, start_in, i: int, j: int, target):
    toks, ein = [], (start_in if i == 0 else edges[i - 1])
    for t in range(i, j):
        hx, hy = world_xy(cv, cv.node_cell[nodes[t]])
        toks.append(decision_token_goal(cv, nodes[t], ein, edges[t], (target[0] - hx, target[1] - hy)))
        ein = edges[t]
    return toks


# ----------------------------------------------------------------------------- model-based code lengths
CODER = "model"          # "model": -log2 p from the learned ranker (arithmetic coding); "phrase": vocabulary parse
P_FLOOR = 0.02           # mixing with uniform, so no branch is ever impossible to code


def decision_bits(cv: Canvas, node: int, in_eid, out_eid: int, bearing=None) -> float:
    from .ranker import branch_features
    outs = outgoing(cv, node, in_eid)
    k = len(outs)
    if k <= 1:
        return 0.0
    if RANKER is None:
        return math.log2(k)
    p = RANKER.probs(branch_features(cv, node, in_eid, outs, bearing), bearing is not None)
    i = [o[0] for o in outs].index(out_eid)
    return -math.log2((1 - P_FLOOR) * float(p[i]) + P_FLOOR / k)


def route_bits_local(cv: Canvas, nodes, edges, start_in, i: int = 0, j: int | None = None) -> float:
    j = len(edges) if j is None else j
    ein, tot = (start_in if i == 0 else edges[i - 1]), 0.0
    for t in range(i, j):
        tot += decision_bits(cv, nodes[t], ein, edges[t], None)
        ein = edges[t]
    return tot


def route_bits_goal(cv: Canvas, nodes, edges, start_in, i: int, j: int, target) -> float:
    ein, tot = (start_in if i == 0 else edges[i - 1]), 0.0
    for t in range(i, j):
        hx, hy = world_xy(cv, cv.node_cell[nodes[t]])
        tot += decision_bits(cv, nodes[t], ein, edges[t], (target[0] - hx, target[1] - hy))
        ein = edges[t]
    return tot
