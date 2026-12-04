"""Shared sampling helpers."""
from __future__ import annotations

import math
import random

from .nav import route


def sample_pairs(cv, k: int, rng: random.Random, min_frac: float = 0.4, max_tries: int = 20000):
    """k (start, goal, start_in, route) with start a fork, goal any node at least min_frac*n away (straight line)."""
    forks = [i for i, t in enumerate(cv.node_kind) if t == "fork"]
    out, tries = [], 0
    while len(out) < k and tries < max_tries:
        tries += 1
        s = rng.choice(forks)
        g = rng.randrange(len(cv.node_cell))
        (x0, y0), (x1, y1) = cv.node_cell[s], cv.node_cell[g]
        if g == s or math.hypot(x1 - x0, y1 - y0) < min_frac * cv.n:
            continue
        sin = rng.choice(cv.adj[s])[0]
        r = route(cv, s, g, sin)
        if r and r[1]:
            out.append((s, g, sin, r))
    return out
