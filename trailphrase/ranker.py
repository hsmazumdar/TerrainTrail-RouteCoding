"""Learned branch ranker: the shared prior knowledge (learned once from all training canvases).

At a fork the robot scores each branch with a conditional-logit model of features it can sense:
  turn size, branch grade (E/M/H), same grade as the trail it is on, log edge length, mean effort of the edge
and, when it has a sub-goal vector, the angle between the branch and its estimated bearing to the sub-goal.
Branches are ranked by score; the instruction names a rank (D = top-ranked, A1 = second, ...).
Two models are fitted: 'local' (no bearing) and 'goal' (with bearing).
"""
from __future__ import annotations

import json
import math
import random

import numpy as np

LOCAL_COLS = [2, 3, 4, 5, 6, 7, 8]

# Which branch features the robot may use (reviewer point: a mapless robot cannot know a branch's full length or
# mean effort before walking it).
#   'full'  : v3 features - log length of the whole edge and its mean effort per cell
#   'local' : only what is sensed at the fork - turn, grade of the first LOOK cells, same-grade flag, and the mean
#             effort of the first LOOK cells; the edge-length feature is held constant (0)
FEATS = "full"
GOAL_COLS = list(range(9))


def branch_features(cv, node, ein, outs, bearing=None):
    from .nav import arrival_grade, branch_grade, branch_vector
    g_now = arrival_grade(cv, node, ein) if ein is not None else -1
    ba = math.atan2(bearing[1], bearing[0]) if bearing is not None else 0.0
    F = []
    for eid, other, turn in outs:
        if bearing is not None:
            v = branch_vector(cv, node, eid)
            a = abs((math.atan2(v[1], v[0]) - ba + math.pi) % (2 * math.pi) - math.pi)
        else:
            a = 0.0
        g = branch_grade(cv, node, eid)
        if FEATS == "local":
            from .nav import LOOK
            near = cv.edge_cells_from(eid, node)[:LOOK]
            eff = float(np.mean([cv.effort[y, x] for x, y in near])) if near else 0.0
            F.append([a, a * a, abs(turn), g == 0, g == 1, g == 2, g == g_now, 0.0, eff])
        else:
            L = len(cv.edges[eid].cells)
            F.append([a, a * a, abs(turn), g == 0, g == 1, g == 2, g == g_now, math.log1p(L),
                      cv.edge_cost_from(eid, node) / (L + 1)])
    return np.array(F, float)


class Ranker:
    def __init__(self, mu=None, sd=None, w_local=None, w_goal=None):
        self.mu, self.sd, self.w_local, self.w_goal = mu, sd, w_local, w_goal

    def scores(self, F, use_goal: bool):
        cols = GOAL_COLS if use_goal else LOCAL_COLS
        w = self.w_goal if use_goal else self.w_local
        Z = ((F - self.mu) / self.sd)[:, cols]
        return Z @ w

    def probs(self, F, use_goal: bool):
        s = self.scores(F, use_goal)
        p = np.exp(s - s.max())
        return p / p.sum()

    # ---- training
    @staticmethod
    def fit(samples, iters: int = 300, lr: float = 0.3, l2: float = 1e-3):
        """samples: list of (F_local_or_goal_matrix, chosen_index, has_bearing)."""
        allF = np.vstack([F for F, _, _ in samples])
        mu, sd = allF.mean(0), allF.std(0) + 1e-9
        r = Ranker(mu, sd, np.zeros(len(LOCAL_COLS)), np.zeros(len(GOAL_COLS)))
        for use_goal in (False, True):
            cols = GOAL_COLS if use_goal else LOCAL_COLS
            data = [(((F - mu) / sd)[:, cols], y) for F, y, hb in samples if hb == use_goal]
            w = np.zeros(len(cols))
            for _ in range(iters):
                g = -l2 * w
                for Z, y in data:
                    s = Z @ w
                    p = np.exp(s - s.max())
                    p /= p.sum()
                    g += (Z[y] - p @ Z) / len(data)
                w += lr * g
            if use_goal:
                r.w_goal = w
            else:
                r.w_local = w
        return r

    def to_json(self) -> str:
        return json.dumps({k: getattr(self, k).tolist() for k in ("mu", "sd", "w_local", "w_goal")})

    @staticmethod
    def from_json(s: str) -> "Ranker":
        d = json.loads(s)
        return Ranker(*(np.array(d[k]) for k in ("mu", "sd", "w_local", "w_goal")))


def training_samples(cvs, routes_per_canvas: int, rng: random.Random, min_frac: float = 0.4):
    """Fork decisions of least-effort routes on training canvases; each fork gives one local and one goal sample
    (goal bearing = exact bearing to a checkpoint 1-8 forks ahead, as the guide's segments would give)."""
    from .nav import outgoing, route, world_xy
    from .experiments_util import sample_pairs
    out = []
    for cv in cvs:
        for s, g, sin, (nodes, edges, _) in sample_pairs(cv, routes_per_canvas, rng, min_frac):
            ein, K = sin, len(edges)
            i = 0
            while i < K:
                j = min(K, i + rng.randint(1, 8)) if rng.random() < 0.6 else K
                tx, ty = world_xy(cv, cv.node_cell[nodes[j]])
                for t in range(i, j):
                    outs = outgoing(cv, nodes[t], ein)
                    if len(outs) >= 2:
                        y = [o[0] for o in outs].index(edges[t])
                        hx, hy = world_xy(cv, cv.node_cell[nodes[t]])
                        out.append((branch_features(cv, nodes[t], ein, outs, None), y, False))
                        out.append((branch_features(cv, nodes[t], ein, outs, (tx - hx, ty - hy)), y, True))
                    ein = edges[t]
                i = j
    return out
