"""Guide-side encoder: segmented compressed instruction (design: Encoder, P4).

The guide has the map. It computes the least-effort route, turns it into decision tokens, and chooses
checkpoints. Schemes:
  single   : one segment for the whole route (check only at the goal)
  equal:k  : a checkpoint every k decisions
  opt      : checkpoints chosen by dynamic programming to minimise  bits + beta * expected extra energy,
             subject to the worst simulated extra energy of each segment <= d_max (None = no limit).
Segment reliability is estimated by simulating the robot under the guide's NOMINAL noise model (the guide
does not know the test noise).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

from . import nav
from .nav import (QB, QD, check_bits, trace_check, route, route_bits_goal, route_bits_local, route_tokens,
                  segment_tokens_goal, segment_vector)
from .robot import RobotParams, Segment, accepts, run_segment
from .terrain import Canvas
from .vocab import Vocab


@dataclass
class Instruction:
    start: int
    start_in: int | None
    goal: int
    nodes: list
    edges: list
    tokens: list
    segments: list
    route_energy: float

    @property
    def bits(self) -> float:
        return sum(s.bits for s in self.segments)

    def text(self) -> str:
        return "  |  ".join(" ".join("+".join(p) for p in s.pieces) or "-" for s in self.segments)


def _energies(cv: Canvas, nodes, edges):
    acc = [0.0]
    for i, eid in enumerate(edges):
        acc.append(acc[-1] + cv.edge_cost_from(eid, nodes[i]))
    return acc


def make_segment(cv, voc: Vocab, nodes, edges, tokens, acc, i, j, check_level, prior="goal", start_in=None,
                 vocab_goal: Vocab | None = None):
    """prior: 'local' (no vector), 'goal' (vector on every segment), or 'goal+flag' / 'local+flag' (one variant of
    the optimiser's per-segment choice; the flag bit saying which variant is charged)."""
    check_level = nav.CHECK_LEVEL if check_level is None else check_level
    seg_in = edges[i - 1] if i > 0 else start_in
    sig = trace_check(cv, [(nodes[k], edges[k]) for k in range(i, j)], seg_in, None, check_level)
    flag = 1.0 if prior.endswith("+flag") else 0.0
    base = prior.split("+")[0]
    if base == "goal" and vocab_goal is not None:
        voc = vocab_goal
    if base == "goal":
        vec, target = segment_vector(cv, nodes, edges, start_in, i, j)
        toks = segment_tokens_goal(cv, nodes, edges, start_in, i, j, target)
        vbits = QB + QD
    else:
        vec, target, toks, vbits = None, None, tokens[i:j], 0
    bits_dec, pieces = voc.parse(toks)
    if nav.CODER == "model":          # with no ranker, route_bits_* give the uniform log2(k) per fork (E12)
        bits_dec = (route_bits_goal(cv, nodes, edges, start_in, i, j, target) if base == "goal"
                    else route_bits_local(cv, nodes, edges, start_in, i, j))
        pieces = [(t,) for t in toks]
    if nav.SEG_CODE == "sep" or nav.SEGCODE is None:
        seg_bits, _how = bits_dec + voc.bits_sep(), "sep"
    else:
        nav.SEGCODE.use_patterns = nav.SEG_CODE == "len+pat" and base != "goal"   # book learned on local segments
        seg_bits, _how = nav.SEGCODE.segment_bits(toks, bits_dec)
    bits = flag + vbits + seg_bits + check_bits(check_level)
    items = nav.trace_items(cv, [(nodes[k], edges[k]) for k in range(i, j)], seg_in, None, 2) if check_level == 2 else None
    return Segment(toks, pieces, bits, i, j, sig, acc[j] - acc[i], vec, target, _how, items)


LOST_PENALTY = 1.0     # a false accept (robot carries on from a wrong node) is charged this many route energies


def simulate_segment(cv, seg: Segment, nodes, edges, start_in, rp: RobotParams, M: int, rng: random.Random,
                     route_energy: float = 0.0):
    """Monte-Carlo estimate of one segment under the guide's nominal noise, judged by the robot's REAL check.
    A walk is good when the robot accepts the true checkpoint node. Accepting a wrong node (false accept) ends the
    simulated walk and is charged LOST_PENALTY x route energy, since the robot is then lost.
    Returns (p_ok, mean extra energy, worst extra energy)."""
    node = nodes[seg.start_idx]
    ein = start_in if seg.start_idx == 0 else edges[seg.start_idx - 1]
    true_node = nodes[seg.end_idx]
    extras, oks = [], 0
    for _ in range(M):
        spent, ok = 0.0, False
        for _a in range(rp.max_retries + 1):
            r = run_segment(cv, node, ein, seg.tokens, seg.exp_energy, rp, rng, seg.target)
            spent += r.energy
            if accepts(cv, r, seg, rp):
                if r.node == true_node:
                    ok = True
                else:
                    spent += LOST_PENALTY * route_energy
                break
            spent += r.energy
        oks += ok
        extras.append(spent - seg.exp_energy)
    return oks / M, sum(extras) / M, max(extras)


def _entries(pl, i, j):
    out = [pl.table[k] for k in ((i, j, 0), (i, j, 1)) if k in pl.table]
    if not out and (i, j) in pl.table:
        out = [pl.table[(i, j)]]
    return out


def _better(old, new, beta_hint: float = 1.0):
    return new[0].bits + beta_hint * new[2] < old[0].bits + beta_hint * old[2]


@dataclass
class Plan:
    start: int
    start_in: int | None
    goal: int
    nodes: list
    edges: list
    tokens: list
    acc: list
    route_energy: float
    table: dict            # (i, j) -> (Segment, p_ok, mean_extra, worst_extra)
    check_level: int
    prior: str = "goal"


def plan(cv: Canvas, start: int, goal: int, start_in, voc: Vocab, check_level: int | None = None,
         nominal: RobotParams | None = None, M: int = 24, max_seg: int = 12, rng: random.Random | None = None,
         simulate: bool = True, prior: str = "goal", full: bool = True, vocab_goal: Vocab | None = None):
    """prior 'auto': both variants (with and without a sub-goal vector) are planned for every segment and the
    optimiser picks per segment; a 1-bit flag per segment is charged."""
    r = route(cv, start, goal, start_in)
    if r is None:
        return None
    nodes, edges, cost = r
    tokens = route_tokens(cv, nodes, edges, start_in)
    if not tokens:
        return None
    acc = _energies(cv, nodes, edges)
    rng = rng or random.Random(0)
    check_level = nav.CHECK_LEVEL if check_level is None else check_level
    nominal = nominal or RobotParams(p_slip=0.03, p_miss=0.03)
    nominal = RobotParams(p_slip=nominal.p_slip, p_miss=nominal.p_miss, check_level=check_level,
                          max_retries=nominal.max_retries, budget_factor=nominal.budget_factor, drift=nominal.drift)
    crn = rng.randrange(1 << 30)     # common random numbers: every candidate segment sees the same noise draws
    K, table = len(tokens), {}
    for j in range(1, K + 1):
        lo = 0 if (full and j == K) else max(0, j - max_seg)
        for i in range(lo, j):
            variants = ["local+flag", "goal+flag"] if prior == "auto" else [prior]
            for vi, pv in enumerate(variants):
                seg = make_segment(cv, voc, nodes, edges, tokens, acc, i, j, check_level, pv, start_in, vocab_goal)
                stats = (simulate_segment(cv, seg, nodes, edges, start_in, nominal, M, random.Random(crn), cost)
                         if simulate else (1.0, 0.0, 0.0))
                key = (i, j)
                if key not in table or _better(table[key], (seg,) + stats):
                    table[key] = (seg,) + stats
                table[(i, j, vi)] = (seg,) + stats
    return Plan(start, start_in, goal, nodes, edges, tokens, acc, cost, table, check_level, prior)


def choose(pl: Plan, scheme: str = "opt", beta: float = 1.0, d_max: float | None = None,
           cv: Canvas | None = None, voc: Vocab | None = None) -> Instruction:
    K = len(pl.tokens)
    if scheme == "single":
        cuts = [0, K]
    elif scheme.startswith("equal"):
        k = int(scheme.split(":")[1])
        cuts = list(range(0, K, k)) + [K]
    elif scheme == "every":
        cuts = list(range(0, K + 1))
    elif scheme == "opt":
        best = [0.0] + [math.inf] * K
        back = [0] * (K + 1)
        pick = [None] * (K + 1)
        for j in range(1, K + 1):
            for i in range(0, j):
                if best[i] == math.inf:
                    continue
                for ent in _entries(pl, i, j):
                    seg, _, mean_x, worst_x = ent
                    if d_max is not None and worst_x > d_max:
                        continue
                    c = best[i] + seg.bits + beta * mean_x
                    if c < best[j]:
                        best[j], back[j], pick[j] = c, i, ent
        if best[K] == math.inf:
            cuts = list(range(0, K + 1))
        else:
            cuts, j = [K], K
            while j > 0:
                j = back[j]
                cuts.append(j)
            cuts = cuts[::-1]
    else:
        raise ValueError(scheme)
    segs = []
    for a, b in zip(cuts, cuts[1:]):
        ents = _entries(pl, a, b)
        ent = min(ents, key=lambda e: e[0].bits + beta * e[2]) if ents else None
        if ent is None:                 # longer than max_seg (single / equal schemes): build without stats
            ent = (make_segment(cv, voc, pl.nodes, pl.edges, pl.tokens, pl.acc, a, b, pl.check_level,
                                 "local+flag" if pl.prior == "auto" else pl.prior, pl.start_in),)
        segs.append(ent[0])
    return Instruction(pl.start, pl.start_in, pl.goal, pl.nodes, pl.edges, pl.tokens, segs, pl.route_energy)


def encode(cv: Canvas, start: int, goal: int, start_in, voc: Vocab, scheme: str = "opt", beta: float = 1.0,
           d_max: float | None = None, check_level: int | None = None, nominal: RobotParams | None = None,
           M: int = 24, max_seg: int = 12, rng: random.Random | None = None, prior: str = "auto",
           vocab_goal: Vocab | None = None):
    pl = plan(cv, start, goal, start_in, voc, check_level, nominal, M, max_seg, rng, simulate=(scheme == "opt"),
              prior=prior, vocab_goal=vocab_goal)
    if pl is None:
        return None
    return choose(pl, scheme, beta, d_max, cv, voc)
