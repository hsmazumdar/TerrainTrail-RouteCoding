"""Robot decoder with noise, checkpoint checks and bounded-error recovery (design: Decoder, P5, P7).

Noise, applied at every fork the robot reaches:
  p_miss : the robot fails to notice the fork; it walks on along the straightest branch, the fork is not
           counted and no decision is used.
  p_slip : the robot notices the fork but takes a random other branch than the one it meant to take.
A segment ends when the robot has counted as many forks as the segment has decisions. It then computes a
short checksum of its own record of the segment (the turns it took and the stretches it walked, nav.trace_items)
and compares it with the checksum in the instruction. On a failed check, a dead end or an exhausted step budget it
walks back along its own steps to the last confirmed checkpoint and retries (fresh noise), up to max_retries.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field

import math

from . import nav
from .nav import apply_token, apply_token_goal, outgoing, trace_check, world_xy
from .terrain import Canvas


@dataclass
class RobotParams:
    p_slip: float = 0.0
    p_miss: float = 0.0
    check_level: int | None = None     # None = nav.CHECK_LEVEL (2: decisions + stretches); 0 = no check
    hash_bits: int | None = None       # None = nav.CHECK_HASH_BITS
    max_retries: int = 3
    budget_factor: float = 1.5
    drift: float = 0.0          # path-integration heading noise, radians per cell step (random walk)


@dataclass
class SegResult:
    node: int
    ein: int | None
    energy: float
    status: str                  # 'arrived' | 'deadend' | 'budget'
    path: list = field(default_factory=list)   # list of (from_node, eid)
    noticed: list = field(default_factory=list)  # per step: did the robot notice the fork it left from
    start_in: int | None = None


def run_segment(cv: Canvas, node: int, ein, decisions, exp_energy: float, rp: RobotParams, rng: random.Random,
                target=None) -> SegResult:
    """target: decoded checkpoint position (world x right, y up) for the goal-aligned default, or None for the
    local default. The robot's position estimate starts exact at the segment start and drifts with rp.drift."""
    m = len(decisions)
    budget = rp.budget_factor * exp_energy + 2.0
    energy, counted, path, noticed = 0.0, 0, [], []
    start_in = ein
    missed = False                                   # the decision at the checkpoint itself is never missed
    est = list(world_xy(cv, cv.node_cell[node]))
    err = 0.0
    drng = random.Random(rng.random())     # drift noise on its own stream, so slips/misses match across drift levels
    while True:
        outs = outgoing(cv, node, ein)
        if not outs:
            return SegResult(node, ein, energy, "deadend", path, noticed, start_in)
        if missed:
            eid, other, _ = min(outs, key=lambda o: abs(o[2]))     # walks on, straightest branch
        else:
            if target is None:
                want = apply_token(cv, node, ein, decisions[counted])
            else:
                want = apply_token_goal(cv, node, ein, decisions[counted], (target[0] - est[0], target[1] - est[1]))
            if want is None:
                return SegResult(node, ein, energy, "deadend", path, noticed, start_in)
            eid, other = want
            if len(outs) >= 2 and rng.random() < rp.p_slip:
                eid, other, _ = rng.choice([o for o in outs if o[0] != want[0]])
        energy += cv.edge_cost_from(eid, node)
        path.append((node, eid))
        noticed.append(not missed)
        if target is not None:                       # path integration over the cells just walked
            prev = world_xy(cv, cv.node_cell[node])
            for c in cv.edge_cells_from(eid, node) + [cv.node_cell[other]]:
                cur = world_xy(cv, c)
                dx, dy = cur[0] - prev[0], cur[1] - prev[1]
                if rp.drift > 0:
                    err += drng.gauss(0.0, rp.drift)
                ce, se = math.cos(err), math.sin(err)
                est[0] += ce * dx - se * dy
                est[1] += se * dx + ce * dy
                prev = cur
        node, ein = other, eid
        n_out = len(outgoing(cv, node, ein))
        missed = n_out >= 2 and rng.random() < rp.p_miss
        if not missed:
            counted += 1
            if counted >= m:
                return SegResult(node, ein, energy, "arrived", path, noticed, start_in)
        if energy > budget:
            return SegResult(node, ein, energy, "budget", path, noticed, start_in)


@dataclass
class Segment:
    tokens: list                 # decision tokens of this segment
    pieces: list                 # phrases used to code it
    bits: float
    start_idx: int               # route node index where it starts
    end_idx: int                 # route node index of its checkpoint
    exp_check: int               # checksum of the expected trace (0 when no check is sent)
    exp_energy: float
    vec: tuple | None = None     # (bearing bin, distance bin) when the goal-aligned prior is used
    target: tuple | None = None  # decoded checkpoint position, world coordinates (robot side)
    how: str = "sep"             # segment-level coding used: 'sep', 'length', 'pattern' or 'escape'


@dataclass
class Episode:
    arrived: bool
    energy: float
    retries: int
    failed_segment: int | None
    trace: list                  # list of (kind, from_node, eid) kind in {'walk','retrace'}
    seg_extra: list              # extra energy per segment (incl. retraces)
    false_accepts: int = 0       # checkpoints accepted on the wrong node (only counted when true_nodes is given)


def accepts(cv: Canvas, r, seg, rp: RobotParams) -> bool:
    """The robot's checkpoint test: it arrived (by its own count) and the checksum of its own trace matches."""
    lvl = nav.CHECK_LEVEL if rp.check_level is None else rp.check_level
    return r.status == "arrived" and (
        lvl == 0 or trace_check(cv, r.path, r.start_in, r.noticed, lvl, rp.hash_bits) == seg.exp_check)


def decode(cv: Canvas, segments, start: int, start_in, goal: int, rp: RobotParams, rng: random.Random,
           true_nodes=None) -> Episode:
    """true_nodes: optional list of the true checkpoint node per segment, used only to count false accepts."""
    node, ein = start, start_in
    total, retries, trace, seg_extra = 0.0, 0, [], []
    n_false = 0
    for si, seg in enumerate(segments):
        spent = 0.0
        ok = False
        for attempt in range(rp.max_retries + 1):
            tgt = None
            if seg.vec is not None:      # re-decode the vector in the robot's frame at this checkpoint
                from .nav import dequantize_vector, heading_angle
                dx, dy = dequantize_vector(seg.vec[0], seg.vec[1], heading_angle(cv, node, ein))
                sx, sy = world_xy(cv, cv.node_cell[node])
                tgt = (sx + dx, sy + dy)
            r = run_segment(cv, node, ein, seg.tokens, seg.exp_energy, rp, rng, tgt)
            spent += r.energy
            trace += [("walk", a, e) for a, e in r.path]
            if accepts(cv, r, seg, rp):
                if true_nodes is not None and r.node != true_nodes[si]:
                    n_false += 1
                node, ein = r.node, r.ein
                ok = True
                break
            # walk back along own steps to the checkpoint
            spent += r.energy
            trace += [("retrace", a, e) for a, e in reversed(r.path)]
            retries += 1
        total += spent
        seg_extra.append(spent - seg.exp_energy)
        if not ok:
            return Episode(False, total, retries, si, trace, seg_extra, n_false)
    return Episode(node == goal, total, retries, None if node == goal else len(segments) - 1, trace, seg_extra,
                   n_false)
