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
    len_noise: float = 0.0      # relative error of the robot's stretch-length measurement (sd of a Gaussian factor)
    grade_noise: float = 0.0    # probability that the robot misreads a stretch's grade
    tolerant: bool = False      # accept if the checksum of any near-boundary reading of the lengths matches
    burst: float = 0.0          # 0 = independent errors; else P(bad -> bad) of a two-state (Gilbert) error process
    back_err: float = 0.0       # per-fork probability of an error while walking back to the checkpoint


BURST_BAD_SHARE = 0.2           # stationary share of forks in the bad state
BURST_BAD_FACTOR = 3.5          # error-rate multiplier in the bad state (good state: (1 - 0.2*3.5) / 0.8 = 0.375)


def _rate_factor(rp: RobotParams, rng: random.Random) -> float:
    """Error-rate multiplier at this fork. Under the burst model the mean error rate stays at p_slip / p_miss."""
    if rp.burst <= 0:
        return 1.0
    bad = getattr(rng, "_bad", rng.random() < BURST_BAD_SHARE)
    stay_bad = rp.burst
    to_bad = (1 - stay_bad) * BURST_BAD_SHARE / (1 - BURST_BAD_SHARE)
    bad = (rng.random() < stay_bad) if bad else (rng.random() < to_bad)
    rng._bad = bad
    return BURST_BAD_FACTOR if bad else (1 - BURST_BAD_SHARE * BURST_BAD_FACTOR) / (1 - BURST_BAD_SHARE)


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
            if len(outs) >= 2 and rng.random() < rp.p_slip * _rate_factor(rp, rng):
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
        missed = n_out >= 2 and rng.random() < rp.p_miss * (_rate_factor(rp, rng) if rp.burst > 0 else 1.0)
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
    exp_items: tuple | None = None   # the expected record itself (for diagnostics: identical-record share q)


@dataclass
class Episode:
    arrived: bool
    energy: float
    retries: int
    failed_segment: int | None
    trace: list                  # list of (kind, from_node, eid) kind in {'walk','retrace'}
    seg_extra: list              # extra energy per segment (incl. retraces)
    false_accepts: int = 0       # checkpoints accepted on the wrong node (only counted when true_nodes is given)


def accepts(cv: Canvas, r, seg, rp: RobotParams, rng: random.Random | None = None, stats: dict | None = None) -> bool:
    """The robot's checkpoint test: it arrived (by its own count) and the checksum of its own trace matches.
    With sensing errors (len_noise, grade_noise) or a tolerant check, the record is the robot's measured one."""
    lvl = nav.CHECK_LEVEL if rp.check_level is None else rp.check_level
    if r.status != "arrived":
        return False
    if lvl == 0:
        return True
    sensing = rp.len_noise > 0 or rp.grade_noise > 0 or rp.tolerant
    if not sensing or lvl != 2 or nav.TRACE_LEN != "log":
        return trace_check(cv, r.path, r.start_in, r.noticed, lvl, rp.hash_bits) == seg.exp_check
    recs = nav.measured_records(cv, r.path, r.start_in, r.noticed, rng or random.Random(0), rp.len_noise,
                                rp.grade_noise, rp.tolerant)
    if stats is not None:
        stats["candidates"] = stats.get("candidates", 0) + len(recs)
        stats["checks"] = stats.get("checks", 0) + 1
    return any(nav.record_check(rec, rp.hash_bits) == seg.exp_check for rec in recs)


def decode(cv: Canvas, segments, start: int, start_in, goal: int, rp: RobotParams, rng: random.Random,
           true_nodes=None, stats: dict | None = None) -> Episode:
    """true_nodes: optional list of the true checkpoint node per segment, used only to count false accepts.
    stats: optional dict that collects wrong arrivals, how many of them left a record identical to the expected one
    (q), how many the check accepted, and walk-back failures."""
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
            acc = accepts(cv, r, seg, rp, rng, stats)
            if stats is not None and true_nodes is not None and r.status == "arrived" and r.node != true_nodes[si]:
                stats["wrong_arrivals"] = stats.get("wrong_arrivals", 0) + 1
                stats["wrong_accepted"] = stats.get("wrong_accepted", 0) + int(acc)
                if seg.exp_items is not None:
                    same = nav.trace_items(cv, r.path, r.start_in, r.noticed, 2) == seg.exp_items
                    stats["wrong_same_record"] = stats.get("wrong_same_record", 0) + int(same)
            if stats is not None and true_nodes is not None and r.status == "arrived" and r.node == true_nodes[si]:
                stats["right_arrivals"] = stats.get("right_arrivals", 0) + 1
                stats["right_rejected"] = stats.get("right_rejected", 0) + int(not acc)
            if acc:
                if true_nodes is not None and r.node != true_nodes[si]:
                    n_false += 1
                node, ein = r.node, r.ein
                ok = True
                break
            # walk back along own steps to the checkpoint
            spent += r.energy
            trace += [("retrace", a, e) for a, e in reversed(r.path)]
            retries += 1
            if rp.back_err > 0 and r.path and rng.random() > (1 - rp.back_err) ** len(r.path):
                # walk-back error: the robot ends one fork away from the checkpoint and believes it is there
                outs = [(e2, o2) for e2, o2, _ in cv.adj[node]]
                if outs:
                    e2, o2 = rng.choice(outs)
                    node, ein = o2, e2
                    if stats is not None:
                        stats["back_lost"] = stats.get("back_lost", 0) + 1
        total += spent
        seg_extra.append(spent - seg.exp_energy)
        if not ok:
            return Episode(False, total, retries, si, trace, seg_extra, n_false)
    return Episode(node == goal, total, retries, None if node == goal else len(segments) - 1, trace, seg_extra,
                   n_false)
