"""Diagnostic: why do some walks fail to arrive even with a checkpoint at every fork?

Hypothesis: false accepts. The robot accepts a checkpoint when the k-bit checksum of its own record of the
segment (turns taken, stretches walked; nav.trace_items) matches the checksum in the instruction. After a slip
or a missed fork its record differs, but with k bits there is a 2^-k chance the checksums still agree, and
then it carries on from the WRONG node.

Note: the guide's own simulator (encoder.simulate_segment) scores a segment as good only when the robot is
on the true checkpoint node, so the optimiser never sees false accepts. This script measures how large that
gap is.

For each test canvas, route pair, scheme and noise seed it reruns robot.decode step by step and records:
  - every checkpoint acceptance, and whether the accepted node is the true checkpoint node
  - why a walk failed: 'false_accept' (accepted a wrong node earlier) or 'retries' (gave up at a checkpoint)
  - the same walk again with an oracle check (accept only the true node), the upper bound for a perfect check
It also measures the undetected-error share: of all segment attempts that ended on a wrong node, the share
the checksum accepted (expected near 2^-k for a k-bit checksum).

Usage:
  python diag_false_accept.py --out results --size 128 [--pairs 10] [--seeds 10] [--jobs 8]
Writes <out>/diag_false_accept_<size>.csv (one row per walk) and prints a summary table
(also saved as <out>/diag_false_accept_<size>.md).
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trailphrase import nav                                    # noqa: E402
from trailphrase.encoder import choose, plan                    # noqa: E402
from trailphrase.experiments import Config, load_canvases, load_prior   # noqa: E402
from trailphrase.experiments_util import sample_pairs          # noqa: E402
from trailphrase.robot import RobotParams, accepts, run_segment   # noqa: E402

SCHEMES = [("single", 0.0), ("equal:3", 0.0), ("every", 0.0), ("opt", 1.0), ("opt", 4.0)]
NOISE = [(0.02, 0.02, 0.0), (0.05, 0.05, 0.0), (0.05, 0.05, 0.02)]


def decode_traced(cv, segs, nodes, edges, start, start_in, goal, rp, rng, oracle=False):
    """Same logic as robot.decode, with each acceptance checked against the true checkpoint node."""
    node, ein = start, start_in
    total, retries = 0.0, 0
    n_acc, false_accepts, first_false = 0, 0, None
    wrong_arrivals, wrong_accepted = 0, 0
    for si, seg in enumerate(segs):
        true_node = nodes[seg.end_idx]
        ok = False
        for _ in range(rp.max_retries + 1):
            tgt = None
            if seg.vec is not None:
                from trailphrase.nav import dequantize_vector, heading_angle
                from trailphrase.robot import world_xy
                dx, dy = dequantize_vector(seg.vec[0], seg.vec[1], heading_angle(cv, node, ein))
                sx, sy = world_xy(cv, cv.node_cell[node])
                tgt = (sx + dx, sy + dy)
            r = run_segment(cv, node, ein, seg.tokens, seg.exp_energy, rp, rng, tgt)
            total += r.energy
            if oracle:
                accept = r.status == "arrived" and r.node == true_node
            else:
                accept = accepts(cv, r, seg, rp)
            if r.status == "arrived" and r.node != true_node:
                wrong_arrivals += 1
                wrong_accepted += int(accept)
            if accept:
                n_acc += 1
                if r.node != true_node:
                    false_accepts += 1
                    if first_false is None:
                        first_false = si
                node, ein, ok = r.node, r.ein, True
                break
            total += r.energy                       # walk back to the last checkpoint
            retries += 1
        if not ok:
            reason = "false_accept" if first_false is not None else "retries"
            return dict(arrived=False, energy=total, retries=retries, accepts=n_acc,
                        false_accepts=false_accepts, reason=reason, wrong_arrivals=wrong_arrivals,
                        wrong_accepted=wrong_accepted)
    arrived = node == goal
    reason = "ok" if arrived else ("false_accept" if first_false is not None else "end_mismatch")
    return dict(arrived=arrived, energy=total, retries=retries, accepts=n_acc,
                false_accepts=false_accepts, reason=reason, wrong_arrivals=wrong_arrivals,
                wrong_accepted=wrong_accepted)


_W = {}


def _init(prior_path, check=(2, 6)):
    rk, voc = load_prior(prior_path)
    nav.set_ranker(rk)
    nav.CHECK_LEVEL, nav.CHECK_HASH_BITS = check
    _W["voc"] = voc


def _canvas(args):
    cv, n_pairs, n_seeds, M, seed = args
    voc = _W["voc"]
    rng = random.Random(seed)
    rows = []
    for pi, (s, g, sin, (nodes, edges, cost)) in enumerate(sample_pairs(cv, n_pairs, rng)):
        pl = plan(cv, s, g, sin, voc["local"][64], M=M, rng=random.Random(seed + pi), prior="auto",
                  vocab_goal=voc["goal"][64])
        if pl is None:
            continue
        for scheme, beta in SCHEMES:
            ins = choose(pl, scheme, beta, cv=cv, voc=voc["local"][64])
            for ps, pm, dr in NOISE:
                rp = RobotParams(p_slip=ps, p_miss=pm, drift=dr)
                for k in range(n_seeds):
                    for oracle in (False, True):
                        e = decode_traced(cv, ins.segments, pl.nodes, pl.edges, s, sin, g, rp,
                                          random.Random(1000 * pi + k), oracle)
                        rows.append({"canvas": cv.name, "family": cv.family, "pair": pi, "scheme": scheme,
                                     "beta": beta, "p_slip": ps, "p_miss": pm, "drift": dr, "seed": k,
                                     "check": "oracle" if oracle else "checksum",
                                     "bits": ins.bits, "segments": len(ins.segments),
                                     "energy_ratio": e["energy"] / cost, **e})
    return rows


def summarise(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["scheme"], r["beta"], r["p_slip"], r["drift"], r["check"])].append(r)
    lines = ["| Scheme | beta | slip/miss | drift | Check | Walks | Arrive | Failed: false accept | Failed: retries |"
             " Walks with any false accept | Mean energy ratio | Worst ratio | Undetected wrong arrivals |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    order = {s: i for i, (s, _) in enumerate(SCHEMES)}
    for key in sorted(groups, key=lambda k: (k[2], k[3], order.get(k[0], 9), k[1], k[4])):
        g = groups[key]
        n = len(g)
        arr = sum(r["arrived"] for r in g) / n
        fa = sum(r["reason"] == "false_accept" for r in g) / n
        rt = sum(r["reason"] == "retries" for r in g) / n
        anyfa = sum(r["false_accepts"] > 0 for r in g) / n
        en = sum(r["energy_ratio"] for r in g) / n
        worst = max(r["energy_ratio"] for r in g)
        wa = sum(r["wrong_arrivals"] for r in g)
        al = sum(r["wrong_accepted"] for r in g) / wa if wa else float("nan")
        lines.append(f"| {key[0]} | {key[1]:.2f} | {key[2]} | {key[3]} | {key[4]} | {n} | {arr:.3f} | {fa:.3f} | "
                     f"{rt:.3f} | {anyfa:.3f} | {en:.2f} | {worst:.2f} | {al:.3f} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results")
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--per-family", type=int, default=None, help="as used for the run (read from config.json)")
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--sim-M", type=int, default=24)
    ap.add_argument("--check-level", type=int, default=2, help="1 = checksum of turns only, 2 = turns + stretches (final)")
    ap.add_argument("--hash-bits", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=max(1, min(8, (os.cpu_count() or 2) - 1)))
    a = ap.parse_args()

    cfg = Config(out=a.out)
    saved = os.path.join(a.out, "config.json")
    if os.path.exists(saved):
        import json
        d = json.load(open(saved))
        cfg.per_family = d.get("per_family", cfg.per_family)
        cfg.families = tuple(d.get("families", cfg.families))
    if a.per_family:
        cfg.per_family = a.per_family
    pp = os.path.join(a.out, f"prior_{a.size}.json")
    test = load_canvases(cfg, a.size, "test")
    print(f"{len(test)} test canvases, {a.pairs} pairs each, {a.seeds} seeds, {a.jobs} jobs")
    jobs = [(cv, a.pairs, a.seeds, a.sim_M, 21 + i) for i, cv in enumerate(test)]
    rows = []
    with ProcessPoolExecutor(a.jobs, initializer=_init, initargs=(pp, (a.check_level, a.hash_bits))) as ex:
        for k, r in enumerate(ex.map(_canvas, jobs), 1):
            rows += r
            print(f"  canvas {k}/{len(jobs)} done")
    tag = f"_check{a.check_level}k{a.hash_bits}"
    path = os.path.join(a.out, f"diag_false_accept_{a.size}{tag}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    table = summarise(rows)
    head = (f"# False-accept diagnostic, check level {a.check_level} ({a.hash_bits}-bit checksum), {a.size}x{a.size} "
            f"({len(test)} canvases, {a.pairs} pairs, {a.seeds} seeds)\n\n"
            "'checksum' = the robot's real check; 'oracle' = accept only the true checkpoint node (perfect check).\n"
            "Undetected wrong arrivals = of segment attempts that ended on a wrong node, the share the checksum accepted.\n\n")
    with open(os.path.join(a.out, f"diag_false_accept_{a.size}{tag}.md"), "w") as fh:
        fh.write(head + table + "\n")
    print(head + table)
    print(f"\nrows -> {path}")


if __name__ == "__main__":
    main()
