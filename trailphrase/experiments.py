"""Experiments E1-E6 (design: Baselines, metrics and experiments). Headless; called from run.py.

Layout of an output directory:
  cache/<size>/<canvas>.pkl          canvases (pooled grade thresholds applied)
  prior_<size>[_lofo-<family>].json  learned ranker + vocabularies
  e1_compression.csv ... e6 rows      one row per (canvas, pair[, condition])
  summary.md                         per-canvas aggregates, paired Wilcoxon tests with Holm correction
"""
from __future__ import annotations

import csv
import json
import math
import os
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass

import numpy as np

from . import nav
from .baselines import Trie, baseline_bits, chain_code, lzma_joint_bits
from .encoder import choose, plan
from .experiments_util import sample_pairs
from .nav import route_cells, segment_tokens_goal, segment_vector, route_tokens
from .ranker import Ranker, training_samples
from .robot import RobotParams, decode
from .terrain import FAMILIES, generate_canvas, grade_thresholds
from .vocab import Vocab, learn_vocab
from .hierarchy import SegmentCode, fit_segment_code

V_LIST = [6, 16, 64, 256]       # 6 = base tokens (D, A1..A4) + separator only


# ----------------------------------------------------------------------------- configuration
@dataclass
class Config:
    out: str = "results"
    sizes: tuple = (128, 256)
    per_family: int = 12            # canvases per family per size; first 2/3 train, rest test
    pairs: int = 100                # E1 pairs per test canvas
    rel_pairs: int = 20             # E2/E3/E6 pairs per test canvas
    seeds: int = 10                 # noise seeds per pair
    sim_M: int = 48                 # guide's simulations per candidate segment (v1: 24)
    train_routes: int = 60          # routes per training canvas for the prior
    jobs: int = max(1, min(8, (os.cpu_count() or 2) - 1))   # capped: 19 workers crashed the i9 (BrokenProcessPool)
    families: tuple = tuple(FAMILIES)
    force: bool = False             # True = recompute experiments whose CSV already exists
    check_level: int = 2            # final checkpoint check: checksum of the robot's own trace (decisions + stretches)
    check_hash_bits: int = 6
    sweep_pairs: int = 10           # pairs per test canvas in the sensitivity sweeps (E6-E8)
    feats: str = "local"            # branch features of the ranker: 'local' (sensed at the fork; v4) or 'full' (v3)
    e11_pairs: int = 30             # E11 pairs per test canvas

    @staticmethod
    def pilot(out="results_pilot"):
        return Config(out=out, sizes=(128,), per_family=3, pairs=6, rel_pairs=3, seeds=4, sim_M=10,
                      train_routes=25, jobs=2, sweep_pairs=2, e11_pairs=4)


def split(cfg: Config):
    n_train = max(1, int(round(cfg.per_family * 2 / 3)))
    return list(range(n_train)), list(range(n_train, cfg.per_family))


def canvas_seed(size: int, fam: int, k: int) -> int:
    return size * 100000 + fam * 1000 + k


# ----------------------------------------------------------------------------- canvases
def _gen(args):
    fam, size, k, thr = args
    f = FAMILIES[fam]
    return generate_canvas(f, canvas_seed(size, fam, k), n=size, thresholds=thr, name=f"{f}-{size}-{k:02d}")


def regrade(cv, thr):
    lo, hi = thr
    g = -np.ones_like(cv.grade)
    e = cv.effort[cv.trail]
    g[cv.trail] = np.where(e <= lo, 0, np.where(e <= hi, 1, 2))
    cv.grade = g
    cv.__dict__.pop("_out_cache", None)


def build_canvases(cfg: Config, size: int, log=print):
    d = os.path.join(cfg.out, "cache", str(size))
    os.makedirs(d, exist_ok=True)
    tr_k, te_k = split(cfg)
    names = {(fi, k): f"{FAMILIES[fi]}-{size}-{k:02d}" for fi in range(len(FAMILIES)) for k in tr_k + te_k
             if FAMILIES[fi] in cfg.families}
    meta_path = os.path.join(d, "thresholds.json")
    if os.path.exists(meta_path) and all(os.path.exists(os.path.join(d, n + ".pkl")) for n in names.values()):
        return json.load(open(meta_path))["thresholds"]
    t0 = time.time()
    jobs = [(fi, size, k, None) for (fi, k) in names]
    with ProcessPoolExecutor(cfg.jobs) as ex:
        cvs = list(ex.map(_gen, jobs))
    train_names = {names[(fi, k)] for (fi, k) in names if k in tr_k}
    thr = grade_thresholds(np.concatenate([cv.effort[cv.trail] for cv in cvs if cv.name in train_names]))
    for cv in cvs:
        regrade(cv, thr)
        with open(os.path.join(d, cv.name + ".pkl"), "wb") as fh:
            pickle.dump(cv, fh)
    json.dump({"thresholds": thr, "train": sorted(train_names)}, open(meta_path, "w"), indent=1)
    log(f"  built {len(cvs)} canvases of {size}x{size} in {time.time() - t0:.0f}s; grade thresholds {thr[0]:.3f}, {thr[1]:.3f}")
    return thr


def load_canvases(cfg: Config, size: int, which: str, families=None):
    d = os.path.join(cfg.out, "cache", str(size))
    tr_k, te_k = split(cfg)
    ks = tr_k if which == "train" else te_k
    fams = families or cfg.families
    out = []
    for fi, f in enumerate(FAMILIES):
        if f not in fams:
            continue
        for k in ks:
            with open(os.path.join(d, f"{f}-{size}-{k:02d}.pkl"), "rb") as fh:
                out.append(pickle.load(fh))
    return out


# ----------------------------------------------------------------------------- shared prior
def corpora(cvs, routes, rng):
    local, goal = [], []
    for cv in cvs:
        for s, g, sin, (nodes, edges, _) in sample_pairs(cv, routes, rng):
            local.append(route_tokens(cv, nodes, edges, sin))
            K, i = len(edges), 0
            while i < K:
                j = min(K, i + rng.randint(1, 8)) if rng.random() < 0.6 else K
                _, tgt = segment_vector(cv, nodes, edges, sin, i, j)
                goal.append(segment_tokens_goal(cv, nodes, edges, sin, i, j, tgt))
                i = j
    return local, goal


def train_prior(cfg: Config, size: int, families=None, tag: str = "", log=print):
    path = os.path.join(cfg.out, f"prior_{size}{tag}.json")
    if os.path.exists(path):
        return load_prior(path)
    t0 = time.time()
    rng = random.Random(7)
    cvs = load_canvases(cfg, size, "train", families)
    nav.set_ranker(None)
    from . import ranker as _rkmod
    _rkmod.FEATS = cfg.feats
    rk = Ranker.fit(training_samples(cvs, cfg.train_routes, rng))
    nav.set_ranker(rk)
    loc, gol = corpora(cvs, cfg.train_routes, random.Random(8))
    voc = {"local": {V: learn_vocab(loc, V) for V in V_LIST}, "goal": {V: learn_vocab(gol, V) for V in V_LIST}}
    d = {"ranker": rk.to_json(), "feats": cfg.feats,
         "vocab": {m: {str(V): v.to_json() for V, v in dd.items()} for m, dd in voc.items()}}
    tmp = path + ".partial"
    json.dump(d, open(tmp, "w"))
    # Segment level: run the guide's optimiser on training routes (separator coding), learn length + pattern codes.
    t1 = time.time()
    jobs = [(cv, max(4, cfg.train_routes // 3), 900 + i) for i, cv in enumerate(cvs)]
    segs = []
    if cfg.jobs > 1:
        with ProcessPoolExecutor(cfg.jobs, initializer=_init, initargs=(tmp,)) as ex:
            for r in ex.map(_segment_corpus, jobs):
                segs += r
    else:
        _init(tmp)
        for j in jobs:
            segs += _segment_corpus(j)
    sc = fit_segment_code(segs)
    d["segcode"] = sc.to_json()
    json.dump(d, open(path, "w"))
    os.remove(tmp)
    nav.set_segcode(sc)
    n_pat = sum(1 for t, b in segs if sc.segment_bits(t, b)[1] == "pattern")
    log(f"  prior {size}{tag}: ranker + vocabularies from {len(cvs)} canvases in {t1 - t0:.0f}s; "
        f"achieved V local {[v.size for v in voc['local'].values()]} goal {[v.size for v in voc['goal'].values()]}; "
        f"segment code from {len(segs)} training segments in {time.time() - t1:.0f}s: {len(sc.pat_bits)} patterns "
        f"cover {n_pat / max(1, len(segs)):.0%} of segments")
    return rk, voc


def _segment_corpus(args):
    """Training segments (decision tokens, ranker bits) as chosen by the guide's optimiser, local prior."""
    cv, n_routes, seed = args
    voc = _W["voc"]
    rng = random.Random(seed)
    saved = nav.SEG_CODE
    nav.SEG_CODE = "sep"
    out = []
    try:
        for pi, (s, g, sin, _) in enumerate(sample_pairs(cv, n_routes, rng)):
            pl = plan(cv, s, g, sin, voc["local"][64], M=12, rng=random.Random(seed + pi), prior="local")
            if pl is None:
                continue
            ins = choose(pl, "opt", 4.0, cv=cv, voc=voc["local"][64])
            for sg in ins.segments:
                b = nav.route_bits_local(cv, pl.nodes, pl.edges, sin, sg.start_idx, sg.end_idx)
                out.append((list(sg.tokens), b))
    finally:
        nav.SEG_CODE = saved
    return out


def load_prior(path):
    d = json.load(open(path))
    from . import ranker as _rkmod
    _rkmod.FEATS = d.get("feats", "full")
    rk = Ranker.from_json(d["ranker"])
    voc = {m: {int(V): Vocab.from_json(s) for V, s in dd.items()} for m, dd in d["vocab"].items()}
    nav.set_segcode(SegmentCode.from_json(d["segcode"]) if "segcode" in d else None)
    return rk, voc


def prior_bits(rk: Ranker, voc_local: Vocab, voc_goal: Vocab) -> float:
    n_params = len(rk.mu) + len(rk.sd) + len(rk.w_local) + len(rk.w_goal)
    seg = nav.SEGCODE.storage_bits() if nav.SEGCODE is not None else 0.0
    return 16.0 * n_params + voc_local.storage_bits() + voc_goal.storage_bits() + seg     # 16-bit weights


# ----------------------------------------------------------------------------- workers
_W = {}


def _init(prior_path, check=(2, 6)):
    rk, voc = load_prior(prior_path)
    nav.set_ranker(rk)
    nav.CHECK_LEVEL, nav.CHECK_HASH_BITS = check
    _W["rk"], _W["voc"] = rk, voc


def _e1_canvas(args):
    """Content bits per destination (route description only); the terminator + end check overhead is the same
    for every encoding and is reported once in its own column."""
    cv, n_pairs, seed = args
    voc = _W["voc"]
    rng = random.Random(seed)
    rows = []
    overhead = voc["local"][6].bits_sep() + nav.check_bits()
    for pi, (s, g, sin, (nodes, edges, cost)) in enumerate(sample_pairs(cv, n_pairs, rng)):
        row = {"canvas": cv.name, "family": cv.family, "size": cv.n, "pair": pi, **baseline_bits(cv, nodes, edges, sin)}
        K = len(edges)
        _, tgt = segment_vector(cv, nodes, edges, sin, 0, K)
        row["content_learned_prior_goal_vector"] = nav.QB + nav.QD + nav.route_bits_goal(cv, nodes, edges, sin, 0, K, tgt)
        row["content_learned_prior_auto"] = 1.0 + min(row["content_learned_prior"], row["content_learned_prior_goal_vector"])
        nav.CODER = "phrase"
        for V in (6, 64):
            toks = route_tokens(cv, nodes, edges, sin)
            row[f"content_phrase_V{V}"] = voc["local"][V].parse(toks)[0]
        nav.CODER = "model"
        row["overhead_end"] = overhead
        rows.append(row)
    return rows


NOISE = [(0.0, 0.0, 0.0), (0.02, 0.02, 0.0), (0.05, 0.05, 0.0), (0.05, 0.05, 0.02), (0.10, 0.10, 0.0)]
SCHEMES = [("single", 0.0), ("equal:4", 0.0), ("equal:3", 0.0), ("equal:2", 0.0), ("every", 0.0),
           ("opt", 0.25), ("opt", 1.0), ("opt", 4.0), ("opt", 16.0)]


def _walk_stats(eps, cost):
    """Honest walk metrics. A walk that did not arrive (gave up, or accepted a wrong checkpoint and ended in the
    wrong place) has no meaningful energy ratio, so energy is also reported over arrived walks only."""
    ratios = [e.energy / cost for e in eps]
    arr = [e.energy / cost for e in eps if e.arrived]
    return {"arrive": float(np.mean([e.arrived for e in eps])),
            "false_accept": float(np.mean([e.false_accepts > 0 for e in eps])),
            "energy_ratio": float(np.mean(ratios)), "worst_ratio": float(np.max(ratios)),
            "p95_ratio": float(np.percentile(ratios, 95)),
            "energy_ratio_arrived": float(np.mean(arr)) if arr else float("nan"),
            "worst_ratio_arrived": float(np.max(arr)) if arr else float("nan"),
            "retries": float(np.mean([e.retries for e in eps]))}


def _rel_core(cv, n_pairs, n_seeds, M, seed, priors, schemes, noise, check=None, nominal=None, extra=None,
              seg_code=None):
    """One reliability run on a canvas. check = (level, hash bits) used by guide AND robot; nominal = the guide's
    assumed (slip, miss) noise. Returns one row per pair x prior x scheme x noise."""
    voc = _W["voc"]
    rng = random.Random(seed)
    saved = (nav.CHECK_LEVEL, nav.CHECK_HASH_BITS, nav.SEG_CODE)
    if check is not None:
        nav.CHECK_LEVEL, nav.CHECK_HASH_BITS = check
    if seg_code is not None:
        nav.SEG_CODE = seg_code
    nom = RobotParams(p_slip=nominal[0], p_miss=nominal[1]) if nominal else None
    rows = []
    try:
        for pi, (s, g, sin, (nodes, edges, cost)) in enumerate(sample_pairs(cv, n_pairs, rng)):
            for prior in priors:
                pl = plan(cv, s, g, sin, voc["local"][64], M=M, rng=random.Random(seed + pi), prior=prior,
                          vocab_goal=voc["goal"][64], nominal=nom)
                for scheme, beta in schemes:
                    ins = choose(pl, scheme, beta, cv=cv, voc=voc["local"][64])
                    n_vec = sum(1 for sg in ins.segments if sg.vec is not None)
                    true_nodes = [pl.nodes[sg.end_idx] for sg in ins.segments]
                    for (ps, pm, dr) in noise:
                        rp = RobotParams(p_slip=ps, p_miss=pm, drift=dr)
                        eps = [decode(cv, ins.segments, s, sin, g, rp, random.Random(1000 * pi + k), true_nodes)
                               for k in range(n_seeds)]
                        row = {"canvas": cv.name, "family": cv.family, "size": cv.n, "pair": pi, "prior": prior,
                               "scheme": scheme, "beta": beta, "p_slip": ps, "p_miss": pm, "drift": dr,
                               "check_level": nav.CHECK_LEVEL, "check_hash_bits": nav.CHECK_HASH_BITS,
                               "nominal": nominal[0] if nominal else 0.03, "sim_M": M,
                               "seg_code": nav.SEG_CODE,
                               "pattern_segments": sum(1 for sg in ins.segments if sg.how == "pattern"),
                               "bits": ins.bits, "segments": len(ins.segments), "vectors": n_vec,
                               "forks": len(edges), **_walk_stats(eps, cost)}
                        if extra:
                            row.update(extra)
                        rows.append(row)
    finally:
        nav.CHECK_LEVEL, nav.CHECK_HASH_BITS, nav.SEG_CODE = saved
    return rows


def _rel_canvas(args):
    """E2/E3: main reliability run (final check design, both priors, all schemes, all noise levels)."""
    cv, n_pairs, n_seeds, M, seed = args
    return _rel_core(cv, n_pairs, n_seeds, M, seed, ("local", "auto"), SCHEMES, NOISE)


DRIFTS = [0.0, 0.02, 0.05, 0.10, 0.20]


def _e6_canvas(args):
    """E6: heading drift. Prior 'goal' puts a sub-goal vector on every segment, so drift actually matters."""
    cv, n_pairs, n_seeds, M, seed = args
    return _rel_core(cv, n_pairs, n_seeds, M, seed, ("goal", "local"),
                     [("equal:3", 0.0), ("every", 0.0), ("opt", 4.0)],
                     [(0.05, 0.05, d) for d in DRIFTS])


CHECKS = [(0, 0), (1, 4), (1, 6), (2, 3), (2, 4), (2, 6), (2, 8), (2, 12), (3, 6), (3, 12)]
# (level, checksum bits): 0 = no check; 1 = checksum of decisions only; 2 = decisions + stretches walked (final);
# 3 = as 2 with coarse stretch lengths (ablation)


def _e7_canvas(args):
    """E7: checkpoint-check design: what the trace checksum covers (decisions only, or decisions + stretches) and
    how many bits it carries, against no check at all."""
    cv, n_pairs, n_seeds, M, seed = args
    rows = []
    for chk in CHECKS:
        rows += _rel_core(cv, n_pairs, n_seeds, M, seed, ("local",),
                          [("single", 0.0), ("equal:3", 0.0), ("every", 0.0), ("opt", 4.0)],
                          [(0.05, 0.05, 0.0)], check=chk)
    return rows


SEG_CODES = ["sep", "len", "len+pat"]


def _e9_canvas(args):
    """E9: segment-level coding (hierarchy): v2 separator vs learned length code vs learned segment patterns with
    escape. Local prior (the pattern book is learned on local segments), slip/miss 0.05."""
    cv, n_pairs, n_seeds, M, seed = args
    rows = []
    for sc in SEG_CODES:
        rows += _rel_core(cv, n_pairs, n_seeds, M, seed, ("local",),
                          [("equal:3", 0.0), ("every", 0.0), ("opt", 1.0), ("opt", 4.0)],
                          [(0.0, 0.0, 0.0), (0.05, 0.05, 0.0)], seg_code=sc)
    return rows


GUIDE = [(nom, m) for nom in (0.01, 0.03, 0.05, 0.08) for m in (12, 24, 48)]


def _e8_canvas(args):
    """E8: guide settings for the optimiser: assumed noise (nominal) x simulations per segment (sim_M).
    Test noise fixed at 5% slip / 5% miss."""
    cv, n_pairs, n_seeds, M, seed = args
    rows = []
    for nom, m in GUIDE:
        rows += _rel_core(cv, n_pairs, n_seeds, m, seed, ("local",), [("opt", 1.0), ("opt", 4.0), ("opt", 16.0)],
                          [(0.05, 0.05, 0.0)], nominal=(nom, nom))
    return rows


def _e5_canvas(args):
    """All nodes of the canvas as destinations from one home; each encoding stored in a prefix tree over its own
    symbols (shared route prefixes are stored once). Every destination also pays the same end overhead."""
    cv, seed = args
    voc = _W["voc"]
    rng = random.Random(seed)
    forks = [i for i, t in enumerate(cv.node_kind) if t == "fork"]
    home = rng.choice(forks)
    sin = cv.adj[home][0][0]
    tries = {k: Trie() for k in ("learned_prior", "turn_by_turn", "waypoints", "step_list")}
    chains, n = [], 0
    coord = 2 * math.ceil(math.log2(cv.n))
    for g in range(len(cv.node_cell)):
        if g == home:
            continue
        r = nav.route(cv, home, g, sin)
        if r is None or not r[1]:
            continue
        nodes, edges, _ = r
        n += 1
        ein, sym = sin, []
        for i, eid in enumerate(edges):
            k = len(nav.outgoing(cv, nodes[i], ein))
            sym.append((nodes[i], ein, eid, k))
            ein = eid
        tries["learned_prior"].insert(sym, lambda t: nav.decision_bits(cv, t[0], t[1], t[2]))
        tries["turn_by_turn"].insert(sym, lambda t: math.ceil(math.log2(t[3])) if t[3] > 1 else 0)
        tries["waypoints"].insert(list(nodes[1:]), lambda t: coord)
        cc = chain_code(route_cells(cv, nodes, edges))
        chains.append(cc)
        tries["step_list"].insert(list(enumerate(cc)), lambda t: 3.0)
    overhead = n * (voc["local"][6].bits_sep() + nav.check_bits())
    row = {"canvas": cv.name, "family": cv.family, "size": cv.n, "destinations": n}
    for k, t in tries.items():
        row[f"{k}_bits"] = t.memory_bits() + overhead
    row["step_list_lzma_joint_bits"] = lzma_joint_bits(chains) + n * math.ceil(math.log2(max(2, n))) + overhead
    row["prior_bits"] = prior_bits(_W["rk"], voc["local"][64], voc["goal"][64])
    return [row]


def _e4_canvas(args):
    cv, n_pairs, seed, V_list = args
    voc = _W["voc"]
    rng = random.Random(seed)
    rows = []
    for pi, (s, g, sin, (nodes, edges, cost)) in enumerate(sample_pairs(cv, n_pairs, rng)):
        row = {"canvas": cv.name, "family": cv.family, "size": cv.n, "pair": pi, "forks": len(edges)}
        for V in V_list:
            pl = plan(cv, s, g, sin, voc["local"][V], simulate=False, prior="auto", vocab_goal=voc["goal"][V])
            row[f"V{V}"] = choose(pl, "opt", 0.0, cv=cv, voc=voc["local"][V]).bits
            row[f"V{V}_achieved"] = voc["local"][V].size
        rows.append(row)
    return rows


# ----------------------------------------------------------------------------- v4 experiments (review response)
def _decision_probs(cv, node, ein, outs):
    from .ranker import branch_features
    k = len(outs)
    if nav.RANKER is None:
        return [1.0 / k] * k
    p = nav.RANKER.probs(branch_features(cv, node, ein, outs, None), False)
    return [(1 - nav.P_FLOOR) * float(x) + nav.P_FLOOR / k for x in p]


def _length_model():
    from .hierarchy import MAX_M
    sc = nav.SEGCODE
    w = [2.0 ** -sc.len_bits.get(m, 30.0) for m in range(1, MAX_M + 1)] + [2.0 ** -sc.len_bits[0]]
    t = sum(w)
    return [x / t for x in w]


def _e11_canvas(args):
    """E11: real arithmetic-coded bits (coder reset at each checkpoint, termination counted) against the ideal
    -log2 p, for the same plans; every codeword is decoded again and checked."""
    from .coder import code_segment, decode_segment
    from .hierarchy import MAX_M, elias_gamma_bits
    cv, n_pairs, seed = args
    voc = _W["voc"]
    rng = random.Random(seed)
    rows = []
    lm = _length_model()
    for pi, (s, g, sin, (nodes, edges, cost)) in enumerate(sample_pairs(cv, n_pairs, rng)):
        pl = plan(cv, s, g, sin, voc["local"][64], M=4, rng=random.Random(seed + pi), prior="local")
        for scheme in ("single", "equal:3", "every"):
            ins = choose(pl, scheme, 0.0, cv=cv, voc=voc["local"][64])
            real = ideal = 0.0
            ok = True
            for sg in ins.segments:
                i, j = sg.start_idx, sg.end_idx
                m = j - i
                models, syms, extra = [lm], [min(m, MAX_M + 1) - 1], 0.0
                if m > MAX_M:
                    extra = elias_gamma_bits(m - MAX_M)
                ein = pl.edges[i - 1] if i > 0 else sin
                for t in range(i, j):
                    outs = nav.outgoing(cv, pl.nodes[t], ein)
                    if len(outs) >= 2:
                        models.append(_decision_probs(cv, pl.nodes[t], ein, outs))
                        syms.append([o[0] for o in outs].index(pl.edges[t]))
                    ein = pl.edges[t]
                bits, idl = code_segment(models, syms)
                ok &= decode_segment(bits, models) == syms
                real += len(bits) + extra + nav.check_bits()
                ideal += idl + extra + nav.check_bits()
            rows.append({"canvas": cv.name, "family": cv.family, "size": cv.n, "pair": pi, "scheme": scheme,
                         "segments": len(ins.segments), "forks": len(edges), "bits_real": real, "bits_ideal": ideal,
                         "roundtrip_ok": int(ok)})
    return rows


def _cond_core(cv, n_pairs, n_seeds, M, seed, schemes, conds, label_keys):
    """Reliability under a list of robot conditions; each cond is a dict of RobotParams fields plus optional
    'hash_bits'. Collects q (identical-record share of wrong arrivals) and needless rejections of the right node."""
    voc = _W["voc"]
    rng = random.Random(seed)
    rows = []
    saved = nav.CHECK_HASH_BITS, nav.LEN_BASE
    try:
        for pi, (s, g, sin, (nodes, edges, cost)) in enumerate(sample_pairs(cv, n_pairs, rng)):
            plans = {}
            for cond in conds:
                c = dict(cond)
                key = (c.pop("hash_bits", saved[0]), c.pop("bin", saved[1]))
                nav.CHECK_HASH_BITS, nav.LEN_BASE = key
                if key not in plans:       # the guide's checksums depend on k and on the length bins
                    plans[key] = plan(cv, s, g, sin, voc["local"][64], M=M, rng=random.Random(seed + pi), prior="local")
                pl = plans[key]
                c.setdefault("p_slip", 0.05)
                c.setdefault("p_miss", 0.05)
                rp = RobotParams(**c)
                for scheme, beta in schemes:
                    ins = choose(pl, scheme, beta, cv=cv, voc=voc["local"][64])
                    true_nodes = [pl.nodes[sg.end_idx] for sg in ins.segments]
                    st = {}
                    eps = [decode(cv, ins.segments, s, sin, g, rp, random.Random(1000 * pi + k), true_nodes, st)
                           for k in range(n_seeds)]
                    row = {"canvas": cv.name, "family": cv.family, "size": cv.n, "pair": pi, "scheme": scheme,
                           "beta": beta, "hash_bits": nav.CHECK_HASH_BITS, "bin": nav.LEN_BASE, "bits": ins.bits,
                           "segments": len(ins.segments), **{k: cond.get(k, 0) for k in label_keys},
                           "p_slip": rp.p_slip, "p_miss": rp.p_miss, **_walk_stats(eps, cost)}
                    for k in ("wrong_arrivals", "wrong_same_record", "wrong_accepted", "right_arrivals",
                              "right_rejected", "back_lost", "checks", "candidates"):
                        row[k] = st.get(k, 0)
                    rows.append(row)
    finally:
        nav.CHECK_HASH_BITS, nav.LEN_BASE = saved
    return rows


E13_CONDS = ([{"len_noise": ln, "tolerant": tol} for ln in (0.0, 0.02, 0.05, 0.10, 0.15, 0.20) for tol in (False, True)]
             + [{"len_noise": 0.05, "grade_noise": gn, "tolerant": tol} for gn in (0.02, 0.05) for tol in (False, True)]
             + [{"len_noise": 0.0, "hash_bits": k} for k in (3, 4, 8, 12)]
             + [{"len_noise": ln, "bin": bw, "tolerant": True} for bw in (1.3, 1.6, 2.0) for ln in (0.0, 0.05, 0.10, 0.20)])


def _e13_canvas(args):
    """E13: the robot's own sensing errors - stretch length measured with relative error 0-20 %, grade misread -
    with the exact and the tolerant check; and the checksum length at perfect sensing (to fit q + (1-q) 2^-k)."""
    cv, n_pairs, n_seeds, M, seed = args
    return _cond_core(cv, n_pairs, n_seeds, M, seed, [("equal:3", 0.0), ("opt", 4.0)], E13_CONDS,
                      ("len_noise", "grade_noise", "tolerant"))


E14_CONDS = [{"burst": b, "back_err": be} for b in (0.0, 0.7, 0.9) for be in (0.0, 0.02, 0.05)]


def _e14_canvas(args):
    """E14: clustered errors (two-state burst process, same mean error rate) and errors while walking back."""
    cv, n_pairs, n_seeds, M, seed = args
    return _cond_core(cv, n_pairs, n_seeds, M, seed, [("equal:3", 0.0), ("every", 0.0), ("opt", 4.0)], E14_CONDS,
                      ("burst", "back_err"))


def _e12_canvas(args):
    """E12: is the learned ranker needed? Uniform turn coding (fixed default branch order, log2 k bits per fork)
    with the same segments and trace checksum, against the learned ranker, same pairs and noise."""
    cv, n_pairs, n_seeds, M, seed = args
    rows = []
    saved = nav.RANKER
    schemes = [("single", 0.0), ("equal:3", 0.0), ("every", 0.0), ("opt", 4.0)]
    noise = [(0.0, 0.0, 0.0), (0.05, 0.05, 0.0), (0.10, 0.10, 0.0)]
    try:
        for coder in ("learned", "uniform"):
            nav.set_ranker(saved if coder == "learned" else None)
            rows += _rel_core(cv, n_pairs, n_seeds, M, seed, ("local",), schemes, noise, extra={"coder": coder})
    finally:
        nav.set_ranker(saved)
    return rows


E15_NETS = [("tree-like (v3)", 60, 0), ("with loops", 60, 24), ("dense, with loops", 30, 24)]


def _e15_canvas(args):
    """E15: other network shapes on the same test terrains - loop-closing connectors and denser drainage lines.
    The prior is the one trained on the standard networks (a transfer test)."""
    from . import terrain
    fam, seed_c, n, thr, name, n_pairs, n_seeds, M, seed = args
    voc = _W["voc"]
    rows = []
    for label, fa, loops in E15_NETS:
        terrain.FLOW_AREA, terrain.LOOPS = fa, loops
        try:
            cv = generate_canvas(fam, seed_c, n=n, thresholds=thr, name=f"{name}-{label}")
        finally:
            terrain.FLOW_AREA, terrain.LOOPS = 60, 0
        forks = sum(1 for k in cv.node_kind if k == "fork")
        cycles = len(cv.edges) - len(cv.node_kind) + 1
        info = {"network": label, "forks_canvas": forks, "cycles": cycles}
        rng = random.Random(seed)
        for pi, (s, g, sin, (nodes, edges, cost)) in enumerate(sample_pairs(cv, n_pairs, rng)):
            row = {"canvas": cv.name, "family": fam, "size": n, "pair": pi, "kind": "bits", **info,
                   "forks": len(edges), "proposed": nav.route_bits_local(cv, nodes, edges, sin),
                   "uniform": sum(math.log2(max(1, len(nav.outgoing(cv, nodes[t], edges[t - 1] if t else sin))))
                                  for t in range(len(edges)))}
            rows.append(row)
        for r in _rel_core(cv, n_pairs, n_seeds, M, seed, ("local",), [("single", 0.0), ("equal:3", 0.0),
                           ("every", 0.0), ("opt", 4.0)], [(0.05, 0.05, 0.0)], extra=info):
            r["kind"] = "walk"
            rows.append(r)
    return rows


# ----------------------------------------------------------------------------- driver
def _run(fn, jobs, prior_path, n_jobs, log=print, label="", check=(2, 6)):
    """Run fn over jobs in a process pool; results keep the job order. If a worker dies (BrokenProcessPool,
    usually memory), retry the unfinished jobs with half the workers, down to 1 (in this process)."""
    results = [None] * len(jobs)
    todo = list(range(len(jobs)))
    while todo:
        if n_jobs <= 1:
            _init(prior_path, check)
            for k, i in enumerate(todo, 1):
                results[i] = fn(jobs[i])
                log(f"    {label} {len(jobs) - len(todo) + k}/{len(jobs)} (serial)")
            todo = []
            break
        try:
            with ProcessPoolExecutor(n_jobs, initializer=_init, initargs=(prior_path, check)) as ex:
                futs = {ex.submit(fn, jobs[i]): i for i in todo}
                for f in as_completed(futs):
                    i = futs[f]
                    results[i] = f.result()
                    todo.remove(i)
                    log(f"    {label} {len(jobs) - len(todo)}/{len(jobs)}")
        except BrokenProcessPool:
            n_jobs = max(1, n_jobs // 2)
            log(f"    worker process died ({len(todo)} jobs left); retrying with {n_jobs} worker(s)")
    rows = []
    for r in results:
        rows += r
    return rows


def _done(cfg, path, log):
    if not cfg.force and os.path.exists(path) and os.path.getsize(path) > 0:
        log(f"  skip (already done): {os.path.basename(path)}   [use --force to recompute]")
        return True
    return False


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_all(cfg: Config, which=("e1", "e2", "e4", "e5", "e9", "e11", "e12", "lofo", "e6", "e7", "e8", "e13", "e14",
                                 "e15"), log=print):
    """Resumable: an experiment whose CSV already exists is skipped (cfg.force recomputes). LOFO is saved per
    held-out family, so an interrupted LOFO resumes at the next family."""
    os.makedirs(cfg.out, exist_ok=True)
    json.dump(cfg.__dict__, open(os.path.join(cfg.out, "config.json"), "w"), indent=1, default=list)
    t_all = time.time()
    log(f"== start {time.strftime('%Y-%m-%d %H:%M:%S')}  jobs={cfg.jobs}  sizes={list(cfg.sizes)}  force={cfg.force}")
    for size in cfg.sizes:
        log(f"== size {size}")
        build_canvases(cfg, size, log)
        train_prior(cfg, size, log=log)
        pp = os.path.join(cfg.out, f"prior_{size}.json")
        test = load_canvases(cfg, size, "test")
        ck = (cfg.check_level, cfg.check_hash_bits)
        nav.CHECK_LEVEL, nav.CHECK_HASH_BITS = ck
        out = lambda name: os.path.join(cfg.out, f"{name}_{size}.csv")      # noqa: E731
        if "e1" in which and not _done(cfg, out("e1_compression"), log):
            t0 = time.time()
            rows = _run(_e1_canvas, [(cv, cfg.pairs, 11 + i) for i, cv in enumerate(test)], pp, cfg.jobs, log, "E1", ck)
            write_csv(out("e1_compression"), rows)
            log(f"  E1 compression: {len(rows)} rows, {time.time() - t0:.0f}s")
        if "e2" in which and not _done(cfg, out("e2_e3_e6_reliability"), log):
            t0 = time.time()
            rows = _run(_rel_canvas, [(cv, cfg.rel_pairs, cfg.seeds, cfg.sim_M, 21 + i) for i, cv in enumerate(test)],
                        pp, cfg.jobs, log, "E2", ck)
            write_csv(out("e2_e3_e6_reliability"), rows)
            log(f"  E2/E3/E6 reliability: {len(rows)} rows, {time.time() - t0:.0f}s")
        if "e4" in which and not _done(cfg, out("e4_vocab"), log):
            t0 = time.time()
            rows = _run(_e4_canvas, [(cv, cfg.pairs, 11 + i, V_LIST) for i, cv in enumerate(test)], pp, cfg.jobs,
                        log, "E4", ck)
            write_csv(out("e4_vocab"), rows)
            log(f"  E4 vocabulary sweep: {len(rows)} rows, {time.time() - t0:.0f}s")
        if "e5" in which and not _done(cfg, out("e5_storage"), log):
            t0 = time.time()
            rows = _run(_e5_canvas, [(cv, 31 + i) for i, cv in enumerate(test)], pp, cfg.jobs, log, "E5", ck)
            write_csv(out("e5_storage"), rows)
            log(f"  E5 storage: {len(rows)} rows, {time.time() - t0:.0f}s")
        if "e9" in which and not _done(cfg, out("e9_hierarchy"), log):
            t0 = time.time()
            rows = _run(_e9_canvas, [(cv, cfg.rel_pairs, cfg.seeds, cfg.sim_M, 51 + i) for i, cv in enumerate(test)],
                        pp, cfg.jobs, log, "E9", ck)
            write_csv(out("e9_hierarchy"), rows)
            log(f"  E9 hierarchy: {len(rows)} rows, {time.time() - t0:.0f}s")
        if "e11" in which and not _done(cfg, out("e11_real_bits"), log):
            t0 = time.time()
            rows = _run(_e11_canvas, [(cv, cfg.e11_pairs, 61 + i) for i, cv in enumerate(test)], pp, cfg.jobs, log, "E11", ck)
            write_csv(out("e11_real_bits"), rows)
            log(f"  E11 real bits: {len(rows)} rows, roundtrip ok {sum(r['roundtrip_ok'] for r in rows)}/{len(rows)}, "
                f"{time.time() - t0:.0f}s")
        if "e12" in which and not _done(cfg, out("e12_uniform_vs_learned"), log):
            t0 = time.time()
            rows = _run(_e12_canvas, [(cv, cfg.rel_pairs, cfg.seeds, cfg.sim_M, 71 + i) for i, cv in enumerate(test)],
                        pp, cfg.jobs, log, "E12", ck)
            write_csv(out("e12_uniform_vs_learned"), rows)
            log(f"  E12 uniform vs learned: {len(rows)} rows, {time.time() - t0:.0f}s")
        if "e15" in which and not _done(cfg, out("e15_networks"), log):
            t0 = time.time()
            thr = json.load(open(os.path.join(cfg.out, "cache", str(size), "thresholds.json")))["thresholds"]
            _, te_k = split(cfg)
            jobs = [(f, canvas_seed(size, fi, k), size, thr, f"{f}-{size}-{k:02d}", cfg.sweep_pairs, cfg.seeds,
                     cfg.sim_M, 81 + 10 * fi + k) for fi, f in enumerate(FAMILIES) if f in cfg.families for k in te_k]
            rows = _run(_e15_canvas, jobs, pp, cfg.jobs, log, "E15", ck)
            write_csv(out("e15_networks"), rows)
            log(f"  E15 network shapes: {len(rows)} rows, {time.time() - t0:.0f}s")
        sweep_test = test if size == min(cfg.sizes) else []      # sweeps on the smallest size only
        for key, fn, name in (("e6", _e6_canvas, "e6_drift"), ("e7", _e7_canvas, "e7_check"),
                              ("e8", _e8_canvas, "e8_guide"), ("e13", _e13_canvas, "e13_sensing"),
                              ("e14", _e14_canvas, "e14_bursts_walkback")):
            if key in which and sweep_test and not _done(cfg, out(name), log):
                t0 = time.time()
                rows = _run(fn, [(cv, cfg.sweep_pairs, cfg.seeds, cfg.sim_M, 41 + i) for i, cv in enumerate(sweep_test)],
                            pp, cfg.jobs, log, key.upper(), ck)
                write_csv(out(name), rows)
                log(f"  {key.upper()} {name}: {len(rows)} rows, {time.time() - t0:.0f}s")
        if "lofo" in which and len(cfg.families) > 1 and not _done(cfg, out("e4_lofo"), log):
            t0 = time.time()
            rows = []
            for fam in cfg.families:
                part = out(f"e4_lofo_part-{fam}")
                if not cfg.force and os.path.exists(part) and os.path.getsize(part) > 0:
                    with open(part, newline="") as fh:
                        rows += list(csv.DictReader(fh))
                    log(f"  LOFO {fam}: loaded saved part")
                    continue
                others = tuple(f for f in cfg.families if f != fam)
                train_prior(cfg, size, families=others, tag=f"_lofo-{fam}", log=log)
                fam_test = load_canvases(cfg, size, "test", families=(fam,))
                part_rows = []
                for tag, path in (("in_family", pp), ("held_out", os.path.join(cfg.out, f"prior_{size}_lofo-{fam}.json"))):
                    rs = _run(_e4_canvas, [(cv, cfg.pairs, 11 + i, [64]) for i, cv in enumerate(fam_test)], path,
                              cfg.jobs, log, f"LOFO {fam} {tag}", ck)
                    for r in rs:
                        r["prior_trained_on"] = tag
                    part_rows += rs
                write_csv(part, part_rows)
                rows += part_rows
                log(f"  LOFO {fam}: done, {time.time() - t0:.0f}s so far")
            write_csv(out("e4_lofo"), rows)
            log(f"  E4 leave-one-family-out: {len(rows)} rows, {time.time() - t0:.0f}s")
    log(f"== all done in {(time.time() - t_all) / 60:.1f} min -> {cfg.out}")
