"""Figures: canvas gallery (effort map with trails and forks)."""
from __future__ import annotations

import os

import numpy as np


def canvas_gallery(cfg, size: int) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .experiments import load_canvases
    cvs = load_canvases(cfg, size, "test")
    fams = list(dict.fromkeys(cv.family for cv in cvs))
    pick = [next(cv for cv in cvs if cv.family == f) for f in fams]
    fig, ax = plt.subplots(1, len(pick), figsize=(4 * len(pick), 4.2))
    ax = np.atleast_1d(ax)
    for a, cv in zip(ax, pick):
        a.imshow(cv.effort, cmap="terrain")
        ys, xs = np.nonzero(cv.trail)
        col = np.array([[0.1, 0.6, 0.1], [0.9, 0.6, 0.0], [0.8, 0.1, 0.1]])[cv.grade[ys, xs]]
        a.scatter(xs, ys, s=1.5 * 128 / cv.n, c=col, marker="s", linewidths=0)
        fx = [cv.node_cell[i] for i, k in enumerate(cv.node_kind) if k == "fork"]
        if fx:
            a.scatter(*zip(*fx), s=6 * 128 / cv.n, c="k")
        a.set_title(f"{cv.family} ({len(fx)} forks)")
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    path = os.path.join(cfg.out, f"canvases_{size}.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def demo_run(out: str, family: str = "mesa", seed: int = 3, size: int = 128, prior_path: str | None = None,
             p_slip: float = 0.05, p_miss: float = 0.05, beta: float = 1.0, pair_seed: int = 4) -> str:
    """One canvas, one route: encode with each checkpoint scheme, let the robot walk it under noise, and save
    demo_<family>.png (map, route, checkpoints, robot walks and retraces) plus demo_<family>.txt."""
    import random
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from . import nav
    from .encoder import choose, plan
    from .experiments import corpora, load_prior
    from .experiments_util import sample_pairs
    from .ranker import Ranker, training_samples
    from .robot import RobotParams, decode
    from .terrain import FAMILIES, generate_canvas
    from .vocab import learn_vocab

    os.makedirs(out, exist_ok=True)
    lines = []
    if prior_path and os.path.exists(prior_path):
        rk, voc = load_prior(prior_path)
        nav.set_ranker(rk)
        vl, vg = voc["local"][64], voc["goal"][64]
        lines.append(f"Shared prior: {prior_path}")
    else:
        tcv = [generate_canvas(f, 9000 + i, n=size) for i, f in enumerate(FAMILIES)]
        nav.set_ranker(None)
        nav.set_ranker(Ranker.fit(training_samples(tcv, 30, random.Random(5))))
        loc, gol = corpora(tcv, 30, random.Random(6))
        vl, vg = learn_vocab(loc, 64), learn_vocab(gol, 64)
        lines.append("Shared prior: quick-trained on 5 canvases (one per family)")
    cv = generate_canvas(family, seed, n=size)
    s, g, sin, _ = sample_pairs(cv, 1, random.Random(pair_seed))[0]
    pl = plan(cv, s, g, sin, vl, prior="auto", vocab_goal=vg, M=16, rng=random.Random(1))
    rp = RobotParams(p_slip=p_slip, p_miss=p_miss)
    lines += [f"Canvas {cv.name}: {cv.node_kind.count('fork')} forks. Route: {len(pl.edges)} forks, "
              f"least-effort energy {pl.route_energy:.1f}. Noise: slip {p_slip}, miss {p_miss}.", ""]
    schemes = [("single", 0.0, "One instruction, no checkpoints"), ("opt", beta, f"Optimised checkpoints (beta={beta})"),
               ("every", 0.0, "Checkpoint at every fork")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 6.2))
    for ax, (sch, b, title) in zip(axes, schemes):
        ins = choose(pl, sch, b, cv=cv, voc=vl)
        eps = [decode(cv, ins.segments, s, sin, g, rp, random.Random(k)) for k in range(200)]
        ratios = np.array([e.energy / ins.route_energy for e in eps])
        show = max(eps, key=lambda e: e.energy)                  # draw the worst of 200 walks
        lines.append(f"{title}: {ins.bits:.1f} bits, {len(ins.segments)} segment(s). Over 200 walks: arrived "
                     f"{np.mean([e.arrived for e in eps]):.0%}, mean energy {ratios.mean():.2f}x, worst {ratios.max():.2f}x")
        for i, sg in enumerate(ins.segments):
            vec = f" vector {sg.vec}" if sg.vec else ""
            lines.append(f"    seg {i + 1}: {' '.join(sg.tokens)}  check {sg.exp_check}  {sg.bits:.1f} bits{vec}")
        e = cv.effort
        ax.imshow(e, cmap="terrain", vmin=np.percentile(e, 2), vmax=np.percentile(e, 98), alpha=0.55)
        ys, xs = np.nonzero(cv.trail)
        ax.scatter(xs, ys, s=1.2, c="0.35", marker="s", linewidths=0)
        for kind, frm, eid in show.trace:
            ed = cv.edges[eid]
            cells = [cv.node_cell[frm]] + cv.edge_cells_from(eid, frm) + [cv.node_cell[ed.b if frm == ed.a else ed.a]]
            px, py = zip(*cells)
            if kind == "retrace":
                ax.plot(px, py, color="red", lw=5, alpha=0.55, zorder=2, solid_capstyle="round")
            else:
                ax.plot(px, py, color="green", lw=1.8, zorder=3)
        rc = nav.route_cells(cv, ins.nodes, ins.edges)
        ax.plot(*zip(*rc), color="black", lw=1.2, ls="--", zorder=4)
        for sg in ins.segments[:-1]:
            x, y = cv.node_cell[ins.nodes[sg.end_idx]]
            ax.scatter([x], [y], s=70, marker="s", facecolors="none", edgecolors="gold", linewidths=2)
        for node, lab, col in ((s, "S", "cyan"), (g, "G", "magenta")):
            x, y = cv.node_cell[node]
            ax.scatter([x], [y], s=120, c=col, edgecolors="k", zorder=5)
            ax.text(x, y, lab, ha="center", va="center", fontsize=7, weight="bold", zorder=6)
        ax.set_title(f"{title}\n{ins.bits:.0f} bits; worst of 200 walks {ratios.max():.2f}x energy", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.text(0.5, 0.015, "Worst of 200 noisy walks shown. Black dashes: least-effort route; green: robot walking; "
             "red band: stretch walked back after a failed check; gold squares: checkpoints; S start, G goal.",
             ha="center", fontsize=9)
    png = os.path.join(out, f"demo_{family}.png")
    fig.savefig(png, dpi=100)
    plt.close(fig)
    with open(os.path.join(out, f"demo_{family}.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return png


# ----------------------------------------------------------------------------- paper figures from result CSVs
_BLUE, _ORANGE = "#2a78d6", "#eb6834"
_INK, _INK2, _GRID, _SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
_EQUAL = ["single", "equal:4", "equal:3", "equal:2", "every"]


def _style(ax):
    ax.set_facecolor(_SURF)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(_INK2)
        ax.spines[sp].set_linewidth(0.8)
    ax.tick_params(colors=_INK2, labelsize=8)
    ax.grid(True, color=_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def frontier_figure(out_dir: str, size: int, noise=(0.05, 0.05, 0.0), prior="local"):
    """Bits per route vs worst detour and mean energy (walks that arrived), equal spacing vs optimiser.
    Per-canvas means, then the median over canvases. Writes fig_frontier_<size>.png; returns the path or None."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .summary import per_canvas, read
    path = os.path.join(out_dir, f"e2_e3_e6_reliability_{size}.csv")
    if not os.path.exists(path):
        return None
    rows = read(path)
    if "worst_ratio_arrived" not in rows[0]:
        return None
    w0 = {"prior": prior, "p_slip": noise[0], "p_miss": noise[1], "drift": noise[2]}

    def med(sc, be, k):
        v = list(per_canvas(rows, k, {**w0, "scheme": sc, "beta": be}).values())
        return float(np.median(v)) if v else float("nan")
    betas = sorted({r["beta"] for r in rows if r["scheme"] == "opt"})
    eq = [(sc, med(sc, 0.0, "bits"), med(sc, 0.0, "worst_ratio_arrived"), med(sc, 0.0, "energy_ratio_arrived"))
          for sc in _EQUAL]
    op = [(f"β={b:g}", med("opt", b, "bits"), med("opt", b, "worst_ratio_arrived"),
           med("opt", b, "energy_ratio_arrived")) for b in betas]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), facecolor=_SURF)
    for ax, k, title in ((axes[0], 2, "Worst detour (walks that arrived)"),
                         (axes[1], 3, "Mean energy (walks that arrived)")):
        _style(ax)
        for pts, col, name, mk in ((eq, _BLUE, "Equal spacing", "o"), (op, _ORANGE, "Optimised checkpoints", "s")):
            xs, ys = [p[1] for p in pts], [p[k] for p in pts]
            ax.plot(xs, ys, color=col, linewidth=2, marker=mk, markersize=6, markeredgecolor=_SURF,
                    markeredgewidth=1.2, label=name, zorder=3)
            merged = {}
            for p in pts:                                  # points that coincide share one label
                key = (round(p[1], 1), round(p[k], 3))
                merged.setdefault(key, []).append(p[0])
            for (x, y), names in merged.items():
                lab = names[0] if len(names) == 1 else names[0].split("=")[0] + "=" + ",".join(n.split("=")[-1] for n in names)
                if col == _BLUE:
                    ax.annotate(lab, (x, y), textcoords="offset points", xytext=(-4, 7), ha="right", fontsize=7,
                                color=_INK2)
                else:
                    ax.annotate(lab, (x, y), textcoords="offset points", xytext=(6, -12), ha="left", fontsize=7,
                                color=_ORANGE)
        ax.set_title(title, fontsize=9.5, color=_INK, loc="left")
        ax.set_xlabel("Instruction length (bits per route)", fontsize=8.5, color=_INK2)
        ax.set_ylabel("Ratio to least-effort route", fontsize=8.5, color=_INK2)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=_INK2, loc="upper right")
    fig.suptitle(f"Bits vs detour, {size}x{size}, slip {noise[0]:g} / miss {noise[1]:g}, prior {prior}",
                 fontsize=10, color=_INK, x=0.01, ha="left")
    fig.tight_layout()
    out = os.path.join(out_dir, f"fig_frontier_{size}.png")
    fig.savefig(out, dpi=200, facecolor=_SURF)
    plt.close(fig)
    return out


def check_figure(out_dir: str, size: int):
    """E7: false-accept rate and arrival vs bits spent on each checkpoint check (checkpoint at every fork).
    Writes fig_check_<size>.png; returns the path or None."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .nav import check_bits
    from .summary import per_canvas, read
    path = os.path.join(out_dir, f"e7_check_{size}.csv")
    if not os.path.exists(path):
        return None
    rows = read(path)
    designs = sorted({(r["check_level"], r["check_hash_bits"]) for r in rows})

    def med(lv, hb, k):
        v = list(per_canvas(rows, k, {"check_level": lv, "check_hash_bits": hb, "scheme": "every"}).values())
        return float(np.median(v)) if v else float("nan")
    fig, ax = plt.subplots(figsize=(5.2, 3.4), facecolor=_SURF)
    _style(ax)
    series = [(2, "Checksum of turns + stretches walked (final)", _BLUE, "o"),
              (1, "Checksum of turns only", _ORANGE, "s"),
              (3, "Turns + stretches, coarse lengths", "#7a7a7a", "^")]
    for lvl, label, col, mk in series:
        pts = [(check_bits(int(lv), int(hb)), med(lv, hb, "false_accept")) for lv, hb in designs if int(lv) == lvl]
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], color=col, linewidth=2, marker=mk, markersize=6,
                markeredgecolor=_SURF, markeredgewidth=1.2, label=label, zorder=3)
        if lvl == 2:
            for x, y in pts:
                ax.annotate(f"k={x:g}", (x, 100 * y), textcoords="offset points", xytext=(5, 5), fontsize=7,
                            color=_INK2)
    none = [med(lv, hb, "false_accept") for lv, hb in designs if int(lv) == 0]
    if none:
        ax.axhline(100 * none[0], color=_INK2, linestyle="--", linewidth=1, label="No check")
    ax.set_xlabel("Bits per checkpoint check", fontsize=8.5, color=_INK2)
    ax.set_ylabel("Walks with a false accept (%)", fontsize=8.5, color=_INK2)
    ax.set_title(f"Checkpoint check design, {size}x{size}, checkpoint at every fork, slip/miss 0.05",
                 fontsize=9, color=_INK, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=_INK2)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    out = os.path.join(out_dir, f"fig_check_{size}.png")
    fig.savefig(out, dpi=200, facecolor=_SURF)
    plt.close(fig)
    return out
