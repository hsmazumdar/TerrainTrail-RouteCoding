"""summary.md from the experiment CSVs: per-canvas aggregation (mean over pairs and seeds), medians with
bootstrap 95% intervals over canvases, and paired two-sided Wilcoxon tests with Holm correction."""
from __future__ import annotations

import csv
import glob
import os
from collections import defaultdict

import numpy as np
from scipy.stats import wilcoxon


def read(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            try:
                r[k] = float(v)
            except (TypeError, ValueError):
                pass
    return rows


def per_canvas(rows, col, where=None):
    acc = defaultdict(list)
    for r in rows:
        if where and not all(r.get(k) == v for k, v in where.items()):
            continue
        if isinstance(r.get(col), float) and not np.isnan(r[col]):
            acc[r["canvas"]].append(r[col])
    return {c: float(np.mean(v)) for c, v in acc.items()}


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x)
    if len(x) < 2:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    meds = [np.median(rng.choice(x, len(x))) for _ in range(n)]
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def holm(ps):
    order = np.argsort(ps)
    adj = np.empty(len(ps))
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


def compare(a: dict, b: dict):
    keys = sorted(set(a) & set(b))
    x, y = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
    if len(keys) < 2 or np.allclose(x, y):
        return len(keys), float("nan")
    try:
        return len(keys), float(wilcoxon(x, y).pvalue)
    except ValueError:
        return len(keys), float("nan")


def fmt(v, d=1):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def summarise(out_dir: str) -> str:
    lines = [f"# Results summary ({out_dir})", ""]
    for path in sorted(glob.glob(os.path.join(out_dir, "e1_compression_*.csv"))):
        rows = read(path)
        size = int(rows[0]["size"])
        cols = [c for c in rows[0] if c in ("step_list", "step_list_lzma", "waypoints", "turn_by_turn",
                                             "turn_by_turn_uniform") or c.startswith("content_")]
        ref = "content_learned_prior"     # final: shared prior, no sub-goal vector (vectors did not pay in v1)
        refpc = per_canvas(rows, ref)
        lines += [f"## E1 Compression, {size}x{size} (bits per destination, noise off)", "",
                  f"Canvases: {len(refpc)}. Mean forks per route: {np.mean([r['route_forks'] for r in rows]):.1f}. "
                  f"Mean steps per route: {np.mean([r['route_steps'] for r in rows]):.0f}. "
                  f"Every encoding also pays the same end overhead (terminator + end check) of {rows[0]['overhead_end']:.1f} bits, not included below.", "",
                  "| Encoding | Median bits (95% CI) | Ratio to proposed | Wilcoxon p (Holm) vs proposed |",
                  "| --- | --- | --- | --- |"]
        stats = []
        for c in cols:
            pc = per_canvas(rows, c)
            med = float(np.median(list(pc.values())))
            lo, hi = boot_ci(list(pc.values()))
            n, p = compare(pc, refpc) if c != ref else (len(pc), float("nan"))
            stats.append([c, med, lo, hi, p])
        ps = np.array([s[4] if not np.isnan(s[4]) else 1.0 for s in stats])
        adj = holm(ps)
        refmed = float(np.median(list(refpc.values())))
        for (c, med, lo, hi, p), pa in sorted(zip(stats, adj), key=lambda t: -t[0][1]):
            star = " (proposed)" if c == ref else (" (fair baseline)" if c == "turn_by_turn_uniform" else "")
            lines.append(f"| {c}{star} | {fmt(med)} ({fmt(lo)}-{fmt(hi)}) | {fmt(med / refmed, 2)} | "
                         f"{'' if c == ref else fmt(pa, 4)} |")
        lines.append("")
    for path in sorted(glob.glob(os.path.join(out_dir, "e2_e3_e6_reliability_*.csv"))):
        rows = read(path)
        size = int(rows[0]["size"])
        if "false_accept" not in rows[0]:
            lines += [f"## E2/E3 Reliability, {size}x{size}: v1 file without false-accept columns, skipped", ""]
            continue
        cols = ("bits", "segments", "vectors", "arrive", "false_accept", "energy_ratio_arrived", "worst_ratio_arrived")
        head = ("| Prior | Scheme | beta | Bits | Segments | Vectors | Arrive | False accept | Energy (arrived) | "
                "Worst (arrived) |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")

        def med(w, k):
            v = list(per_canvas(rows, k, w).values())
            return float(np.median(v)) if v else float("nan")

        def row_line(w, label):
            m = {k: med(w, k) for k in cols}
            return (f"| {label} | {fmt(m['bits'])} | {fmt(m['segments'], 1)} | {fmt(m['vectors'], 1)} | "
                    f"{fmt(m['arrive'], 3)} | {fmt(m['false_accept'], 3)} | {fmt(m['energy_ratio_arrived'], 2)} | "
                    f"{fmt(m['worst_ratio_arrived'], 2)} |")
        noises = sorted({(r["p_slip"], r["p_miss"], r["drift"]) for r in rows})
        schemes = sorted({(r["scheme"], r["beta"]) for r in rows},
                         key=lambda t: (["single", "equal:4", "equal:3", "equal:2", "every", "opt"].index(t[0]), t[1]))
        lines += [f"## E2/E3 Reliability, {size}x{size}", "",
                  "Per-canvas means over pairs and noise seeds, then the median over canvases. Energy is relative to the "
                  "least-effort route and is taken over walks that arrived; a walk that gave up or accepted a wrong "
                  "checkpoint counts against Arrive. False accept = share of walks that accepted a wrong checkpoint.", ""]
        main = (0.05, 0.05, 0.0)
        lines += [f"### Main condition: slip {main[0]:g}, miss {main[1]:g}, drift {main[2]:g}", "", head]
        for pr in ("local", "auto"):
            for sc, be in schemes:
                w = {"prior": pr, "scheme": sc, "beta": be, "p_slip": main[0], "p_miss": main[1], "drift": main[2]}
                lines.append(row_line(w, f"{pr} | {sc} | {fmt(be, 2)}"))
        lines += ["", "### Across noise levels (prior local)", "",
                  "| Scheme | beta | slip/miss/drift | Bits | Arrive | False accept | Energy (arrived) | Worst (arrived) |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- |"]
        for nz in noises:
            for sc, be in (("single", 0.0), ("equal:3", 0.0), ("every", 0.0), ("opt", 4.0)):
                w = {"prior": "local", "scheme": sc, "beta": be, "p_slip": nz[0], "p_miss": nz[1], "drift": nz[2]}
                lines.append(f"| {sc} | {fmt(be, 2)} | {nz[0]:g}/{nz[1]:g}/{nz[2]:g} | {fmt(med(w, 'bits'))} | "
                             f"{fmt(med(w, 'arrive'), 3)} | {fmt(med(w, 'false_accept'), 3)} | "
                             f"{fmt(med(w, 'energy_ratio_arrived'), 2)} | {fmt(med(w, 'worst_ratio_arrived'), 2)} |")
        # hypothesis tests at the main condition, prior local
        w0 = {"prior": "local", "p_slip": main[0], "p_miss": main[1], "drift": main[2]}
        pc = lambda k, sc, be: per_canvas(rows, k, {**w0, "scheme": sc, "beta": be})      # noqa: E731
        tests = [("worst (arrived): single vs every", pc("worst_ratio_arrived", "single", 0.0), pc("worst_ratio_arrived", "every", 0.0)),
                 ("worst (arrived): single vs equal:3", pc("worst_ratio_arrived", "single", 0.0), pc("worst_ratio_arrived", "equal:3", 0.0)),
                 ("worst (arrived): equal:3 vs opt(beta=1)", pc("worst_ratio_arrived", "equal:3", 0.0), pc("worst_ratio_arrived", "opt", 1.0)),
                 ("bits: equal:3 vs opt(beta=1)", pc("bits", "equal:3", 0.0), pc("bits", "opt", 1.0)),
                 ("worst (arrived): equal:2 vs opt(beta=4)", pc("worst_ratio_arrived", "equal:2", 0.0), pc("worst_ratio_arrived", "opt", 4.0)),
                 ("bits: equal:2 vs opt(beta=4)", pc("bits", "equal:2", 0.0), pc("bits", "opt", 4.0)),
                 ("arrive: single vs every", pc("arrive", "single", 0.0), pc("arrive", "every", 0.0))]
        res = [(name, *compare(a, b), float(np.median(list(a.values()))), float(np.median(list(b.values()))))
               for name, a, b in tests]
        adj = holm(np.array([r[2] if not np.isnan(r[2]) else 1.0 for r in res]))
        lines += ["", f"### Paired tests, main condition, prior local (Wilcoxon, Holm over {len(res)} tests)", "",
                  "| Comparison | Canvases | Median A | Median B | p (Holm) |", "| --- | --- | --- | --- | --- |"]
        for (name, n, p, ma, mb), pa in zip(res, adj):
            lines.append(f"| {name} | {n} | {fmt(ma, 2)} | {fmt(mb, 2)} | {fmt(pa, 4)} |")
        lines.append("")
    for name, title, keys in (("e6_drift", "E6 Heading drift (slip 0.05, miss 0.05)", ("prior", "scheme", "beta", "drift")),
                              ("e7_check", "E7 Checkpoint-check design (prior local, slip 0.05, miss 0.05)",
                               ("check_level", "check_hash_bits", "scheme", "beta")),
                              ("e8_guide", "E8 Guide settings for the optimiser (prior local, test noise 0.05/0.05)",
                               ("nominal", "sim_M", "scheme", "beta")),
                              ("e9_hierarchy", "E9 Segment-level coding: separator vs learned length code vs "
                               "segment patterns (prior local)", ("seg_code", "p_slip", "scheme", "beta"))):
        for path in sorted(glob.glob(os.path.join(out_dir, f"{name}_*.csv"))):
            rows = read(path)
            size = int(rows[0]["size"])
            lines += [f"## {title}, {size}x{size}", "",
                      "| " + " | ".join(keys) + " | Bits | Arrive | False accept | Energy (arrived) | Worst (arrived) |",
                      "| " + " | ".join("---" for _ in keys) + " | --- | --- | --- | --- | --- |"]
            conds = sorted({tuple(r[k] for k in keys) for r in rows}, key=lambda t: tuple(str(x) for x in t))
            for c in conds:
                w = dict(zip(keys, c))
                m = {k: float(np.median(list(per_canvas(rows, k, w).values()) or [float("nan")]))
                     for k in ("bits", "arrive", "false_accept", "energy_ratio_arrived", "worst_ratio_arrived")}
                cells = [(str(int(v)) if float(v).is_integer() and k != "beta" else fmt(v, 2)) if isinstance(v, float)
                         else str(v) for k, v in zip(keys, c)]
                lines.append("| " + " | ".join(cells) + f" | {fmt(m['bits'])} | {fmt(m['arrive'], 3)} | "
                             f"{fmt(m['false_accept'], 3)} | {fmt(m['energy_ratio_arrived'], 2)} | "
                             f"{fmt(m['worst_ratio_arrived'], 2)} |")
            lines.append("")
    for path in sorted(glob.glob(os.path.join(out_dir, "e4_vocab_*.csv"))):
        rows = read(path)
        size = int(rows[0]["size"])
        vs = [c for c in rows[0] if c.startswith("V") and not c.endswith("_achieved")]
        lines += [f"## E4 Vocabulary size, {size}x{size} (bits per destination, minimum-bits plan)", "",
                  "| V target | V achieved | Median bits |", "| --- | --- | --- |"]
        for v in vs:
            pc = per_canvas(rows, v)
            lines.append(f"| {v[1:]} | {int(rows[0][v + '_achieved'])} | {fmt(np.median(list(pc.values())))} |")
        lines.append("")
    for path in sorted(p for p in glob.glob(os.path.join(out_dir, "e4_lofo_*.csv")) if "_part-" not in p):
        rows = read(path)
        size = int(rows[0]["size"])
        lines += [f"## E4 Leave-one-family-out, {size}x{size}", "",
                  "| Held-out family | Prior trained in family (bits) | Prior trained without it (bits) | Change |",
                  "| --- | --- | --- | --- |"]
        for fam in sorted({r["family"] for r in rows}):
            a = [r["V64"] for r in rows if r["family"] == fam and r["prior_trained_on"] == "in_family"]
            b = [r["V64"] for r in rows if r["family"] == fam and r["prior_trained_on"] == "held_out"]
            lines.append(f"| {fam} | {fmt(np.mean(a))} | {fmt(np.mean(b))} | {fmt(100 * (np.mean(b) / np.mean(a) - 1))}% |")
        lines.append("")
    for path in sorted(glob.glob(os.path.join(out_dir, "e5_storage_*.csv"))):
        rows = read(path)
        size = int(rows[0]["size"])
        lines += [f"## E5 Storage, {size}x{size} (all nodes of a canvas as destinations from one home)", "",
                  "| Encoding | Median destinations per KB |", "| --- | --- |"]
        for k in ("learned_prior", "turn_by_turn", "waypoints", "step_list", "step_list_lzma_joint"):
            per = [r["destinations"] / (r[f"{k}_bits"] / 8192.0) for r in rows]
            lines.append(f"| {k} | {fmt(np.median(per))} |")
        pb = rows[0]["prior_bits"]
        lines += ["", f"One-time shared prior (ranker weights + vocabularies): {pb:.0f} bits ({pb / 8192:.2f} KB).", ""]
    try:
        from .figures import check_figure, frontier_figure
        figs = []
        for path in sorted(glob.glob(os.path.join(out_dir, "e2_e3_e6_reliability_*.csv"))):
            figs.append(frontier_figure(out_dir, int(read(path)[0]["size"])))
        for path in sorted(glob.glob(os.path.join(out_dir, "e7_check_*.csv"))):
            figs.append(check_figure(out_dir, int(read(path)[0]["size"])))
        figs = [f for f in figs if f]
        if figs:
            lines += ["## Figures", ""] + [f"- {os.path.basename(f)}" for f in figs] + [""]
    except (ImportError, OSError, ValueError, KeyError, IndexError, RuntimeError) as exc:   # figures optional
        lines += [f"(figures not drawn: {exc})", ""]
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write(text)
    return text
