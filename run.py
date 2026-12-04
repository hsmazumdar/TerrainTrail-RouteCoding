"""Headless command-line runner for the Paper 1 experiments.

  python run.py pilot                         quick end-to-end check (3 canvases/family, 128 only), ~minutes
  python run.py all   [--out results] [--jobs 8] [--sizes 128,256] [--per-family 12] [--force]
                      (resumable: experiments whose CSV exists are skipped unless --force)
  python run.py e1 | e2 | e4 | e5 | lofo | e6 | e7 | e8 | e9 | e11 | e12 | e13 | e14 | e15   one experiment (e6 drift, e7 check design, e8 guide settings, e9 segment coding, e11 real bits, e12 uniform vs learned, e13 sensing errors, e14 bursts and walk-back errors, e15 network shapes) (canvases and prior are built and cached first)
  python run.py summary --out results         rebuild summary.md from the CSVs
  python run.py figure --out results          canvas gallery PNG (results/canvases_<size>.png)
  python run.py demo [--family mesa --seed 3] one route, three checkpoint schemes, robot under noise -> demo/
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from trailphrase.experiments import Config, run_all       # noqa: E402
from trailphrase.summary import summarise                  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["pilot", "all", "e1", "e2", "e4", "e5", "lofo", "e6", "e7", "e8", "e9", "e11", "e12", "e13", "e14", "e15", "summary", "figure", "demo"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--sizes", default=None, help="comma list, e.g. 128,256")
    ap.add_argument("--per-family", type=int, default=None)
    ap.add_argument("--pairs", type=int, default=None)
    ap.add_argument("--rel-pairs", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--family", default="mesa")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--prior", default=None)
    ap.add_argument("--force", action="store_true", help="recompute experiments whose CSV already exists")
    ap.add_argument("--feats", default=None, choices=["local", "full"], help="ranker features (default local)")
    a = ap.parse_args()

    if a.cmd == "demo":
        from trailphrase.figures import demo_run
        size = int(a.sizes.split(",")[0]) if a.sizes else 128
        print(demo_run(a.out or "demo", a.family, a.seed, size, a.prior))
        return

    cfg = Config.pilot() if a.cmd == "pilot" else Config()
    if a.out:
        cfg.out = a.out
    if a.jobs:
        cfg.jobs = a.jobs
    if a.sizes:
        cfg.sizes = tuple(int(s) for s in a.sizes.split(","))
    cfg.force = a.force
    if a.feats:
        cfg.feats = a.feats
    for k in ("per_family", "pairs", "rel_pairs", "seeds"):
        v = getattr(a, k)
        if v is not None:
            setattr(cfg, k, v)

    saved = os.path.join(cfg.out, "config.json")
    if a.cmd in ("summary", "figure") and os.path.exists(saved):
        import json
        for k, v in json.load(open(saved)).items():
            if k in ("per_family", "families", "sizes") and getattr(a, k, None) is None:
                setattr(cfg, k, tuple(v) if isinstance(v, list) else v)
    if a.cmd == "summary":
        print(summarise(cfg.out))
        return
    if a.cmd == "figure":
        from trailphrase.figures import canvas_gallery
        for size in cfg.sizes:
            print(canvas_gallery(cfg, size))
        return
    which = (("e1", "e2", "e4", "e5", "e9", "e11", "e12", "lofo", "e6", "e7", "e8", "e13", "e14", "e15")
             if a.cmd in ("pilot", "all") else (a.cmd,))
    run_all(cfg, which)
    print(summarise(cfg.out))


if __name__ == "__main__":
    main()
