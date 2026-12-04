# TerrainTrail-RouteCoding

Code and data for the paper

> **Mapless Robotic Navigation as a Noisy Communication Channel: Compact Route Coding and Trace-Based Error Detection**
> Kanak Patel and Himanshu S. Mazumdar (corresponding author), R&D Centre, Dharmsinh Desai University, Nadiad, India.
> Manuscript submitted for publication (2026).

Repository: https://github.com/hsmazumdar/TerrainTrail-RouteCoding

A guide that knows the terrain describes a route to a mapless robot as a short message; the robot decodes it while
walking. Decisions at forks are arithmetic-coded against a branch ranker that both sides share; the route is cut into
segments closed by checkpoints; at each checkpoint the robot compares a k-bit checksum (low bits of CRC-32) of its own
record of the segment (turns taken, stretch lengths walked) with the one in the message, and walks back to retry on a
mismatch. Undetected errors follow P = q + (1 - q) 2^-k, where q is the share of errors that leave the record unchanged.
Terrain is procedural (five families: valley, ridges, mesa, hills, floodplain; 128 x 128 and 256 x 256 canvases),
with trails along drainage lines and ridge crests.

## Contents

| Path | What |
| --- | --- |
| `trailphrase/terrain.py` | Canvases: height field, effort, drainage/ridge trail network (optional loops), trail graph |
| `trailphrase/ranker.py` | Branch ranker (conditional logit; local or full features) |
| `trailphrase/nav.py` | Decision coding, trace record and checksum, segment-level code settings |
| `trailphrase/coder.py` | Real integer arithmetic coder (32-bit), one codeword per segment |
| `trailphrase/hierarchy.py` | Learned segment-length code and segment-pattern book (MDL) |
| `trailphrase/encoder.py` | Guide: route plan, checkpoint schemes, optimiser |
| `trailphrase/robot.py` | Noisy robot: slips, misses, bursts, drift, sensing noise; checkpoint check and walk-back |
| `trailphrase/experiments.py`, `summary.py`, `figures.py` | Experiments E1-E15, summary tables, figures |
| `run.py` | Command-line runner |
| `diag_false_accept.py` | False-accept diagnostic (undetected wrong arrivals) |
| `gui.py` | Interactive viewer (tkinter) |
| `make_tables.py` | Rebuilds the paper's tables from the result CSVs |
| `data/results_v3/` | Study with the full-feature ranker: E1-E9 (paper Tables 1-4, Figs 2-5) |
| `data/results_v4/` | Study with the local-feature ranker: E1-E15 incl. real coder bits, uniform vs learned, sensing noise, bursts, networks (paper Section 4.7, Table 5) |
| `data/results_v3/paper_assets/` | Paper figures (Fig1-Fig5) |

Paper tables and their sources: Table 1 (E1), Table 2 (E2/E3), Table 3 (E7) and Table 4 (E4) come from
`data/results_v3`; Table 5 (E13) and the numbers in Section 4.7 (E11, E12, E14, E15) from `data/results_v4`.

## For reviewers: one-click launchers

The `launchers/` folder holds ready-made scripts: double-click the `.bat` file on Windows, or run
`sh launchers/<name>.sh` on Linux and macOS. The first launcher you run creates a private Python environment in `.venv`
and installs the four packages (needs Python 3.10+ and internet, about a minute); nothing is installed system-wide.

| Launcher | What it does | Time | Output |
| --- | --- | --- | --- |
| `1_check_paper_tables` | Rebuilds every table in the paper from the published per-route results | < 1 min | `data/results_v3/tables/`, `data/results_v4/tables/` |
| `2_demo_one_route` | Plans and codes one route, then lets the noisy robot walk it under three checkpoint schemes | < 1 min | `demo/` (opens the picture) |
| `3_quick_rerun` | Small end-to-end rerun of the experiments (3 canvases per family, 128 x 128); close to, not identical with, the paper | a few minutes | `results_pilot/summary.md` |
| `4_viewer` | Interactive viewer: terrains, trail network, routes, checkpoints | interactive | window |
| `5_full_study` | The full v4 study from fixed seeds (local-feature ranker, E1-E15), both sizes, plus the diagnostic and the tables; resumable | about 3 h with 8 cores | `results_rerun/` (should match `data/results_v4`) |

Suggested order: 1 (checks that the paper's numbers follow from the data), 2 (shows the method on one route),
3 (shows the pipeline runs end to end), then 5 if you want a full independent reproduction.

## Requirements

Python 3.10+ with numpy, scipy, matplotlib and pandas (`pip install -r requirements.txt`); tkinter for the viewer.

## Reproduce

| What | Command |
| --- | --- |
| Quick end-to-end check | `python run.py pilot --out results_pilot` |
| Full v4 study (local-feature ranker), both sizes, resumable | `python run.py all --out results_v4 --feats local --jobs 8` |
| Full v3 study (full-feature ranker, E1-E9) | `python run.py all --out results_v3 --feats full --jobs 8` |
| One experiment | `python run.py e1` (or `e2`, `e4`, `e5`, `e6`, `e7`, `e8`, `e9`, `e11`, `e12`, `e13`, `e14`, `e15`, `lofo`) |
| False-accept diagnostic | `python diag_false_accept.py --out results_v4 --size 128 --jobs 8` |
| Paper tables from the published CSVs | `python make_tables.py data/results_v3 data/results_v4` |
| Viewer | `python gui.py --prior data/results_v4/prior_128.json` |

Canvases are regenerated from fixed seeds, so a rerun reproduces the published numbers.

Note: `data/results_v4/e12_uniform_vs_learned_*.csv` were recomputed on 4 Dec 2026 after a fix in `encoder.py`
(uniform segment bits under a missing ranker); the arrival numbers did not change.

## Licence

MIT (see `LICENSE`). Please cite the paper (see `CITATION.md`).
