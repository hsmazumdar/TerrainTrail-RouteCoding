# TerrainTrail-RouteCoding

Code and data for the paper

> **Learning Short, Unique, Hierarchical Route Descriptions for Mapless Robots on Natural Terrain**
> Kanak Patel and Himanshu S. Mazumdar (corresponding author), R&D Centre, Dharmsinh Desai University, Nadiad, India.
> Manuscript submitted for publication (2026).

Repository: https://github.com/hsmazumdar/TerrainTrail-RouteCoding

A guide that knows the terrain describes a route to a mapless robot as a short message; the robot decodes it while
walking. Decisions at forks are coded against a branch ranker that both sides share; the route is cut into segments
closed by checkpoints; at each checkpoint the robot compares a k-bit checksum (low bits of CRC-32) of its own record of
the segment (turns taken, stretches walked) with the one in the message, and walks back to retry on a mismatch.
Terrain is procedural (five families: valley, ridges, mesa, hills, floodplain; 128 x 128 and 256 x 256 canvases),
with trails along drainage lines and ridge crests.

## Contents

| Path | What |
| --- | --- |
| `trailphrase/terrain.py` | Canvases: height field, effort, drainage/ridge trail network, trail graph |
| `trailphrase/ranker.py` | Branch ranker (conditional logit) |
| `trailphrase/nav.py` | Decision coding, trace record and checksum, segment-level code settings |
| `trailphrase/hierarchy.py` | Learned segment-length code and segment-pattern book (MDL) |
| `trailphrase/encoder.py` | Guide: route plan, checkpoint schemes, optimiser |
| `trailphrase/robot.py` | Noisy robot: slips, misses, drift; checkpoint check and walk-back |
| `trailphrase/experiments.py`, `summary.py`, `figures.py` | Experiments E1-E9, summary tables, figures |
| `run.py` | Command-line runner |
| `diag_false_accept.py` | False-accept diagnostic (undetected wrong arrivals) |
| `gui.py` | Interactive viewer (tkinter) |
| `make_tables.py` | Rebuilds the paper's tables from the result CSVs |
| `data/results_v3/` | Full study results used in the paper: per-route CSVs, trained priors, summary, figures |
| `data/results_v3/paper_assets/` | Paper figures (Fig1-Fig5) and tables (Table1-Table6) |

## For reviewers: one-click launchers

The `launchers/` folder holds ready-made scripts: double-click the `.bat` file on Windows, or run
`sh launchers/<name>.sh` on Linux and macOS. The first launcher you run creates a private Python environment in `.venv`
and installs the four packages (needs Python 3.10+ and internet, about a minute); nothing is installed system-wide.

| Launcher | What it does | Time | Output |
| --- | --- | --- | --- |
| `1_check_paper_tables` | Rebuilds every table in the paper from the published per-route results in `data/results_v3` | < 1 min | `data/results_v3/tables/` |
| `2_demo_one_route` | Plans and codes one route, then lets the noisy robot walk it under three checkpoint schemes | < 1 min | `demo/` (opens the picture) |
| `3_quick_rerun` | Small end-to-end rerun of experiments E1-E9 (3 canvases per family, 128 x 128); close to, not identical with, the paper | 1-3 min | `results_pilot/summary.md` |
| `4_viewer` | Interactive viewer: terrains, trail network, routes, checkpoints | interactive | window |
| `5_full_study` | The full study from fixed seeds, both sizes, plus the false-accept diagnostic and the tables; resumable | about 2 h with 8 cores | `results_rerun/` (should match `data/results_v3`) |

Suggested order: 1 (checks that the paper's numbers follow from the data), 2 (shows the method on one route),
3 (shows the pipeline runs end to end), then 5 if you want a full independent reproduction.

## Requirements

Python 3.10+ with numpy, scipy, matplotlib and pandas (`pip install -r requirements.txt`); tkinter for the viewer.

## Reproduce

| What | Command |
| --- | --- |
| Quick end-to-end check (about 1-2 minutes) | `python run.py pilot --out results_pilot` |
| Full study, both sizes (resumable; about 1.5-2 h with 8 jobs) | `python run.py all --out results_v3 --jobs 8` |
| One experiment | `python run.py e1` (or `e2`, `e4`, `e5`, `e6`, `e7`, `e8`, `e9`, `lofo`) |
| False-accept diagnostic | `python diag_false_accept.py --out results_v3 --size 128 --jobs 8` |
| Paper tables from the published CSVs | `python make_tables.py data/results_v3` |
| Viewer | `python gui.py --prior data/results_v3/prior_128.json` |

On Windows, `run_v3_study.bat` runs the full study and the diagnostic from the internal disk. Canvases are
regenerated from fixed seeds, so a rerun reproduces the published numbers.

## Licence

MIT (see `LICENSE`). Please cite the paper (see `CITATION.md`).
