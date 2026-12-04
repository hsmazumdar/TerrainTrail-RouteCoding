#!/bin/sh
# Full study exactly as in the paper (both sizes, all experiments)
# Regenerates everything from fixed seeds; the result CSVs and tables should match data/results_v4 (local-feature ranker, E1-E15). Resumable: rerun the launcher to continue after an interruption.
# Time: about 3 hours with 8 cores (longer on fewer).  Output: results_rerun/summary.md and results_rerun/tables/
. "$(dirname "$0")/_env.sh"
echo
echo "=== Full study exactly as in the paper (both sizes, all experiments) (about 3 hours with 8 cores (longer on fewer)) ==="
echo
if "$PY" run.py all --out results_rerun --feats local --jobs $JOBS && "$PY" diag_false_accept.py --out results_rerun --size 128 --jobs $JOBS && "$PY" make_tables.py results_rerun results_rerun; then echo; echo "Finished. Output: results_rerun/summary.md and results_rerun/tables/"; else echo; echo "FAILED - see the messages above."; exit 1; fi
