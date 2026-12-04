#!/bin/sh
# Full study exactly as in the paper (both sizes, all experiments)
# Regenerates everything from fixed seeds; the result CSVs and tables should match data/results_v3. Resumable: rerun the launcher to continue after an interruption.
# Time: about 2 hours with 8 cores (longer on fewer).  Output: results_rerun/summary.md and results_rerun/tables/
. "$(dirname "$0")/_env.sh"
echo
echo "=== Full study exactly as in the paper (both sizes, all experiments) (about 2 hours with 8 cores (longer on fewer)) ==="
echo
if "$PY" run.py all --out results_rerun --jobs $JOBS && "$PY" diag_false_accept.py --out results_rerun --size 128 --jobs $JOBS && "$PY" make_tables.py results_rerun; then echo; echo "Finished. Output: results_rerun/summary.md and results_rerun/tables/"; else echo; echo "FAILED - see the messages above."; exit 1; fi
