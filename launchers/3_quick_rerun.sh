#!/bin/sh
# Small end-to-end rerun of all experiments (pilot)
# Regenerates canvases, trains the ranker, and runs experiments E1-E9 on a reduced set (3 canvases per family, 128 x 128 only). Numbers are close to, not identical with, the paper.
# Time: about 1-3 minutes.  Output: results_pilot/summary.md
. "$(dirname "$0")/_env.sh"
echo
echo "=== Small end-to-end rerun of all experiments (pilot) (about 1-3 minutes) ==="
echo
if "$PY" run.py pilot --out results_pilot --jobs $JOBS; then echo; echo "Finished. Output: results_pilot/summary.md"; else echo; echo "FAILED - see the messages above."; exit 1; fi
