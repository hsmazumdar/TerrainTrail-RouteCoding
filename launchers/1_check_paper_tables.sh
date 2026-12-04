#!/bin/sh
# Rebuild the paper's tables from the published results
# Recomputes every table in the paper (medians, ratios, Wilcoxon tests) from the per-route CSVs in data/results_v3.
# Time: under 1 minute.  Output: data/results_v3/tables/Table*.csv
. "$(dirname "$0")/_env.sh"
echo
echo "=== Rebuild the paper's tables from the published results (under 1 minute) ==="
echo
if "$PY" make_tables.py data/results_v3 data/results_v4; then echo; echo "Finished. Output: data/results_v3/tables/ and data/results_v4/tables/"; else echo; echo "FAILED - see the messages above."; exit 1; fi
