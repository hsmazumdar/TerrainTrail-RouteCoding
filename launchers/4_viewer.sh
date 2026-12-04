#!/bin/sh
# Interactive viewer (canvases, trails, routes, checkpoints)
# Opens a window to browse terrains, plan routes and watch the robot decode them. Needs tkinter (bundled with python.org installers).
# Time: interactive.  Output: a window
. "$(dirname "$0")/_env.sh"
echo
echo "=== Interactive viewer (canvases, trails, routes, checkpoints) (interactive) ==="
echo
if "$PY" gui.py --prior data/results_v4/prior_128.json; then echo; echo "Finished. Output: a window"; else echo; echo "FAILED - see the messages above."; exit 1; fi
