#!/bin/sh
# One route, three checkpoint schemes, robot under noise
# Plans one route on a mesa canvas, codes it, and lets the noisy robot walk it under three checkpoint schemes.
# Time: under 1 minute.  Output: demo/demo_mesa.png and demo/demo_mesa.txt
. "$(dirname "$0")/_env.sh"
echo
echo "=== One route, three checkpoint schemes, robot under noise (under 1 minute) ==="
echo
if "$PY" run.py demo --family mesa --seed 3 --out demo; then echo; echo "Finished. Output: demo/demo_mesa.png and demo/demo_mesa.txt"; else echo; echo "FAILED - see the messages above."; exit 1; fi
