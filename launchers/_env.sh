# Shared helper (sourced): go to the repository folder, find Python, make/use .venv, install requirements once.
cd "$(dirname "$0")/.." || exit 1
if [ ! -x .venv/bin/python ]; then
  SYSPY=$(command -v python3 || command -v python) || { echo "Python 3.10 or newer was not found; install it and run this launcher again."; exit 1; }
  echo "Creating a private Python environment in .venv (first run only) ..."
  "$SYSPY" -m venv .venv || { echo "Could not create .venv (on Debian/Ubuntu: sudo apt install python3-venv)"; exit 1; }
fi
PY="$PWD/.venv/bin/python"
if [ ! -f .venv/.installed ]; then
  echo "Installing numpy, scipy, matplotlib, pandas (first run only, needs internet) ..."
  "$PY" -m pip install --disable-pip-version-check -q -r requirements.txt || { echo "Package installation failed"; exit 1; }
  echo ok > .venv/.installed
fi
JOBS=$("$PY" -c "import os;print(max(1,min(8,(os.cpu_count() or 2)-1)))")
