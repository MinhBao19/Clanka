#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-python3.12}
case "${1:-}" in
    '') target='.[detection]' ;;
    --preview-only) target='.' ;;
    *) echo 'Usage: ./install.sh [--preview-only]' >&2; exit 2 ;;
esac
command -v "$PYTHON" >/dev/null || { echo 'Install Python 3.12 with venv support, or set PYTHON=python3.13' >&2; exit 1; }
"$PYTHON" -m venv .venv
.venv/bin/python -m pip install "$target"
.venv/bin/python -m pip check
echo 'Setup complete. Run ./run.sh webcam camera or ./run.sh baxter camera'
