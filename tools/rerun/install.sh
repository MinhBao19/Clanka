#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python_bin=${RERUN_PYTHON:-python3}
if ! "$python_bin" -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    echo 'The pinned Rerun environment requires Python 3.12+. Ubuntu 24.04 includes it.' >&2
    echo 'If installed separately, use RERUN_PYTHON=python3.12 ./tools/rerun/install.sh' >&2
    exit 1
fi
"$python_bin" -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r ../../motion/requirements.txt
echo 'Rerun bridge installed. Start RobotSim, then run ./tools/rerun/run.sh from the repository root.'
