#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    echo 'Run ./tools/rerun/install.sh from the repository root first.' >&2
    exit 1
fi
export PATH="$PWD/.venv/bin:$PATH"
export PYTHONPATH="$PWD/../..${PYTHONPATH:+:$PYTHONPATH}"
source ./graphics.sh
exec .venv/bin/python bridge.py "$@"
