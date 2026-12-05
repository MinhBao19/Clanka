#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x tools/rerun/.venv/bin/python ]]; then
  echo 'Run ./tools/rerun/install.sh first.' >&2
  exit 1
fi
export PATH="$PWD/tools/rerun/.venv/bin:$PATH"
exec tools/rerun/.venv/bin/python -m simulator "$@"
