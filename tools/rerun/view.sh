#!/usr/bin/env bash
set -euo pipefail
viewer_dir=$(cd "$(dirname "$0")" && pwd)
source "$viewer_dir/graphics.sh"
if [[ -n ${RERUN_CLI:-} ]]; then
    cli=$RERUN_CLI
elif [[ -x "$viewer_dir/.venv/bin/rerun" ]]; then
    cli="$viewer_dir/.venv/bin/rerun"
elif [[ -x "$viewer_dir/../../.venv/bin/rerun" ]]; then
    cli="$viewer_dir/../../.venv/bin/rerun"
else
    echo 'Run ./tools/rerun/install.sh from the repository root, or set RERUN_CLI to a Rerun executable.' >&2
    exit 1
fi
exec python3 "$viewer_dir/viewer.py" "$cli" "$@"
