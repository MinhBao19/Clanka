#!/usr/bin/env bash
set -euo pipefail
viewer_dir=$(cd "$(dirname "$0")" && pwd)
source "$viewer_dir/graphics.sh"
if [[ -x "$viewer_dir/.venv/bin/rerun" ]]; then
    exec "$viewer_dir/.venv/bin/rerun" "$@"
elif [[ -x "$viewer_dir/../../.venv/bin/rerun" ]]; then
    exec "$viewer_dir/../../.venv/bin/rerun" "$@"
fi
exec rerun "$@"
