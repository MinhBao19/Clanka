#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd "$(dirname "$0")" && pwd)
backend_dir=${BAXTER_PROJECT_DIR:-$project_dir}
source_dir=${RERUN_SOURCE_DIR:-$project_dir/rerun}
api_url=${CLANKA_API_URL:-http://127.0.0.1:8001}
export CLANKA_API_URL="$api_url"

if [[ -f "$backend_dir/scripts/compose.sh" ]]; then
    (cd "$backend_dir" && ./scripts/compose.sh stop studio)
    (cd "$backend_dir" && ./scripts/compose.sh up -d simulator web)
fi
if ! curl -fsS --max-time 3 "$api_url/api/v1/health" >/dev/null; then
    echo 'Start RobotSim on port 8001 first, or set BAXTER_PROJECT_DIR to its checkout.' >&2
    exit 1
fi
if [[ ! -x "$project_dir/tools/rerun/.venv/bin/python" ]]; then
    echo 'Run ./tools/rerun/install.sh first.' >&2
    exit 1
fi

if [[ -n ${RERUN_NATIVE_BIN:-} ]]; then
    native_bin=$RERUN_NATIVE_BIN
else
    if ! command -v cargo >/dev/null 2>&1; then
        echo 'Install Rust with rustup, or set RERUN_NATIVE_BIN to the patched release executable.' >&2
        exit 1
    fi
    (cd "$source_dir" && cargo build --release -p extend_viewer_ui)
    native_bin="$source_dir/target/release/extend_viewer_ui"
fi
if [[ ! -x "$native_bin" ]]; then
    echo "Native viewer executable is missing: $native_bin" >&2
    exit 1
fi

export PATH="$project_dir/tools/rerun/.venv/bin:$PATH"
source "$project_dir/tools/rerun/graphics.sh"
python - <<'PY'
import socket
with socket.socket() as sock:
    if sock.connect_ex(('127.0.0.1', 9877)) == 0:
        raise SystemExit('Port 9877 is already in use. Close the old native viewer first.')
PY
viewer_pid=
bridge_pid=
cleanup() {
    trap - EXIT INT TERM
    for pid in "$bridge_pid" "$viewer_pid"; do
        if [[ -n "$pid" ]]; then kill "$pid" 2>/dev/null || true; fi
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM
"$native_bin" &
viewer_pid=$!
python - "$viewer_pid" <<'PY'
import os, socket, sys, time
deadline = time.monotonic() + 30
while time.monotonic() < deadline:
    try:
        os.kill(int(sys.argv[1]), 0)
        with socket.create_connection(('127.0.0.1', 9877), timeout=0.2):
            break
    except ProcessLookupError:
        raise SystemExit('Native viewer exited before its gRPC server was ready.')
    except OSError:
        time.sleep(0.1)
else:
    raise SystemExit('Native viewer did not open port 9877 within 30 seconds.')
PY
"$project_dir/tools/rerun/run.sh" --url "$api_url" \
    --connect rerun+http://127.0.0.1:9877/proxy "$@" &
bridge_pid=$!
wait -n "$viewer_pid" "$bridge_pid"
