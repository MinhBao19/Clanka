#!/usr/bin/env bash
set -euo pipefail
project_dir=$(cd "$(dirname "$0")" && pwd)
export CLANKA_DIGITAL_TWIN=1
export CLANKA_API_URL=http://127.0.0.1:8002
python3 - "$project_dir" <<'PY'
import os, sys
sys.path.insert(0, os.path.join(sys.argv[1], 'tools', 'digital_twin'))
from http_util import call, token
state = call('http://127.0.0.1:8002', '/twin/status', token(), timeout=1)
if not state['fresh'] or state['error']:
    raise SystemExit('Twin gateway is not ready: ' + str(state['error']))
print('Starting native viewer through digital-twin gateway; mode=' + state['mode'])
PY
exec "$project_dir/start-native.sh" "$@"
