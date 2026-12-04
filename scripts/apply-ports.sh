#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
profile=${1:?Usage: ./scripts/apply-ports.sh /path/to/profile.json}
python3 - "$profile" <<'PY'
import sys,json
from pathlib import Path
sys.path.insert(0,'web')
from configuration import deployment_env
p=json.loads(Path(sys.argv[1]).read_text()); env=deployment_env(p['profile'])
old=Path('.env').read_text(); keys={'WEB_PORT','ROBOTSIM_API_PORT','ROBOTSIM_UDP_HOST_PORT'}
Path('.env.next').write_text('\n'.join(x for x in old.splitlines() if x.split('=',1)[0] not in keys)+'\n'+env)
PY
cp .env .env.previous
./scripts/compose.sh stop studio simulator
mv .env.next .env
if ! ./start.sh; then
 ./scripts/compose.sh stop studio simulator || true
 mv .env.previous .env
 ./start.sh || true
 echo 'Port change failed; previous configuration restored.' >&2; exit 1
fi
