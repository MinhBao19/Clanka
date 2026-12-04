#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
./scripts/compose.sh up -d
port=$(./scripts/compose.sh config --format json | python3 -c 'import json,sys; print(json.load(sys.stdin)["services"]["studio"]["ports"][0]["published"])')
url="http://localhost:$port"
for i in $(seq 1 90); do
 if curl -fsS --max-time 2 "$url/api/v1/health" >/dev/null && curl -fsS --max-time 2 "$url/api/profiles" >/dev/null && curl -fsS --max-time 2 "$url/api/status" >/dev/null && curl -fsS --max-time 2 "$url/api/lab" >/dev/null; then
  echo "Baxter Connect: $url"; if command -v xdg-open >/dev/null; then xdg-open "$url" >/dev/null 2>&1 & fi; exit 0
 fi
 sleep 2
done
 echo 'Startup not ready; inspect ./scripts/compose.sh logs --tail=100' >&2; exit 1
