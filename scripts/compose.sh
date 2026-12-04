#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v docker >/dev/null 2>&1; then
    echo 'Docker is required. See README.md for prerequisites.' >&2
    exit 1
fi
if [[ ! -f .env ]]; then cp .env.example .env; fi
if docker info >/dev/null 2>&1; then D=(docker); else D=(sudo docker); fi
args=(compose --project-name baxter-connect-v060 -f compose.yaml)
if [[ ${BAXTER_HOST_AGENT:-0} == 1 ]]; then args+=(-f compose.host.yaml); fi
if [[ ${BAXTER_EMULATOR:-0} == 1 ]]; then args+=(--profile emulator); fi
exec "${D[@]}" "${args[@]}" "$@"
