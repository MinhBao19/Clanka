#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
BAXTER_EMULATOR=1 ./scripts/compose.sh stop
