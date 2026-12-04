#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
./scripts/compose.sh logs -f --tail=100 "$@"
