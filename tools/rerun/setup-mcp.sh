#!/usr/bin/env bash
set -euo pipefail

viewer_dir=$(cd "$(dirname "$0")" && pwd)
exec codex mcp add rerun -- "$viewer_dir/view.sh" mcp --endpoint http://127.0.0.1:9877
