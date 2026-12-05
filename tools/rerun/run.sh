#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -x .venv/bin/python ]]; then
    echo 'Run ./tools/rerun/install.sh from the repository root first.' >&2
    exit 1
fi
export PATH="$PWD/.venv/bin:$PATH"
# This VM's GL driver can't render to R32Float, which crashes the viewer
# ("Adapter does not support drawing to texture format R32Float").
# Vulkan (llvmpipe) works.
export WGPU_BACKEND="${WGPU_BACKEND:-vulkan}"
exec .venv/bin/python bridge.py "$@"
