#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

usage() { echo 'Usage: ./run.sh {baxter|webcam} {camera|detect|calibrate [distance_m]|depth}'; }
mode=${1:-webcam}
task=${2:-detect}
[[ $mode != --help ]] || { usage; exit 0; }
case "$mode" in baxter|webcam) ;; *) usage >&2; exit 2 ;; esac
case "$task" in camera|detect|calibrate|depth) ;; *) usage >&2; exit 2 ;; esac
[[ -x .venv/bin/python ]] || { echo 'Run ./install.sh first' >&2; exit 1; }
shift "$(( $# < 2 ? $# : 2 ))"

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CLANKA_CONFIG="${CLANKA_CONFIG:-$PWD/profiles/$mode}"
case "$task" in
    camera) exec .venv/bin/python tools/camera_test.py "$@" ;;
    detect) exec .venv/bin/python tools/detector_test.py "$@" ;;
    calibrate) exec .venv/bin/python tools/calibrate_focal.py --distance "${1:-1.1}" --samples 20 ;;
    depth) exec .venv/bin/python tools/distance_test.py ;;
esac
