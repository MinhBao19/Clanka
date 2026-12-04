#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

echo "Stopping RobotSim..."

docker compose stop

echo "RobotSim stopped."
