#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"

API_PORT="${ROBOTSIM_API_PORT:-8000}"
STUDIO_PORT="${ROBOTSIM_STUDIO_PORT:-8080}"

API_URL="http://localhost:${API_PORT}/api/v1/health"
STUDIO_URL="http://localhost:${STUDIO_PORT}"

echo "=========================================="
echo "          RobotSim Launcher"
echo "=========================================="

# Verify Docker availability.
if ! docker info >/dev/null 2>&1; then
    echo "ERROR: Docker is not running or is inaccessible."
    exit 1
fi

echo "[1/4] Starting RobotSim containers..."

docker compose up -d

wait_for_service() {
    local name="$1"
    local url="$2"
    local timeout="${3:-120}"

    echo "Waiting for ${name}..."

    for ((i=0; i<timeout; i++)); do
        if curl --fail --silent \
            --max-time 2 "$url" >/dev/null 2>&1; then

            echo "${name} is ready."
            return 0
        fi

        sleep 1
    done

    echo "ERROR: ${name} failed to start."

    docker compose ps
    docker compose logs --tail=50

    return 1
}

echo "[2/4] Checking simulation API..."

wait_for_service "Simulation API" "$API_URL"

echo "[3/4] Checking RobotSim Studio..."

wait_for_service "RobotSim Studio" "$STUDIO_URL"

echo "[4/4] Opening RobotSim Studio..."

if command -v xdg-open >/dev/null 2>&1 &&
   [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then

    nohup xdg-open "$STUDIO_URL" \
        >/dev/null 2>&1 &

else
    echo "Desktop browser unavailable."
    echo "Open ${STUDIO_URL} manually."
fi

echo
echo "=========================================="
echo " RobotSim is ready"
echo " Studio: ${STUDIO_URL}"
echo " API:    http://localhost:${API_PORT}"
echo "=========================================="
