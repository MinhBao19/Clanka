#!/usr/bin/env bash

set -e


# =====================================================================
# Configuration
# =====================================================================

INTERFACE="enp56s0"

HOST_IP="192.168.0.100"
BAXTER_IP="192.168.0.10"

CONTAINER_NAME="baxter"
IMAGE="dabaspark/kinetic-baxter:nvidia"

PROJECT_DIR="$HOME/ros_stuff/Baxter-Reborn"
CONTAINER_PROJECT_DIR="/home/ros/Baxter-Reborn"


# =====================================================================
# Mode
# =====================================================================

MODE="${1:-}"

if [ "$MODE" != "sim" ] && [ "$MODE" != "real" ]; then
    echo "Usage:"
    echo "  $0 sim"
    echo "  $0 real"
    exit 1
fi

echo
echo "========================================"
echo " Baxter mode: $MODE"
echo "========================================"
echo


# =====================================================================
# Check project
# =====================================================================

if [ ! -d "$PROJECT_DIR" ]; then
    echo "ERROR: Project directory does not exist:"
    echo "  $PROJECT_DIR"
    exit 1
fi

if [ ! -d "$PROJECT_DIR/ros_ws/src" ]; then
    echo "ERROR: ROS workspace does not exist:"
    echo "  $PROJECT_DIR/ros_ws"
    exit 1
fi


# =====================================================================
# Physical Baxter network
# =====================================================================

if [ "$MODE" = "real" ]; then
    echo "Setting up Baxter Ethernet..."

    sudo ip addr flush dev "$INTERFACE"
    sudo ip addr add "$HOST_IP/24" dev "$INTERFACE"
    sudo ip link set "$INTERFACE" up

    echo
    echo "Testing Baxter connection..."

    if ping -c 1 -W 1 "$BAXTER_IP" >/dev/null 2>&1; then
        echo "Baxter reachable at $BAXTER_IP."
    else
        echo "WARNING: Baxter at $BAXTER_IP did not respond."
    fi
else
    echo "Simulation mode."
    echo "Skipping physical Baxter Ethernet setup."
fi


# =====================================================================
# X11
# =====================================================================

echo
echo "Allowing Docker X access..."

xhost +local:root >/dev/null 2>&1 || true
xhost +local:docker >/dev/null 2>&1 || true


# =====================================================================
# Start container
# =====================================================================

if docker ps -aq -f "name=^/${CONTAINER_NAME}$" | grep -q .; then
    echo
    echo "Starting existing container..."

    docker start "$CONTAINER_NAME" >/dev/null
else
    echo
    echo "Creating Baxter container..."

    docker run \
        -d \
        --name "$CONTAINER_NAME" \
        --network host \
        --gpus all \
        -e NVIDIA_VISIBLE_DEVICES=all \
        -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
        -e DISPLAY="$DISPLAY" \
        -e QT_X11_NO_MITSHM=1 \
        -e LIBGL_ALWAYS_INDIRECT=0 \
        -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
        -v "$PROJECT_DIR:$CONTAINER_PROJECT_DIR:rw" \
        "$IMAGE" \
        sleep infinity
fi


# =====================================================================
# Enter container
# =====================================================================

echo
echo "Entering container..."

docker exec \
    -it \
    --user ros \
    -e BAXTER_MODE="$MODE" \
    "$CONTAINER_NAME" \
    bash -c '

        set -e


        # -------------------------------------------------------------
        # Update repository
        # -------------------------------------------------------------

        cd /home/ros/Baxter-Reborn

        echo
        echo "========================================"
        echo " Updating Baxter-Reborn"
        echo "========================================"
        echo

        echo "Current branch:"
        git rev-parse --abbrev-ref HEAD

        echo
        echo "Pulling latest changes..."

        git pull


        # -------------------------------------------------------------
        # ROS Kinetic
        # -------------------------------------------------------------

        echo
        echo "========================================"
        echo " Setting up ROS Kinetic"
        echo "========================================"
        echo

        source /opt/ros/kinetic/setup.bash


        # -------------------------------------------------------------
        # Baxter SDK
        # -------------------------------------------------------------

        echo
        echo "========================================"
        echo " Setting up Baxter SDK"
        echo "========================================"
        echo

        # Baxter SDK
        cd /home/ros/Baxter-Reborn/ros_ws

        if [ "$BAXTER_MODE" = "sim" ]; then
            source ./baxter.sh sim
        else
            source ./baxter.sh 192.168.0.10
        fi


        # -------------------------------------------------------------
        # Build Baxter-Reborn workspace
        # -------------------------------------------------------------

        echo
        echo "========================================"
        echo " Building Baxter-Reborn"
        echo "========================================"
        echo

        cd /home/ros/Baxter-Reborn/ros_ws

        catkin_make


        # -------------------------------------------------------------
        # Source Baxter-Reborn workspace
        # -------------------------------------------------------------

        source devel/setup.bash


        # -------------------------------------------------------------
        # Ready
        # -------------------------------------------------------------

        echo
        echo "========================================"
        echo " Baxter-Reborn ready"
        echo "========================================"
        echo
        echo "Mode:           $BAXTER_MODE"
        echo "ROS_MASTER_URI: $ROS_MASTER_URI"
        echo "ROS_IP:         ${ROS_IP:-<unset>}"
        echo "ROS_HOSTNAME:   ${ROS_HOSTNAME:-<unset>}"
        echo

        cd /home/ros/Baxter-Reborn/ros_ws

        exec bash
    '