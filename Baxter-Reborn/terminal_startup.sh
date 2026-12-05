#!/usr/bin/env bash

BASE_DIR="$HOME/ros_stuff/Baxter-Reborn"
HOST_CORE="$BASE_DIR/host_core"
CONTAINER_NAME="baxter"

MODE="${1:-}"


# ------------------------------------------------------------
# Mode selection
# ------------------------------------------------------------

if [ "$MODE" != "sim" ] && [ "$MODE" != "real" ]; then
    echo "Usage:"
    echo "  $0 sim"
    echo "  $0 real"
    exit 1
fi


echo "Starting Baxter workspace in '$MODE' mode..."


# ------------------------------------------------------------
# Baxter command
# ------------------------------------------------------------

if [ "$MODE" = "sim" ]; then
    BAXTER_COMMAND="./baxter.sh sim"
else
    BAXTER_COMMAND="./baxter.sh"
fi


# ------------------------------------------------------------
# Temporary bootstrap
# ------------------------------------------------------------

BOOTSTRAP="/tmp/baxter_tabs_$$.sh"


cat > "$BOOTSTRAP" <<EOF
#!/usr/bin/env bash

BASE_DIR="$BASE_DIR"
HOST_CORE="$HOST_CORE"
CONTAINER_NAME="$CONTAINER_NAME"
MODE="$MODE"
BAXTER_COMMAND="$BAXTER_COMMAND"


# ------------------------------------------------------------
# ROS 1 - Startup
# ------------------------------------------------------------

gnome-terminal \
    --tab \
    --title="ROS 1 - Startup [\$MODE]" \
    --working-directory="\$BASE_DIR" \
    -- bash -ic "
        cd '\$BASE_DIR'

        echo
        echo '========================================'
        echo ' Baxter mode: \$MODE'
        echo '========================================'
        echo

        ./startup_baxter.sh '\$MODE'

        exec bash
    "


# ------------------------------------------------------------
# ROS 2-4
# ------------------------------------------------------------

for i in 2 3 4; do

    gnome-terminal \
        --tab \
        --title="ROS \$i [\$MODE]" \
        --working-directory="\$BASE_DIR" \
        -- bash -c "

            echo 'Waiting for Baxter container...'

            until docker inspect \
                --format='{{.State.Running}}' \
                '\$CONTAINER_NAME' \
                2>/dev/null | grep -q '^true\$'; do

                sleep 1

            done

            echo
            echo 'Baxter container is running.'
            echo

            docker exec \
                -it \
                '\$CONTAINER_NAME' \
                bash -c '

                    # ROS Kinetic
                    source /opt/ros/kinetic/setup.bash

                    # Baxter-Reborn workspace
                    cd ~/Baxter-Reborn/ros_ws
                    source devel/setup.bash

                    # Baxter environment
                    $BAXTER_COMMAND

                    # Stay inside the container
                    exec bash
                '

            echo
            echo 'Docker shell exited.'
            echo

            exec bash
        "

done


# ------------------------------------------------------------
# Host 1-4
# ------------------------------------------------------------

for i in 1 2 3 4; do

    gnome-terminal \
        --tab \
        --title="Host \$i" \
        --working-directory="\$HOST_CORE" \
        -- bash -ic "

            cd '\$BASE_DIR'

            source .venv/bin/activate

            cd host_core

            exec bash
        "

done


# ------------------------------------------------------------
# Cleanup
# ------------------------------------------------------------

rm -f "$BOOTSTRAP"

EOF


chmod +x "$BOOTSTRAP"


# ------------------------------------------------------------
# Open ONE window
# ------------------------------------------------------------

gnome-terminal \
    --window \
    --title="Baxter Workspace [$MODE]" \
    -- bash "$BOOTSTRAP"