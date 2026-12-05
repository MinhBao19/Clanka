#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: tools/digital_twin/start-kinetic.sh [options]

Run the local Clanka Baxter agent in the headless ROS Kinetic SDK container.
The agent listens on 127.0.0.1:8766 and follows physical joint feedback by default.

  --robot-ip IP           Robot IPv4 address (default 192.168.0.10)
  --local-ip IP           VM IPv4 address reachable by Baxter (default 192.168.0.20)
  --robot-hostname NAME   Map a hostname advertised by Baxter to its IPv4 address
  --motion                Accept physical motion commands
  --electric-gripper ARM  Expose a calibrated left or right electric gripper
                          in motion mode. Repeat for both arms.
  --command-port PORT     Listen for joint commands over UDP
  --command-bind IP       Bind the UDP listener to this IPv4 address (default 127.0.0.1)
  -h, --help              Show this help

Environment defaults: BAXTER_ROBOT_IP, BAXTER_LOCAL_IP, BAXTER_ROBOT_HOSTNAME.
Set BAXTER_TWIN_TOKEN or use the existing repository .env.twin.
EOF
}

fail() {
    printf 'start-kinetic: %s\n' "$*" >&2
    exit 1
}

robot_ip=${BAXTER_ROBOT_IP:-192.168.0.10}
local_ip=${BAXTER_LOCAL_IP:-192.168.0.20}
robot_hostname=${BAXTER_ROBOT_HOSTNAME:-}
motion=0
electric_gripper=0
agent_args=()

while (( $# )); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --motion) motion=1; shift ;;
        --robot-ip|--local-ip|--robot-hostname|--electric-gripper|--command-port|--command-bind)
            [[ -n ${2:-} && $2 != -* ]] || fail "$1 requires a value"
            case "$1" in
                --robot-ip) robot_ip=$2 ;;
                --local-ip) local_ip=$2 ;;
                --robot-hostname) robot_hostname=$2 ;;
                --electric-gripper)
                    [[ $2 == left || $2 == right ]] || fail 'choose the left or right gripper'
                    electric_gripper=1
                    agent_args+=("$1" "$2")
                    ;;
                --command-port|--command-bind) agent_args+=("$1" "$2") ;;
            esac
            shift 2
            ;;
        *) fail "unknown option: $1" ;;
    esac
done

if (( !motion )); then
    (( !electric_gripper )) || fail '--electric-gripper requires --motion'
    agent_args+=(--follow-only)
fi

agent_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$agent_dir/../.." && pwd)
if [[ -z ${BAXTER_TWIN_TOKEN:-} && -f $repo_dir/.env.twin ]]; then
    source "$repo_dir/.env.twin"
fi
[[ ${BAXTER_TWIN_TOKEN:-} =~ ^.{32,}$ ]] || fail 'set BAXTER_TWIN_TOKEN to a random secret of at least 32 characters'
export BAXTER_TWIN_TOKEN

if ( : >/dev/tcp/127.0.0.1/8766 ) 2>/dev/null; then
    fail 'port 8766 is in use. Stop the existing agent or SSH tunnel before switching.'
fi

host_mapping=()
if [[ -n $robot_hostname ]]; then
    host_mapping+=(--add-host "$robot_hostname:$robot_ip")
fi

export ROS_MASTER_URI="http://$robot_ip:11311"
export ROS_IP="$local_ip"

image=dabaspark/kinetic-baxter@sha256:f22aaa2ee96bf30a14899df1c448cebab94767db165eb94b2a71aa016d4f02d7
exec docker run --rm --init --network host --name clanka-baxter-kinetic \
    --env ROS_MASTER_URI --env ROS_IP --env BAXTER_TWIN_TOKEN \
    "${host_mapping[@]}" \
    --mount "type=bind,source=$agent_dir,target=/clanka,readonly" \
    --entrypoint /bin/bash "$image" -c '
        source /opt/ros/kinetic/setup.bash &&
        source /home/ros/ros_ws/devel/setup.bash &&
        exec python /clanka/ros_agent.py "$@"
    ' bash "${agent_args[@]}"
