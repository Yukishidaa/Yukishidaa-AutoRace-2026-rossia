#!/usr/bin/env bash
# Start a fresh AutoRace simulation and controller; control the light separately.
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_dir"

if [[ ! -f /opt/ros/lyrical/setup.bash ]]; then
    echo 'ROS 2 Lyrical was not found at /opt/ros/lyrical.' >&2
    exit 1
fi

if [[ -f "$repo_dir/install/setup.bash" ]]; then
    workspace_setup="$repo_dir/install/setup.bash"
elif [[ -f "$repo_dir/../../install/setup.bash" ]]; then
    workspace_setup="$(cd -- "$repo_dir/../.." && pwd)/install/setup.bash"
else
    echo 'Built workspace not found. Build the workspace containing this repository first.' >&2
    exit 1
fi

source /opt/ros/lyrical/setup.bash
source "$workspace_setup"
set -u

sim_pid=''
controller_pid=''
cleanup() {
    trap - EXIT INT TERM
    if [[ -n "$controller_pid" ]]; then
        kill -TERM "$controller_pid" 2>/dev/null || true
        wait "$controller_pid" 2>/dev/null || true
    fi
    if [[ -n "$sim_pid" ]]; then
        kill -TERM "$sim_pid" 2>/dev/null || true
        wait "$sim_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

world_service='/world/autorace_2026/set_pose'
services="$(gz service -l 2>/dev/null || true)"
if [[ "$services" == *"$world_service"* ]]; then
    echo 'AutoRace Gazebo is already running. Stop it before starting a fresh run.' >&2
    exit 1
fi

echo 'Starting Gazebo and RViz...'
ros2 launch robot_bringup autorace_2026.launch.py &
sim_pid=$!

echo 'Waiting for the Gazebo world and camera...'
ready=false
for ((attempt = 0; attempt < 90; attempt++)); do
    if ! kill -0 "$sim_pid" 2>/dev/null; then
        echo 'Gazebo launch exited before the world was ready.' >&2
        exit 1
    fi
    services="$(gz service -l 2>/dev/null || true)"
    if [[ "$services" == *"$world_service"* ]] &&
       ros2 topic info /camera/image_raw 2>/dev/null | grep -Eq 'Publisher count: [1-9]'; then
        ready=true
        break
    fi
    sleep 1
done
if [[ "$ready" != true ]]; then
    echo 'Timed out waiting for the Gazebo world or camera.' >&2
    exit 1
fi

echo 'Starting the controller...'
ros2 launch robocar_controller robocar_lane.launch.py camera_timeout_s:=0.6 wait_for_green:=true &
controller_pid=$!

sleep 2
if ! kill -0 "$controller_pid" 2>/dev/null; then
    echo 'Controller exited during startup.' >&2
    exit 1
fi

echo 'Controller is running. Switch the traffic light manually in another terminal.'
echo 'Press Ctrl+C here to stop the run.'
wait "$controller_pid"
