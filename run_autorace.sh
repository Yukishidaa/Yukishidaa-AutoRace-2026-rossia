#!/usr/bin/env bash
# Start a fresh AutoRace simulation and controller; control the light separately.
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_dir"

record_run=false
for argument in "$@"; do
    case "$argument" in
        --record) record_run=true ;;
        *)
            echo 'Usage: ./run_autorace.sh [--record]' >&2
            exit 2
            ;;
    esac
done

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
bag_pid=''
bag_dir=''
cleanup() {
    trap - EXIT INT TERM
    if [[ -n "$bag_pid" ]]; then
        kill -TERM -- "-$bag_pid" 2>/dev/null || true
        wait "$bag_pid" 2>/dev/null || true
        if [[ ! -f "$bag_dir/metadata.yaml" ]] && compgen -G "$bag_dir/*.mcap" > /dev/null; then
            echo 'Recovering rosbag metadata...'
            ros2 bag reindex -s mcap "$bag_dir" || true
        fi
        if [[ -f "$bag_dir/metadata.yaml" ]]; then
            echo "Saved recording: $bag_dir"
        else
            echo "Recording has no metadata file: $bag_dir" >&2
        fi
    fi
    if [[ -n "$controller_pid" ]]; then
        kill -TERM -- "-$controller_pid" 2>/dev/null || true
        wait "$controller_pid" 2>/dev/null || true
    fi
    if [[ -n "$sim_pid" ]]; then
        kill -TERM -- "-$sim_pid" 2>/dev/null || true
        wait "$sim_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

world_service='/world/autorace_2026/set_pose'
services="$(timeout 5s gz service -l 2>/dev/null || true)"
if [[ "$services" == *"$world_service"* ]]; then
    echo 'AutoRace Gazebo is already running. Stop it before starting a fresh run.' >&2
    exit 1
fi

echo 'Starting Gazebo and RViz...'
setsid ros2 launch robot_bringup autorace_2026.launch.py &
sim_pid=$!

echo 'Waiting for robocar to appear in Gazebo...'
ready=false
for ((attempt = 0; attempt < 90; attempt++)); do
    if ! kill -0 "$sim_pid" 2>/dev/null; then
        echo 'Gazebo launch exited before the world was ready.' >&2
        exit 1
    fi
    models="$(timeout 5s gz model --list 2>/dev/null || true)"
    if [[ "$models" =~ (^|[[:space:]])-[[:blank:]]+robocar($|[[:space:]]) ]]; then
        ready=true
        break
    fi
    sleep 1
done
if [[ "$ready" != true ]]; then
    echo 'Timed out waiting for robocar in Gazebo.' >&2
    exit 1
fi

echo 'Starting the controller...'
# The Gazebo track shoulder enters the white mask at the generic threshold of 170.
setsid ros2 launch robocar_controller robocar_lane.launch.py camera_timeout_s:=0.6 wait_for_green:=true white_value_min:=200 &
controller_pid=$!

sleep 2
if ! kill -0 "$controller_pid" 2>/dev/null; then
    echo 'Controller exited during startup.' >&2
    exit 1
fi

if [[ "$record_run" == true ]]; then
    mkdir -p "$repo_dir/recordings"
    bag_dir="$repo_dir/recordings/autorace_$(date +%Y%m%d_%H%M%S)"
    echo "Recording camera, lidar, odometry and commands to: $bag_dir"
    setsid ros2 bag record \
        --use-sim-time \
        --storage mcap \
        --storage-preset-profile zstd_fast \
        --output "$bag_dir" \
        --topics \
        /camera/image_raw /camera/camera_info /scan /imu /odom \
        /cmd_vel /lane/debug_image /tf /tf_static /clock &
    bag_pid=$!
    sleep 2
    if ! kill -0 "$bag_pid" 2>/dev/null; then
        echo 'Rosbag recorder exited during startup.' >&2
        exit 1
    fi
fi

echo 'Controller is running. Switch the traffic light manually in another terminal.'
echo 'Press Ctrl+C here to stop the run.'
wait "$controller_pid"
