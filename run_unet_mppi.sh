#!/usr/bin/env bash
# Start the perception and navigation nodes against an existing simulation.
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
source /opt/ros/lyrical/setup.bash
source install/local_setup.bash
mode=${1:-local_road}
default_profile=fast
if [[ "$mode" == unet ]]; then default_profile=baseline; fi
profile=${2:-$default_profile}
missions=false
if [[ "$profile" == fast || "$profile" == flow ]]; then missions=true; fi
if [[ "$mode" != unet && "$mode" != local_road ]]; then
    echo "Usage: $0 [unet|local_road] [baseline|cruise|smooth|steady|flow|fast] [auto_gate] [auto_finish]" >&2
    exit 2
fi
python=recordings/.unet-env/bin/python
model=mvp/road_unet_v2.pt
if [[ ! -x "$python" || ! -r "$model" ]]; then
    echo 'Missing CPU environment or U-Net v2 weights. See robocar_controller/README.md.' >&2
    exit 1
fi
masks=''
nav=''
cleanup() {
    trap - EXIT INT TERM
    for pid in "$nav" "$masks"; do
        if [[ -n "$pid" ]]; then kill -INT -- "-$pid" 2>/dev/null || true; fi
    done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
setsid "$python" robot_bringup/scripts/unet_masks.py "$model" --ros-args -p use_sim_time:=true -p reliable_images:="${RELIABLE_IMAGES:-true}" &
masks=$!
setsid ros2 launch robocar_controller robocar_navigation.launch.py \
    controller:=mppi reliable_images:="${RELIABLE_IMAGES:-true}" reference_mode:="$mode" camera_timeout_s:=0.6 motion_profile:="$profile" auto_gate:="${3:-$missions}" auto_finish:="${4:-$missions}" &
nav=$!
wait -n "$masks" "$nav"
