#!/usr/bin/env bash
# Experimental U-Net lane following in Gazebo with a separate command watchdog.
set -eo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_dir"
source /opt/ros/lyrical/setup.bash
source "$repo_dir/install/setup.bash"
model="$repo_dir/recordings/road-unet-v2-yellow/road_unet.pt"
if [[ ! -f "$model" ]]; then
    model="$repo_dir/mvp/road_unet_v2.pt"
fi
python="$repo_dir/recordings/.unet-env/bin/python"
if [[ ! -x "$python" || ! -f "$model" ]]; then
    echo 'U-Net environment or checkpoint is missing (see mvp/FUTURE_WORK.md).' >&2
    exit 1
fi
sim=''; guard=''; drive=''
cleanup() {
    trap - EXIT INT TERM
    for pid in "$drive" "$guard" "$sim"; do
        if [[ -n "$pid" ]]; then kill -INT -- "-$pid" 2>/dev/null || true; fi
    done
    for pid in "$drive" "$guard" "$sim"; do
        if [[ -n "$pid" ]]; then wait "$pid" 2>/dev/null || true; fi
    done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if timeout 5s gz service -l 2>/dev/null | grep -Fxq '/world/autorace_2026/set_pose'; then
    echo 'AutoRace is already running. Stop it before launching another controller.' >&2
    exit 1
fi
setsid ros2 launch robot_bringup autorace_2026.launch.py & sim=$!
for ((i=0;i<90;i++)); do
    if ! kill -0 "$sim" 2>/dev/null; then echo 'Gazebo exited.' >&2; exit 1; fi
    if timeout 4s gz model --list 2>/dev/null | grep -Eq '^[[:space:]]*-[[:space:]]+robocar[[:space:]]*$'; then break; fi
    if (( i == 89 )); then echo 'Timed out waiting for robocar.' >&2; exit 1; fi
    sleep 1
done
setsid python3 robot_bringup/scripts/unet_guard.py --ros-args -p use_sim_time:=true & guard=$!
setsid "$python" robot_bringup/scripts/unet_drive.py --ros-args -p use_sim_time:=true -p wait_for_green:=true \
    -p camera_timeout_s:=0.6 -p model_path:="$model" -r /cmd_vel:=/unet/candidate_cmd_vel & drive=$!
echo 'U-Net is running. Use ./control_track.sh in another terminal to start the traffic light.'
wait "$drive"
