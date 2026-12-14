#!/usr/bin/env bash
# Isolated Gazebo only: one controller and one guard, linked through a fault-injection relay.
set -eo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$repo"
mode="${1:?Usage: run_fault_trial.sh MODE OUTPUT_DIR}"
output="${2:?Usage: run_fault_trial.sh MODE OUTPUT_DIR}"
[[ "$mode" == covered_image || "$mode" == covered_roi || "$mode" == camera_loss || "$mode" == lidar_loss ]] || exit 2
[[ ! -e "$output" ]] || { echo 'Output already exists' >&2; exit 1; }
mkdir -p "$output"; output="$(cd "$output" && pwd)"
source /opt/ros/lyrical/setup.bash; source "$repo/install/setup.bash"
if timeout 4 gz service -l 2>/dev/null | grep -Fxq '/world/autorace_2026/set_pose'; then
    echo 'Existing simulation detected; stop it first.' >&2; exit 1
fi
sim=''; proxy=''; guard=''; drive=''
cleanup() {
    trap - EXIT INT TERM
    for p in "$drive" "$guard" "$proxy" "$sim"; do [[ -z "$p" ]] || kill -INT -- "-$p" 2>/dev/null || true; done
    for ((i=0;i<60;i++)); do
        alive=false
        for p in "$drive" "$guard" "$proxy" "$sim"; do
            if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; then alive=true; fi
        done
        [[ "$alive" == false ]] && break
        sleep .1
    done
    for p in "$drive" "$guard" "$proxy" "$sim"; do
        if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; then kill -KILL -- "-$p" 2>/dev/null || true; fi
    done
    for p in "$drive" "$guard" "$proxy" "$sim"; do [[ -z "$p" ]] || wait "$p" 2>/dev/null || true; done
}
trap cleanup EXIT; trap 'exit 130' INT; trap 'exit 143' TERM
setsid ros2 launch robot_bringup autorace_2026.launch.py rviz:=false \
    gz_args:='-r -s --headless-rendering autorace_2026.sdf' >"$output/sim.log" 2>&1 & sim=$!
for ((i=0;i<90;i++)); do
    kill -0 "$sim" 2>/dev/null || { echo 'Gazebo exited' >&2; exit 1; }
    if timeout 4 gz model --list 2>/dev/null | grep -Eq '^[[:space:]]*-[[:space:]]+robocar[[:space:]]*$'; then break; fi
    (( i < 89 )) || { echo 'Robot did not appear' >&2; exit 1; }
    sleep 1
done
setsid python3 robot_bringup/planner_pilot/fault_probe.py "$mode" "$output/result.json" >"$output/probe.log" 2>&1 & proxy=$!
setsid python3 robot_bringup/scripts/unet_guard.py --ros-args -p use_sim_time:=true -r /scan:=/probe/scan >"$output/guard.log" 2>&1 & guard=$!
setsid recordings/.unet-env/bin/python robot_bringup/scripts/unet_drive.py --ros-args -p use_sim_time:=true \
    -p wait_for_green:=false -p camera_timeout_s:=0.6 -p model_path:="$repo/mvp/road_unet_v2.pt" \
    -r /camera/image_raw:=/probe/camera -r /scan:=/probe/scan -r /cmd_vel:=/unet/candidate_cmd_vel >"$output/drive.log" 2>&1 & drive=$!
wait "$proxy"; proxy=''
test -f "$output/result.json" || { echo 'No result; see probe.log' >&2; exit 1; }
cat "$output/result.json"
