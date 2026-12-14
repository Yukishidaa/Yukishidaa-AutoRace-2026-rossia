#!/usr/bin/env bash
# A bounded headless sensor-recording trial. Run in an isolated ROS/Gazebo environment.
set -eo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo"
output="${1:?Usage: record_unet_trial.sh OUTPUT_DIRECTORY [WALL_SECONDS]}"
duration="${2:-45}"
if [[ -e "$output" ]]; then echo "Output already exists: $output" >&2; exit 1; fi
mkdir -p "$output"
output="$(cd "$output" && pwd)"
source /opt/ros/lyrical/setup.bash
source "$repo/install/setup.bash"
model="$repo/mvp/road_unet_v2.pt"
py="$repo/recordings/.unet-env/bin/python"
[[ -x "$py" && -f "$model" ]] || { echo 'Missing U-Net environment or checkpoint' >&2; exit 1; }
if timeout 4 gz service -l 2>/dev/null | grep -Fxq '/world/autorace_2026/set_pose'; then
    echo 'Existing simulation detected; stop it first.' >&2; exit 1
fi
sim=''; recorder=''; guard=''; drive=''
cleanup() {
    trap - EXIT INT TERM
    for p in "$drive" "$guard" "$recorder" "$sim"; do
        if [[ -n "$p" ]]; then kill -INT -- "-$p" 2>/dev/null || true; fi
    done
    # Gazebo / rosbag shutdown can hang; give processes time to flush first.
    for ((attempt=0;attempt<100;attempt++)); do
        alive=false
        for p in "$drive" "$guard" "$recorder" "$sim"; do
            if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; then alive=true; fi
        done
        [[ "$alive" == false ]] && break
        sleep .1
    done
    for p in "$drive" "$guard" "$recorder" "$sim"; do
        if [[ -n "$p" ]] && kill -0 "$p" 2>/dev/null; then
            echo "Forcing termination of process group $p; the bag may require reindexing." >&2
            kill -KILL -- "-$p" 2>/dev/null || true
        fi
    done
    for p in "$drive" "$guard" "$recorder" "$sim"; do
        if [[ -n "$p" ]]; then wait "$p" 2>/dev/null || true; fi
    done
    if [[ -d "$output/bag" && ! -f "$output/bag/metadata.yaml" ]]; then
        echo 'Bag metadata missing; attempting reindex.' >&2
        ros2 bag reindex "$output/bag" >>"$output/bag.log" 2>&1 || echo 'Reindex failed; see bag.log.' >&2
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'model=mvp/road_unet_v2.pt\nwall_duration_s=%s\n' "$duration" > "$output/config.txt"
git rev-parse HEAD >> "$output/config.txt"
setsid ros2 launch robot_bringup autorace_2026.launch.py rviz:=false \
    gz_args:='-r -s --headless-rendering autorace_2026.sdf' >"$output/sim.log" 2>&1 & sim=$!
for ((i=0;i<90;i++)); do
    kill -0 "$sim" 2>/dev/null || { echo 'Simulation exited; see sim.log' >&2; exit 1; }
    if timeout 4 gz model --list 2>/dev/null | grep -Eq '^[[:space:]]*-[[:space:]]+robocar[[:space:]]*$'; then break; fi
    if ((i==89)); then echo 'Robot did not appear; see sim.log' >&2; exit 1; fi
    sleep 1
done
setsid ros2 bag record -s mcap -o "$output/bag" --topics /camera/image_raw /camera/camera_info /scan /odom /tf /tf_static /clock /cmd_vel /unet/candidate_cmd_vel /unet/guard_status /lane/debug_image /unet/segmentation_debug >"$output/bag.log" 2>&1 & recorder=$!
sleep 4
kill -0 "$recorder" 2>/dev/null || { echo 'Recorder exited; see bag.log' >&2; exit 1; }
setsid python3 robot_bringup/scripts/unet_guard.py --ros-args -p use_sim_time:=true >"$output/guard.log" 2>&1 & guard=$!
setsid "$py" robot_bringup/scripts/unet_drive.py --ros-args -p use_sim_time:=true -p wait_for_green:=true \
    -p camera_timeout_s:=0.6 -p model_path:="$model" -r /cmd_vel:=/unet/candidate_cmd_vel >"$output/drive.log" 2>&1 & drive=$!
sleep 5
timeout 15 ros2 run referee_console sim_track_control light green >"$output/light.log" 2>&1 || { echo 'Could not set green; see light.log' >&2; exit 1; }
sleep "$duration"
kill -0 "$drive" 2>/dev/null || { echo 'Controller exited; see drive.log' >&2; exit 1; }
kill -0 "$recorder" 2>/dev/null || { echo 'Recorder exited; see bag.log' >&2; exit 1; }
echo "Recording interval complete: $output"
