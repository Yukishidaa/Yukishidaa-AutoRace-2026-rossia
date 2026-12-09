#!/usr/bin/env bash
# Interactive controls for the AutoRace 2026 Gazebo traffic light and gate.
set -eo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$repo_dir"

gate_open_seconds="${1:-15}"
if [[ ! "$gate_open_seconds" =~ ^[0-9]+$ ]]; then
    echo 'Usage: ./control_track.sh [gate-open-seconds (1-300)]' >&2
    exit 1
fi
gate_open_seconds=$((10#$gate_open_seconds))
if (( gate_open_seconds < 1 || gate_open_seconds > 300 )); then
    echo 'Usage: ./control_track.sh [gate-open-seconds (1-300)]' >&2
    exit 1
fi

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

world_service='/world/autorace_2026/set_pose'
services="$(gz service -l 2>/dev/null || true)"
if [[ "$services" != *"$world_service"* ]]; then
    echo 'AutoRace Gazebo is not running. Start ./run_autorace.sh first.' >&2
    exit 1
fi

confirm() {
    local answer
    while true; do
        if ! IFS= read -r -p "$1 [Y/n] " answer; then
            echo >&2
            return 1
        fi
        case "${answer,,}" in
            ''|y|yes|д|да) return 0 ;;
            n|no|н|нет) return 1 ;;
            *) echo 'Введите y или n (Enter = y).' ;;
        esac
    done
}

gate_open=false
close_gate() {
    if [[ "$gate_open" == true ]]; then
        echo 'Closing the barrier gate...'
        if ros2 run referee_console sim_track_control gate close; then
            gate_open=false
        else
            echo 'Could not close the gate automatically; check Gazebo.' >&2
        fi
    fi
}
trap close_gate EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if confirm 'Запустить цикл светофора (красный → жёлтый → зелёный)?'; then
    ros2 run referee_console sim_track_control light cycle
fi

echo 'Дождитесь, пока робот подъедет к шлагбауму.'
if confirm 'Открыть шлагбаум сейчас?'; then
    ros2 run referee_console sim_track_control gate open
    gate_open=true
    echo "Шлагбаум закроется автоматически через ${gate_open_seconds} с."
    sleep "$gate_open_seconds"
    close_gate
fi
