#!/usr/bin/env python3
"""Switch Gazebo's GUI camera to a chase view after robocar is spawned."""

import subprocess
import time


REQUEST = (
    'track_mode: FOLLOW_LOOK_AT '
    'follow_target: {name: "robocar" type: MODEL} '
    'track_target: {name: "robocar" type: MODEL} '
    'follow_offset: {x: -1.0 y: 0.0 z: 0.7} '
    'track_offset: {x: 0.0 y: 0.0 z: 0.05} '
    'follow_pgain: 0.8 track_pgain: 0.8'
)


def main() -> None:
    command = ['gz', 'topic', '-t', '/gui/track', '-m', 'gz.msgs.CameraTrack', '-p', REQUEST]
    for _ in range(40):
        try:
            topics = subprocess.run(
                ['gz', 'topic', '-l'], capture_output=True, text=True, timeout=3,
            )
            models = subprocess.run(
                ['gz', 'model', '--list'], capture_output=True, text=True, timeout=3,
            )
            if '/gui/track' in topics.stdout.splitlines() and 'robocar' in models.stdout:
                result = subprocess.run(command, capture_output=True, text=True, timeout=3)
                if result.returncode == 0:
                    print('Gazebo camera is following robocar.', flush=True)
                    return
        except (OSError, subprocess.TimeoutExpired):
            pass
        time.sleep(0.5)
    print('Could not set Gazebo camera follow mode.', flush=True)


if __name__ == '__main__':
    main()
