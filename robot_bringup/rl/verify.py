"""Contract checks and deliberate fault injection in an isolated simulator."""

import argparse
from pathlib import Path
import time

from gymnasium.utils.env_checker import check_env
from stable_baselines3.common.env_checker import check_env as check_sb3
from environment import AutoRaceEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    env = AutoRaceEnv(args.folder)
    try:
        check_env(env, skip_render_check=True, skip_close_check=True)
        check_sb3(env, warn=True)
        print("Gymnasium and SB3 checks passed")
        for sensor in ["scan", "odom", "rgb", "clock_pause", "lane_lost", "emergency_stop"]:
            env.reset(seed=14)
            env.step([1, 0])
            if sensor == "clock_pause":
                time.sleep(0.5)
            elif sensor == "lane_lost":
                env.grid = None
            elif sensor == "emergency_stop":
                env.sim.emergency = True
            else:
                ns, msg, t = env.state[sensor]
                env.state[sensor] = (ns, msg, t - 0.5)
            _, _, _, cut, info = env.step([1.0, 0.0])
            print(sensor, info)
            assert info["applied"] == (0.0, 0.0)
            assert env.sim.latest["drive"][0] == (0.0, 0.0)
            assert info["reason"] == (
                "scan_stale"
                if sensor == "clock_pause"
                else sensor + "_stale"
                if sensor in ("scan", "odom", "rgb")
                else sensor
            )
            if sensor == "emergency_stop":
                env.reset(seed=15)
                assert env.step([1.0, 0.0])[-1]["reason"] == "emergency_stop"
                env.sim.emergency = False
        env.reset(seed=16)
        env.pause_for_update()
        time.sleep(0.45)
        _, _, _, cut, info = env.step([1.0, 0.0])
        assert cut and info["result"] == "update_pause" and not info["technical"]
        assert env.sim.latest["drive"][0] == (0.0, 0.0)
        print("Fault checks passed")
    finally:
        env.close()


if __name__ == "__main__":
    main()
