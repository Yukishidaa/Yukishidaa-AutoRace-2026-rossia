"""Replay the guard at the last stop with the robot stationary."""

import argparse
import json
from pathlib import Path
import numpy as np
from challenge import BASE, Track2D, protect, scan_blocks
from robocar_controller.mppi_geometry import footprint_hits, transform


def diagnose(folder):
    old = {x["seed"]: x for x in json.loads((BASE / "test-trained.json").read_text())["tight"]}
    env = Track2D(stage="blocks", layout="pair_random", max_steps=450, tight_pair=True)
    stats = []
    for row in json.loads((folder / "nine.json").read_text()):
        seed = row["seed"]
        env.reset(seed=seed)
        assert np.allclose(env.blocks, row["blocks"])
        assert all(
            old[seed][k] == row[v]
            for k, v in [("steps", "steps"), ("result", "result"), ("braking_steps", "brakes")]
        )
        states = np.load(folder / f"{seed}.npz")["states"]
        assert np.all(states[-20:, 3:] == 0)
        first, last = row["events"][0], row["events"][-1]
        pose = states[-1, :3]
        points = scan_blocks(pose, env.blocks)[1]

        def check(action):
            return protect(
                action, (0.0, 0.0), pose, env.guard_hull, points, env.grid, env.origin, 0, "", False
            )[2]

        stats.append(
            dict(
                seed=seed,
                gap_cm=round(100 * (env.blocks[1][0] - env.blocks[0][0]), 2),
                first_hit=first["hits"],
                last_hit=last["hits"],
                first_speed=first["velocity"][0],
                repeated_brakes=len(row["events"]),
                inside_margin=footprint_hits(points, transform(env.guard_hull, pose)),
                from_rest=check(row["command"]),
                slow_probe=check((0.01, row["command"][1])),
                final_speed_request=row["command"][0],
            )
        )
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    result = diagnose(folder)
    (folder / "diagnosis.json").write_text(json.dumps(result, indent=2))
    for row in result:
        print(*row.values())
