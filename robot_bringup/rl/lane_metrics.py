"""Measure edge risk and recovery over matched distances, excluding time stopped."""

import argparse
import csv
import json
from pathlib import Path
import cv2
import numpy as np
from lane_reward import LaneReward, RESERVE
from obstacle_laps import scene
from compare_laps import audit, check_weights


def aligned(poses, progress, targets):
    # First arrival at each position. Repeated stationary samples add no weight.
    assert np.all(np.diff(progress) >= 0) and targets[-1] <= progress[-1]
    return poses[np.searchsorted(progress, targets)]


def measure(root, names, start=83000, count=100):
    data = audit([root / name for name in names], start, count)
    output = []
    collected = {name: [] for name in names}
    for i, seed in enumerate(range(start, start + count)):
        env, _, positions = scene(seed)
        metric = LaneReward(env, positions)
        end = min(float(rr[i]["progress_m"]) for rr in data)
        targets = np.arange(0.02, end, 0.02)
        for group, name in zip(data, names):
            with np.load(root / name / f"{seed}.npz") as trace:
                assert np.array_equal(trace["positions"], positions)
                assert np.array_equal(trace["route"], env.route)
                poses = aligned(trace["poses"], trace["progress"], targets)
            stats = np.array([metric.measures(pose, s) for pose, s in zip(poses, targets)])
            collected[name].append(stats)
            output.append(dict(seed=seed, model=name, result=group[i]["result"], **summary(stats)))
        env.close()
    return output, {name: summary(np.vstack(items)) for name, items in collected.items()}


def summary(stats):
    margin, error, window = stats.T
    valid = error[window > 0]
    return dict(
        samples=len(margin),
        near_edge_pct=100 * np.mean(margin < RESERVE),
        margin_p05_cm=100 * np.percentile(margin, 5),
        return_samples=len(valid),
        return_error_cm=100 * np.mean(valid) if len(valid) else None,
        within_5cm_pct=100 * np.mean(valid <= 0.05) if len(valid) else None,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--control", action="store_true")
    mode.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    root = args.folder
    cv2.setNumThreads(1)
    names = ["before", "after"]
    if args.control:
        phase = json.loads((root / "select.json").read_text())["trained"]
        check_weights(
            root / "old-reward", Path(__file__).parent / f"examples/ppo-full/phase-{phase}.zip"
        )
        names.append("old-reward")
    if args.validation:
        records, stats = measure(root, [f"val-{n}" for n in range(4)], 78000, 48)
        prefix = "validation-metrics"
    else:
        records, stats = measure(root, names)
        prefix = "lane-metrics"
    with (root / f"{prefix}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (root / f"{prefix}.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    main()
