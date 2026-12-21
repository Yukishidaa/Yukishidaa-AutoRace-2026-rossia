"""Audit closed-course traces and group stops by the closest block to the axle."""

from pathlib import Path
import argparse
import json
from collections import Counter
import numpy as np


def location(route, index):
    if abs(route[index, 0]) > abs(route[0, 0]):
        return "hairpin"
    left = route[index] - route[(index - 4) % (len(route) - 1)]
    right = route[(index + 4) % (len(route) - 1)] - route[index]
    return (
        "s"
        if abs(np.arctan2(np.linalg.det(np.array([left, right])), left @ right)) > 0.02
        else "straight"
    )


def report(folder):
    rows = []
    blocks = Counter()
    for seed in range(71000, 71100):
        with np.load(folder / f"{seed}.npz") as rec:
            row = json.loads(str(rec["row"]))
            route = rec["route"]
            poses = rec["poses"]
            obstacles = rec["blocks"]
            reasons = rec["reasons"]
            actions = rec["actions"]
            progress = rec["progress"]
            assert seed == row["seed"] and len(poses) == len(progress) == row["steps"] + 1
            assert len(actions) == len(reasons) == row["steps"]
            assert np.isfinite(actions).all() and np.isfinite(poses).all()
            assert np.max(np.diff(progress)) < 0.025
            assert abs(progress[-1] - row["progress_m"]) < 1e-6
            assert (row["result"] == "success") == bool(progress[-1] >= row["length_m"] - 0.03)
            zones = [
                location(route, int(np.argmin(np.linalg.norm(route - p[:2], axis=1))))
                for p in obstacles
            ]
            blocks.update(zones)
            nearest = np.linalg.norm(obstacles[:, :2] - poses[-1, :2], axis=1)
            row["nearest"] = zones[int(nearest.argmin())]
            row["distance"] = float(nearest.min())
            rows.append(row)
    ok = [r for r in rows if r["result"] == "success"]
    fail = [r for r in rows if r["result"] != "success"]
    print("blocks", blocks, "results", Counter(r["result"] for r in rows))
    for k in ("course", "blocks", "last_brake"):
        print(k, Counter((r[k], r["result"]) for r in rows))
    print("stops", Counter((r["nearest"], r["last_brake"]) for r in fail))
    for name, group, key in [
        ("time", ok, "time_s"),
        ("length", rows, "length_m"),
        ("radius", rows, "hairpin_m"),
        ("steps", rows, "steps"),
        ("nearest", fail, "distance"),
    ]:
        values = [r[key] for r in group]
        if values:
            print(name, sum(values), np.mean(values), np.median(values), min(values), max(values))
    print(
        "distance",
        sum(r["progress_m"] for r in rows),
        "successful with braking",
        sum(r["braking_steps"] > 0 for r in ok),
    )
    for group, key in [
        (ok, "braking_steps"),
        (ok, "length_m"),
        (ok, "hairpin_m"),
        (fail, "progress_m"),
    ]:
        print(
            [
                (r["seed"], r[key], r["blocks"], r["last_brake"])
                for r in sorted(group, key=lambda r: r[key], reverse=key != "hairpin_m")[:3]
            ]
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
