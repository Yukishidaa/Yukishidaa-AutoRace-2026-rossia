"""Select on validation only, then audit paired frozen test traces."""

from pathlib import Path
import argparse
import csv
import hashlib
from collections import Counter
import json
import shutil
import numpy as np
from obstacle_laps import FILES


def rows(folder):
    with (folder / "laps.csv").open() as stream:
        return list(csv.DictReader(stream))


def score(data):
    failures = sum(r["result"] in ("collision", "outside") for r in data)
    return (
        -failures,
        sum(r["result"] == "success" for r in data),
        -sum(int(r["braking_steps"]) for r in data),
        -sum(int(r["steps"]) for r in data if r["result"] == "success"),
    )


def audit(folders, start, count):
    data = [rows(f) for f in folders]
    for group in data:
        assert [int(r["seed"]) for r in group] == list(range(start, start + count))
        assert len({r["route_hash"] for r in group}) == count
    for seed in range(start, start + count):
        ref = None
        for group, folder in zip(data, folders):
            with np.load(folder / f"{seed}.npz") as rec:
                r = group[seed - start]
                assert len(rec["actions"]) == int(r["steps"])
                assert json.loads(str(rec["row"]))["result"] == r["result"]
                # Inside hairpins, projection on the centreline outruns the axle.
                travel = np.linalg.norm(np.diff(rec["poses"][:, :2], axis=0), axis=1)
                assert np.max(travel) <= 0.01200001
                assert np.allclose(travel, abs(rec["actions"][:, 4]) * 0.1, atol=0.000004)
                assert np.max(np.diff(rec["progress"])) < 0.05
                assert (rec["progress"][-1] >= float(r["length_m"]) - 0.03) == (
                    r["result"] == "success"
                )
                geom = [rec[k] for k in ("route", "width", "blocks", "positions")] + [
                    rec["poses"][0]
                ]
                if ref is None:
                    ref = geom
                assert all(np.array_equal(a, b) for a, b in zip(geom, ref))
    return data


def check_weights(folder, model):
    expected = json.loads((folder / "summary.json").read_text())["weights"]
    for path in (model, FILES[1]):
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected[path.name]:
            raise ValueError(f"{folder} was evaluated with different weights: {path}")


def select(root, val_start=77000, val_count=24):
    data = audit([root / f"val-{i}" for i in range(4)], val_start, val_count)
    for i in range(4):
        check_weights(root / f"val-{i}", root / f"phase-{i}.zip" if i else FILES[0])
    scores = list(map(score, data))
    trained = max(range(1, 4), key=scores.__getitem__)
    winner = max(range(4), key=scores.__getitem__)
    shutil.copyfile(root / f"phase-{trained}.zip", root / "best-trained.zip")
    shutil.copyfile(root / f"phase-{winner}.zip" if winner else FILES[0], root / "best.zip")
    return dict(scores=scores, trained=trained, winner=winner)


def compare(root, start=80000):
    a, b = audit([root / "before", root / "after"], start, 100)
    seeds = root / "seeds.json"
    if not seeds.exists():
        seeds = root.parent / "seeds.json"
    check_weights(root / "before", FILES[0])
    check_weights(root / "after", seeds.parent / "best-trained.zip")
    training = json.loads(seeds.read_text())
    assert all(72000 <= n < 76000 for n in training)
    assert not set(range(start, start + 100)).intersection(training)
    if (seeds.parent / "val-0" / "laps.csv").exists():
        validation = rows(seeds.parent / "val-0")
        assert not ({r["seed"] for r in a} & {r["seed"] for r in validation})
        assert not ({r["route_hash"] for r in a} & {r["route_hash"] for r in validation})
    same = [(x, y) for x, y in zip(a, b) if x["result"] == y["result"] == "success"]
    times = [np.mean([float(pair[i]["time_s"]) for pair in same]) for i in (0, 1)]

    def stats(rr):
        ok = [r for r in rr if r["result"] == "success"]
        return dict(
            results=Counter(r["result"] for r in rr),
            finished_after_braking=sum(int(r["braking_steps"]) > 0 for r in ok),
            brakes=sum(int(r["braking_steps"]) for r in rr),
            finishes_by_course=Counter(r["course"] for r in ok),
            last_stop=Counter(r["last_brake"] for r in rr if r["result"] != "success"),
        )

    return dict(
        before=stats(a),
        after=stats(b),
        common=len(same),
        common_times=times,
        gained=[
            x["seed"] for x, y in zip(a, b) if x["result"] != "success" and y["result"] == "success"
        ],
        lost=[
            x["seed"] for x, y in zip(a, b) if x["result"] == "success" and y["result"] != "success"
        ],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("mode", choices=("select", "compare"))
    p.add_argument("--start", type=int, default=80000)
    p.add_argument("--val-start", type=int, default=77000)
    p.add_argument("--val-count", type=int, default=24)
    args = p.parse_args()
    result = (
        select(args.folder, args.val_start, args.val_count)
        if args.mode == "select"
        else compare(args.folder, args.start)
    )
    (args.folder / (args.mode + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(result)
