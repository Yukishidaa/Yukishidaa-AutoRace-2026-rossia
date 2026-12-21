"""Controlled repeats of held laps. Test one block removed and the road alone."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
import obstacle_laps as laps
from compare_laps import rows
from lap_report import location


@torch.inference_mode()
def repeat(task):
    seed, mode = task
    env, _, positions = laps.scene(seed)
    with np.load(laps.folder_out / f"{seed}.npz") as rec:
        assert np.array_equal(env.blocks, rec["blocks"])
        assert np.array_equal(rec["route"], env.route)
        assert np.array_equal(env.pose, rec["poses"][0])
        last = rec["poses"][-1, :2]
        distance = np.linalg.norm(rec["blocks"][:, :2] - last, axis=1)
        nearest = int(distance.argmin())
        position = positions[nearest]
        zone = location(env.route, int((env.start + position) / env.spacing))
        offset = position - rec["progress"][-1]
    if mode == "clear":
        env.blocks = []
    elif mode == "nearest":
        env.blocks.pop(nearest)
    else:
        raise ValueError(mode)
    env.history = None
    obs = env.observe()
    laps.pace.reset()
    while not env.done:
        raw, _ = laps.model.predict(obs, deterministic=True)
        obs, *_ = env.step(laps.pace.action(env, raw))
        if laps.pace.failures >= 12 and not env.done:
            assert env.applied == (0.0, 0.0)
            env.done = True
            env.result = "held"
    env.close()
    return dict(
        seed=seed,
        mode=mode,
        nearest_index=nearest + 1,
        zone=zone,
        distance_m=distance[nearest],
        offset_m=offset,
        result=env.result,
        progress_m=env.best,
        steps=env.count,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    a = parser.parse_args()
    folder = a.folder / "after"
    failed = [int(r["seed"]) for r in rows(folder) if r["result"] == "held"]
    tasks = [(s, m) for s in failed for m in ("nearest", "clear")]
    if not tasks:
        print("No held laps")
        return
    with ProcessPoolExecutor(
        a.workers,
        mp_context=mp.get_context("spawn"),
        initializer=laps.setup,
        initargs=(folder, a.folder / "best-trained.zip"),
    ) as pool:
        outcomes = list(pool.map(repeat, tasks))
    with (a.folder / "diagnosis.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=outcomes[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(outcomes)
    print(Counter((r["mode"], r["result"]) for r in outcomes))
    print(Counter((r["zone"], r["result"]) for r in outcomes if r["mode"] == "nearest"))


if __name__ == "__main__":
    main()
