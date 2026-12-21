"""Frozen PPO + Pace on randomized closed courses. Save every simulation step."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import csv
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from stable_baselines3 import PPO
from track2d import Track2D, BOX, transform, footprint_in_grid
from pace import Pace

HERE = Path(__file__).parent
FILES = [HERE / "examples/ppo-mixed/best.zip", HERE / "examples/ppo-pace/pace.npz"]


def scene(seed):
    course = "double_s" if seed % 2 else "single_s"
    e = Track2D(stage="lap", course=course, layout="empty", max_steps=2400)
    e.reset(seed=seed)
    rng = np.random.default_rng([seed, 719])
    n = int(rng.integers(3, 7))
    # Uniform positions conditioned on a minimum longitudinal separation.
    for _ in range(1000):
        pos = np.sort(rng.uniform(0.65, e.length - 0.60, n))
        if np.min(np.diff(pos)) < 0.45:
            continue
        blocks = []
        for s in pos:
            b = e.at(e.start + s, rng.choice([-1, 1]) * rng.uniform(0.135, 0.195))
            b[2] += rng.uniform(-0.12, 0.12)
            if not footprint_in_grid(transform(BOX, b), e.grid, e.origin, 0.02):
                break
            blocks.append(b)
        if len(blocks) == n:
            e.blocks = blocks
            e.history = None
            return e, e.observe(), pos
    raise ValueError(seed)


def setup(folder, weights=FILES[0]):
    global model, folder_out, pace
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model = PPO.load(weights, device="cpu")
    pace = Pace(FILES[1])
    folder_out = folder


@torch.inference_mode()
def lap(seed):
    path = folder_out / f"{seed}.npz"
    e, obs, pos = scene(seed)
    pace.reset()
    poses = [e.pose.copy()]
    progress = [0.0]
    actions = []
    reasons = []
    while not e.done:
        raw, _ = model.predict(obs, deterministic=True)
        cmd = pace.action(e, raw)
        obs, *_ = e.step(cmd)
        assert e.observation_space.contains(obs)
        poses.append(e.pose.copy())
        progress.append(e.best)
        actions.append([*raw, *e.request, *e.applied])
        reasons.append(e.reason)
        if pace.failures >= 12 and not e.done:
            assert e.applied == (0.0, 0.0)
            e.result = "held"
            e.done = True
    brakes = [r for r in reasons if r.startswith("braking_")]
    row = dict(
        seed=seed,
        course=e.course,
        result=e.result,
        blocks=len(pos),
        steps=e.count,
        time_s=e.count * 0.1,
        length_m=e.length,
        progress_m=e.best,
        width_m=e.width,
        braking_steps=len(brakes),
        last_brake=brakes[-1] if brakes else "",
        min_spacing_m=float(np.min(np.diff(pos))),
        route_hash=hashlib.sha256(e.route.tobytes()).hexdigest(),
        **e.geometry,
    )
    np.savez_compressed(
        path,
        poses=poses,
        route=e.route,
        blocks=e.blocks,
        width=e.width,
        positions=pos,
        actions=actions,
        progress=progress,
        reasons=reasons,
        row=json.dumps(row),
    )
    e.close()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--model", type=Path, default=FILES[0])
    parser.add_argument("--start", type=int, default=71000)
    parser.add_argument("--count", type=int, default=100)
    a = parser.parse_args()
    if a.count < 1 or a.start < 0:
        parser.error("Invalid lap range")
    paths = [a.model, FILES[1]]
    a.folder.mkdir(parents=True)
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in paths}
    rows = []
    with ProcessPoolExecutor(
        a.workers,
        mp_context=mp.get_context("spawn"),
        initializer=setup,
        initargs=(a.folder, a.model),
    ) as pool:
        for r in pool.map(lap, range(a.start, a.start + a.count)):
            rows.append(r)
            if len(rows) % 10 == 0:
                print(len(rows), Counter(x["result"] for x in rows))
    assert len({r["route_hash"] for r in rows}) == a.count
    assert all(hashlib.sha256(f.read_bytes()).hexdigest() == hashes[f.name] for f in paths)
    with (a.folder / "laps.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(
        weights=hashes,
        results=Counter(r["result"] for r in rows),
        blocks=sum(r["blocks"] for r in rows),
        steps=sum(r["steps"] for r in rows),
    )
    (a.folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
