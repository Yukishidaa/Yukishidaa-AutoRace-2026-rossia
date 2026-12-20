"""Reproducible, inference-only 2D laps. Record poses for replay without rerunning PPO."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
from stable_baselines3 import PPO
import torch

from track2d import Track2D
from robocar_controller.mppi_geometry import transform

WEIGHTS = Path(__file__).resolve().parent / "examples/ppo-turn/final.zip"


def init_worker(folder):
    global policy, output
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    policy = PPO.load(WEIGHTS, device="cpu")
    assert policy.num_timesteps == 30720
    output = folder


@torch.inference_mode()
def lap(task):
    seed, course = task
    env = Track2D(stage="lap", layout="empty", max_steps=1800, speed=0.12, noise=0.0, course=course)
    obs, _ = env.reset(seed=seed)
    assert not env.blocks
    states = [env.pose.copy()]
    causes = Counter()
    center = env.route[:-1].astype(np.float32)
    direction = "CCW" if center[0, 1] < 0 else "CW"
    radius = abs(float(center[0, 1]))
    events = []
    while not env.done:
        action, _ = policy.predict(obs, deterministic=True)
        obs, _, _, _, info = env.step(action)
        assert env.observation_space.contains(obs)
        causes[info["reason"]] += 1
        states.append(env.pose.copy())
        events.append(info["reason"])
    poses = np.array(states)
    # Continuous distance to the closed reference polyline. Estimate clearance by
    # sampling the footprint perimeter at <= 1 cm intervals, not the padded guard.
    lengths = np.linalg.norm(np.roll(env.hull, -1, axis=0) - env.hull, axis=1)
    samples = np.vstack(
        [
            np.linspace(p, q, int(np.ceil(d / 0.01)), endpoint=False)
            for p, q, d in zip(env.hull, np.roll(env.hull, -1, axis=0), lengths)
        ]
    )
    errors = []
    margins = []
    for pose in poses:

        def distance(pt):
            return abs(cv2.pointPolygonTest(center, tuple(pt), True))

        errors.append(distance(pose[:2]))
        margins.append(env.width / 2 - max(map(distance, transform(samples, pose))))
    np.savez_compressed(
        output / f"{seed}.npz",
        poses=poses,
        errors=errors,
        margins=margins,
        route=env.route,
        reasons=events,
    )
    env.close()
    return dict(
        course=course,
        seed=seed,
        direction=direction,
        result=env.result,
        steps=env.count,
        time_s=env.count / 10,
        length_m=env.goal,
        progress_m=env.best,
        travel_m=np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum(),
        radius_m=env.geometry.get("hairpin_m", radius),
        min_s_radius_m=env.geometry.get("min_s_radius_m", ""),
        max_s_angle_deg=env.geometry.get("max_s_angle_deg", ""),
        width_m=env.width,
        bend_m=env.geometry["bend_m"]
        if env.geometry
        else np.max(
            np.abs(np.abs(center[:, 1]) - radius)[
                (np.abs(center[:, 0]) < abs(center[0, 0])) & (center[:, 1] * center[0, 1] < 0)
            ]
        ).item(),
        mean_error_cm=np.mean(errors[1:]) * 100,
        max_error_cm=max(errors) * 100,
        min_margin_cm=min(margins) * 100,
        braking_steps=sum(v for k, v in causes.items() if k.startswith("braking_")),
        non_run_steps=env.count - causes["run"],
        route_hash=hashlib.sha256(env.route.tobytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--technical", action="store_true")
    args = parser.parse_args()
    tasks = (
        [(s, "double_s" if s % 2 else "single_s") for s in range(11000, 11100)]
        if args.technical
        else [(s, "oval") for s in range(10000, 10100)]
    )
    args.folder.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    weight_hash = hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    rows = []
    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=init_worker, initargs=(args.folder,)
    ) as pool:
        with (args.folder / "laps.csv").open("w", newline="") as stream:
            for row in pool.map(lap, tasks):
                if not rows:
                    writer = csv.DictWriter(stream, fieldnames=row.keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                if len(rows) % 10 == 0:
                    print(len(rows), Counter(r["result"] for r in rows), flush=True)
    assert len({r["route_hash"] for r in rows}) == 100
    assert weight_hash == hashlib.sha256(WEIGHTS.read_bytes()).hexdigest()
    summary = dict(
        sha256=weight_hash,
        workers=args.workers,
        wall_s=time.monotonic() - start,
        results=Counter(r["result"] for r in rows),
        steps=sum(r["steps"] for r in rows),
        braking_steps=sum(r["braking_steps"] for r in rows),
    )
    for k in (
        "time_s",
        "length_m",
        "radius_m",
        "width_m",
        "bend_m",
        "mean_error_cm",
        "max_error_cm",
        "min_margin_cm",
    ):
        values = [r[k] for r in rows if k != "time_s" or r["result"] == "success"]
        if values:
            summary[k] = dict(
                mean=np.mean(values),
                median=np.median(values),
                p95=np.percentile(values, 95),
                min=min(values),
                max=max(values),
            )
    (args.folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    main()
