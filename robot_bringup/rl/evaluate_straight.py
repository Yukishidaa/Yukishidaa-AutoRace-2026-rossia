"""Compare trusted PPO snapshots on matched, held-out 2D straight starts."""

import argparse
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
import torch

from track2d import Track2D


def evaluate(path, seeds, speed, deterministic):
    model = PPO.load(path, device="cpu")
    env = Track2D(stage="straight", layout="empty", max_steps=220, speed=speed)
    trials = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        torch.manual_seed(seed)
        stops = 0
        while not env.done:
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, _, _, _, info = env.step(action)
            stops += int(info["reason"].startswith("braking_"))
        trials.append(
            dict(
                seed=seed,
                progress=info["progress"],
                result=info["result"],
                steps=env.count,
                reward=env.total,
                braking_steps=stops,
            )
        )
    env.close()
    return dict(
        success=sum(t["result"] == "success" for t in trials),
        mean_progress=float(np.mean([t["progress"] for t in trials])),
        mean_reward=float(np.mean([t["reward"] for t in trials])),
        trials=trials,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    settings = json.loads((args.folder / "run.json").read_text())
    seeds = range(1000, 1010)
    results = {}
    for mode in ("deterministic", "sampled"):
        for name in ("initial", "final"):
            key = f"{mode}_{name}"
            data = evaluate(
                args.folder / f"{name}.zip", seeds, settings["speed"], mode == "deterministic"
            )
            results[key] = data
            print(key, data["success"], "/", len(seeds), data["mean_progress"], data["mean_reward"])
    (args.folder / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
