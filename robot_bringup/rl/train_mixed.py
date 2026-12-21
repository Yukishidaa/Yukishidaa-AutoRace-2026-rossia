"""Headless 2D curriculum. Save after each completed PPO update group."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from track2d import Track2D
from train import Journal

GAPS = [(0.72, 1.0), (0.62, 0.90), (0.52, 0.80), (0.45, 0.70)]
STEPS = 10240
LR = 0.00005


class Mixed(Track2D):
    def __init__(self, trace_dir=None):
        super().__init__(stage="blocks", layout="single_random", max_steps=450, trace_dir=trace_dir)
        self.phase = 0

    def reset(self, *, seed=None, options=None):
        if seed is not None or not hasattr(self, "chooser"):
            self.chooser = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        self.layout = "single_random" if self.chooser.random() < 0.35 else "pair_random"
        self.pair_gap = GAPS[self.phase]
        return super().reset(seed=seed, options=options)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--train", required=True, action="store_true")
    parser.add_argument("--seed", type=int, default=472)
    args = parser.parse_args()
    folder = args.folder
    folder.mkdir(parents=True)
    source = Path(__file__).parent / "examples/ppo-block/final.zip"
    config = dict(
        seed=args.seed,
        source="ppo-block/final.zip",
        gaps=GAPS,
        steps_per_phase=STEPS,
        learning_rate=LR,
        single_probability=0.35,
    )
    (folder / "run.json").write_text(json.dumps(config, indent=2))
    env = Monitor(Mixed(folder))
    model = PPO.load(source, env=env, device="cpu", seed=args.seed, learning_rate=LR, verbose=0)
    start = time.monotonic()
    with (folder / "episodes.jsonl").open("w") as stream:
        for i, gap in enumerate(GAPS):
            # Keep the current episode intact. New spacing starts on the next reset.
            env.unwrapped.phase = i
            model.learn(total_timesteps=STEPS, callback=Journal(stream), reset_num_timesteps=False)
            assert model.policy.optimizer.param_groups[0]["lr"] == LR
            model.save(folder / f"phase-{i + 1}")
            print(i + 1, gap, model.num_timesteps, time.monotonic() - start, flush=True)
    env.close()


if __name__ == "__main__":
    main()
