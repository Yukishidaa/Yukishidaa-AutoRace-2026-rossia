"""Headless PPO refinement. Never overwrite the parent policy."""

import argparse
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from challenge import BASE, Challenge
from train import Journal


class Practice(Challenge):
    def __init__(self):
        super().__init__("triple")

    def reset(self, *, seed=None, options=None):
        if seed is not None or not hasattr(self, "chooser"):
            self.chooser = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
        self.kind = self.chooser.choice(
            ["triple", "tight", "turn", "single"], p=[0.50, 0.25, 0.15, 0.10]
        )
        return super().reset(seed=seed, options=options)

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if not self.done:
            # Score approach to the next block even while the rear is passing the previous one.
            for i, s in enumerate(self.distances):
                dx = s - self.progress
                if 0.0 < dx < 0.52:
                    angle = self.pose[2]
                    normal = np.array([-np.sin(angle), np.cos(angle)])
                    clearance = (
                        self.side * (-1) ** i * ((self.blocks[i][:2] - self.pose[:2]) @ normal)
                    )
                    r -= 0.10 * np.clip((0.24 - clearance) / 0.16, 0, 1)
            if self.stalled:
                r -= 0.3
        return obs, float(r), term, trunc, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--train", action="store_true", required=True)
    args = parser.parse_args()
    args.folder.mkdir(parents=True)
    env = Monitor(Practice())
    model = PPO.load(
        BASE / "best.zip", env=env, device="cpu", seed=912, learning_rate=3e-5, verbose=0
    )
    with (args.folder / "episodes.jsonl").open("w") as stream:
        for i in [1, 2]:
            model.learn(total_timesteps=10240, callback=Journal(stream), reset_num_timesteps=False)
            model.save(args.folder / f"phase-{i}")
            print(i, model.num_timesteps)
    env.close()


if __name__ == "__main__":
    main()
