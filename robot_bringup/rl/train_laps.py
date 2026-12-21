"""Headless full-lap PPO refinement with fixed Pace and braking guard."""

import argparse
import json
from pathlib import Path
import cv2
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.monitor import Monitor
from obstacle_laps import FILES, PPO, Pace, scene
from lap_report import location
from train import Journal
from lane_reward import LaneReward, shaping


class FullLap(gym.Env):
    def __init__(self, lane=False):
        self.lane = lane
        sample, _, _ = scene(72000)
        self.observation_space = sample.observation_space
        self.action_space = sample.action_space
        self.pace = Pace(FILES[1])
        self.index = 72000
        self.episodes = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.index = 72000
        # Bias toward combinations of closely spaced blocks and bends.
        while self.index < 76000:
            s = self.index
            self.index += 1
            env, obs, pos = scene(s)
            curves = sum(
                location(env.route, int((env.start + d) / env.spacing)) != "straight" for d in pos
            )
            if curves >= 2 and (min(np.diff(pos)) < 0.95 or len(pos) >= 5):
                break
        else:
            raise RuntimeError("Training seed range exhausted")
        self.env = env
        self.positions = pos
        if self.lane:
            self.reward_map = LaneReward(env, pos)
        self.passed = 0
        self.pace.reset()
        self.episodes.append(s)
        return obs, {"seed": s}

    def step(self, action):
        e = self.env
        previous = e.best
        obs, r, term, trunc, info = e.step(self.pace.action(e, action))
        if self.pace.failures >= 12 and not e.done:
            assert e.applied == (0.0, 0.0)
            term = e.done = True
            info["result"] = e.result = "held"
            r = -5.0
        if not e.done:
            if self.lane:
                r += shaping(*self.reward_map.measures(e.pose, e.progress), e.best - previous)
            if e.reason.startswith("braking_"):
                r -= 0.20
            if (
                self.passed < len(self.positions)
                and e.progress > self.positions[self.passed] + 0.32
            ):
                self.passed += 1
                r += 2.0
        return obs, float(r), term, trunc, info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--train", action="store_true", required=True)
    parser.add_argument("--lane", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(parents=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    env = Monitor(FullLap(lane=args.lane))
    model = PPO.load(FILES[0], env=env, device="cpu", seed=1701, learning_rate=2e-5, verbose=0)
    # Explore close to the already trained steering policy.
    with torch.no_grad():
        model.policy.log_std.fill_(np.log(0.21))
    with (args.folder / "episodes.jsonl").open("w") as stream:
        for i in range(1, 4):
            model.learn(total_timesteps=10240, callback=Journal(stream), reset_num_timesteps=False)
            model.save(args.folder / f"phase-{i}")
            (args.folder / "seeds.json").write_text(json.dumps(env.unwrapped.episodes))
            print(i, model.num_timesteps, len(env.unwrapped.episodes), flush=True)
    env.close()


if __name__ == "__main__":
    main()
