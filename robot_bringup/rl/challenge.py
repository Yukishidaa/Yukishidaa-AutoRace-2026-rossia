"""Frozen PPO obstacle trials and headless simulation."""

import argparse
import json
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO
from track2d import Track2D, scan_blocks, protect

BASE = Path(__file__).parent / "examples/ppo-mixed"
OLD = json.loads((BASE / "test-trained.json").read_text())["tight"]
NINE = [r["seed"] for r in OLD if r["result"] == "stalled"]


class Challenge(Track2D):
    """Score along the lane, including when world X stops increasing."""

    def __init__(self, kind):
        if kind not in ("turn", "triple", "tight", "single"):
            raise ValueError(kind)
        self.kind = kind
        super().__init__(stage="blocks", max_steps=450, layout="empty")

    def reset(self, *, seed=None, options=None):
        turn = self.kind == "turn"
        self.stage = "turn" if turn else "blocks"
        self.layout = "empty" if turn else "pair_random"
        super().reset(seed=seed, options=options)
        self.layout = "empty"  # Use our own arc-length scoring, keep physical checks.
        rng = self.np_random
        self.side = int(rng.choice([-1, 1]))
        if turn:
            distances = [0.42 + rng.uniform(0.22, 0.78) * (self.goal - 0.8)]
        elif self.kind == "triple":
            distances = np.cumsum([rng.uniform(0.5, 0.72), *rng.uniform(0.48, 0.80, 2)])
            self.goal = 2.83
        elif self.kind == "tight":
            distances = np.cumsum([rng.uniform(0.58, 0.98), rng.uniform(0.45, 0.70)])
        else:
            distances = [rng.uniform(0.58, 0.98)]
            self.goal = 1.85
        self.blocks = []
        self.distances = distances
        for i, s in enumerate(distances):
            block = self.at(self.start + s, self.side * (-1) ** i * rng.uniform(0.135, 0.195))
            block[2] += rng.uniform(-0.12, 0.12)
            self.blocks.append(block)
        self.passed = self.brakes = self.stalled = 0
        self.history = None
        return self.observe(), {}

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        brake = self.reason.startswith("braking_")
        self.brakes += int(brake)
        self.stalled = self.stalled + 1 if brake else 0
        if self.passed < len(self.blocks) and self.progress > self.distances[self.passed] + 0.32:
            self.passed += 1
            r += 4
        if self.stalled >= 20 and not self.done:
            term = self.done = True
            self.result = info["result"] = "stalled"
            r = -3
        return obs, r, term, trunc, info


def run(model, env, seed, folder):
    obs, _ = env.reset(seed=seed)
    events = []
    states = []
    while not env.done:
        action, _ = model.predict(obs, deterministic=True)
        pose = env.pose.copy()
        vel = env.velocity
        obs, *_ = env.step(action)
        states.append([*env.pose, *env.applied])
        if env.reason.startswith("braking_") and env.stalled == 1:
            hits = []
            for j, b in enumerate(env.blocks):
                points = scan_blocks(pose, [b])[1]
                why = protect(
                    env.request,
                    vel,
                    pose,
                    env.guard_hull,
                    points,
                    env.grid,
                    env.origin,
                    0,
                    "",
                    False,
                )[2]
                if why == "braking_obstacle":
                    hits.append(j + 1)
            events.append(
                dict(
                    step=env.count,
                    reason=env.reason,
                    hits=hits,
                    pose=pose.tolist(),
                    command=env.request,
                    velocity=vel,
                )
            )
    row = dict(
        seed=seed,
        blocks=np.array(env.blocks).tolist(),
        width=env.width,
        result=env.result,
        steps=env.count,
        brakes=env.brakes,
        events=events,
        command=env.request,
        passed=env.passed,
    )
    np.savez_compressed(
        folder / f"{seed}.npz",
        states=states,
        blocks=env.blocks,
        hull=env.hull,
        width=env.width,
        route=env.route[
            int(env.start / env.spacing) : int((env.start + env.goal) / env.spacing) + 1
        ],
        result=env.result,
    )
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("kind")
    parser.add_argument("--model", type=Path, default=BASE / "best.zip")
    parser.add_argument("--seed", type=int, default=33000)
    parser.add_argument("--count", type=int, default=30)
    a = parser.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    model = PPO.load(a.model, device="cpu")
    env = (
        Track2D(stage="blocks", layout="pair_random", max_steps=450, tight_pair=True)
        if a.kind == "nine"
        else Challenge(a.kind)
    )
    rows = []
    for seed in NINE if a.kind == "nine" else range(a.seed, a.seed + a.count):
        row = run(model, env, seed, a.folder)
        rows.append(row)
        print(
            seed,
            row["result"],
            row["passed"],
            row["brakes"],
            row["events"][-1:][0]["reason"] if row["events"] else "",
            flush=True,
        )
    (a.folder / (a.kind + ".json")).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
