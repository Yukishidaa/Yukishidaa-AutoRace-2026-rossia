"""Paired deterministic evaluation of the straight and fine-tuned PPO policies."""

import argparse
import json
from pathlib import Path
from stable_baselines3 import PPO
from track2d import Track2D


def evaluate(path, speed, count):
    model = PPO.load(path, device="cpu")
    trials = []
    for stage in ("turn", "straight"):
        env = Track2D(
            stage=stage, max_steps=450 if stage == "turn" else 220, speed=speed, layout="empty"
        )
        groups = dict(left=0, right=0) if stage == "turn" else dict(straight=0)
        seed = 2000 if stage == "turn" else 1000
        while min(groups.values()) < count:
            obs, _ = env.reset(seed=seed)
            current = seed
            seed += 1
            direction = ("left" if env.pose[1] < 0 else "right") if stage == "turn" else stage
            if groups[direction] == count:
                continue
            groups[direction] += 1
            stops = 0
            while not env.done:
                action, _ = model.predict(obs, deterministic=True)
                obs, _, _, _, info = env.step(action)
                stops += int(info["reason"].startswith("braking_"))
            trials.append(
                dict(
                    seed=current,
                    direction=direction,
                    result=info["result"],
                    progress=info["progress"],
                    goal=env.goal,
                    steps=env.count,
                    braking_steps=stops,
                )
            )
        env.close()
        for direction in groups:
            subset = [t for t in trials if t["direction"] == direction]
            print(
                direction,
                sum(t["result"] == "success" for t in subset),
                "/",
                count,
                "braking steps",
                sum(t["braking_steps"] for t in subset),
                flush=True,
            )
    return trials


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint", choices=["before", "after"])
    parser.add_argument("--count", type=int, default=10)
    args = parser.parse_args()
    settings = json.loads((args.folder / "run.json").read_text())
    path = settings["resume"] if args.checkpoint == "before" else args.folder / "final.zip"
    data = evaluate(path, settings["speed"], args.count)
    (args.folder / f"{args.checkpoint}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
