"""Frozen PPO, same unseen starts and one or two randomly offset blocks."""

import argparse
from collections import Counter
import json
from pathlib import Path
from stable_baselines3 import PPO
from track2d import Track2D


def evaluate(model_path, count=20, first_seed=15000, gui=False, pair=False, tight=False):
    model = PPO.load(model_path, device="cpu")
    env = Track2D(
        stage="blocks",
        layout="pair_random" if pair else "single_random",
        tight_pair=tight,
        max_steps=450,
        render_mode="human" if gui else None,
        pace=2,
    )
    env.display_mode = "PPO   /   проверка без случайных действий"
    rows = []
    counts = Counter()
    seed = first_seed
    while len(rows) < 2 * count:
        obs, _ = env.reset(seed=seed)
        seed += 1
        side = "left" if env.side == 1 else "right"
        if counts[side] >= count:
            continue
        counts[side] += 1
        init = env.at(env.start)
        block = env.blocks[0] - init
        while not env.done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _, info = env.step(action)
        assert env.cleared or env.result != "success"
        rows.append(
            dict(
                seed=seed - 1,
                side=side,
                block=block.tolist(),
                blocks=(env.blocks - init).tolist(),
                passed=env.passed,
                width=env.width,
                result=env.result,
                steps=env.count,
                braking_steps=env.brakes,
                cleared=env.cleared,
                progress=env.best,
                end_offset_cm=float(abs(env.pose[1] - init[1]) * 100),
            )
        )
    env.close()
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=15000)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--pair", action="store_true")
    parser.add_argument("--tight", action="store_true", help="Pair spacing 45–70 cm")
    args = parser.parse_args()
    if args.tight and not args.pair:
        parser.error("--tight requires --pair")
    if args.count < 1:
        parser.error("Use a positive count per side")
    rows = evaluate(args.checkpoint, args.count, args.seed, args.gui, args.pair, args.tight)
    args.output.write_text(json.dumps(rows, indent=2) + "\n")
    for side in ("left", "right"):
        part = [x for x in rows if x["side"] == side]
        print(
            side,
            Counter(x["result"] for x in part),
            "cleared",
            sum(x["cleared"] for x in part),
            "without braking",
            sum(x["result"] == "success" and x["braking_steps"] == 0 for x in part),
        )
