"""Compare identical seeded starts, optionally intervene only after a recorded stop."""

import argparse
import json
from pathlib import Path
import numpy as np
from challenge import BASE, NINE, OLD, Challenge, Track2D, PPO
from pace import Pace


def trial(model, pace, kind, seed, folder, replay=False):
    env = (
        Track2D(stage="blocks", layout="pair_random", max_steps=450, tight_pair=True)
        if kind == "nine"
        else Challenge(kind)
    )
    obs, _ = env.reset(seed=seed)
    activate = next(r["steps"] for r in OLD if r["seed"] == seed) - 19 if replay == "last" else 0
    if pace:
        pace.reset()
    states = []
    stops = []
    lead = []
    while not env.done:
        raw, _ = model.predict(obs, deterministic=True)
        cmd = (
            pace.action(env, raw)
            if pace and (not replay or activate and env.count >= activate)
            else raw
        )
        obs, *_ = env.step(cmd)
        if pace and pace.failures >= 12:
            assert env.applied == (0.0, 0.0)
            env.result = "held"
            env.done = True
        brake = env.reason.startswith("braking_")
        if brake and env.stalled == 1:
            stops.append(env.count)
        states.append([*env.pose, *env.applied, int(brake)])
        if replay == "first" and brake and not activate:
            activate = env.count
        if activate and env.count == activate:
            assert brake and env.stalled == 1 and env.applied == (0.0, 0.0)
        if not stops and env.count > 6:
            gap = min(
                (s - env.progress for s in getattr(env, "distances", []) if s > env.progress),
                default=10,
            )
            if 0.18 < gap < 0.36:
                lead.append(env.applied[0])
    path = folder / f"{seed}.npz"
    np.savez_compressed(
        path,
        states=states,
        blocks=env.blocks,
        hull=env.hull,
        width=env.width,
        route=env.route[
            int(env.start / env.spacing) : int((env.start + env.goal) / env.spacing) + 1
        ],
        result=env.result,
    )
    return dict(
        seed=seed,
        result=env.result,
        steps=env.count,
        brakes=env.brakes,
        stops=stops,
        activate=activate,
        lead=float(np.mean(lead)) if lead else None,
        reason=env.reason,
        passed=env.passed,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("kind", choices=["nine", "triple", "turn", "tight", "single"])
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--seed", type=int, default=61000)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--replay", choices=("first", "last"))
    args = parser.parse_args()
    if args.replay and args.kind != "nine":
        parser.error("Replay only supports the nine archived stops")
    model = PPO.load(BASE / "best.zip", device="cpu")
    pace = Pace(args.weights) if args.weights else None
    args.folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in NINE if args.kind == "nine" else range(args.seed, args.seed + args.count):
        row = trial(model, pace, args.kind, seed, args.folder, args.replay)
        print(seed, row["result"], row["steps"], row["brakes"], row["reason"], flush=True)
        rows.append(row)
    (args.folder / (args.kind + ".json")).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
