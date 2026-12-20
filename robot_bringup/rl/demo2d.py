"""Visual demo and timed rollouts only. No PPO or weight updates."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
from track2d import RANDOM_BLOCKS, Track2D, STAGES, LAYOUTS, COURSES


def follow(obs):
    x, y, *_ = obs[-44:-4].reshape(8, 5)[3]
    return np.array([1.0, np.clip(0.30 * y / (x * x + y * y + 0.001), -1.0, 1.0)], np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["show", "headless", "rgb", "gui"], default="show")
    parser.add_argument("--course", choices=COURSES, default="oval")
    parser.add_argument("--stage", choices=STAGES, default="lap")
    parser.add_argument("--layout", choices=LAYOUTS, default="blocked")
    parser.add_argument("--driver", choices=["mix", "random", "follow"], default="mix")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=1250)
    parser.add_argument("--episodes", type=int, default=2)
    parser.add_argument("--pace", type=int, choices=[1, 2, 4, 8, 16, 0], default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.steps, args.episodes) < 1:
        parser.error("Use positive counts")
    if args.layout in RANDOM_BLOCKS and args.stage != "blocks":
        parser.error("Use --stage blocks with random obstacle layouts")
    if args.course != "oval" and (args.stage != "lap" or args.layout != "empty"):
        parser.error("Use --stage lap --layout empty with technical courses")
    timed = args.mode != "show"
    render = {"headless": None, "rgb": "rgb_array"}.get(args.mode, "human")
    env = Track2D(
        stage=args.stage,
        layout=args.layout,
        course=args.course,
        render_mode=render,
        pace=0 if timed else args.pace,
    )
    durations = []
    resets = []
    results = []
    try:
        if timed:
            obs, _ = env.reset(seed=args.seed)
            for _ in range(min(args.steps, 20)):
                obs, _, end, cut, _ = env.step(follow(obs))
                if render == "rgb_array":
                    env.render()
                if end or cut:
                    break
            if env.panel:
                env.panel.episode = -1
            env.episode = 0
            env.scores.clear()
        start = time.perf_counter()
        for ep in range(args.episodes):
            random = args.driver == "random" or (args.driver == "mix" and ep % 2 == 0)
            env.following = not random
            env.display_mode = (
                "Генератор случайных команд" if random else "Сценарий по центру полосы"
            ) + "   /   без обучения"
            env.max_steps = min(100, args.steps) if args.driver == "mix" and random else args.steps
            rng = np.random.default_rng(args.seed + ep)
            tick = time.perf_counter()
            obs, _ = env.reset(seed=args.seed + ep)
            resets.append(time.perf_counter() - tick)
            while not env.done:
                tick = time.perf_counter()
                action = rng.uniform(-1, 1, 2) if random else follow(obs)
                obs, reward, end, cut, info = env.step(action)
                if render == "rgb_array":
                    env.render()
                durations.append(time.perf_counter() - tick)
                if not env.observation_space.contains(obs) or not np.isfinite(reward):
                    raise RuntimeError("Invalid transition")
            results.append(dict(seed=args.seed + ep, steps=env.count, score=env.total, **info))
            if not timed:
                print(results[-1], flush=True)
        elapsed = time.perf_counter() - start
        result = dict(
            settings=vars(args),
            steps=len(durations),
            wall_s=elapsed,
            steps_per_s=len(durations) / sum(durations),
            including_reset_per_s=len(durations) / elapsed,
            step_ms_p50_p95=(1000 * np.percentile(durations, [50, 95])).tolist(),
            reset_ms_p50_p95=(1000 * np.percentile(resets, [50, 95])).tolist(),
        )
        print(json.dumps(result, default=str, indent=2))
        if args.output:
            args.output.write_text(
                json.dumps(dict(**result, episodes=results), default=str, indent=2) + "\n"
            )
    except KeyboardInterrupt:
        print("Показ остановлен")
    finally:
        env.close()


if __name__ == "__main__":
    main()
