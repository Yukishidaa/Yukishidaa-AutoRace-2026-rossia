"""Scripted or frozen policy actions. No optimizer or policy updates."""

import argparse
import signal
import json
from pathlib import Path
import time
import cv2
import numpy as np

from environment import AutoRaceEnv
from judge import ROUTES


def scripted(obs, step):
    # Pure geometric test signal from the observed path, no ground truth.
    sections = obs[-44:-4].reshape(8, 5)
    x, y, _, _, valid = sections[3]
    if not valid:
        return np.array([-1.0, 0.0], np.float32)
    throttle = 0.60 if step % 80 < 40 else 0.90
    return np.array([throttle, np.clip(0.25 * y / (x * x + y * y + 0.001), -0.6, 0.6)], np.float32)


def main():
    def terminate(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--policy", type=Path, help="Evaluate a trusted PPO checkpoint")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--stage", choices=list(ROUTES), default="straight")
    parser.add_argument("--domain", type=int, default=87)
    parser.add_argument("--layout", default="random")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.episodes, args.steps) < 1:
        parser.error("Expected positive episode and step counts")
    policy = None
    if args.policy:
        from stable_baselines3 import PPO

        policy = PPO.load(args.policy, device="cpu")
    args.folder.mkdir(parents=True, exist_ok=False)
    env = AutoRaceEnv(
        args.folder,
        args.stage,
        args.steps,
        render_mode="human" if args.gui else None,
        domain=args.domain,
        layout=args.layout,
    )
    if policy is not None:
        env.display_mode = "PPO  •  проверка весов"
    durations, resets, episodes = [], [], []
    try:
        # Exclude simulator startup, discovery and the initial model warmup.
        env.reset(seed=args.seed)
        for i in range(8):
            _, _, end, cut, _ = env.step([-1, 0])
            if end or cut:
                break
        start = time.perf_counter()
        for ep in range(args.episodes):
            tick = time.perf_counter()
            obs, _ = env.reset(seed=args.seed + ep)
            resets.append(time.perf_counter() - tick)
            assert env.observation_space.contains(obs)
            for i in range(args.steps):
                before = time.perf_counter()
                if policy is not None:
                    action, _ = policy.predict(obs, deterministic=True)
                else:
                    action = [0.65, 0.0] if args.layout == "blocked" else scripted(obs, i)
                obs, reward, end, cut, info = env.step(action)
                if args.layout == "blocked" and (i % 10 == 0 or end or cut):
                    print(i, info, "waiting", env.block_wait, "closed", env.blocked, flush=True)
                if info.get("technical"):
                    raise RuntimeError(info)
                durations.append(time.perf_counter() - before)
                assert env.observation_space.contains(obs) and np.isfinite(reward)
                if args.gui and (i % 5 == 0 or end or cut):
                    cv2.imwrite(str(args.folder / f"view-{ep}-{i:04}.jpg"), env.render_image)
                if end or cut:
                    break
            episodes.append(dict(steps=i + 1, score=env.total, **info))
            print(ep + 1, episodes[-1], flush=True)
        elapsed = time.perf_counter() - start
        result = dict(
            settings=vars(args),
            steps=len(durations),
            wall_s=elapsed,
            steps_per_s=len(durations) / sum(durations),
            including_reset_per_s=len(durations) / elapsed,
            step_ms_p50_p95=(1000 * np.percentile(durations, [50, 95])).tolist(),
            reset_s_p50_p95=np.percentile(resets, [50, 95]).tolist(),
            episodes=episodes,
        )
        data = json.dumps(result, default=str, indent=2)
        (args.folder / "result.json").write_text(data + "\n")
        print(data.split('"episodes": [')[0])
    finally:
        env.close()


if __name__ == "__main__":
    main()
