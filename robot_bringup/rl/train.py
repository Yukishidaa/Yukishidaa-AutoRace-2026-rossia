"""Opt-in PPO entry point. Merely importing this file never starts Gazebo or learning."""

import argparse
import json
from pathlib import Path
import signal
import time

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from track2d import RANDOM_BLOCKS, STAGES, Track2D


class Journal(BaseCallback):
    def __init__(self, stream):
        super().__init__()
        self.stream = stream

    def _on_rollout_start(self):
        if self.training_env.has_attr("pace"):
            step = self.num_timesteps
            total = self.locals["total_timesteps"]
            self.training_env.set_attr(
                "display_mode",
                f"PPO   /   обновлений {step // self.model.n_steps}   •   шаги {step + 1}–{step + self.model.n_steps} из {total}",
            )

    def _on_step(self):
        for info in self.locals["infos"]:
            if info.get("technical"):
                # Never silently collect a buffer full of broken transitions.
                raise RuntimeError(f"Technical interruption: {info['reason']}")
            if "episode" in info:
                print(
                    json.dumps(
                        dict(
                            step=self.num_timesteps,
                            result=info["result"],
                            progress=info["progress"],
                            **info["episode"],
                        )
                    ),
                    file=self.stream,
                    flush=True,
                )
        return True

    def _on_rollout_end(self):
        # World remains paused during gradient updates. Discard old drive commands.
        if self.training_env.has_attr("pause_for_update"):
            self.training_env.env_method("pause_for_update")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--train", action="store_true", required=True, help="Explicitly allow weight updates"
    )
    parser.add_argument("--sim", choices=["gazebo", "2d"], default="gazebo")
    parser.add_argument("--stage", choices=STAGES, default="straight")
    parser.add_argument(
        "--layout",
        choices=[*RANDOM_BLOCKS, "random", "single", "original", "mirrored", "blocked"],
        default="random",
    )
    parser.add_argument("--speed", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=10240)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--pace", type=int, choices=[0, 1, 2, 4, 8, 16], default=4)
    parser.add_argument("--render-stride", type=int, default=1)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--domain", type=int, default=87)
    args = parser.parse_args()
    if args.layout in RANDOM_BLOCKS and (args.sim != "2d" or args.stage != "blocks"):
        parser.error("Random obstacle layouts require --sim 2d --stage blocks")
    if args.steps < 1024 or args.steps % 1024:
        parser.error("Use a positive multiple of 1024 environment steps")
    args.folder.mkdir(parents=True, exist_ok=False)
    (args.folder / "run.json").write_text(json.dumps(vars(args), default=str, indent=2))
    limits = dict(straight=220, turn=450, blocks=450, lap=3600)
    settings = dict(
        stage=args.stage,
        max_steps=limits[args.stage],
        speed=args.speed,
        render_mode="human" if args.gui else None,
        layout=args.layout,
    )
    if args.sim == "2d":
        env = Monitor(
            Track2D(
                **settings,
                trace_dir=args.folder if args.layout in RANDOM_BLOCKS else None,
                pace=args.pace,
                render_stride=args.render_stride,
            )
        )
    else:
        from environment import AutoRaceEnv

        env = Monitor(AutoRaceEnv(args.folder, domain=args.domain, **settings))
    env.unwrapped.display_mode = "PPO  •  сбор для обучения"
    model = None

    def stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        if args.resume:
            model = PPO.load(args.resume, env=env, device="cpu", seed=args.seed)
        else:
            model = PPO(
                "MlpPolicy",
                env,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
                n_steps=1024,
                batch_size=64,
                n_epochs=4,
                learning_rate=0.0003,
                gamma=0.995,
                gae_lambda=0.95,
                clip_range=0.2,
                device="cpu",
                seed=args.seed,
                verbose=1,
            )
        if not args.resume:
            model.save(args.folder / "initial")
        with (args.folder / "episodes.jsonl").open("w") as stream:
            callbacks = [
                Journal(stream),
                CheckpointCallback(10240, str(args.folder), name_prefix="policy"),
            ]
            start = time.monotonic()
            model.learn(
                total_timesteps=args.steps, callback=callbacks, reset_num_timesteps=not args.resume
            )
            print("Seconds including startup and updates:", time.monotonic() - start)
        model.save(args.folder / "final")
    except KeyboardInterrupt:
        if model is not None:
            model.save(args.folder / "interrupted")
        raise
    finally:
        env.close()


if __name__ == "__main__":
    main()
