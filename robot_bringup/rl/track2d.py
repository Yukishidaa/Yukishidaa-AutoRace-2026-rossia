"""Standalone Gymnasium track. No ROS, Gazebo or policy required."""

import json
import math
from types import SimpleNamespace
import sys

import cv2
import gymnasium as gym
import numpy as np
import yaml

from bootstrap import ROOT

sys.path.insert(0, str(ROOT / "robocar_controller"))
from robocar_controller.mppi_geometry import transform, footprint_in_grid, route_samples
from technical import technical_circuit, validate_road
from features import sections, lidar, frame, protect

PHI = np.linspace(0, math.tau, 720)
RAYS = np.column_stack((np.cos(PHI), np.sin(PHI)))
BOX = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [0.0425, 0.09]
COURSES = ("oval", "single_s", "double_s")
STAGES = ("straight", "turn", "blocks", "lap")
RANDOM_BLOCKS = ("single_random", "pair_random")
LAYOUTS = (*RANDOM_BLOCKS, "random", "original", "mirrored", "single", "blocked", "empty")


def circuit(rng, extension=0.0):
    # Two tangential semicircles and a smooth chicane on the return straight.
    a, b = rng.uniform(1.15, 1.45), rng.uniform(0.65, 0.86)
    a += extension
    x = np.linspace(-a, a, 120, endpoint=False)
    t = np.linspace(-np.pi / 2, np.pi / 2, 100, endpoint=False)
    bend = rng.uniform(-0.25, 0.25) * np.cos(np.pi * x / (2 * a)) ** 2
    route = np.vstack(
        (
            np.c_[x, 0 * x - b],
            np.c_[a + b * np.cos(t), b * np.sin(t)],
            np.c_[-x, b + bend],
            np.c_[-a - b * np.cos(t), -b * np.sin(t)],
            [-a, -b],
        )
    )
    route[:, 1] *= rng.choice([-1, 1])
    return route_samples(route, 0.012), a


def scan_blocks(pose, blocks):
    origin = transform(np.array([[-0.13, 0.0]]), pose)[0]
    ranges = np.full(720, np.inf)
    for x, y, angle in blocks:
        delta = transform(origin - [x, y], (0, 0, -angle))
        rays = transform(RAYS, (0, 0, pose[2] - angle))
        # Ray / oriented rectangle intersection in the block frame.
        rays[np.abs(rays) < 1e-12] = 1e-12
        u, v = (BOX[0] - delta) / rays, (BOX[2] - delta) / rays
        near = np.minimum(u, v).max(axis=1)
        far = np.maximum(u, v).min(axis=1)
        np.minimum(ranges, np.where((near >= 0) & (near <= far), near, np.inf), out=ranges)
    return lidar(
        SimpleNamespace(
            ranges=ranges, range_min=0.01, range_max=12, angle_min=-np.pi, angle_step=math.tau / 719
        ),
        pose,
    )


class Track2D(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        stage="lap",
        max_steps=1500,
        speed=0.12,
        render_mode=None,
        layout="random",
        noise=0.0,
        pace=1,
        render_stride=1,
        course="oval",
        trace_dir=None,
        tight_pair=False,
    ):
        super().__init__()
        if (
            (layout in RANDOM_BLOCKS and stage != "blocks")
            or course not in COURSES
            or (course != "oval" and (stage != "lap" or layout != "empty"))
            or stage not in STAGES
            or layout not in LAYOUTS
            or max_steps < 1
            or not 0 < speed <= 0.22
            or render_mode not in (None, "human", "rgb_array")
            or not 0 <= noise <= 0.05
            or render_stride < 1
            or pace < 0
        ):
            raise ValueError("Invalid 2D configuration")
        self.trace_dir = trace_dir
        self.course = course
        self.render_stride = render_stride
        self.stage, self.layout, self.speed, self.max_steps = stage, layout, speed, max_steps
        if tight_pair and layout != "pair_random":
            raise ValueError("tight_pair requires pair_random")
        self.pair_gap = (0.45, 0.70) if tight_pair else (0.72, 1.00)
        self.noise, self.render_mode, self.pace = noise, render_mode, pace
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (232,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        cfg = yaml.safe_load((ROOT / "robocar_controller/config/mppi.yaml").read_text())
        self.hull = np.array(
            json.loads(cfg["local_costmap"]["local_costmap"]["ros__parameters"]["footprint"])
        )
        self.guard_hull = self.hull + np.sign(self.hull) * 0.012
        self.done = True
        self.episode = 0
        self.emergency = False
        self.panel = None
        self.display_mode = "Демонстрация"
        self.scores = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        self.episode += 1
        self.geometry = {}
        if self.course == "oval":
            self.route, a = circuit(rng, 0.40 if self.layout == "pair_random" else 0.0)
        else:
            self.route, self.geometry = technical_circuit(rng, self.course == "double_s")
            a = -self.route[0, 0]
        self.spacing = np.linalg.norm(np.diff(self.route, axis=0), axis=1).mean()
        self.length = (len(self.route) - 1) * self.spacing
        self.width = rng.uniform(0.62, 0.68)
        half = max(150, math.ceil((abs(self.route).max() + 1.0) / 0.02)) if self.geometry else 150
        self.origin = np.full(2, -half * 0.02)
        self.grid = np.full((2 * half, 2 * half), 100, np.uint8)
        cv2.polylines(
            self.grid,
            [np.floor((self.route - self.origin) / 0.02).astype(np.int32)],
            True,
            0,
            int(self.width / 0.02) - 2,
        )
        if self.geometry:
            validate_road(self)
        self.start = 2 * a - 0.42 if self.stage == "turn" else 0.18
        self.goal = dict(
            straight=1.1, turn=self.length / 2 - 2 * a + 0.8, blocks=1.85, lap=self.length
        )[self.stage]
        if self.layout == "pair_random":
            self.goal = 2.55
        self.pose = self.at(self.start, rng.uniform(-0.018, 0.018))
        self.pose[2] += rng.uniform(-0.05, 0.05)
        self.blocks = []
        if self.stage in ("blocks", "lap") and self.layout != "empty":
            if self.layout in RANDOM_BLOCKS:
                self.side = int(rng.choice([-1, 1]))
                distance = rng.uniform(0.58, 0.98)
                for i in range(2 if self.layout == "pair_random" else 1):
                    if i:
                        distance += rng.uniform(*self.pair_gap)
                    block = self.at(
                        self.start + distance, self.side * (-1) ** i * rng.uniform(0.135, 0.195)
                    )
                    block[2] += rng.uniform(-0.12, 0.12)
                    self.blocks.append(block)
                self.back_edges = [transform(BOX, b)[:, 0].max() for b in self.blocks]
                self.passed = 0
                self.stalled = self.brakes = 0
                self.cleared = False
                self.record = []
            elif self.layout == "blocked":
                self.blocks = [self.at(self.start + 0.45, y) for y in (-0.18, 0, 0.18)]
            else:
                flip = (
                    rng.choice([-1, 1])
                    if self.layout == "random"
                    else (-1 if self.layout == "mirrored" else 1)
                )
                for i in range(1 if self.layout == "single" else 3):
                    s, y = 0.54 + i * 0.52, flip * (-1) ** i * 0.19
                    if self.layout == "random":
                        s += rng.uniform(-0.04, 0.04)
                        y += rng.uniform(-0.012, 0.012)
                    block = self.at(self.start + s, y)
                    if self.layout == "random":
                        block[2] += rng.uniform(-0.09, 0.09)
                    self.blocks.append(block)
        self.count = self.wait = self.progress = self.best = self.reward = self.total = 0
        self.velocity = self.applied = self.request = (0.0, 0.0)
        self.done = False
        self.reason = "reset"
        self.result = ""
        self.trace = [self.pose[:2].copy()]
        self.history = None
        obs = self.observe()
        return obs, {"stage": self.stage}

    def at(self, s, offset=0):
        i = int(s / self.spacing) % (len(self.route) - 1)
        p, q = self.route[i : i + 2]
        t = math.atan2(*(q - p)[::-1])
        return np.array([p[0] - offset * math.sin(t), p[1] + offset * math.cos(t), t])

    def observe(self):
        # Project onto the nearest segment and unwrap the lap seam.
        n = len(self.route) - 1
        delta = self.route[:-1] - self.pose[:2]
        i = np.argmin(np.einsum("ij,ij->i", delta, delta))
        tangent = self.route[i + 1] - self.route[i - 1 if i else n - 1]
        tangent /= np.linalg.norm(tangent)
        s = i * self.spacing - delta[i] @ tangent
        self.progress += (
            s - self.start - self.progress + self.length / 2
        ) % self.length - self.length / 2
        path = self.route[(i + np.arange(62)) % n].copy()
        path[0] = self.route[i] - (delta[i] @ tangent) * tangent
        self.widths = sections(path, self.pose, self.grid, self.origin)
        if self.noise:
            self.widths[:, 1] += self.np_random.normal(0, self.noise) * self.widths[:, 4]
        sectors, self.points = scan_blocks(self.pose, self.blocks)
        current = frame(sectors, self.widths, self.velocity, self.applied)
        obs = np.concatenate((current if self.history is None else self.history, current))
        self.history = current
        return obs

    def step(self, action):
        if self.done:
            raise gym.error.ResetNeeded("Call reset before step")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("Invalid action")
        self.request = ((float(action[0]) + 1) * self.speed / 2, float(action[1]) * 0.8)
        prev = self.applied
        v, w, self.reason = protect(
            self.request,
            self.velocity,
            self.pose,
            self.guard_hull,
            self.points,
            self.grid,
            self.origin,
            0.0,
            "",
            self.emergency,
        )
        self.applied = (v, w)
        # Exact constant-twist integration for 100 ms about the drive axle.
        half = w * 0.05
        distance = v * 0.1 * (math.sin(half) / half if half else 1.0)
        angle = self.pose[2] + half
        self.pose += [distance * math.cos(angle), distance * math.sin(angle), 2 * half]
        self.velocity = self.applied
        self.count += 1
        self.trace.append(self.pose[:2].copy())
        self.wait = self.wait + 1 if self.reason == "blocked" else 0
        if self.layout == "blocked" and self.wait == 20:
            self.blocks = []
        obs = self.observe()
        gain = max(0.0, self.progress - self.best)
        self.best = max(self.progress, self.best)
        hull = transform(self.hull, self.pose)
        self.reward = 10 * gain - 0.004 - 0.04 * abs(v - prev[0]) - 0.015 * abs(w - prev[1])
        if self.reason.startswith("braking_"):
            self.reward -= 0.12
        if self.reason in ("blocked", "emergency_stop"):
            self.reward = 0.0
        scored = self.layout in RANDOM_BLOCKS
        if scored:
            self.brakes += int(self.reason.startswith("braking_"))
            self.stalled = self.stalled + 1 if self.reason.startswith("braking_") else 0
            # Simulator-only scoring. Penalize projected lateral overlap on approach.
            index = min(self.passed, len(self.blocks) - 1)
            block = self.blocks[index]
            dx = block[0] - self.pose[0]
            if -0.21 < dx < 0.55:
                projected_y = self.pose[1] + max(0.0, dx) * math.sin(self.pose[2])
                clearance = self.side * (-1) ** index * (block[1] - projected_y)
                self.reward -= 0.14 * min(1.0, max(0.0, (0.24 - clearance) / 0.16))
            if not self.cleared and hull[:, 0].min() > self.back_edges[index]:
                self.passed += 1
                self.cleared = self.passed == len(self.blocks)
                self.reward += 4.0
            if self.cleared:
                self.reward -= 0.04 * min(1.0, abs(self.pose[1] - self.route[0, 1]) / 0.16)
            if self.trace_dir is not None:
                self.record.append((*self.pose, v, w, int(self.reason.startswith("braking_"))))
        if not footprint_in_grid(hull, self.grid, self.origin, 0.02):
            self.reward, self.result = -10.0, "outside"
        elif any(
            cv2.intersectConvexConvex(
                hull.astype(np.float32), transform(BOX, b).astype(np.float32)
            )[0]
            > 0
            for b in self.blocks
        ):
            self.reward, self.result = -10.0, "collision"
        elif scored and self.stalled >= 20:
            self.reward, self.result = -3.0, "stalled"
        elif self.best >= self.goal - 0.03:
            self.reward, self.result = 5.0, "success"
        self.total += self.reward
        terminated = bool(self.result)
        truncated = not terminated and self.count >= self.max_steps
        if truncated:
            self.result = "timeout"
        self.done = terminated or truncated
        if self.done:
            self.scores = (self.scores + [self.total])[-40:]
            if scored and self.trace_dir is not None:
                np.savez_compressed(
                    self.trace_dir / f"episode-{self.episode:04}.npz",
                    states=self.record,
                    block=self.blocks[0],
                    blocks=self.blocks,
                    passed=self.passed,
                    start=self.at(self.start),
                    width=self.width,
                    goal=self.goal,
                    result=self.result,
                    score=self.total,
                    cleared=self.cleared,
                    brakes=self.brakes,
                    side=self.side,
                )
        if self.render_mode == "human" and (
            self.pace or self.count % self.render_stride == 0 or self.done or self.count == 1
        ):
            self.render()
        return (
            obs,
            float(self.reward),
            terminated,
            truncated,
            dict(
                reason=self.reason,
                result=self.result,
                request=self.request,
                applied=self.applied,
                progress=float(self.best),
            ),
        )

    def render(self):
        if self.panel is None:
            from panel2d import Panel

            self.panel = Panel(self)
        return self.panel.draw(self)

    def close(self):
        if self.panel:
            self.panel.close()
            self.panel = None
