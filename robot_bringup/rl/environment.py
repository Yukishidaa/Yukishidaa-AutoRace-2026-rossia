"""Gymnasium environment for a single isolated ROS 2 / Gazebo AutoRace world."""

import math
import time

import cv2
import gymnasium as gym
import numpy as np

from bootstrap import ROOT
from features import frame, lidar, protect, sections
from judge import Judge, ROUTES
from simulator import Simulator
from unet_masks import load_model, segment
from referee_console.sim_track_control import LIGHT_XY, LIGHT_YAW, LIGHT_Z, GATE_POSE
from robocar_controller.lane_geometry import CameraGround
from robocar_controller.mppi_geometry import corridor_grid, transform, yaw
from robocar_controller.local_road import LocalRoad
from robocar_controller.gate import CameraGate
from robocar_controller.finish import Finish
from robocar_controller.traffic_light import StartTrafficLight


class AutoRaceEnv(gym.Env):
    # Gazebo sensor noise is not seeded by Gymnasium.
    spec = gym.envs.registration.EnvSpec(
        "AutoRace-v0", entry_point="environment:AutoRaceEnv", nondeterministic=True
    )
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 10}

    def __init__(
        self,
        folder,
        stage="straight",
        max_steps=200,
        speed=0.12,
        render_mode=None,
        domain=87,
        layout="random",
    ):
        super().__init__()
        if (
            stage not in ROUTES
            or not 0 < speed <= 0.22
            or max_steps < 1
            or layout not in ("random", "original", "mirrored", "single", "blocked")
            or render_mode not in (None, "human", "rgb_array")
        ):
            raise ValueError("Invalid environment settings")
        self.stage, self.speed, self.layout = stage, speed, layout
        self.max_steps, self.render_mode = max_steps, render_mode
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (232,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.sim = Simulator(folder, render_mode == "human", domain)
        self.judge = Judge()
        self.hull = self.judge.hull + np.sign(self.judge.hull) * 0.012
        self.road = LocalRoad()
        cv2.setNumThreads(1)
        self.model = load_model(ROOT / "mvp/road_unet_v2.pt")
        self.camera = CameraGround(
            640, 480, 320 / math.tan(math.radians(57.5)), 0.103, 0.20, 0.065, -0.00567
        )
        self.done = True
        self.closed = False
        self.update_pause = False

    def _layout(self):
        random = self.layout == "random"
        flip = self.np_random.integers(2) if random else self.layout == "mirrored"
        side = -1 if flip else 1
        blocks = [
            (x, 1.72 + side * y, 0.0) for x, y in [(-0.19, -0.188), (-0.68, 0.188), (-1.17, -0.188)]
        ]
        if random:
            blocks = [
                (
                    x + self.np_random.uniform(-0.04, 0.04),
                    y + self.np_random.uniform(-0.015, 0.015),
                    self.np_random.uniform(-0.1, 0.1),
                )
                for x, y, _ in blocks
            ]
        elif self.layout == "single":
            blocks[1:] = [(3.0, 3.0, 0.0), (3.0, 4.0, 0.0)]
        elif self.layout == "blocked":
            blocks = [(-0.22, y, 0.0) for y in (1.54, 1.72, 1.90)]
        self._place_blocks(blocks)
        self.blocked = self.layout == "blocked"
        self.block_wait = 0

    def _place_blocks(self, blocks):
        for i, (x, y, a) in enumerate(blocks, 1):
            self.sim.place(f"work_block_{i}", x, y, 0.0, a)
        self.blocks = blocks

    def _light(self, color):
        for name, z in LIGHT_Z.items():
            self.sim.place("light_" + name, *LIGHT_XY, z if name == color else -1.0, LIGHT_YAW)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.closed:
            raise RuntimeError("Environment closed")
        if self.sim.process is None:
            self.sim.start()
        self.done = True
        self.update_pause = False
        for _ in range(6):
            state = self.sim.advance((0.0, 0.0))
            twist = state["odom"][1].twist
            if abs(twist.linear.x) < 0.001 and abs(twist.angular.z) < 0.005:
                break
        else:
            raise RuntimeError("Stop before reset failed")
        self._layout()
        x, y = ROUTES[self.stage][0]
        angle = math.pi if self.stage == "blocks" else 0.0
        if self.stage != "lap":
            y += self.np_random.uniform(-0.018, 0.018)
            angle += self.np_random.uniform(-0.05, 0.05)
        else:
            self._light("red")
            self.sim.place("gate_boom", *GATE_POSE)
        self.sim.place("robocar", x, y, 0.043, angle)
        self.road.reset()
        self.light, self.gate, self.finish = StartTrafficLight(), CameraGate(fast=True), Finish()
        self.count = self.wait_gate = self.still = self.lost = 0
        self.green_requested = False
        self.total = self.reward = 0.0
        self.applied = self.request = (0.0, 0.0)
        self.reason = "reset"
        self.base = None
        self.history = None
        for _ in range(4):
            state = self.sim.advance((0.0, 0.0))
        if math.dist(state["truth"][1][:2], (x, y)) > 0.03:
            raise RuntimeError("World failed to reset robot")
        self.judge.reset(self.stage, self.blocks, state["truth"][1])
        obs = self._observe(state)
        if self.grid is None:
            raise RuntimeError("No valid road at spawn")
        self.done = False
        return obs, {"stage": self.stage}

    def _observe(self, state):
        self.state = state
        odom = state["odom"][1]
        p = odom.pose
        raw = np.array([p.position.x, p.position.y, yaw(p.orientation)])
        if self.base is None:
            self.base = raw
        self.pose = np.r_[
            transform(raw[:2] - self.base[:2], (0.0, 0.0, -self.base[2])), raw[2] - self.base[2]
        ]
        self.velocity = (odom.twist.linear.x, odom.twist.angular.z)
        stamp, image, received = state["rgb"]
        if image.pixel_format_type != 3 or (image.width, image.height, image.step) != (
            640,
            480,
            1920,
        ):
            raise ValueError("invalid_camera")
        rgb = np.frombuffer(image.data, np.uint8).reshape(480, 640, 3)
        self.image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        self.mask = segment(self.model, self.image)
        if self.stage == "lap":
            self.light.update(self.image)
            self.gate.update(self.image, stamp)
            self.finish.advance(self.pose)
            self.finish.observe(self.image, stamp, self.pose)
        self.sectors, self.points = lidar(state["scan"][1], self.pose)
        result = self.road.update(self.mask, self.camera, self.pose, stamp, received)
        self.origin = self.pose[:2] - 1.5
        self.grid = self.path = None
        if result is not None:
            self.path, polygon = result
            self.grid = corridor_grid(polygon, self.origin, 0.02, 150)
        self.widths = sections(self.path, self.pose, self.grid, self.origin)
        current = frame(self.sectors, self.widths, self.velocity, self.applied)
        obs = np.r_[current if self.history is None else self.history, current]
        self.history = current
        return obs

    def _mission(self):
        if self.blocked and self.block_wait >= 20:
            # The judge clears the road after two seconds at rest in front of it.
            self._place_blocks([(3.0, 3.0 + i, 0.0) for i in range(3)])
            self.judge.blocks = []
            self.blocked = False
        if self.stage == "lap":
            if self.count >= 6 and not self.green_requested and self.light.color == "red":
                self.green_requested = True
                self._light("green")
            if not self.light.green_latched:
                return "red"
            if self.gate.hold:
                self.wait_gate += 1
                if self.wait_gate == 40:
                    self.sim.place("gate_boom", *GATE_POSE, roll=-math.pi / 2)
                return "gate"
            if self.finish.done:
                return "finish"
        return ""

    def pause_for_update(self):
        # No movement while gradients are computed. If observations expire,
        # truncate on the next step rather than executing the stale action.
        self.sim.send((0.0, 0.0))
        self.update_pause = True

    def _stop(self, reason):
        self.sim.send((0.0, 0.0))
        self.done = True
        self.applied = (0.0, 0.0)
        return (
            np.r_[self.history, self.history],
            0.0,
            False,
            True,
            {"reason": reason, "applied": self.applied, "request": self.request, "technical": True},
        )

    def step(self, action):
        if self.done:
            raise gym.error.ResetNeeded("Call reset before step")
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            self._stop("invalid_action")
            raise ValueError("Invalid action")
        self.request = ((float(action[0]) + 1) * self.speed / 2, float(action[1]) * 0.8)
        self.sim.executor.spin_once(timeout_sec=0.0)
        paused, self.update_pause = self.update_pause, False
        now = time.monotonic()
        for key in ("scan", "odom", "rgb"):
            stamp, _, received = self.state[key]
            if now - received > 0.4 or not 0 <= self.sim.ns - stamp <= 400_000_000:
                obs, reward, terminated, truncated, info = self._stop(key + "_stale")
                if paused and self.sim.latest["clock"][0] == self.sim.ns:
                    info.update(technical=False, result="update_pause", progress=self.judge.best)
                return obs, reward, terminated, truncated, info
        v, w, self.reason = protect(
            self.request,
            self.velocity,
            self.pose,
            self.hull,
            self.points,
            self.grid,
            self.origin,
            (self.sim.ns - self.state["scan"][0]) * 1e-9,
            self._mission(),
            self.sim.emergency,
        )
        self.applied = v, w
        try:
            state = self.sim.advance(self.applied)
            obs = self._observe(state)
        except (ValueError, RuntimeError) as error:
            return self._stop(str(error))
        self.count += 1
        # Retain paused sensing while the road is occluded. Never coast on
        # the previous action. Limit unconfirmed lane loss to one simulated second.
        self.lost = self.lost + 1 if self.grid is None and self.reason != "blocked" else 0
        if self.grid is None:
            self.sim.send((0.0, 0.0))
        if self.blocked:
            waiting = self.reason in ("blocked", "lane_lost") and abs(self.velocity[0]) < 0.005
            self.block_wait = self.block_wait + 1 if waiting else 0
        self.still = (
            self.still + 1 if self.finish.done and max(map(abs, self.velocity)) < 0.005 else 0
        )
        self.reward, result = self.judge.score(
            state["truth"][1],
            self.applied,
            "blocked" if self.block_wait and self.blocked else self.reason,
            self.still >= 30,
        )
        if self.lost >= 10 and not result:
            self.reward, result = -1.0, "lane_lost"
        self.total += self.reward
        terminated = bool(result)
        truncated = not terminated and self.count >= self.max_steps
        self.done = terminated or truncated
        if self.done:
            self.sim.send((0.0, 0.0))
        if self.render_mode == "human":
            self.render()
        return (
            obs,
            self.reward,
            terminated,
            truncated,
            dict(
                reason=self.reason,
                result=result,
                request=self.request,
                applied=self.applied,
                progress=self.judge.best,
            ),
        )

    def render(self):
        from viewer import draw

        display = draw(self)
        self.render_image = display
        if self.render_mode == "human":
            cv2.imshow("AutoRace | Gymnasium", display)
            if cv2.waitKey(1) & 255 == 27:
                raise KeyboardInterrupt
        else:
            return cv2.cvtColor(display, cv2.COLOR_BGR2RGB)

    def close(self):
        if not self.closed:
            self.closed = True
            if self.render_mode == "human":
                cv2.destroyAllWindows()
            self.sim.close()
