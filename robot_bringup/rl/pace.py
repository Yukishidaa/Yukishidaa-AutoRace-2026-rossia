"""Small residual policy for the 2D PPO. All commands go through Track2D.step."""

import numpy as np
from track2d import transform

# Relative speed and outward yaw increment (rad/s).
ACTIONS = np.array(
    [
        (1, 0),
        (0.90, 0.045),
        (0.80, 0.08),
        (0.67, 0.14),
        (0.48, 0.22),
        (0.25, 0.32),
        (0.08, 0.38),
        (0, 0.48),
    ]
)


class Pace:
    def __init__(self, path):
        self.reset()
        with np.load(path) as data:
            self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(3)]

    def reset(self):
        self.pivot = 0
        self.failures = 0
        self.travel = 0.0

    def choose(self, x, y, brake):
        h = np.array([x * 4, abs(y) * 6, int(brake)])
        for w, b in self.layers[:-1]:
            h = np.tanh(w @ h + b)
        w, b = self.layers[-1]
        return int(np.argmax(w @ h + b))

    def action(self, env, command):
        if env.count == 0:
            self.reset()
        # Do not let short, unsuccessful pivots restart the retry budget forever.
        self.travel += abs(env.applied[0]) * 0.1
        if self.travel >= 0.05:
            self.travel = self.failures = 0
        if env.reason.startswith("braking_"):
            self.failures += 1
        if self.failures >= 12:
            return np.array([-1.0, 0.0], dtype=np.float32)
        if env.reason == "braking_obstacle":
            self.pivot = 8
        if not len(env.points):
            return command
        local = transform(env.points - env.pose[:2], (0, 0, -env.pose[2]))
        front = local[(local[:, 0] > 0.045) & (local[:, 0] < 0.52) & (abs(local[:, 1]) < 0.22)]
        if not len(front):
            return command
        x, y = front[np.argmin(front[:, 0] + 2 * abs(front[:, 1]))]
        brake = self.pivot > 0 and abs(y) < 0.139
        self.pivot = self.pivot - 1 if brake else 0
        ratio, delta = ACTIONS[self.choose(x, y, brake)]
        v = (command[0] + 1) * 0.5 * ratio
        w = (0 if brake else command[1]) - np.sign(y) * delta / 0.8
        return np.clip([2 * v - 1, w], -1, 1).astype(np.float32)
