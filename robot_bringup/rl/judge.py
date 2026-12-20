"""Simulation labels only. None of these coordinates enter the observations."""

import json
import xml.etree.ElementTree as ET
import numpy as np
import yaml
from bootstrap import ROOT
from measure_autorace_lap import WORLD, surface, CENTER, PIXELS_PER_M, Obstacle, signed_gap
from robocar_controller.mppi_geometry import route_progress, transform, footprint_in_grid

# Ordered control points for measuring forward progress, independent of the driver.
SOUTH = [(-1.42, -1.74), (1.25, -1.74), (1.69, -1.64), (2.0, -1.37), (2.1, -0.95)]
NORTH = [
    (2.1, 1.0),
    (1.95, 1.43),
    (1.62, 1.67),
    (1.3, 1.63),
    (0.9, 1.43),
    (0.55, 1.56),
    (0.2, 1.72),
    (-1.47, 1.72),
]
WEST = [(-1.94, 1.52), (-2.12, 1.12), (-2.12, 0.66), (-1.88, 0.18), (-1.43, 0.04)]
RETURN = [
    (0.43, 0.04),
    (0.88, -0.1),
    (1.04, -0.43),
    (0.87, -0.75),
    (0.5, -0.88),
    (-1.45, -0.88),
    (-1.87, -1.0),
    (-2.05, -1.34),
    (-1.9, -1.63),
    (-1.42, -1.74),
    (-1.07, -1.74),
]
ROUTES = {
    "straight": [(0.0, -1.74), (1.1, -1.74)],
    "turn": [(0.85, -1.74), *SOUTH[1:], (2.1, -0.25)],
    "blocks": [(0.30, 1.70), (-1.46, 1.72)],
    "lap": SOUTH + NORTH + WEST + RETURN,
}


class Judge:
    def __init__(self):
        cfg = yaml.safe_load((ROOT / "robocar_controller/config/mppi.yaml").read_text())
        self.hull = np.array(
            json.loads(cfg["local_costmap"]["local_costmap"]["ros__parameters"]["footprint"])
        )
        model = ET.parse(WORLD).find("world/model[@name='track_surface']/link")
        road = np.maximum.reduce(
            [
                surface(model.find(f"visual[@name='{name}']"))
                for name in ("asphalt", "accel_zone", "braking_zone", "white_tape", "yellow_tape")
            ]
        )
        self.grid = (road == 0).astype(np.uint8)

    def reset(self, stage, blocks, pose):
        self.route = np.array(ROUTES[stage])
        self.length = np.linalg.norm(np.diff(self.route, axis=0), axis=1).sum()
        self.blocks = [Obstacle(x, y, 0.085, 0.18, a).polygon() for x, y, a in blocks]
        self.stage = stage
        self.progress = self.best = route_progress(self.route[:3], pose[:2])
        self.previous = np.zeros(2)

    def score(self, pose, applied, reason, finish):
        # Only project onto nearby segments to avoid jumping across the lap seam.
        d = np.r_[0.0, np.linalg.norm(np.diff(self.route, axis=0), axis=1).cumsum()]
        start = max(0, np.searchsorted(d, self.progress - 0.30) - 1)
        end = np.searchsorted(d, self.progress + 0.30) + 1
        self.progress = float(d[start] + route_progress(self.route[start:end], pose[:2]))
        gain = max(0.0, self.progress - self.best)
        self.best = max(self.progress, self.best)
        hull = transform(self.hull, pose)
        outside = not footprint_in_grid(hull, self.grid, -CENTER / PIXELS_PER_M, 1 / PIXELS_PER_M)
        gap = min((signed_gap(hull, b) for b in self.blocks), default=10.0)
        change = np.abs(np.array(applied) - self.previous)
        self.previous = np.array(applied)
        if outside or gap <= 0.0:
            return -10.0, "outside" if outside else "collision"
        if (self.stage != "lap" and self.progress >= self.length - 0.03) or (
            self.stage == "lap" and finish and self.progress > self.length - 0.55
        ):
            return 5.0, "success"
        if reason in ("red", "gate", "emergency_stop", "blocked"):
            return 0.0, ""
        penalty = 0.12 if reason.startswith("braking_") else 0.0
        reward = 10 * gain - 0.004 - 0.04 * change[0] - 0.015 * change[1] - penalty
        return float(reward), ""
