"""Simulation-only lane shaping. Never changes the observation or applied action."""

import cv2
import numpy as np
from track2d import transform

CELL = 0.02
RESERVE = 0.06


def clearance(field, hull, origin):
    """Minimum raster gap from the occupied footprint cells to the road edge."""
    vertices = np.floor((hull - origin) / CELL).astype(np.int32)
    lo = vertices.min(axis=0)
    hi = vertices.max(axis=0)
    if np.any(lo < 0) or np.any(hi >= field.shape[::-1]):
        return 0.0
    local = np.zeros((hi[1] - lo[1] + 1, hi[0] - lo[0] + 1), np.uint8)
    cv2.fillConvexPoly(local, vertices - lo, 1)
    crop = field[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
    return max(0.0, (cv2.minMaxLoc(crop, mask=local)[0] - 1) * CELL)


def return_window(s, positions):
    # Wait for the tail to clear. Do not pull toward a closely following block.
    i = np.searchsorted(positions, s, side="right")
    return bool(
        i
        and 0.32 <= s - positions[i - 1] <= 1.15
        and (i == len(positions) or positions[i] - s > 0.55)
    )


def shaping(margin, offset, active, gain):
    risk = max(0.0, 1 - margin / RESERVE)
    penalty = 0.09 * risk * risk
    if active:
        # Only reward centering while advancing and with adequate body clearance.
        penalty += 0.055 * min(1.0, offset / 0.14)
        if margin >= RESERVE:
            penalty -= 1.5 * min(0.012, max(0.0, gain)) * max(0.0, 1 - offset / 0.08)
    return -penalty


class LaneReward:
    def __init__(self, env, positions):
        self.field = cv2.distanceTransform(
            (env.grid == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        self.origin = env.origin
        self.hull = env.hull
        self.positions = positions
        self.route = env.route.astype(np.float32)

    def measures(self, pose, s):
        margin = clearance(self.field, transform(self.hull, pose), self.origin)
        active = return_window(s, self.positions)
        error = abs(cv2.pointPolygonTest(self.route, tuple(pose[:2]), True)) if active else 0.0
        return margin, error, active
