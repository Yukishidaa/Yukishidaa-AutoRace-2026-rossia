"""Short-lived observations of actual paint. Never insert inferred edges."""
from collections import deque
import math

import numpy as np

from .lane_geometry import Boundary
from .mppi_geometry import transform


class LaneMemory:
    def __init__(self):
        self.frames = deque(maxlen=24)

    def store(self, boundaries, pose, stamp, received, far):
        if any(b is None or b.samples is None or b.residual > .025 for b in boundaries):
            return
        points = []
        for b in boundaries:
            samples = b.samples[b.samples[:, 0] <= far]
            if len(samples) < 6 or not np.isfinite(samples).all():
                return
            points.append(transform(samples, pose))
        self.frames.append((pose, stamp, received, points))

    def predict(self, pose, stamp, received):
        # Reproject recent points into the optical frame's capture pose.
        clouds = [[], []]
        for origin, then, arrival, points in self.frames:
            if (not 0 < stamp - then <= 2_000_000_000 or not 0 <= received - arrival <= 2.5
                    or math.dist(pose[:2], origin[:2]) > .25):
                continue
            for cloud, samples in zip(clouds, points):
                cloud.append(transform(samples - pose[:2], (0., 0., -pose[2])))
        return tuple(self.fit(cloud) for cloud in clouds)

    @staticmethod
    def fit(cloud):
        if len(cloud) < 2:
            return None
        points = np.vstack(cloud)
        points = points[(points[:, 0] > .06) & (points[:, 0] < .85)]
        if len(points) < 12:
            return None
        # Equal weight per longitudinal bin, independent of frame rate.
        bins = np.floor(points[:, 0] / .035).astype(int)
        ids = np.unique(bins)
        if len(ids) < 7 or np.max(np.diff(ids)) > 4:
            return None
        samples = np.array([np.median(points[bins == i], axis=0) for i in ids])
        x, y = samples.T
        coeff = np.polyfit(x, y, 2)
        error = np.quantile(np.abs(np.polyval(coeff, points[:, 0]) - points[:, 1]), .9)
        if error > .035:
            return None
        return Boundary(coeff, x[0], x[-1], len(x), float(error), samples)
