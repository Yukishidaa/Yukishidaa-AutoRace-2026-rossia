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


def paint_fragments(mask, top, camera):
    """Project short components individually, without bridging the gap in pixels."""
    import cv2
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    points = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < 10 or h >= 24 or w > camera.width * .15:
            continue
        for row in range(y, y+h, 2):
            cols = np.flatnonzero(labels[row, x:x+w] == label)
            if len(cols) < 2:
                continue
            p = camera.project(x + float(np.median(cols)), top + row)
            if p is not None and .1 < p[0] < 1.1:
                points.append(p)
                if len(points) > 256:  # Bound pairwise matching on noisy masks.
                    return np.empty((0, 2))
    return np.asarray(points, dtype=float).reshape(-1, 2)


class FragmentMemory:
    """Only corroborate fresh paint. Stored points cannot independently steer."""
    def __init__(self):
        self.frames = deque(maxlen=8)

    def update(self, fragments, pose, stamp, received):
        if self.frames and stamp <= self.frames[-1][1]:
            return (None, None)
        confirmed = []
        for index, current in enumerate(fragments):
            support = np.zeros(len(current), dtype=bool)
            for origin, then, arrival, clouds in self.frames:
                if (stamp - then > 700_000_000 or not 0 <= received-arrival <= 1.
                        or math.dist(origin[:2], pose[:2]) > .12):
                    continue
                old = transform(clouds[index] - pose[:2], (0., 0., -pose[2]))
                if len(old):
                    support |= np.any(np.sum((current[:, None] - old)**2, axis=2) < .035**2, axis=1)
            confirmed.append(current[support])
        self.frames.append((pose, stamp, received, tuple(transform(f, pose) for f in fragments)))
        return confirmed


def extend_edge(edge, fragments):
    """Follow a contiguous, tangent-consistent chain from a measured boundary."""
    if edge is None or edge.samples is None or fragments is None or edge.residual > .025:
        return None
    samples = [edge.samples[np.argmax(edge.samples[:, 0])]]
    slope = edge.slope(edge.far)
    for point in sorted(fragments, key=lambda p: p[0]):
        dx, dy = point - samples[-1]
        if dx < .018:
            continue
        if dx > .12:
            break
        if math.hypot(dx, dy) > .15 or abs(dy - slope * dx) > .035:
            continue
        samples.append(point)
        slope = (slope + dy / dx) / 2
    if len(samples) < 3 or samples[-1][0] - edge.far < .07:
        return None
    points = np.vstack((edge.samples, samples[1:]))
    x, y = points.T
    coeff = np.polyfit(x, y, 2)
    error = np.abs(np.polyval(coeff, x) - y)
    if error.max() > .035:
        return None
    return Boundary(coeff, edge.near, x[-1], len(x), float(np.median(error)), points)
