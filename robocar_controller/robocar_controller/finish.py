"""Recognize two staggered rows of paint and track their midline in odom."""

import math

import cv2
import numpy as np

from .lane_geometry import CameraGround


def checker_line(frame):
    """Return forward normal angle and signed range from the axle to the line."""
    h, w = frame.shape[:2]
    camera = CameraGround(w, h, w / (2 * math.tan(math.radians(57.5))),
                          .103, .20, .065, -.00567)
    top = h // 2
    hsv = cv2.cvtColor(frame[top:], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 165), (180, 65, 255))
    # Separate corners touching after rasterization.
    mask = cv2.erode(mask, np.ones((3, 5), np.uint8))
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=4)
    points = []
    for (x, y, width, height, area), (u, v) in zip(stats[1:], centers[1:]):
        if x == 0 or y == 0 or x + width >= w or y + height >= h - top:
            continue
        if area < .00020*w*h or area < .32*width*height:
            continue
        point = camera.project(u, v + top)
        if point and .12 < point[0] < .60 and abs(point[1]) < .34:
            points.append(point)
    points.sort(key=lambda p: p[1])
    for i in range(len(points)-3):
        group = np.array(points[i:i+4])
        # Every second white tile belongs to the same row. Fit the transverse
        # direction using both rows, then verify spacing and alternation.
        tangent = (group[2:] - group[:2]).mean(axis=0)
        if tangent[1] < .055 or abs(tangent[0]) > tangent[1]:
            continue
        tangent /= np.linalg.norm(tangent)
        normal = np.array([tangent[1], -tangent[0]])
        spacing = np.diff(group @ tangent)
        depth = group @ normal
        if not np.all((.035 < spacing) & (spacing < .075)):
            continue
        if np.max(abs(depth[2:] - depth[:2])) > .012:
            continue
        if not .022 < abs(depth[::2].mean() - depth[1::2].mean()) < .052:
            continue
        return math.atan2(normal[1], normal[0]), float(depth.mean())
    return None


class Finish:
    # Rear overhang 213 mm, half stripe 36 mm, plus localization margin.
    clearance = .28

    def __init__(self):
        self.start = None
        self.armed = False
        self.line = None
        self.done = False
        self.last = 0
        self.samples = []

    def advance(self, pose):
        x, y, _ = pose
        if self.start is None:
            self.start = (x, y)
        if math.dist(self.start, (x, y)) > 1.0:
            self.armed = True  # Leave the shared start/finish before detection.
        if self.line is not None:
            nx, ny, offset = self.line
            if nx*x + ny*y - offset >= self.clearance:
                self.done = True

    def observe(self, frame, stamp, pose):
        if not self.armed or self.line is not None or stamp <= self.last:
            return
        if stamp - self.last > 350_000_000:
            self.samples.clear()
        self.last = stamp
        detection = checker_line(frame)
        if detection is None:
            self.samples.clear()
            return
        x, y, heading = pose
        angle, distance = detection
        nx, ny = math.cos(heading + angle), math.sin(heading + angle)
        if self.samples:
            ax, ay, offset = self.samples[-1]
            if ax*nx + ay*ny < .985 or abs(offset - ax*x - ay*y - distance) > .035:
                self.samples.clear()
        self.samples.append((nx, ny, nx*x + ny*y + distance))
        if len(self.samples) >= 3:
            line = np.mean(self.samples, axis=0)
            self.line = line / np.linalg.norm(line[:2])
