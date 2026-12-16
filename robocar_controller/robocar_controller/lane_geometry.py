"""Extract road boundaries and a ground-plane center path from a camera image."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np


@dataclass
class Boundary:
    coefficients: np.ndarray
    near: float
    far: float
    rows: int
    residual: float
    samples: Optional[np.ndarray] = None

    def lateral(self, forward: float) -> float:
        return float(np.polyval(self.coefficients, forward))

    def slope(self, forward: float) -> float:
        return float(np.polyval(np.polyder(self.coefficients), forward))


@dataclass
class CameraGround:
    width: int
    height: int
    focal: float
    camera_height: float
    pitch: float
    forward_offset: float
    lateral_offset: float

    def project(self, column: float, row: float) -> Optional[tuple[float, float]]:
        q = (row - self.height / 2.0) / self.focal
        denominator = math.sin(self.pitch) + q * math.cos(self.pitch)
        if denominator <= 0.08:
            return None
        ray_length = self.camera_height / denominator
        forward = self.forward_offset + ray_length * (
            math.cos(self.pitch) - q * math.sin(self.pitch)
        )
        lateral = self.lateral_offset - ray_length * (column - self.width / 2.0) / self.focal
        return forward, lateral

    def to_pixel(self, forward: float, lateral: float) -> tuple[int, int]:
        x = forward - self.forward_offset
        q = (self.camera_height * math.cos(self.pitch) - x * math.sin(self.pitch)) / (
            x * math.cos(self.pitch) + self.camera_height * math.sin(self.pitch)
        )
        ray_length = self.camera_height / (math.sin(self.pitch) + q * math.cos(self.pitch))
        column = self.width / 2.0 - self.focal * (lateral - self.lateral_offset) / ray_length
        row = self.height / 2.0 + self.focal * q
        return int(round(column)), int(round(row))


def boundary_candidates(mask: np.ndarray, roi_top: int, camera: CameraGround, *,
                        max_sample_gap: Optional[float] = None) -> list[Boundary]:
    """Follow connected paint through rows; reject short lettering and broad symbols."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = []
    for label in range(1, count):
        left, top, component_width, component_height, area = stats[label]
        if area < 30 or component_height < 20:
            continue
        component = labels[top:top + component_height, left:left + component_width] == label
        ground_points = []
        for local_row in range(0, component_height, 2):
            columns = np.flatnonzero(component[local_row])
            if columns.size < 2 or columns.size > camera.width * 0.12:
                continue
            point = camera.project(left + float(np.median(columns)), roi_top + top + local_row)
            if point is not None and 0.10 <= point[0] <= 1.3:
                ground_points.append(point)
        if len(ground_points) < 12:
            continue
        points = np.asarray(ground_points)
        if max_sample_gap is not None:
            # Segmentation can join transverse paint to the stripe. Keep
            # the continuous portion nearest the camera (rows run far to near).
            gaps = np.flatnonzero(np.linalg.norm(np.diff(points, axis=0), axis=1) > max_sample_gap)
            if gaps.size:
                points = points[gaps[-1]+1:]
                if len(points) < 12:
                    continue
        forward_span = float(np.ptp(points[:, 0]))
        if forward_span < 0.10:
            continue
        degree = 2 if forward_span >= 0.22 and len(points) >= 20 else 1
        coefficients = np.polyfit(points[:, 0], points[:, 1], degree)
        residual = float(np.median(np.abs(np.polyval(coefficients, points[:, 0]) - points[:, 1])))
        if residual > 0.055:
            continue
        candidates.append(Boundary(
            coefficients=coefficients,
            near=float(np.min(points[:, 0])),
            far=float(np.max(points[:, 0])),
            rows=len(points),
            residual=residual,
            samples=points,
        ))
    return candidates


def choose_boundary(
    candidates: list[Boundary], side: int, lane_width: float,
    previous: Optional[Boundary],
) -> Optional[Boundary]:
    """side=+1 is the yellow/left edge, side=-1 the white/right edge."""
    ranked = []
    for candidate in candidates:
        forward = min(max(0.34, candidate.near), candidate.far)
        lateral = candidate.lateral(forward)
        if not -1.1 <= lateral <= 1.1:
            continue
        score = abs(lateral - side * lane_width / 2.0)
        if previous is not None:
            near = max(candidate.near, previous.near)
            far = min(candidate.far, previous.far)
            if far - near >= 0.08:
                # Compare both curves on the visible overlap. A stripe or an
                # arrow can agree with the old edge at one point by chance.
                samples = np.linspace(near, far, 5)
                offsets = np.abs(
                    np.polyval(candidate.coefficients, samples)
                    - np.polyval(previous.coefficients, samples)
                )
                if float(np.median(offsets)) > 0.24:
                    continue
                score = float(np.mean(offsets))
            elif previous.near - 0.08 <= forward <= previous.far + 0.08:
                jump = abs(lateral - previous.lateral(forward))
                if jump > 0.24:
                    continue
                score = jump
        score += 0.03 * candidate.residual - 0.0004 * candidate.rows
        ranked.append((score, candidate))
    return min(ranked, key=lambda item: item[0])[1] if ranked else None


def center_path(
    left: Optional[Boundary], right: Optional[Boundary], lane_width: float,
) -> list[tuple[float, float]]:
    """Make a centerline; a lone edge is offset along its local normal."""
    if left is None and right is None:
        return []
    if left is not None and right is not None:
        near = max(left.near, right.near)
        far = min(left.far, right.far)
        if far - near >= 0.10:
            sample = min(max(0.34, near), far)
            separation = left.lateral(sample) - right.lateral(sample)
            if 0.30 <= separation <= 0.95:
                return [
                    (float(forward), (left.lateral(forward) + right.lateral(forward)) / 2.0)
                    for forward in np.arange(near, far + 0.01, 0.035)
                ]
        # A mismatched pair is more dangerous than following one known edge.
        if left.rows >= right.rows:
            right = None
        else:
            left = None
    boundary = left if left is not None else right
    side = 1 if left is not None else -1
    path = []
    for forward in np.arange(boundary.near, boundary.far + 0.01, 0.035):
        slope = float(np.clip(boundary.slope(forward), -3.0, 3.0))
        normal = math.hypot(1.0, slope)
        # Left boundary -> shift to the right; right boundary -> shift left.
        path.append((
            float(forward + side * lane_width * slope / (2.0 * normal)),
            float(boundary.lateral(forward) - side * lane_width / (2.0 * normal)),
        ))
    return sorted(path)


def lookahead_point(
    path: list[tuple[float, float]], distance: float,
) -> Optional[tuple[float, float]]:
    usable = [point for point in path if point[0] >= 0.12]
    if not usable:
        return None
    return min(usable, key=lambda point: abs(math.hypot(*point) - distance))
