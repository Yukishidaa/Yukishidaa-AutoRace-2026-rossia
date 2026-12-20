"""Geometry shared by the MPPI reference and the independent motion guard."""

from dataclasses import dataclass
import math

import cv2
import numpy as np


def yaw(quaternion):
    return math.atan2(
        2.0 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y),
        1.0 - 2.0 * (quaternion.y ** 2 + quaternion.z ** 2),
    )


def transform(points, pose):
    x, y, angle = pose
    c, s = math.cos(angle), math.sin(angle)
    return points @ np.array([[c, s], [-s, c]]) + [x, y]


def route_progress(route, position):
    edges = np.diff(route, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    fractions = np.clip(np.sum((position - route[:-1]) * edges, axis=1) / lengths**2, 0, 1)
    offsets = route[:-1] + fractions[:, None] * edges - position
    index = np.argmin(np.sum(offsets**2, axis=1))
    return float(lengths[:index].sum() + fractions[index] * lengths[index])


def route_samples(points, spacing=0.035):
    points = np.asarray(points, dtype=float)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if len(points) < 2 or not np.isfinite(points).all() or np.any(lengths < 1e-6):
        raise ValueError('The fixture needs at least two distinct, finite route points')
    distance = np.r_[0.0, lengths.cumsum()]
    sample = np.linspace(0, distance[-1], int(np.ceil(distance[-1] / spacing)) + 1)
    return np.column_stack([np.interp(sample, distance, axis) for axis in points.T])


def corridor_polygon(route, half_width, end_extension=0.0):
    if end_extension:
        direction = route[-1] - route[-2]
        extension = route[-1] + end_extension * direction / np.linalg.norm(direction)
        route = np.vstack((route, extension))
    tangents = np.gradient(route, axis=0)
    normal = tangents[:, ::-1] * [-1, 1] / np.linalg.norm(tangents, axis=1)[:, None]
    return np.vstack((route + half_width * normal, (route - half_width * normal)[::-1]))


@dataclass(frozen=True)
class Corridor:
    route: np.ndarray
    polygon: np.ndarray
    capture_pose: tuple
    stamp_ns: int
    received: float

    def usable(self, pose, now_ns, steady, max_age, max_distance, min_remaining):
        age = (now_ns - self.stamp_ns) * 1e-9
        length = np.linalg.norm(np.diff(self.route, axis=0), axis=1).sum()
        remaining = length - route_progress(self.route, pose[:2])
        return (
            0 <= age <= max_age and steady - self.received <= max_age
            and math.dist(self.capture_pose[:2], pose[:2]) <= max_distance
            and remaining >= min_remaining
        )


def corridor_grid(polygon, origin, resolution, cells):
    allowed = np.zeros((cells, cells), dtype=np.uint8)
    if polygon is not None:
        # One inward cell prevents rounding a partially forbidden cell into free space.
        vertices = np.rint((polygon - origin) / resolution - 0.5).astype(np.int32)
        cv2.fillPoly(allowed, [vertices], 1)
        allowed = cv2.erode(allowed, np.ones((3, 3), dtype=np.uint8))
    return (100 * (1 - allowed)).astype(np.int8)


def braking_poses(pose, linear, angular, delay, brake, angular_brake):
    """Integrate latency plus braking, sampling rotation as well as translation."""
    x, y, heading = pose
    yield pose
    dt = 0.04
    time = 0.0
    while time < delay or abs(linear) > 1e-6 or abs(angular) > 1e-6:
        midpoint = heading + angular * dt / 2.0
        x += linear * dt * math.cos(midpoint)
        y += linear * dt * math.sin(midpoint)
        heading += angular * dt
        if time >= delay:
            linear = math.copysign(max(0.0, abs(linear) - brake * dt), linear)
            angular = math.copysign(max(0.0, abs(angular) - angular_brake * dt), angular)
        time += dt
        yield x, y, heading


def footprint_hits(points, hull):
    if len(points) == 0:
        return False
    edges = np.roll(hull, -1, axis=0) - hull
    relative = points[:, None, :] - hull
    cross = edges[:, 0] * relative[..., 1] - edges[:, 1] * relative[..., 0]
    return bool(np.any(np.all(cross >= -1e-8, axis=1)))


def footprint_in_grid(hull, grid, origin, resolution):
    vertices = np.floor((hull - origin) / resolution).astype(np.int32)
    low = vertices.min(axis=0)
    high = vertices.max(axis=0)
    if np.any(low < 0) or high[0] >= grid.shape[1] or high[1] >= grid.shape[0]:
        return False
    covered = np.zeros((high[1] - low[1] + 1, high[0] - low[0] + 1), dtype=np.uint8)
    cv2.fillConvexPoly(covered, vertices - low, 1)
    return not np.any(grid[low[1]:high[1] + 1, low[0]:high[0] + 1][covered != 0] != 0)


def has_connected_progress(costs, origin, resolution, start, route, radius):
    """Test a local route cross-section before retrying a stalled controller."""
    nearest = np.argmin(np.linalg.norm(route - start, axis=1))
    ahead = route[nearest:]
    distance = np.r_[0., np.linalg.norm(np.diff(ahead, axis=0), axis=1).cumsum()]
    index = min(int(np.searchsorted(distance, 0.50)), len(ahead) - 1)
    if index == 0:
        return False
    target = ahead[index]
    tangent = target - ahead[index - 1]
    normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
    destinations = target + np.arange(-0.18, 0.19, 0.03)[:, None] * normal
    size = 2 * math.ceil(radius / resolution) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    free = cv2.erode((costs < 254).astype(np.uint8), kernel, borderValue=0)
    _, labels = cv2.connectedComponents(free, connectivity=4)
    cells = np.floor((np.vstack((start, destinations)) - origin) / resolution).astype(int)
    x, y = cells.T
    valid = (x >= 0) & (x < labels.shape[1]) & (y >= 0) & (y < labels.shape[0])
    if not valid[0]:
        return False
    component = labels[y[0], x[0]]
    return bool(component and np.any(labels[y[1:][valid[1:]], x[1:][valid[1:]]] == component))


def braking_guard(pose, actual, requested, footprint, points, grid, origin, resolution,
                  delay, linear_brake, angular_brake):
    """Common last braking check for the ROS guard and synchronous Gazebo steps."""
    for linear, angular in (actual, requested):
        for projected in braking_poses(pose, linear, angular, delay, linear_brake, angular_brake):
            hull = transform(footprint, projected)
            if not footprint_in_grid(hull, grid, origin, resolution):
                return 0.0, 0.0, 'braking_corridor'
            if footprint_hits(points, hull):
                return 0.0, 0.0, 'braking_obstacle'
    return *requested, 'run'
