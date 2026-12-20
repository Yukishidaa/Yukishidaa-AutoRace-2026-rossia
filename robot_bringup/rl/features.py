"""Sensor-only features. No Gazebo world poses or reward labels."""

import math
import numpy as np
from robocar_controller.mppi_geometry import transform, braking_guard

DISTANCES = np.arange(1, 9) * 0.08
OFFSETS = np.arange(0.0, 0.62, 0.02)


def lidar(scan, pose):
    r = np.asarray(scan.ranges, dtype=float)
    if (
        r.shape != (720,)
        or not math.isfinite(scan.angle_step)
        or abs(scan.angle_step) * 719 < 6.0
        or not math.isfinite(scan.angle_min)
    ):
        raise ValueError("invalid_scan")
    valid = np.isfinite(r) & (r >= scan.range_min) & (r <= scan.range_max)
    if (valid | np.isposinf(r)).mean() < 0.9:
        raise ValueError("invalid_scan")
    # laser_frame is turned 180 degrees relative to the chassis.
    angles = scan.angle_min + np.arange(720) * scan.angle_step + math.pi
    sectors = np.full(72, 2.0)
    np.minimum.at(
        sectors,
        np.floor((angles % math.tau) * 72 / math.tau).astype(int) % 72,
        np.where(valid, r, np.where(np.isposinf(r), 2.0, 0.0)),
    )
    rays = np.column_stack((np.cos(angles[valid]), np.sin(angles[valid]))) * r[valid, None]
    return sectors / 2.0, transform(rays - [0.130, 0.0], pose)


def sections(path, pose, grid, origin):
    out = np.zeros((8, 5))
    if path is None:
        return out
    delta = np.diff(path, axis=0)
    lengths = np.linalg.norm(delta, axis=1)
    ends = lengths.cumsum()
    ids = np.searchsorted(ends, DISTANCES)
    n = np.count_nonzero(ids < len(ends))
    ids = ids[:n]
    tangent = delta[ids] / lengths[ids, None]
    centers = path[ids + 1] - (ends[ids] - DISTANCES[:n])[:, None] * tangent
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    samples = (
        centers[:, None, None, :]
        + normal[:, None, None, :]
        * np.array([1.0, -1.0])[None, :, None, None]
        * OFFSETS[None, None, :, None]
    )
    cells = np.floor((samples - origin) / 0.02).astype(int)
    valid = ((cells >= 0) & (cells < grid.shape[::-1])).all(axis=-1)
    free = np.zeros_like(valid)
    free[valid] = grid[cells[valid][:, 1], cells[valid][:, 0]] == 0
    widths = np.logical_and.accumulate(free, axis=-1).sum(axis=-1) * 0.02
    out[:n, :2] = transform(centers - pose[:2], (0.0, 0.0, -pose[2]))
    out[:n, 2:4] = widths
    out[:n, 4] = (widths.min(axis=1) > 0) & (widths.max(axis=1) <= 0.60)
    out[out[:, 4] == 0] = 0
    return out


def frame(sectors, road, velocity, applied):
    values = np.r_[
        sectors, road.ravel(), np.array(velocity) / [0.22, 0.8], np.array(applied) / [0.22, 0.8]
    ]
    if values.shape != (116,) or not np.isfinite(values).all():
        raise ValueError("invalid_observation")
    return np.clip(values, -1, 1).astype(np.float32)


def frontal_wall(points, pose):
    """Conservative hold for a continuous close return spanning the approach."""
    local = transform(points - pose[:2], (0.0, 0.0, -pose[2]))
    local = local[(local[:, 0] > 0.0) & (local[:, 0] < 0.46)]
    bins = np.linspace(-0.20, 0.20, 9)
    if len(local) < 8:
        return False
    # Require roughly coplanar returns, not two obstacles with an open centre.
    x = np.median(local[:, 0])
    counts, _ = np.histogram(local[np.abs(local[:, 0] - x) < 0.06, 1], bins)
    return bool(np.all(counts > 0))


def protect(request, actual, pose, hull, points, grid, origin, scan_age, hold, emergency):
    if emergency:
        return 0.0, 0.0, "emergency_stop"
    if hold:
        return 0.0, 0.0, hold
    if not 0 <= scan_age <= 0.4:
        return 0.0, 0.0, "scan_stale"
    if frontal_wall(points, pose):
        return 0.0, 0.0, "blocked"
    if grid is None:
        return 0.0, 0.0, "lane_lost"
    if (
        not np.isfinite([*request, *actual, *pose]).all()
        or abs(actual[0]) > 0.42
        or abs(actual[1]) > 1.30
    ):
        return 0.0, 0.0, "invalid_motion"
    if not any(request):
        return 0.0, 0.0, "stop"
    v, w = request
    v = min(v, max(0.0, actual[0]) + 0.025)
    w = float(np.clip(w, actual[1] - 0.16, actual[1] + 0.16))
    return braking_guard(
        pose, actual, (v, w), hull, points, grid, origin, 0.02, 0.13 + scan_age, 0.25, 1.60
    )
