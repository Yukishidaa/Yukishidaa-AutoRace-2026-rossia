"""Conservative short-range lane reconstruction from a contiguous paint edge."""

import numpy as np

from .mppi_geometry import corridor_polygon, transform


def inferred_lane(left, right, width, previous, pose):
    """Estimate a parallel lane only when the measurement agrees with odometry."""
    edges = [(edge, side) for edge, side in ((left, 1), (right, -1)) if edge is not None]
    if not edges or previous is None:
        return None
    old = transform(previous - pose[:2], (0., 0., -pose[2]))
    if np.any(np.diff(old[:, 0]) <= 0):
        return None
    if len(edges) == 2:
        near, far = max(left.near, right.near), min(left.far, right.far)
        if far > near:
            x = np.linspace(near, far, 6)
            separation = np.polyval(left.coefficients, x) - np.polyval(right.coefficients, x)
            if np.all(separation < 0) and near <= old[-1, 0]:
                # A marking beyond the opposite edge (e.g. parking bay) cannot
                # bound this lane. Only disambiguate using observed history.
                center = np.interp(near, *old.T)
                edges = [(e, s) for e, s in edges if s * (e.lateral(near) - center) > .2 * width]
                if len(edges) != 1:
                    return None
            # At a turn the inner edge can leave the forward-facing
            # branch. Require agreement at the near end and reject any
            # narrowing, but do not use a divergent tail to widen the lane.
            elif np.any(separation < .8 * width) or np.any(separation[:2] > 1.5 * width):
                return None
    edge, side = max(edges, key=lambda pair: pair[0].far - pair[0].near)
    if edge.near > .36 or edge.far - edge.near < .28 or edge.residual > .025:
        return None

    if edge.samples is not None and abs(edge.slope(edge.far) - edge.slope(edge.near)) > .8:
        arc = outer_arc(edge.samples, side, width, old)
        if arc is not None:
            return arc

    # Shift along the measured normal, retaining only the forward-facing arc.
    x = np.linspace(edge.near, min(edge.far, 1.), 32)
    slope = np.polyval(np.polyder(edge.coefficients), x)
    offset = side * width / (2 * np.hypot(1, slope))
    u = x + slope * offset
    v = np.polyval(edge.coefficients, x) - offset
    if not np.isfinite([u, v]).all() or np.any(np.diff(u) <= 0) or u[-1] < .38:
        return None

    overlap = min(old[-1, 0], u[-1])
    if overlap < u[0] - .07:
        return None
    probe = np.linspace(u[0], max(u[0], overlap), 6)
    if np.max(np.abs(np.interp(probe, *old.T) - np.interp(probe, u, v))) > .11:
        return None

    # Preserve the already traversed road under the rear overhang. Fit the
    # blind gap from recent odometry and the new arc, without extending ahead.
    history = old[(old[:, 0] >= -.28) & (old[:, 0] <= min(.12, u[0]))]
    if len(history) < 4:
        return None
    curve = np.polyfit(np.r_[history[:, 0], u], np.r_[history[:, 1], v], 2)
    if np.max(np.abs(np.polyval(curve, u) - v)) > .055:
        return None
    forward = np.arange(-.34, min(.75, u[-1]), .025)
    center = np.column_stack((forward, np.polyval(curve, forward)))
    if not np.isfinite(center).all() or abs(curve[0]) * width >= .95:
        return None
    # Keep a margin on both sides for unknown width and projection error.
    return inferred_corridor(center, width)


def inferred_corridor(center, width):
    """Keep the rear cap behind the blind zone even on a diagonal tangent."""
    half = width / 2 - .065
    tangent = center[1] - center[0]
    tangent /= np.linalg.norm(tangent)
    # A perpendicular end cap projects up to half * sin(heading) forward.
    # Extend only along the historical tangent; leave both lateral limits intact.
    extra = half * abs(tangent[1])
    if extra > 1e-6 and tangent[0] > .5:
        back = center[0] - tangent * (extra / tangent[0])
        polygon_path = np.vstack((back, center))
    else:
        polygon_path = center
    return center[:-6], corridor_polygon(polygon_path, half)


def outer_arc(points, side, width, old):
    """Fit the outer paint directly in metres when y(x) normals would fold."""
    if len(points) < 12 or not np.isfinite(points).all():
        return None
    x, y = points.T
    matrix = np.column_stack((2 * x, 2 * y, np.ones_like(x)))
    (cx, cy, c), _, rank, _ = np.linalg.lstsq(matrix, x*x + y*y, rcond=None)
    if rank < 3 or side * cy >= 0 or c + cx*cx + cy*cy <= 0:
        return None
    radius = np.sqrt(c + cx*cx + cy*cy)
    error = np.abs(np.hypot(x - cx, y - cy) - radius)
    r = radius - width / 2
    if np.quantile(error, .9) > .018 or r <= width / 2 or abs(cx) > .7 * r:
        return None
    angles = np.arctan2(x - cx, side * (y - cy))
    start = np.arcsin(-cx / r)
    end = min(np.max(angles), 1.48, start + .75 / r)
    if np.ptp(angles) < .55 or (end - start) * r < .37:
        return None
    theta = np.arange(start, end, .025 / r)
    arc = np.column_stack((cx + r * np.sin(theta), cy + side * r * np.cos(theta)))
    overlap = arc[arc[:, 0] <= old[-1, 0]]
    if len(overlap) < 5 or np.max(np.abs(overlap[:, 1] - np.interp(overlap[:, 0], *old.T))) > .11:
        return None
    rear_x = np.arange(-.35, -.01, .025)
    rear = np.column_stack((rear_x, np.interp(rear_x, *old.T)))
    center = np.vstack((rear, arc))
    # Blend the join so the normal at the axle cannot jump across the footprint.
    prior = np.interp(center[:, 0], *old.T)
    center[:, 1] = prior + np.clip(center[:, 0] / .18, 0, 1) * (center[:, 1] - prior)
    return inferred_corridor(center, width)


def blind_center(history, x, near, center):
    """Bridge the blind zone without accumulating a kink at the axle.

    Repeatedly blending an extrapolated tangent into the previous estimate
    at each frame distorts a static lane even when odometry is unchanged.
    Join the rear history and the nearest measured cross-section directly.
    """
    anchor = x[x <= -.213][-1]  # last grid point behind the rear of the body
    rear = np.interp(anchor, *history.T)
    bridge = rear + (center - rear) * (x - anchor) / (near - anchor)
    return np.where(x < anchor, np.interp(x, *history.T), bridge)
