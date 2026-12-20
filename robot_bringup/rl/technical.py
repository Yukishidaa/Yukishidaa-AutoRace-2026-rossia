"""Closed courses made of tangent circular arcs and straight connectors."""

import math

import cv2
import numpy as np


def technical_circuit(rng, double):
    from robocar_controller.mppi_geometry import route_samples

    hairpin = rng.uniform(0.38, 0.57)

    # A chicane shifts the lane outwards and then returns it to its original line.
    def chicane():
        radius = rng.uniform(0.38, 0.64)
        angle = math.radians(rng.uniform(45, 85))
        link = rng.uniform(0.05, 0.42)
        run = 4 * radius * math.sin(angle) + link
        offset = 2 * radius * (1 - math.cos(angle))
        return radius, angle, link, run, offset

    top = chicane()
    bottom = chicane() if double else None
    span = max(top[3], bottom[3] if bottom else 0) + rng.uniform(1.05, 1.95)
    points = [np.array([[-span / 2, -hairpin]])]
    heading = 0.0

    def line(length):
        points.append(points[-1][-1:] + length * np.array([math.cos(heading), math.sin(heading)]))

    def arc(radius, angle):
        nonlocal heading
        angles = np.linspace(heading, heading + angle, math.ceil(abs(angle) * radius / 0.006) + 1)
        offsets = np.column_stack((np.sin(angles), -np.cos(angles))) * math.copysign(radius, angle)
        points.append(points[-1][-1] + offsets[1:] - offsets[0])
        heading += angle

    for shape in (bottom, top):
        if shape is None:
            line(span)
        else:
            radius, angle, link, run, _ = shape
            lead = rng.uniform(0.47, span - run - 0.18)
            line(lead)
            arc(radius, -angle)
            arc(radius, angle)
            line(link)
            arc(radius, angle)
            arc(radius, -angle)
            line(span - run - lead)
        arc(hairpin, math.pi)

    raw = np.vstack(points)
    if np.linalg.norm(raw[0] - raw[-1]) > 1e-8:
        raise ValueError("Open circuit")
    raw[-1] = raw[0]
    raw[:, 1] *= rng.choice([-1, 1])
    bends = [s for s in (top, bottom) if s]
    stats = dict(
        hairpin_m=hairpin,
        min_s_radius_m=min(s[0] for s in bends),
        max_s_angle_deg=math.degrees(max(s[1] for s in bends)),
        bend_m=max(s[4] for s in bends),
    )
    return route_samples(raw, 0.012), stats


def validate_road(env):
    # A closed non-branching strip has one connected road and one interior island.
    if (
        cv2.connectedComponents((env.grid == 0).astype(np.uint8))[0] != 2
        or cv2.connectedComponents((env.grid != 0).astype(np.uint8))[0] != 3
    ):
        raise ValueError("Broken or overlapping road")
    # Check clearance along the sampled centerline using the full padded body
    # circumscribed circle. Account for grid rounding at both ends.
    cells = np.floor((env.route - env.origin) / 0.02).astype(int)
    distances = cv2.distanceTransform(
        (env.grid == 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    clearance = distances[cells[:, 1], cells[:, 0]].min() * 0.02
    if clearance < np.linalg.norm(env.guard_hull, axis=1).max() + 0.03:
        raise ValueError("Insufficient body clearance")
    # Non-neighbouring arms must stay separate even between sampled points.
    line = env.route[:-1:3]
    indices = np.arange(len(line))
    separation = np.abs(indices[:, None] - indices) * 3 * env.spacing
    far = np.minimum(separation, env.length - separation) > 1.1
    dx = line[:, None, 0] - line[:, 0]
    dy = line[:, None, 1] - line[:, 1]
    if np.min((dx * dx + dy * dy)[far]) < (env.width + 0.04) ** 2:
        raise ValueError("Overlapping arms")
