#!/usr/bin/env python3
"""Deterministic geometric pilot; candidate labels are NOT a driving safety certificate."""
import argparse
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# base_link collision bounds from the existing MPPI geometry; margin is a hypothesis.
FOOTPRINT = np.array([[-.213, -.108], [.066, -.108], [.066, .108], [-.213, .108]])
CATEGORIES = ('clear', 'left', 'right', 'multiple', 'multiple_spaced', 'turn', 'narrow', 'blocked')
HORIZON = 1.8


def box(x, y, length, width, yaw=0.):
    p = np.array([[-length/2, -width/2], [length/2, -width/2],
                  [length/2, width/2], [-length/2, width/2]], dtype=np.float64)
    c, s = math.cos(yaw), math.sin(yaw)
    return p @ np.array([[c, s], [-s, c]]) + [x, y]


def simulated_lidar(obstacles):
    """Ideal 2D obstacle-only rays from configured laser pose; no noise or occluded-road sensing."""
    angles = -math.pi + np.arange(360)*2*math.pi/360 + math.pi
    direction = np.column_stack((np.cos(angles), np.sin(angles)))
    direction[np.abs(direction) < 1e-12] = 1e-12
    origin = np.array([-.13, 0.])
    distance = np.full(360, np.inf)
    for obstacle in obstacles:
        x, y, length, width = obstacle[:4]
        yaw = obstacle[4] if len(obstacle) > 4 else 0.
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array([[c, -s], [s, c]])
        local_origin = (origin - [x, y]) @ rotation
        local_direction = direction @ rotation
        local_direction[np.abs(local_direction) < 1e-12] = 1e-12
        low = np.array([-length/2, -width/2]); high = np.array([length/2, width/2])
        t1 = (low-local_origin)/local_direction; t2 = (high-local_origin)/local_direction
        enter = np.max(np.minimum(t1,t2),axis=1); leave = np.min(np.maximum(t1,t2),axis=1)
        hit = (leave >= np.maximum(enter, 0)) & (enter >= .05) & (enter <= 3.)
        distance = np.minimum(distance, np.where(hit, enter, np.inf))
    valid = np.isfinite(distance)
    return {'angle_min_rad': -math.pi, 'angle_increment_rad': 2*math.pi/360,
            'range_max_m': 3., 'ranges_m': [round(float(d), 4) if v else None for d,v in zip(distance,valid)],
            'valid_return_mask': valid.tolist(), 'no_return_interpretation': 'unknown'}


def evaluate(curve, width, obstacles, offset, wave=0.):
    # Smooth bounded offsets, with the path starting at the robot's current pose.
    x = np.linspace(0, HORIZON, 91)
    ramp = np.sin(np.pi * x / HORIZON)**2
    y = curve*x*x + (offset + wave*np.cos(np.pi*x/HORIZON))*ramp
    dy = np.gradient(y, x)
    curvature = np.gradient(dy, x) / (1 + dy*dy)**1.5
    if np.max(np.abs(curvature)) > 5.0:
        return {'offset': offset, 'wave': wave, 'valid': False, 'reason': 'curvature'}
    previous_hull = None
    for px, py, slope in zip(x, y, dy):
        a = math.atan(slope); c, s = math.cos(a), math.sin(a)
        hull = FOOTPRINT @ np.array([[c, s], [-s, c]]) + [px, py]
        # Conservative normal-distance approximation to the analytic road.
        residual = np.abs(hull[:, 1] - curve * hull[:, 0]**2)
        allowance = width/2 * np.sqrt(1 + (2*curve*hull[:, 0])**2)
        if np.any(residual > allowance - .015):
            return {'offset': offset, 'wave': wave, 'valid': False, 'reason': 'road_boundary'}
        # Swept convex hull between consecutive poses; conservative for this short step.
        swept = cv2.convexHull(np.vstack((previous_hull, hull)).astype(np.float32)).reshape(-1, 2) if previous_hull is not None else hull.astype(np.float32)
        for obs in obstacles:
            if cv2.intersectConvexConvex(swept, obs.astype(np.float32))[0] > 1e-8:
                return {'offset': offset, 'wave': wave, 'valid': False, 'reason': 'collision'}
        previous_hull = hull
    return {'offset': offset, 'wave': wave, 'valid': True, 'reason': None}


def reference_profile(curve, candidate):
    """Hypothetical speed profile; it does not certify tracking or braking capability."""
    x = np.linspace(0, HORIZON, 91)
    y = curve*x*x + (candidate['offset'] + candidate['wave']*np.cos(np.pi*x/HORIZON))*np.sin(np.pi*x/HORIZON)**2
    dy = np.gradient(y, x)
    curvature = np.gradient(dy, x)/(1+dy*dy)**1.5
    distance = np.hypot(np.diff(x), np.diff(y))
    speed = np.minimum(.06, .8/np.maximum(np.abs(curvature), 1e-6))
    speed[0] = 0.; speed[-1] = 0.
    for i, d in enumerate(distance, 1): speed[i] = min(speed[i], math.sqrt(speed[i-1]**2+2*.15*d))
    for i in range(len(speed)-2, -1, -1): speed[i] = min(speed[i], math.sqrt(speed[i+1]**2+2*.20*distance[i]))
    return {'x_m': x.tolist(), 'y_m': y.tolist(), 'yaw_rad': np.arctan(dy).tolist(),
            'speed_mps': speed.tolist(), 'assumptions': {'max_speed_mps': .06, 'max_yaw_rate_radps': .8,
            'accel_mps2': .15, 'brake_mps2': .20, 'start_end_speed_mps': 0.}}


def scene(rng, index, split):
    category = CATEGORIES[index % len(CATEGORIES)]
    curve = float(rng.uniform(-.45, .45)) if category == 'turn' else float(rng.uniform(-.03, .03))
    width = float(rng.uniform(.62, .70))
    x = float(rng.uniform(.50, .64)); base = curve*x*x
    y = float(rng.uniform(.10, .15)); obs = []
    # Test uses an offset/dimension range outside the training domain.
    size = ((.105, .135, .15, .19) if split != 'test' else (.14, .16, .195, .21))
    length = float(rng.uniform(*size[:2])); obstacle_width = float(rng.uniform(*size[2:])); yaw = float(rng.uniform(-.18, .18))
    if category in ('left', 'right', 'turn'):
        side = -1 if category == 'right' else 1
        obs.append((x, base + side*y, length, obstacle_width, yaw))
    elif category in ('multiple', 'multiple_spaced'):
        x2 = float(rng.uniform(.90, 1.02)) if category == 'multiple' else float(rng.uniform(1.23, 1.38))
        shift = float(rng.uniform(.105, .15)); side = int(rng.choice([-1, 1]))
        obs = [(x, base+side*shift, length, obstacle_width, yaw),
               (x2, curve*x2**2-side*shift, length, obstacle_width, -yaw)]
    elif category == 'narrow':
        obs = [(x, base+.26, .18, .10, 0.), (x, base-.26, .18, .10, 0.)]
    elif category == 'blocked':
        obs = [(x, base, .12, .85, 0.)]
    # A 1.5 cm envelope is a pilot hypothesis, not a validated safety margin.
    obstacles = [box(o[0], o[1], o[2]+.03, o[3]+.03, o[4]) for o in obs]
    candidates = [evaluate(curve, width, obstacles, float(offset), float(wave))
                  for offset in np.linspace(-.20, .20, 9) for wave in (-.30, -.15, 0., .15, .30)]
    valid = [i for i, c in enumerate(candidates) if c['valid']]
    # This ranking is only a provisional geometric label, not a teacher proven in Gazebo.
    best = min(valid, key=lambda i: abs(candidates[i]['offset']) + abs(candidates[i]['wave'])) if valid else None
    return {'id': f'{split}-{index:04d}', 'split': split, 'category': category,
            'road': {'curvature_coefficient': curve, 'width_m': width},
            'obstacles_xy_length_width_yaw': obs, 'simulated_lidar': simulated_lidar(obs), 'candidates': candidates,
            'selected_candidate': best, 'selected_profile': reference_profile(curve, candidates[best]) if best is not None else None,
            'stop': best is None}


def draw(item, filename):
    im = np.full((450, 700, 3), 250, np.uint8)
    def pix(x, y): return int(75 + 310*x), int(225 - 310*y)
    curve = item['road']['curvature_coefficient']; half = item['road']['width_m']/2
    x = np.linspace(-.23, HORIZON, 150)
    for sign in (-1, 1):
        p = np.array([pix(a, curve*a*a + sign*half*math.sqrt(1+(2*curve*a)**2)) for a in x], np.int32)
        cv2.polylines(im, [p], False, (40, 40, 40), 2)
    for o in item['obstacles_xy_length_width_yaw']:
        cv2.fillConvexPoly(im, np.array([pix(*p) for p in box(*o)], np.int32), (40, 40, 220))
    for c in item['candidates']:
        xx = np.linspace(0, HORIZON, 91); yy = curve*xx**2 + (c['offset']+c['wave']*np.cos(np.pi*xx/HORIZON))*np.sin(np.pi*xx/HORIZON)**2
        p = np.array([pix(a, b) for a, b in zip(xx, yy)], np.int32)
        cv2.polylines(im, [p], False, (60, 170, 50) if c['valid'] else (190, 190, 190), 1)
    cv2.polylines(im, [np.array([pix(*p) for p in FOOTPRINT], np.int32)], True, (200, 80, 20), 2)
    cv2.putText(im, f"{item['id']} {item['category']} stop={item['stop']}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (0,0,0), 1)
    cv2.imwrite(str(filename), im)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('output', type=Path); p.add_argument('--seed', type=int, default=41)
    p.add_argument('--count', type=int, default=700)
    a = p.parse_args()
    if a.count < 80: p.error('count must be at least 80 to cover all categories in every split')
    a.output.mkdir(parents=True, exist_ok=False)
    items = []
    train_count, val_count = a.count*7//10, a.count*15//100
    for split, n, seed_offset in [('train', train_count, 0), ('validation', val_count, 10000),
                                   ('test', a.count-train_count-val_count, 20000)]:
        rng = np.random.default_rng(a.seed + seed_offset)
        items.extend(scene(rng, i, split) for i in range(n))
    with (a.output/'scenes.jsonl').open('w') as f:
        for item in items: f.write(json.dumps(item, sort_keys=True) + '\n')
    for category in CATEGORIES:
        item = next(x for x in items if x['split'] == 'test' and x['category'] == category)
        draw(item, a.output/f"example-{category}.png")
    stats = {c: {'count': sum(i['category']==c for i in items),
                 'stop': sum(i['category']==c and i['stop'] for i in items)} for c in CATEGORIES}
    manifest = {'seed': a.seed, 'count': len(items), 'splits': dict(Counter(i['split'] for i in items)),
                'categories': stats, 'footprint_m': FOOTPRINT.tolist(), 'sampling_m': .02,
                'warning': 'Synthetic screening only, not a validated teacher or safety check. Lidar is ideal; speed/braking assumptions and discrete swept collision are unvalidated.'}
    (a.output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__': main()
