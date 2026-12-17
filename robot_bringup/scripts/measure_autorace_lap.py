"""Offline geometry check for a truth.log from AutoRace with static work blocks."""
import argparse
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import yaml

from run_mppi_trials import signed_gap, Obstacle, transform

ROOT = Path(__file__).resolve().parents[2]
WORLD = ROOT / 'robot_bringup/worlds/autorace_2026.sdf'
PIXELS_PER_M = 200
CENTER = np.array([550, 500])


def pixels(points):
    return np.rint(points * PIXELS_PER_M + CENTER).astype(np.int32)


def surface(visual):
    data = (WORLD.parent / visual.findtext('geometry/mesh/uri')).read_bytes()
    count = struct.unpack_from('<I', data, 80)[0]
    points = np.ndarray((count, 3, 3), '<f4', buffer=data, offset=96, strides=(50, 12, 4))
    image = np.zeros((1000, 1100), np.uint8)
    for triangle in pixels(points[:, :, :2]):
        cv2.fillConvexPoly(image, triangle, 255)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    folder = parser.parse_args().folder
    poses = np.loadtxt(folder / 'truth.log')
    if (poses.ndim != 2 or poses.shape[1] != 4 or not np.isfinite(poses).all()
            or np.any(np.diff(poses[:, 0]) <= 0)):
        parser.error('Expected an ordered log with sim_s, x, y and yaw')
    params = yaml.safe_load((ROOT / 'robocar_controller/config/mppi.yaml').read_text())
    hull = np.array(json.loads(params['local_costmap']['local_costmap']['ros__parameters']['footprint']))
    world = ET.parse(WORLD).find('world')
    surfaces = world.find("model[@name='track_surface']/link")
    road = np.zeros((1000, 1100), np.uint8)
    image = np.zeros((*road.shape, 3), np.uint8)
    for name in ('asphalt', 'accel_zone', 'braking_zone', 'white_tape', 'yellow_tape'):
        mask = surface(surfaces.find(f"visual[@name='{name}']"))
        road |= mask
        image[mask > 0] = {'white_tape': (255, 255, 255), 'yellow_tape': (20, 215, 255)}.get(name, (75, 75, 75))
    # When provided, scene.json records static block poses read back from
    # Gazebo. Never substitute nominal coordinates for a missing moved block.
    snapshot = folder / 'scene.json'
    layout = json.loads(snapshot.read_text()) if snapshot.exists() else None
    gaps = {}
    for model in world.findall('model'):
        if not model.get('name').startswith('work_block_'):
            continue
        if layout is not None and model.get('name') not in layout:
            parser.error(f"Missing pose of {model.get('name')}")
        pose = layout[model.get('name')] if layout is not None else model.findtext('pose').split()
        x, y, z, roll, pitch, heading = map(float, pose)
        if not np.isfinite([x, y, z, roll, pitch, heading]).all() or max(abs(z), abs(roll), abs(pitch)) > .001:
            parser.error('Expected level work blocks on the ground')
        block = Obstacle(x, y, .085, .180, heading).polygon()
        cv2.fillConvexPoly(image, pixels(block), (20, 90, 246))
        near = poses[np.hypot(poses[:, 1]-x, poses[:, 2]-y) < .6]
        gaps[model.get('name')] = min((signed_gap(transform(hull, p[1:]), block) for p in near), default=None)
    outside = outside_hull = 0
    for i, pose in enumerate(poses):
        poly = pixels(transform(hull, pose[1:]))
        u, v = poly.T
        if (min(u) < 0 or min(v) < 0 or max(u) >= road.shape[1] or max(v) >= road.shape[0]
                or np.any(road[v, u] == 0)):
            outside += 1
            outside_hull += 1
        else:
            x, y, w, h = cv2.boundingRect(poly)
            footprint = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), poly - np.int32([x, y]), 1)
            if np.any((road[y:y+h, x:x+w] == 0) & (footprint > 0)):
                outside_hull += 1
        if i % 80 == 0:
            cv2.polylines(image, [poly], True, (204, 140, 75), 1)
    cv2.polylines(image, [pixels(poses[:, 1:3])], False, (130, 255, 50), 4)
    cv2.fillConvexPoly(image, poly, (230, 136, 35))
    cv2.imwrite(str(folder / 'lap.png'), image[::-1])
    summary = dict(samples=len(poses), outside_vertex_samples=outside, min_gap_m=gaps,
                   distance_m=float(np.linalg.norm(np.diff(poses[:, 1:3], axis=0), axis=1).sum()),
                   last_pose=poses[-1].tolist())
    # Require a full excursion before counting the start stripe a second time.
    distance = np.r_[0., np.linalg.norm(np.diff(poses[:, 1:3], axis=0), axis=1).cumsum()]
    finish = np.flatnonzero((distance[1:] > 16.) & (poses[:-1, 1] < -1.42)
                            & (poses[1:, 1] >= -1.42) & (np.abs(poses[1:, 2]+1.74) < .34)
                            & (np.cos(poses[1:, 3]) > .7))
    summary['outside_hull_samples'] = outside_hull
    summary['block_source'] = 'scene.json' if layout is not None else 'default SDF'
    summary['max_sample_interval_s'] = float(np.diff(poses[:, 0]).max())
    summary['lap_s'] = None
    if len(finish):
        summary['lap_s'] = float(poses[finish[0]+1, 0] - poses[np.argmax(distance > .005), 0])
    print(summary)
    (folder / 'geometry.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
