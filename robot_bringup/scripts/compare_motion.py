"""Measure motion from equally spaced samples of an offline Gazebo truth.log."""
import argparse
import json
from pathlib import Path

import numpy as np


def measure(poses, length):
    if (poses.ndim != 2 or poses.shape[1] != 4 or len(poses) < 3 or not np.isfinite(poses).all()
            or np.any(np.diff(poses[:, 0]) <= 0) or np.max(np.diff(poses[:, 0])) > .1):
        raise ValueError('Expected consecutive sim_s x y yaw samples, gaps <= 0.1 s')
    distance = np.r_[0., np.linalg.norm(np.diff(poses[:, 1:3], axis=0), axis=1).cumsum()]
    if not .3 < length <= distance[-1]:
        raise ValueError(f'Length must exceed 0.3 m and be within recorded {distance[-1]:.3f} m')
    start = poses[np.argmax(distance > .005), 0]
    end = poses[np.argmax(distance >= length), 0]
    t = np.arange(start, end, .1)
    if len(t) < 3:
        raise ValueError('Too few samples for variation')
    speed = np.diff(np.interp(t, poses[:, 0], distance)) / .1
    yaw_rate = np.diff(np.interp(t, poses[:, 0], np.unwrap(poses[:, 3]))) / .1
    return dict(elapsed_s=float(end-start), slow_s=.1 * int(np.sum(speed < .01)),
                linear_variation_per_m=float(np.abs(np.diff(speed)).sum()/length),
                angular_variation_per_m=float(np.abs(np.diff(yaw_rate)).sum()/length))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    parser.add_argument('--length', type=float, required=True, help='Common travel distance in metres')
    args = parser.parse_args()
    for folder in args.folders:
        print(folder, json.dumps(measure(np.loadtxt(folder / 'truth.log'), args.length)))
