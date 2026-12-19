"""Offline evaluation of the bend after the third work block, using Gazebo poses."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def intervals(t, below):
    changes = np.flatnonzero(np.diff(np.r_[False, below, False]))
    return [(float(t[a]), float(t[b])) for a, b in changes.reshape(-1, 2)]


def measure(folder):
    poses = np.loadtxt(folder / 'truth.log')
    # Fixed spatial window across runs. Only the observer uses world coordinates.
    t, x, y, _ = poses.T
    indexes = np.flatnonzero((x < -1.30) & (y >= .13) & (y < 1.90))
    if not len(indexes) or np.any(np.diff(indexes) != 1):
        raise ValueError('Expected one continuous passage through the bend')
    poses = poses[indexes]
    t = poses[:, 0]
    dt = np.diff(t)
    if not len(dt) or min(dt) <= 0 or max(dt) > .10:
        raise ValueError('Invalid pose timing')
    v = np.linalg.norm(np.diff(poses[:, 1:3], axis=0), axis=1)/dt
    stops = intervals(t, v < .005)
    cmd = np.loadtxt(folder / 'commands.log')
    cmd = cmd[(cmd[:, 0] >= t[0]) & (cmd[:, 0] <= t[-1])]
    zeros = intervals(cmd[:, 0], np.abs(cmd[:-1, 1]) < .005)
    result = dict(start=t[0], end=t[-1], min_speed_m_s=float(v.min()), stops=stops,
                  stopped_s=sum(b-a for a, b in stops), low_commands=zeros)
    log = folder / 'timing.log'
    if log.exists():
        rows = [line.split(maxsplit=4) for line in log.read_text().splitlines()]
        turn = [r for r in rows if t[0] <= float(r[1]) <= t[-1]]
        for k in ('mission', 'reference', 'guard'):
            result[k] = dict(Counter(r[4] for r in turn if r[0] == k))
        for k in ('odom', 'mask', 'nav'):
            data = np.array([[float(r[2]), float(r[3]), float(r[4])] for r in turn if r[0] == k])
            if len(data) < 2:
                raise ValueError(f'No timing data for {k}')
            wall, clock, stamp = data.T
            result[k] = dict(age_p95_ms=round(float(np.percentile(clock-stamp, 95))*1000, 1),
                             max_wall_gap_ms=round(float(max(np.diff(wall)))*1000, 1),
                             max_stamp_gap_ms=round(float(max(np.diff(stamp)))*1000, 1))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    for folder in parser.parse_args().folders:
        print(folder, json.dumps(measure(folder)))
