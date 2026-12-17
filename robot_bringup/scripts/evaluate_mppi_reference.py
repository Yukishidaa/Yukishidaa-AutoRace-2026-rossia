"""Offline lateral error of the published odom path against AutoRace paint."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from nav_msgs.msg import Odometry, Path as RosPath
from rclpy.serialization import deserialize_message
import rosbag2_py as bag

from robocar_controller.mppi_geometry import transform, yaw


def interpolate(series, stamp):
    i = np.searchsorted(series[:, 0], stamp)
    if i == 0 or i == len(series) or series[i, 0] - series[i-1, 0] > .1:
        return None
    return np.array([np.interp(stamp, series[:, 0], axis) for axis in series[:, 1:].T])


def record_truth(folder):
    """Observer only. Write Gazebo poses to disk without publishing to ROS."""
    import time
    from gz.transport import Node
    from gz.msgs.pose_v_pb2 import Pose_V

    folder.mkdir(exist_ok=True, parents=True)
    topic = '/world/autorace_2026/dynamic_pose/info'
    node = Node()
    with (folder / 'truth.log').open('x') as stream:
        last = -1.

        def observe(message):
            nonlocal last
            stamp = message.header.stamp.sec + message.header.stamp.nsec * 1e-9
            if 0 <= stamp - last < .03:
                return
            for pose in message.pose:
                if pose.name == 'robocar':
                    print(stamp, pose.position.x, pose.position.y, yaw(pose.orientation),
                          file=stream, flush=True)
                    last = stamp
                    break

        if not node.subscribe(Pose_V, topic, observe):
            raise RuntimeError(f'Cannot subscribe to {topic}')
        try:
            while True:
                time.sleep(1.)
        except KeyboardInterrupt:
            pass
        finally:
            node.unsubscribe(topic)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Directory containing bag/ and truth.log (sim_s x y yaw)')
    parser.add_argument('--record-truth', action='store_true', help='Log Gazebo poses until Ctrl+C')
    args = parser.parse_args()
    if args.record_truth:
        record_truth(args.folder)
        return
    from evaluate_lane_sequence import mesh, crossings
    truth = np.loadtxt(args.folder / 'truth.log')
    if truth.ndim != 2 or truth.shape[1] != 4 or not np.isfinite(truth).all():
        parser.error('Expected at least two valid poses in truth.log')
    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=str(args.folder / 'bag'), storage_id='mcap'), bag.ConverterOptions('', ''))
    paths, odom = [], []
    topic = '/robocar/mppi/reference_path'
    reader.set_filter(bag.StorageFilter(topics=['/odom', topic]))
    while reader.has_next():
        name, raw, *_ = reader.read_next_ext()
        msg = deserialize_message(raw, Odometry if name == '/odom' else RosPath)
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if msg.header.frame_id != 'odom':
            raise ValueError('Expected odom frame')
        if name == '/odom':
            p = msg.pose.pose
            odom.append([stamp, p.position.x, p.position.y, yaw(p.orientation)])
        else:
            paths.append((stamp, [(p.pose.position.x, p.pose.position.y) for p in msg.poses]))
    if len(odom) < 2 or not paths:
        parser.error('Missing odometry or reference path messages')
    odom = np.asarray(odom)
    for series in (odom, truth):
        if np.any(np.diff(series[:, 0]) < 0):
            raise ValueError('Use one monotonic simulation episode')
        series[:, 3] = np.unwrap(series[:, 3])
    yellow, white = mesh('surface-03.stl'), mesh('surface-02.stl')
    skipped = Counter()
    rows = []
    for stamp, route in paths:
        pose, world = interpolate(odom, stamp), interpolate(truth, stamp)
        if pose is None or world is None:
            skipped['unsynchronized'] += 1
            continue
        if not route:
            skipped['empty'] += 1
            continue
        x, y = transform(np.asarray(route) - pose[:2], (0., 0., -pose[2])).T
        if np.any(np.diff(x) <= 0) or not x[0] <= .35 <= x[-1]:
            skipped['no_cross_section'] += 1
            continue
        left, right = crossings(yellow, world, .35), crossings(white, world, .35)
        left = left[(left > 0) & (left < .6)]
        right = right[(right < 0) & (right > -.6)]
        if (not len(left) or not len(right) or np.ptp(left) > .09 or np.ptp(right) > .09
                or not .45 < min(left) - max(right) < .9):
            skipped['ambiguous_paint'] += 1
            continue
        error = np.interp(.35, x, y) - (min(left) + max(right)) / 2
        rows.append(dict(sim_s=stamp, error_m=float(error)))
    errors = np.abs([r['error_m'] for r in rows])
    summary = dict(paths=len(paths), comparable=len(rows), skipped=dict(skipped),
                   mae_m=float(errors.mean()) if rows else None,
                   p95_m=float(np.percentile(errors, 95)) if rows else None)
    print(summary)
    (args.folder / 'reference_errors.json').write_text(json.dumps(dict(summary=summary, rows=rows), indent=2))


if __name__ == '__main__':
    main()
