#!/usr/bin/env python3
"""Create offline, timestamped lane/lidar snapshots; never publishes motion commands."""
import argparse
import bisect
import json
import math
from pathlib import Path
import sys

import cv2
from cv_bridge import CvBridge
import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'robot_bringup/scripts'))
sys.path.insert(0, str(ROOT/'robocar_controller'))
from train_road_unet import RoadUNet
from robocar_controller.lane_geometry import CameraGround, boundary_candidates, choose_boundary, center_path


def stamp(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


def pose_at(odom, times, t):
    i = bisect.bisect_left(times, t)
    if i == 0 or i == len(times): return None
    a, b = odom[i-1], odom[i]
    if b[0]-a[0] > .15 or max(t-a[0], b[0]-t) > .10: return None
    f = (t-a[0])/(b[0]-a[0])
    yawdiff = math.atan2(math.sin(b[3]-a[3]), math.cos(b[3]-a[3]))
    return [a[1]+f*(b[1]-a[1]), a[2]+f*(b[2]-a[2]), a[3]+f*yawdiff]


def tf(points, pose, inverse=False):
    arr = np.asarray(points, dtype=float).reshape(-1, 2)
    c, s = math.cos(pose[2]), math.sin(pose[2])
    rot = np.array([[c, s], [-s, c]])
    return (arr - pose[:2]) @ rot.T if inverse else arr @ rot + pose[:2]


def retained_path(memory, pose, t):
    """Offline diagnostic cache only: age and distance gates, no safety guarantee."""
    if memory and 0 <= t-memory[0] <= 1 and math.dist(pose[:2], memory[1][:2]) <= .15:
        return tf(memory[2], pose, inverse=True).tolist()
    return []


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bag', type=Path); p.add_argument('output', type=Path)
    p.add_argument('--checkpoint', type=Path, default=ROOT/'mvp/road_unet_v2.pt')
    p.add_argument('--interval', type=float, default=.5)
    a = p.parse_args()
    if a.interval <= 0: p.error('interval must be positive')
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(a.bag), storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    topic_types = {x.name: x.type for x in reader.get_all_topics_and_types()}
    selected = ['/camera/image_raw', '/scan', '/odom']
    if any(t not in topic_types for t in selected): raise RuntimeError('Bag needs camera, scan and odom')
    reader.set_filter(rosbag2_py.StorageFilter(topics=selected))
    types = {t:get_message(topic_types[t]) for t in selected}
    frames, odom, scans = [], [], []
    bridge = CvBridge(); last = -math.inf
    while reader.has_next():
        topic, data, _, _ = reader.read_next_ext(); msg = deserialize_message(data, types[topic]); t = stamp(msg)
        if topic == '/camera/image_raw' and t-last >= a.interval:
            frames.append((t, bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8').copy(), msg.header.frame_id)); last=t
        elif topic == '/scan': scans.append((t, msg))
        elif topic == '/odom':
            q = msg.pose.pose.orientation
            yaw = math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))
            odom.append((t, msg.pose.pose.position.x, msg.pose.pose.position.y, yaw))
    scans.sort(key=lambda x:x[0]); odom.sort(); times=[x[0] for x in odom]; scan_times=[x[0] for x in scans]
    cfg = yaml.safe_load((ROOT/'robot_description/config/robocar_params.yaml').read_text())
    cx, cy, cz = map(float, cfg['camera_xyz'].split()); lx, ly, _ = map(float, cfg['laser_xyz'].split())
    laser_yaw = float(cfg['laser_rpy'].split()[2]); laser_pose = [lx, ly, laser_yaw]
    cam = CameraGround(640, 480, 320/math.tan(cfg['camera_hfov_rad']/2), cz+cfg['wheel_radius'], float(cfg['camera_rpy'].split()[1]), cx, cy)
    torch.set_num_threads(2); model = RoadUNet(); ckpt = torch.load(a.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['weights']); model.eval()
    a.output.mkdir(parents=True, exist_ok=False); memory = None; rows = []
    for t, image, frame in frames:
        pose = pose_at(odom, times, t)
        if pose is None: continue
        rgb = cv2.cvtColor(cv2.resize(image, (256,192), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb.copy()).permute(2,0,1).float().unsqueeze(0)/255
        with torch.inference_mode(): mask = model(tensor).argmax(1)[0].numpy().astype(np.uint8)+1
        mask = cv2.resize(mask, (640,480), interpolation=cv2.INTER_NEAREST)
        bounds = [choose_boundary(boundary_candidates((mask[206:403]==cls).astype(np.uint8)*255, 206, cam), side, .65, None)
                  for cls, side in ((3, 1), (2, -1))]
        current = center_path(*bounds, .65)
        confidence = 'both' if all(b is not None for b in bounds) else ('one' if any(b is not None for b in bounds) else 'none')
        if confidence == 'both' and len(current) > 2:
            memory = (t, pose, tf(current, pose))
        retained = retained_path(memory, pose, t)
        index = bisect.bisect_left(scan_times, t); choices = [j for j in (index-1, index) if 0 <= j < len(scans)]
        obs = []; known = False; scan_dt = None; valid_beams = 0; unknown_beams = 0; scan_frame = None; scan_data = None
        if choices:
            st, scan = scans[min(choices, key=lambda j: abs(scans[j][0]-t))]; scan_dt = st-t
            spose = pose_at(odom, times, st); scan_frame = scan.header.frame_id
            if abs(scan_dt) <= .15 and spose is not None and scan_frame == 'laser_frame':
                pts = []
                beam_valid = []
                for i, d in enumerate(scan.ranges):
                    if math.isfinite(d) and scan.range_min <= d < scan.range_max:
                        angle = scan.angle_min + i*scan.angle_increment
                        pts.append((d*math.cos(angle), d*math.sin(angle))); valid_beams += 1
                        beam_valid.append(True)
                    else:
                        unknown_beams += 1; beam_valid.append(False)
                obs = tf(tf(tf(pts, laser_pose), spose), pose, inverse=True).round(4).tolist()
                scan_data = {'angle_min': scan.angle_min, 'angle_increment': scan.angle_increment,
                             'range_min': scan.range_min, 'range_max': scan.range_max,
                             'ranges_m': [float(d) if valid else None for d, valid in zip(scan.ranges, beam_valid)],
                             'valid_return_mask': beam_valid}
                known = True
        rows.append({'image_stamp_s': t, 'camera_frame': frame, 'pose_odom': pose,
                     'lane_observations': confidence, 'path_base_m': np.asarray(current).reshape(-1, 2).tolist(),
                     'boundaries': [None if b is None else {'coefficients': b.coefficients.tolist(),
                                    'near_m': b.near, 'far_m': b.far} for b in bounds],
                     'cached_path_base_m': retained, 'cache_age_s': t-memory[0] if retained else None,
                     'scan_available': known, 'scan_frame': scan_frame, 'scan_offset_s': scan_dt,
                     'lidar_points_base_m': obs, 'scan': scan_data, 'valid_beams': valid_beams, 'unknown_beams': unknown_beams})
    info = {'bag': str(a.bag), 'topics': topic_types, 'sampled_frames': len(frames), 'snapshots': len(rows),
            'note': 'Offline diagnostic only. Extrinsics from robot_description config, not recorded TF; finite returns only, all other beams unknown. Cache is not safety validated; do not drive with this output.'}
    (a.output/'snapshots.json').write_text(json.dumps({'metadata': info, 'snapshots': rows}, indent=1)+'\n')
    print(json.dumps({**info, 'topics': list(topic_types), 'scan_available': sum(r['scan_available'] for r in rows),
                      'both_boundaries': sum(r['lane_observations']=='both' for r in rows),
                      'cached': sum(bool(r['cached_path_base_m']) for r in rows)}, indent=2))

if __name__ == '__main__': main()
