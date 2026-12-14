#!/usr/bin/env python3
"""Summarize recorded data coverage; this does not establish safety."""
import argparse
import bisect
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
import rosbag2_py
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('bag', type=Path); p.add_argument('--output', type=Path)
    a = p.parse_args(); reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(a.bag), storage_id='mcap'), rosbag2_py.ConverterOptions('', ''))
    all_types = {x.name:x.type for x in reader.get_all_topics_and_types()}
    requested = ['/camera/image_raw','/camera/camera_info','/scan','/odom','/tf','/tf_static','/cmd_vel','/unet/candidate_cmd_vel','/unet/guard_status']
    topics = [t for t in requested if t in all_types]; reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    types = {t:get_message(all_types[t]) for t in topics}; counts=Counter(); statuses=Counter(); stamps=defaultdict(list)
    frames=defaultdict(Counter); odom=[]; final_nonzero=0; candidates_nonzero=0; transforms=Counter(); odom_tf=[]
    while reader.has_next():
        topic, data, _, _ = reader.read_next_ext(); counts[topic]+=1
        msg=deserialize_message(data, types[topic])
        if hasattr(msg, 'header'):
            h=msg.header; stamps[topic].append(h.stamp.sec+h.stamp.nanosec*1e-9); frames[topic][h.frame_id]+=1
        if topic=='/unet/guard_status': statuses[msg.data]+=1
        if topic=='/odom': odom.append((msg.pose.pose.position.x, msg.pose.pose.position.y))
        if topic in ('/cmd_vel','/unet/candidate_cmd_vel') and abs(msg.twist.linear.x)>.001:
            if topic=='/cmd_vel': final_nonzero+=1
            else: candidates_nonzero+=1
        if topic in ('/tf','/tf_static'):
            for tf in msg.transforms:
                transforms[f'{tf.header.frame_id}->{tf.child_frame_id}'] += 1
                if tf.header.frame_id == 'odom' and tf.child_frame_id == 'base_footprint':
                    odom_tf.append(tf.header.stamp.sec+tf.header.stamp.nanosec*1e-9)
    gaps={}
    for topic, t in stamps.items():
        d=np.diff(sorted(t)); d=d[d>0]
        if len(d): gaps[topic]={'median_s':float(np.median(d)), 'p95_s':float(np.percentile(d,95)), 'max_s':float(np.max(d))}
    odom_tf.sort(); bracketed=0
    for t in stamps['/camera/image_raw']:
        i=bisect.bisect_left(odom_tf,t)
        if 0 < i < len(odom_tf) and max(t-odom_tf[i-1],odom_tf[i]-t) <= .1: bracketed += 1
    output={'bag':str(a.bag), 'counts':dict(counts), 'missing_topics':[t for t in requested if not counts[t]],
            'header_gap_s':gaps, 'frames':{k:dict(v) for k,v in frames.items()}, 'transforms':dict(transforms),
            'guard_status_counts':dict(statuses), 'nonzero_final_commands':final_nonzero,
            'nonzero_candidate_commands':candidates_nonzero,
            'odom_distance_m':sum(math.dist(x,y) for x,y in zip(odom,odom[1:])),
            'camera_frames_with_bracketing_odom_tf_100ms':bracketed,
            'note':'Header gaps are simulation-time measurements; status counts are publications, not durations or unique stop events. TF bracketing checks timestamps only, not tf2 interpolation or calibration.'}
    result=json.dumps(output,indent=2)+'\n'
    if a.output: a.output.write_text(result)
    print(result)

if __name__=='__main__': main()
