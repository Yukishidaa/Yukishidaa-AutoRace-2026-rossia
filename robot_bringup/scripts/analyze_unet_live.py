#!/usr/bin/env python3
"""Evaluate U-Net lane centers on a recorded ROS 2 bag, entirely offline."""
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

from train_road_unet import RoadUNet
from evaluate_lane_sequence import mesh, crossings
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'robocar_controller'))
from robocar_controller.lane_geometry import CameraGround, boundary_candidates, choose_boundary, center_path


def timestamp(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bag',type=Path); parser.add_argument('output',type=Path)
    parser.add_argument('--checkpoint',type=Path,default=Path('recordings/road-unet-v2-yellow/road_unet.pt'))
    args=parser.parse_args(); args.output.mkdir(parents=True,exist_ok=False)
    reader=rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(args.bag),storage_id='mcap'),rosbag2_py.ConverterOptions('',''))
    reader.set_filter(rosbag2_py.StorageFilter(topics=['/camera/image_raw','/odom','/cmd_vel']))
    types={x.name:get_message(x.type) for x in reader.get_all_topics_and_types()}
    frames=[]; odom=[]; cmds=[]; last=-math.inf; bridge=CvBridge()
    while reader.has_next():
        topic,buf,_,_=reader.read_next_ext(); msg=deserialize_message(buf,types[topic]); t=timestamp(msg.header.stamp)
        if topic=='/camera/image_raw' and t-last>=.45:
            frames.append((t,bridge.imgmsg_to_cv2(msg,desired_encoding='bgr8').copy())); last=t
        elif topic=='/odom':
            q=msg.pose.pose.orientation; yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
            odom.append((t,msg.pose.pose.position.x,msg.pose.pose.position.y,yaw))
        elif topic=='/cmd_vel': cmds.append((t,msg.twist.linear.x,msg.twist.angular.z))
    if len(odom)<2 or not frames: raise RuntimeError('Bag has no recorded images or odometry')
    odom.sort(); times=[o[0] for o in odom]; torch.set_num_threads(4)
    model=RoadUNet(); model.load_state_dict(torch.load(args.checkpoint,map_location='cpu',weights_only=True)['weights']); model.eval()
    cfg=yaml.safe_load((ROOT/'robot_description/config/robocar_params.yaml').read_text()); cx,cy,cz=map(float,cfg['camera_xyz'].split())
    cam=CameraGround(640,480,320/math.tan(cfg['camera_hfov_rad']/2),cz+cfg['wheel_radius'],float(cfg['camera_rpy'].split()[1]),cx,cy)
    yellow,white=mesh('surface-03.stl'),mesh('surface-02.stl')
    output=[]; last_world=None
    for t,img in frames:
        idx=bisect.bisect_left(times,t)
        if idx==0 or idx==len(times): continue
        a,b=odom[idx-1],odom[idx]
        if b[0]-a[0]>.15 or t-a[0]>.10 or b[0]-t>.10: continue
        alpha=(t-a[0])/(b[0]-a[0]); turn=math.atan2(math.sin(b[3]-a[3]),math.cos(b[3]-a[3]))
        pose=(a[1]+alpha*(b[1]-a[1]),a[2]+alpha*(b[2]-a[2]),a[3]+alpha*turn)
        small=cv2.resize(img,(256,192),interpolation=cv2.INTER_AREA)
        x=torch.from_numpy(cv2.cvtColor(small,cv2.COLOR_BGR2RGB).copy()).permute(2,0,1).float().unsqueeze(0)/255
        with torch.inference_mode(): labels=model(x).argmax(1)[0].numpy().astype(np.uint8)+1
        labels=cv2.resize(labels,(640,480),interpolation=cv2.INTER_NEAREST)
        bounds=[]
        for cls,side in ((3,1),(2,-1)):
            m=(labels[int(.43*480):int(.84*480)]==cls).astype(np.uint8)*255
            bounds.append(choose_boundary(boundary_candidates(m,int(.43*480),cam),side,.65,None))
        path=center_path(*bounds,.65)
        c,s=math.cos(pose[2]),math.sin(pose[2]); arr=np.array(path).reshape((-1,2))
        world=arr@np.array([[c,s],[-s,c]])+pose[:2] if len(arr) else np.empty((0,2))
        # Compare point clouds within shared local forward window, symmetric nearest distances.
        delta=None
        if last_world is not None and len(world)>2 and t-last_world[0]<=1.0:
            prev=last_world[1]; inv=(prev-pose[:2])@np.array([[c,-s],[s,c]])
            prev=prev[(inv[:,0]>=.2)&(inv[:,0]<=.6)]
            cur=world[(arr[:,0]>=.2)&(arr[:,0]<=.6)]
            if len(prev)>2 and len(cur)>2:
                d=np.linalg.norm(prev[:,None,:]-cur[None,:,:],axis=2)
                delta=float((np.mean(d.min(axis=0))+np.mean(d.min(axis=1)))/2)
        last_world=(t,world) if len(world)>2 else None
        # Gazebo spawn is known and the initial odom origin is fixed at spawn.
        worldpose=(-1.42+pose[0],-1.74+pose[1],pose[2]); xx=.35
        yl=crossings(yellow,worldpose,xx); wh=crossings(white,worldpose,xx)
        yl=yl[(yl>0)&(yl<.6)]; wh=wh[(wh<0)&(wh>-.6)]
        truth=float((min(yl)+max(wh))/2) if len(yl) and len(wh) else None
        estimate=float(np.interp(xx,arr[:,0],arr[:,1])) if len(arr)>1 and arr[0,0]<=xx<=arr[-1,0] else None
        row={'t':t,'pose_odom':pose,'yellow':bounds[0] is not None,'white':bounds[1] is not None,
             'path_points':len(path),'center_y_035_m':estimate,'reference_y_035_m':truth,
             'error_m':estimate-truth if estimate is not None and truth is not None else None,
             'adjacent_world_path_distance_m':delta}
        output.append(row)
        if len(path)>1: cv2.polylines(img,[np.array([cam.to_pixel(*p) for p in path],np.int32)],False,(0,255,0),2)
        if truth is not None: cv2.circle(img,cam.to_pixel(xx,truth),6,(255,0,255),-1)
        cv2.putText(img,f't={t:.1f} y={bounds[0] is not None} w={bounds[1] is not None}',(8,25),0,.65,(255,255,255),2)
        cv2.imwrite(str(args.output/f'{len(output):04}.jpg'),img,[cv2.IMWRITE_JPEG_QUALITY,85])
    err=np.array([r['error_m'] for r in output if r['error_m'] is not None]); d=np.array([r['adjacent_world_path_distance_m'] for r in output if r['adjacent_world_path_distance_m'] is not None])
    moving=[c for c in cmds if abs(c[1])>.001]; distance=sum(math.hypot(b[1]-a[1],b[2]-a[2]) for a,b in zip(odom,odom[1:]))
    summary={'sampled_images':len(frames),'processed_with_odom':len(output),'odom_distance_m':distance,
             'movement_command_count':len(moving),'yellow_found':sum(r['yellow'] for r in output),'white_found':sum(r['white'] for r in output),
             'path_found':sum(r['path_points']>0 for r in output),'reference_comparable':len(err),
             'center_abs_error_median_m':float(np.median(np.abs(err))) if len(err) else None,
             'center_abs_error_p95_m':float(np.percentile(np.abs(err),95)) if len(err) else None,
             'adjacent_path_pairs':len(d),'adjacent_world_path_distance_median_m':float(np.median(d)) if len(d) else None,
             'adjacent_world_path_distance_p95_m':float(np.percentile(d,95)) if len(d) else None,
             'notes':'0.45 s image subsampling; odometry interpolation; world reference assumes spawn-to-odom alignment; symmetric point-cloud distance includes along-path sampling effects; ground truth crossings may be ambiguous.'}
    (args.output/'analysis.json').write_text(json.dumps({'summary':summary,'frames':output},indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__': main()
