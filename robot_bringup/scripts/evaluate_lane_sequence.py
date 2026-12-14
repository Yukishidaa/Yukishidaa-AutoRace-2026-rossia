#!/usr/bin/env python3
"""Capture an ordered synthetic camera sequence and compare to painted meshes."""
import argparse
import json
import math
from pathlib import Path
import struct
import sys

import cv2
import numpy as np
import torch
import yaml

from road_segmentation_pilot import make_scene, capture
from train_road_unet import RoadUNet

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'robocar_controller'))
from robocar_controller.lane_geometry import CameraGround, boundary_candidates, choose_boundary, center_path


def mesh(name):
    data = (ROOT / 'robot_bringup/worlds/autorace_2026/meshes' / name).read_bytes()
    count = struct.unpack_from('<I', data, 80)[0]
    return np.array([[struct.unpack_from('<3f', data, 84 + 50*i + 12 + 12*j)[:2]
                      for j in range(3)] for i in range(count)])


def crossings(triangles, pose, x):
    dx = triangles - pose[:2]
    c, s = math.cos(pose[2]), math.sin(pose[2])
    local = np.stack((c*dx[:,:,0]+s*dx[:,:,1], -s*dx[:,:,0]+c*dx[:,:,1]), axis=-1)
    ys = []
    for i in range(3):
        a, b = local[:, i], local[:, (i+1)%3]
        denom = b[:,0] - a[:,0]
        valid = (np.abs(denom)>1e-8) & ((a[:,0]-x)*(b[:,0]-x)<=0)
        ys.extend((a[valid,1] + (x-a[valid,0])*(b[valid,1]-a[valid,1])/denom[valid]).tolist())
    return np.array(ys)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=Path('recordings/road-unet-v2-yellow/road_unet.pt'))
    parser.add_argument('--course', choices=('straight', 'west_turn'), default='straight')
    args=parser.parse_args()
    out=args.output.resolve(); out.mkdir(parents=True,exist_ok=False)
    # The known straight extends from x=-1.42 to x=+1.05. Frame spacing 0.06 m.
    if args.course == 'straight':
        views={f'frame_{i:02}': (-1.35 + i*.06, -1.74, 0.0, 0.0, 0.0) for i in range(12)}
    else:
        views={f'frame_{i:02}': (-2.15 + .28*(i/11)**2, .81 - .73*(i/11),
                                  -1.57 + .87*(i/11), 0.0, 0.0) for i in range(12)}
    scene=make_scene(out, views, (256,192)); capture(scene, views, required_labels={0,1})
    torch.set_num_threads(4)
    model=RoadUNet(); checkpoint=torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict(checkpoint['weights']); model.eval()
    config=yaml.safe_load((ROOT/'robot_description/config/robocar_params.yaml').read_text())
    cx,cy,cz=map(float,config['camera_xyz'].split()); pitch=float(config['camera_rpy'].split()[1])
    camera=CameraGround(640,480,320/math.tan(config['camera_hfov_rad']/2),cz+config['wheel_radius'],pitch,cx,cy)
    yellow,white=mesh('surface-03.stl'),mesh('surface-02.stl')
    rows=[]
    for name, pose in views.items():
        rgb=cv2.imread(str(out/f'{name}_rgb.png'))
        tensor=torch.from_numpy(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB).copy()).permute(2,0,1).float().unsqueeze(0)/255
        with torch.inference_mode(): mask=model(tensor).argmax(1)[0].numpy().astype(np.uint8)+1
        mask=cv2.resize(mask,(640,480),interpolation=cv2.INTER_NEAREST)
        bounds=[]
        for label,side in ((3,1),(2,-1)):
            part=(mask[int(.43*480):int(.84*480)]==label).astype(np.uint8)*255
            bounds.append(choose_boundary(boundary_candidates(part,int(.43*480),camera),side,.65,None))
        path=center_path(*bounds,.65)
        # Fixed 0.35 m lookahead, no extrapolation beyond the fitted path.
        reference_x=.35
        left=crossings(yellow,pose,reference_x); right=crossings(white,pose,reference_x)
        left=left[(left>0)&(left<.6)]; right=right[(right<0)&(right>-.6)]
        truth=(float((min(left)+max(right))/2) if len(left) and len(right) else None)
        estimated=(float(np.interp(reference_x, [p[0] for p in path], [p[1] for p in path]))
                   if path and path[0][0]<=reference_x<=path[-1][0] else None)
        row={'frame':name,'pose_world':pose[:3],'yellow':bounds[0] is not None,'white':bounds[1] is not None,
             'reference_x_m':reference_x,'estimated_y_m':estimated,'truth_y_m':truth,
             'error_m': estimated-truth if estimated is not None and truth is not None else None}
        rows.append(row)
        vis=cv2.resize(rgb,(640,480))
        if path:
            pts=np.array([camera.to_pixel(*p) for p in path],np.int32)
            cv2.polylines(vis,[pts],False,(0,255,0),2)
        if truth is not None:
            cv2.circle(vis,camera.to_pixel(reference_x,truth),6,(255,0,255),-1)
        cv2.imwrite(str(out/f'{name}_geometry.png'),vis)
    differences=[b['estimated_y_m']-a['estimated_y_m'] for a,b in zip(rows,rows[1:])
                 if a['estimated_y_m'] is not None and b['estimated_y_m'] is not None]
    errors=[r['error_m'] for r in rows if r['error_m'] is not None]
    summary={'frames':len(rows),'comparable':len(errors),'mae_m':float(np.mean(np.abs(errors))) if errors else None,
             'max_abs_error_m':float(np.max(np.abs(errors))) if errors else None,
             'max_adjacent_delta_m':float(np.max(np.abs(differences))) if differences else None,
             'yellow_detected':sum(r['yellow'] for r in rows),'white_detected':sum(r['white'] for r in rows),
             'note':'Synthetic spatial sequence, stationary cameras, not a time series from moving robot. Each path is estimated independently.'}
    (out/'results.json').write_text(json.dumps({'summary':summary,'frames':rows},indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False))

if __name__=='__main__': main()
