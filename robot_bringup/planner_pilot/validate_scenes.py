#!/usr/bin/env python3
"""Independent dense SAT recheck of selected synthetic trajectories (not a safety certificate)."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np


def rectangle(x, y, yaw, left, right, half_width):
    p = np.array([[left,-half_width],[right,-half_width],[right,half_width],[left,half_width]])
    c,s=math.cos(yaw),math.sin(yaw)
    return p @ np.array([[c,s],[-s,c]]) + [x,y]


def overlaps(a,b):
    for p in (a,b):
        edges=np.roll(p,-1,axis=0)-p
        for edge in edges[:2]:
            axis=np.array([-edge[1],edge[0]]); aa=a@axis; bb=b@axis
            if max(aa)<min(bb) or max(bb)<min(aa): return False
    return True


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scenes',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args(); stats=Counter(); failures=[]
    for line in args.scenes.open():
        item=json.loads(line); stats['scenes']+=1
        if item['selected_candidate'] is None: stats['no_candidate']+=1; continue
        stats['checked']+=1; cand=item['candidates'][item['selected_candidate']]; curve=item['road']['curvature_coefficient']; width=item['road']['width_m']
        x=np.linspace(0,1.8,361); y=curve*x*x+(cand['offset']+cand['wave']*np.cos(np.pi*x/1.8))*np.sin(np.pi*x/1.8)**2
        heading=np.arctan(np.gradient(y,x)); obstacles=[]
        for ox,oy,length,w,angle in item['obstacles_xy_length_width_yaw']:
            obstacles.append(rectangle(ox,oy,angle,-length/2,length/2,w/2))
        for px,py,angle in zip(x,y,heading):
            body=rectangle(px,py,angle,-.213,.066,.108)
            if any(overlaps(body, o) for o in obstacles):
                failures.append({'id':item['id'],'kind':'collision','x_m':float(px)}); stats['collision']+=1; break
            if np.any(np.abs(body[:,1]-curve*body[:,0]**2)>width/2*np.sqrt(1+(2*curve*body[:,0])**2)):
                failures.append({'id':item['id'],'kind':'boundary','x_m':float(px)}); stats['boundary']+=1; break
    result={'counts':dict(stats),'failures':failures,'step_m':.005,
            'note':'Independent separating-axis rectangle collision check on selected path only. Road check uses same analytic road approximation. No continuous guarantee, dynamics or real-world validation.'}
    s=json.dumps(result,indent=2)+'\n'
    if args.output:args.output.write_text(s)
    print(s)

if __name__=='__main__':main()
