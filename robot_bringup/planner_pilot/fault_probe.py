#!/usr/bin/env python3
"""Isolated Gazebo sensor relay and fault observer; never publishes motion commands."""
import argparse
import json
import math
from pathlib import Path
import time

from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import String


class Probe(Node):
    def __init__(self, mode):
        super().__init__('planner_fault_probe')
        self.mode=mode; self.started=time.monotonic(); self.active=None; self.end=None
        self.commands=[]; self.positions=[]; self.reasons=[]; self.first_motion=None; self.cam_count=0; self.scan_count=0; self.affected=0
        self.cam_pub=self.create_publisher(Image, '/probe/camera', qos_profile_sensor_data)
        self.scan_pub=self.create_publisher(LaserScan, '/probe/scan', qos_profile_sensor_data)
        self.create_subscription(Image, '/camera/image_raw', self.camera, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.scan, qos_profile_sensor_data)
        self.create_subscription(TwistStamped, '/cmd_vel', self.command, 10)
        self.create_subscription(Odometry, '/odom', self.odom, qos_profile_sensor_data)
        self.create_subscription(String, '/unet/guard_status', self.status, 10)

    def injecting(self): return self.active is not None and time.monotonic()-self.active < 4.0

    def camera(self, msg):
        if self.injecting() and self.mode=='camera_loss': self.affected+=1; return
        if self.injecting() and self.mode=='covered_image': msg.data = bytes(len(msg.data)); self.affected+=1
        if self.injecting() and self.mode=='covered_roi':
            data = bytearray(msg.data)
            begin = int(msg.height*.43)*msg.step; end = int(msg.height*.84)*msg.step
            data[begin:end] = bytes(end-begin)
            msg.data = bytes(data)
            self.affected+=1
        self.cam_pub.publish(msg); self.cam_count+=1

    def scan(self, msg):
        if self.injecting() and self.mode=='lidar_loss': self.affected+=1; return
        self.scan_pub.publish(msg); self.scan_count+=1

    def command(self,msg):
        now=time.monotonic(); self.commands.append((now,float(msg.twist.linear.x),float(msg.twist.angular.z)))
        if abs(msg.twist.linear.x) > .005 and self.first_motion is None: self.first_motion=now
        if (self.active is None and self.first_motion is not None and now-self.first_motion >= .75
                and abs(msg.twist.linear.x) > .005):
            self.active=now; self.get_logger().info('FAULT INJECTION STARTED: '+self.mode)
        if self.active is not None and now-self.active >= 6.0: self.end=now

    def odom(self,msg):
        self.positions.append((time.monotonic(),float(msg.pose.pose.position.x),float(msg.pose.pose.position.y)))

    def status(self,msg): self.reasons.append((time.monotonic(),msg.data))

    def result(self):
        if self.active is None: return {'mode': self.mode, 'valid':False, 'reason':'no initial motion'}
        t=self.active
        during=[(x-t,v,w) for x,v,w in self.commands if t <= x <= t+3.8]
        final=[(x,v,w) for x,v,w in self.commands if t+2 <= x <= t+3.8]
        poses=[(x,y) for when,x,y in self.positions if t+2 <= when <= t+3.8]
        all_reasons=sorted(set(r for when,r in self.reasons if t <= when <= t+4))
        zeros=[dt for dt,v,w in during if abs(v)<.001 and abs(w)<.001]
        after=[v for when,v,w in self.commands if t+4.3 <= when <= t+6 and abs(v)>.005]
        return {'mode':self.mode,'valid':bool(final and len(poses)>=2 and self.affected>0),'fault_duration_wall_s':4.0,
                'affected_sensor_messages':self.affected,
                'first_zero_after_fault_s':zeros[0] if zeros else None,
                'settled_final_nonzero_messages':sum(abs(v)>=.001 or abs(w)>=.001 for _,v,w in final),
                'settled_final_command_samples':len(final),
                'settled_position_displacement_m':math.dist(poses[0],poses[-1]) if len(poses)>=2 else None,
                'guard_reasons_during_fault':all_reasons,'motion_after_restoring':bool(after),
                'forwarded_camera_messages':self.cam_count,'forwarded_lidar_messages':self.scan_count,
                'notes':'Wall-time injection; covered_image blacks out the whole image; covered_roi blacks out the controller ROI, not just paint. Pose displacement is endpoint separation, not total braking distance. Guard status does not contain follower lane-loss reason.'}


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('covered_image','covered_roi','camera_loss','lidar_loss'));p.add_argument('output',type=Path);args=p.parse_args()
    rclpy.init();node=Probe(args.mode)
    try:
        while rclpy.ok() and node.end is None and time.monotonic()-node.started < 55:
            rclpy.spin_once(node,timeout_sec=.1)
        result=node.result();args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)
    finally: node.destroy_node();rclpy.try_shutdown()

if __name__=='__main__':main()
