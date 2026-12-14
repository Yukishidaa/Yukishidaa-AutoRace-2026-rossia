#!/usr/bin/env python3
"""Experimental U-Net perception feeding the existing Pure Pursuit controller."""
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import rclpy
from rclpy.time import Time
import torch
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image

from train_road_unet import RoadUNet
from robocar_controller.lane_follower import LaneFollower
from robocar_controller.lane_geometry import CameraGround, boundary_candidates, choose_boundary, center_path, lookahead_point


class UnetFollower(LaneFollower):
    def __init__(self):
        super().__init__()
        model_path = self.declare_parameter('model_path', '').value
        if not model_path:
            raise ValueError('model_path must name a U-Net checkpoint')
        self.model = RoadUNet()
        checkpoint = torch.load(Path(model_path), map_location='cpu', weights_only=True)
        if checkpoint['resolution'] != [256, 192] or tuple(checkpoint['labels']) != ('road','white','yellow','outside','obstacle'):
            raise ValueError('Unsupported checkpoint format')
        self.model.load_state_dict(checkpoint['weights'])
        self.model.eval()
        self.mask_debug = self.create_publisher(Image, '/unet/segmentation_debug', qos_profile_sensor_data)
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        self._p['max_speed'] = min(float(self._p['max_speed']), 0.06)
        self._p['min_turn_speed'] = min(float(self._p['min_turn_speed']), 0.04)
        self.get_logger().info('U-Net loaded; maximum speed is 0.06 m/s')

    def _on_image(self, msg):
        self._error = None
        now = self.get_clock().now()
        age = (now - Time.from_msg(msg.header.stamp)).nanoseconds * 1e-9
        if age < 0 or age > float(self._p['camera_timeout_s']):
            return
        started = time.monotonic()
        try:
            image = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            if self._p['wait_for_green']:
                self._traffic.update(image)
            small = cv2.resize(image, (256, 192), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().unsqueeze(0) / 255
            with torch.inference_mode():
                mask = self.model(tensor).argmax(1)[0].numpy().astype(np.uint8) + 1
            h, w = image.shape[:2]
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
            if self.mask_debug.get_subscription_count():
                colors = np.array([[0, 0, 0], [70, 190, 65], [255, 255, 255],
                                   [0, 220, 245], [210, 135, 80], [190, 70, 235]], dtype=np.uint8)
                colored = colors[mask]
                overlay = cv2.addWeighted(image, 0.55, colored, 0.45, 0.0)
                debug = self._bridge.cv2_to_imgmsg(overlay, encoding='bgr8')
                debug.header = msg.header
                self.mask_debug.publish(debug)
            top, bottom = int(h * .43), int(h * .84)
            camera = CameraGround(w,h,self._focal_px(w),float(self._p['camera_height_m']),
                                  float(self._p['camera_pitch_rad']),float(self._p['camera_forward_m']),
                                  float(self._p['camera_lateral_m']))
            boundaries = []
            for cls, side, previous in ((3, 1, self._left_boundary), (2, -1, self._right_boundary)):
                binary = (mask[top:bottom] == cls).astype(np.uint8) * 255
                candidates = boundary_candidates(binary, top, camera)
                boundaries.append(choose_boundary(candidates, side, self._lane_width_m, previous))
            self._left_boundary, self._right_boundary = boundaries
            self._path = center_path(*boundaries, self._lane_width_m)
            self._goal = lookahead_point(self._path, float(self._p['lookahead_m']))
            self._block_bearing = self._find_block_bearing(image) if self._blocks_passed < 3 else None
            current_age = (self.get_clock().now() - Time.from_msg(msg.header.stamp)).nanoseconds * 1e-9
            if self._goal is None or current_age < 0 or current_age > float(self._p['camera_timeout_s']):
                return
            forward, lateral = self._goal
            self._curvature = 2.0*lateral/max(forward*forward+lateral*lateral, .03)
            self._error = float(np.clip(-lateral/max(self._lane_width_m/2, .1), -1, 1))
            self._turn_demand = min(1.0, abs(self._curvature)/5)
            self._last_frame_time = self.get_clock().now()
            self._publish_debug(image, camera)
            self.get_logger().info(f'U-Net inference+geometry {(time.monotonic()-started)*1000:.1f} ms', throttle_duration_sec=5.0)
        except Exception as error:
            self._error = None
            self._block_bearing = None
            self.get_logger().error(f'U-Net image failed: {error}', throttle_duration_sec=2.0)


def main():
    rclpy.init()
    node = UnetFollower()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node._publish(0.0, 0.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
