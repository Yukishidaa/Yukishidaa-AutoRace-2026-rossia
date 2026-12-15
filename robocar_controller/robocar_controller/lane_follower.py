"""Simple vision lane follower with camera and front-obstacle watchdogs."""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np
from cv_bridge import CvBridge
from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, LaserScan

from .lane_geometry import (
    Boundary, CameraGround, boundary_candidates, center_path, choose_boundary,
    lookahead_point,
)
from .traffic_light import StartTrafficLight


class LaneFollower(Node):
    def __init__(self) -> None:
        super().__init__('lane_follower')
        self.declare_parameter('max_speed', 0.12)
        self.declare_parameter('min_turn_speed', 0.06)
        self.declare_parameter('max_angular_speed', 0.8)
        self.declare_parameter('lookahead_m', 0.28)
        self.declare_parameter('max_angular_acceleration', 1.6)
        self.declare_parameter('max_linear_acceleration', 0.25)
        self.declare_parameter('block_detection_distance_m', 0.85)
        self.declare_parameter('block_pass_clearance_m', 0.28)
        self.declare_parameter('block_release_distance_m', 0.22)
        self.declare_parameter('block_max_lane_offset_m', 0.18)
        self.declare_parameter('avoid_speed', 0.05)
        self.declare_parameter('wait_for_green', False)
        self.declare_parameter('camera_timeout_s', 0.4)
        self.declare_parameter('lidar_timeout_s', 0.4)
        self.declare_parameter('obstacle_distance_m', 0.35)
        self.declare_parameter('obstacle_half_angle_rad', 0.35)
        self.declare_parameter('lane_width_m', 0.65)
        self.declare_parameter('camera_height_m', 0.103)
        self.declare_parameter('camera_pitch_rad', 0.20)
        self.declare_parameter('camera_hfov_rad', 2.007128639793479)
        self.declare_parameter('camera_forward_m', 0.065)
        self.declare_parameter('camera_lateral_m', -0.00567)
        self.declare_parameter('yellow_hue_min', 15)
        self.declare_parameter('yellow_hue_max', 40)
        self.declare_parameter('yellow_sat_min', 70)
        self.declare_parameter('yellow_value_min', 130)
        self.declare_parameter('white_value_min', 170)
        self.declare_parameter('white_sat_max', 70)

        self._p = {name: self.get_parameter(name).value for name in (
            'max_speed', 'min_turn_speed', 'max_angular_speed', 'lookahead_m',
            'max_angular_acceleration', 'max_linear_acceleration',
            'block_detection_distance_m', 'block_pass_clearance_m',
            'block_release_distance_m', 'block_max_lane_offset_m', 'avoid_speed',
            'wait_for_green',
            'camera_timeout_s',
            'lidar_timeout_s',
            'obstacle_distance_m', 'obstacle_half_angle_rad', 'lane_width_m',
            'camera_height_m', 'camera_pitch_rad', 'camera_hfov_rad',
            'camera_forward_m', 'camera_lateral_m',
            'yellow_hue_min', 'yellow_hue_max', 'yellow_sat_min', 'yellow_value_min',
            'white_value_min', 'white_sat_max',
        )}
        self._bridge = CvBridge()
        self._traffic = StartTrafficLight()
        self._last_frame_time = None
        self._last_scan_time = None
        self._error: Optional[float] = None
        self._curvature = 0.0
        self._turn_demand = 0.0
        self._last_angular = 0.0
        self._last_speed = 0.0
        self._left_boundary: Optional[Boundary] = None
        self._right_boundary: Optional[Boundary] = None
        self._path: list[tuple[float, float]] = []
        self._goal: Optional[tuple[float, float]] = None
        self._lane_width_m = float(self._p['lane_width_m'])
        self._obstacle = False
        self._block_bearing: Optional[float] = None
        self._block_point: Optional[tuple[float, float]] = None
        self._avoid_side = 0
        self._last_block_time = None
        self._odom_pose: Optional[tuple[float, float, float]] = None
        self._tracked_block_odom: Optional[tuple[float, float]] = None
        self._avoid_offset_m = 0.0
        self._pass_offset_m: Optional[float] = None
        self._blocks_passed = 0
        self._next_avoid_side = 0
        self._mode = 'STARTING'
        self._stop_reason = ''
        self._yellow_pixels = 0
        self._white_pixels = 0
        self._yellow_line_rows = 0
        self._white_line_rows = 0
        self._pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self._debug_pub = self.create_publisher(Image, '/lane/debug_image', qos_profile_sensor_data)
        self.create_subscription(
            Image, '/camera/image_raw', self._on_image, qos_profile_sensor_data
        )
        self.create_subscription(
            LaserScan, '/scan', self._on_scan, qos_profile_sensor_data
        )
        self.create_subscription(
            Odometry, '/odom', self._on_odom, qos_profile_sensor_data
        )
        self.create_timer(0.05, self._control_tick)

    def _on_image(self, msg: Image) -> None:
        self._last_frame_time = self.get_clock().now()
        try:
            image = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            if self._p['wait_for_green']:
                self._traffic.update(image)
            height, width = image.shape[:2]
            roi_top = int(height * 0.43)
            roi_bottom = int(height * 0.84)
            hsv = cv2.cvtColor(image[roi_top:roi_bottom, :], cv2.COLOR_BGR2HSV)
            self._block_bearing = (
                self._find_block_bearing(image) if self._blocks_passed < 3 else None
            )
            yellow = cv2.inRange(
                hsv,
                np.array([
                    self._p['yellow_hue_min'], self._p['yellow_sat_min'],
                    self._p['yellow_value_min'],
                ]),
                np.array([self._p['yellow_hue_max'], 255, 255]),
            )
            white = cv2.inRange(
                hsv,
                np.array([0, 0, self._p['white_value_min']]),
                np.array([180, self._p['white_sat_max'], 255]),
            )
            self._yellow_pixels = int(cv2.countNonZero(yellow))
            self._white_pixels = int(cv2.countNonZero(white))
            camera = CameraGround(
                width=width,
                height=height,
                focal=self._focal_px(width),
                camera_height=float(self._p['camera_height_m']),
                pitch=float(self._p['camera_pitch_rad']),
                forward_offset=float(self._p['camera_forward_m']),
                lateral_offset=float(self._p['camera_lateral_m']),
            )
            left_candidates = boundary_candidates(yellow, roi_top, camera)
            right_candidates = boundary_candidates(white, roi_top, camera)
            self._yellow_line_rows = sum(candidate.rows for candidate in left_candidates)
            self._white_line_rows = sum(candidate.rows for candidate in right_candidates)
            left = choose_boundary(
                left_candidates, 1, self._lane_width_m, self._left_boundary,
            )
            right = choose_boundary(
                right_candidates, -1, self._lane_width_m, self._right_boundary,
            )
            self._left_boundary = left
            self._right_boundary = right
            self._path = center_path(left, right, self._lane_width_m)
            self._goal = lookahead_point(self._path, float(self._p['lookahead_m']))
            if self._goal is None:
                self._error = None
                self._publish_debug(image, camera)
                return
            forward, lateral = self._goal
            distance_sq = forward * forward + lateral * lateral
            self._curvature = 2.0 * lateral / max(distance_sq, 0.03)
            self._error = float(np.clip(-lateral / max(self._lane_width_m / 2.0, 0.1), -1.0, 1.0))
            self._turn_demand = min(1.0, abs(self._curvature) / 5.0)
            self._publish_debug(image, camera)
        except Exception as exc:  # malformed frames must result in a safe stop
            self.get_logger().warning(f'Could not process camera frame: {exc}')
            self._error = None
            self._block_bearing = None

    @staticmethod
    def _find_block_bearing(image: np.ndarray) -> Optional[float]:
        height, width = image.shape[:2]
        hsv = cv2.cvtColor(image[int(height * 0.20):int(height * 0.80), :], cv2.COLOR_BGR2HSV)
        orange = cv2.inRange(hsv, np.array([4, 130, 100]), np.array([18, 255, 255]))
        count, _, stats, centroids = cv2.connectedComponentsWithStats(orange, connectivity=8)
        blocks = []
        for label in range(1, count):
            _, _, component_width, component_height, area = stats[label]
            if area >= 100 and component_width >= 8 and component_height >= 14:
                blocks.append((area, float(centroids[label, 0])))
        if not blocks:
            return None
        center_x = max(blocks)[1]
        focal_px = (width / 2.0) / math.tan(2.007128639793479 / 2.0)
        return -math.atan2(center_x - width / 2.0, focal_px)

    def _focal_px(self, width: int) -> float:
        return (width / 2.0) / math.tan(float(self._p['camera_hfov_rad']) / 2.0)

    def _publish_debug(
        self, image: np.ndarray, camera: CameraGround,
    ) -> None:
        if self._debug_pub.get_subscription_count() == 0:
            return
        debug = image.copy()
        height, width = debug.shape[:2]
        cv2.line(debug, (width // 2, 0), (width // 2, height - 1), (255, 0, 0), 1)
        for boundary, color in (
            (self._left_boundary, (0, 255, 255)),
            (self._right_boundary, (255, 255, 0)),
        ):
            if boundary is None:
                continue
            pixels = [
                camera.to_pixel(float(forward), boundary.lateral(float(forward)))
                for forward in np.linspace(boundary.near, boundary.far, 20)
            ]
            cv2.polylines(debug, [np.asarray(pixels, dtype=np.int32)], False, color, 2)
        if self._path:
            pixels = [camera.to_pixel(*point) for point in self._path]
            cv2.polylines(debug, [np.asarray(pixels, dtype=np.int32)], False, (0, 255, 0), 2)
        if self._goal is not None:
            cv2.circle(debug, camera.to_pixel(*self._goal), 7, (0, 0, 255), -1)
        if self._block_bearing is not None:
            focal_px = (width / 2.0) / math.tan(2.007128639793479 / 2.0)
            block_x = int(width / 2.0 - focal_px * math.tan(self._block_bearing))
            cv2.line(debug, (block_x, int(height * 0.25)),
                     (block_x, int(height * 0.75)), (0, 140, 255), 2)
        active_block = self._active_block_point()
        block_distance = math.hypot(*active_block) if active_block is not None else None
        label = self._mode
        if block_distance is not None:
            label += f' block={block_distance:.2f}m'
            label += f' side={self._avoid_side:+d}'
        if self._avoid_offset_m:
            label += f' offset={self._avoid_offset_m:+.2f}m'
        label += f' width={self._lane_width_m:.2f}m passed={self._blocks_passed}'
        if self._p['wait_for_green']:
            label += f' light={self._traffic.color}'
        if self._goal is not None:
            label += f' goal=({self._goal[0]:.2f},{self._goal[1]:+.2f})m'
        cv2.putText(debug, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (255, 255, 255), 2)
        status = (
            f'yellow={"yes" if self._left_boundary is not None else "no"} '
            f'white={"yes" if self._right_boundary is not None else "no"}'
        )
        if self._stop_reason:
            status += f' stop={self._stop_reason}'
        cv2.putText(debug, status, (12, 55), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (255, 255, 255), 2)
        self._debug_pub.publish(self._bridge.cv2_to_imgmsg(debug, encoding='bgr8'))

    def _on_scan(self, msg: LaserScan) -> None:
        self._last_scan_time = self.get_clock().now()
        half_angle = float(self._p['obstacle_half_angle_rad'])
        # The robocar's laser_frame is rotated by pi around base_link, so
        # angle pi in /scan points to the robot's forward direction.
        nearest = math.inf
        block_match = None
        for index, distance in enumerate(msg.ranges):
            angle = msg.angle_min + index * msg.angle_increment
            forward_error = math.atan2(
                math.sin(angle - math.pi), math.cos(angle - math.pi)
            )
            if not (math.isfinite(distance) and msg.range_min <= distance <= msg.range_max):
                continue
            if abs(forward_error) <= half_angle:
                nearest = min(nearest, distance)
            if (
                self._block_bearing is not None
                and abs(self._block_bearing) < 0.8
                and abs(forward_error - self._block_bearing) < 0.45
                and distance < float(self._p['block_detection_distance_m'])
            ):
                if block_match is None or distance < block_match[0]:
                    block_match = (distance, forward_error)
        self._obstacle = nearest < float(self._p['obstacle_distance_m'])
        if block_match is None:
            self._block_point = None
            if (
                self._odom_pose is None
                and self._last_block_time is not None
                and (self.get_clock().now() - self._last_block_time).nanoseconds * 1e-9 > 0.6
            ):
                self._avoid_side = 0
        else:
            self._last_block_time = self.get_clock().now()
            distance, bearing = block_match
            self._block_point = (
                distance * math.cos(bearing), distance * math.sin(bearing),
            )
            if self._avoid_side == 0:
                if self._blocks_passed > 0 and self._next_avoid_side:
                    self._avoid_side = self._next_avoid_side
                else:
                    lateral = self._block_point[1]
                    lane_lateral = self._lane_lateral_at(self._block_point[0] - 0.13)
                    if lane_lateral is not None:
                        lateral -= lane_lateral
                    if abs(lateral) < 0.04:
                        self._avoid_side = -1 if (self._error or 0.0) >= 0.0 else 1
                    else:
                        self._avoid_side = -1 if lateral > 0.0 else 1
            if self._tracked_block_odom is None and self._odom_pose is not None:
                x, y, yaw = self._odom_pose
                forward, lateral = self._block_point
                forward -= 0.13  # laser_frame is 13 cm behind base_link
                self._tracked_block_odom = (
                    x + math.cos(yaw) * forward - math.sin(yaw) * lateral,
                    y + math.sin(yaw) * forward + math.cos(yaw) * lateral,
                )

    def _on_odom(self, msg: Odometry) -> None:
        pose = msg.pose.pose
        q = pose.orientation
        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )
        x, y = pose.position.x, pose.position.y
        self._odom_pose = (x, y, yaw)
        if self._tracked_block_odom is None:
            return
        dx = self._tracked_block_odom[0] - x
        dy = self._tracked_block_odom[1] - y
        forward = math.cos(yaw) * dx + math.sin(yaw) * dy
        if forward < -float(self._p['block_release_distance_m']):
            self._blocks_passed += 1
            self._next_avoid_side = -self._avoid_side
            self._avoid_side = 0
            self._tracked_block_odom = None
            self._block_point = None
            self._pass_offset_m = None
            self.get_logger().info(
                f'Passed construction block {self._blocks_passed}; '
                f'next avoidance side {self._next_avoid_side:+d}'
            )

    def _active_block_point(self) -> Optional[tuple[float, float]]:
        if self._tracked_block_odom is not None and self._odom_pose is not None:
            x, y, yaw = self._odom_pose
            dx = self._tracked_block_odom[0] - x
            dy = self._tracked_block_odom[1] - y
            return (
                math.cos(yaw) * dx + math.sin(yaw) * dy,
                -math.sin(yaw) * dx + math.cos(yaw) * dy,
            )
        return self._block_point

    def _lane_lateral_at(self, forward: float) -> Optional[float]:
        if not self._path or forward < self._path[0][0] - 0.08 or forward > self._path[-1][0] + 0.08:
            return None
        return float(np.interp(
            forward,
            [point[0] for point in self._path],
            [point[1] for point in self._path],
        ))

    def _block_avoidance_offset(self, forward: float, lateral: float) -> float:
        offset = self._pass_offset_m
        if offset is None:
            if not 0.0 <= forward < 0.80:
                return 0.0
            lane_at_block = self._lane_lateral_at(forward)
            # A lidar return is a surface point. Allow a small band beyond the
            # nominal marking before discarding a camera-confirmed block.
            if lane_at_block is None or abs(lateral - lane_at_block) > self._lane_width_m / 2 + 0.06:
                return 0.0
            # Preserve space for the chassis and a small tracking margin.
            limit = min(float(self._p['block_max_lane_offset_m']),
                        max(0.0, self._lane_width_m / 2 - 0.11 - 0.03))
            distance_on_avoid_side = self._avoid_side * (lateral - lane_at_block)
            clearance = float(self._p['block_pass_clearance_m'])
            shift = float(np.clip(distance_on_avoid_side + clearance, min(0.18, limit), limit))
            offset = self._avoid_side * shift
            if self._tracked_block_odom is not None:
                self._pass_offset_m = offset
        # Latch the shift until the tracked block clears the rear of the robot.
        return offset * float(np.clip((0.80 - forward) / 0.30, 0.0, 1.0))

    def _publish(self, speed: float, angular: float) -> None:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x = float(speed)
        msg.twist.angular.z = float(angular)
        self._pub.publish(msg)

    def _control_tick(self) -> None:
        now = self.get_clock().now()
        stale = (
            self._last_frame_time is None
            or (now - self._last_frame_time).nanoseconds * 1e-9 > float(self._p['camera_timeout_s'])
        )
        scan_stale = (
            self._last_scan_time is None
            or (now - self._last_scan_time).nanoseconds * 1e-9 > float(self._p['lidar_timeout_s'])
        )
        if stale or scan_stale or self._obstacle or self._error is None:
            self._last_angular = 0.0
            self._last_speed = 0.0
            self._publish(0.0, 0.0)
            self._set_mode('STOP')
            if self._obstacle:
                self._stop_reason = 'obstacle'
                self.get_logger().warning('Safety stop: obstacle in front sector', throttle_duration_sec=2.0)
            elif scan_stale:
                self._stop_reason = 'lidar stale'
                self.get_logger().warning('Safety stop: lidar scan is stale', throttle_duration_sec=2.0)
            elif stale:
                self._stop_reason = 'camera stale'
                self.get_logger().warning('Safety stop: camera frame is stale', throttle_duration_sec=2.0)
            elif self._error is None:
                self._stop_reason = 'lane lost'
                self.get_logger().warning(
                    'Safety stop: lane markings not detected '
                    f'(yellow_pixels={self._yellow_pixels}, white_pixels={self._white_pixels}, '
                    f'yellow_line_rows={self._yellow_line_rows}, '
                    f'white_line_rows={self._white_line_rows})',
                    throttle_duration_sec=2.0,
                )
            return

        if self._p['wait_for_green'] and not self._traffic.green_latched:
            self._last_angular = 0.0
            self._last_speed = 0.0
            self._publish(0.0, 0.0)
            self._set_mode('WAIT_GREEN')
            self._stop_reason = f'light {self._traffic.color}'
            return

        self._stop_reason = ''
        max_speed = float(self._p['max_speed'])
        min_speed = float(self._p['min_turn_speed'])
        lane_speed = max_speed - (max_speed - min_speed) * self._turn_demand
        lane_speed = min(
            lane_speed,
            float(self._p['max_angular_speed']) / max(abs(self._curvature), 0.01),
        )
        lane_angular = lane_speed * self._curvature
        active_block = self._active_block_point()
        self._avoid_offset_m = 0.0
        if active_block is not None and self._avoid_side and self._goal is not None:
            forward, lateral = active_block
            self._avoid_offset_m = self._block_avoidance_offset(forward, lateral)
            if abs(self._avoid_offset_m) > 0.005:
                goal_forward, goal_lateral = self._goal
                goal_lateral += self._avoid_offset_m
                curvature = 2.0 * goal_lateral / max(
                    goal_forward * goal_forward + goal_lateral * goal_lateral, 0.03,
                )
                speed = min(lane_speed, float(self._p['avoid_speed']) + 0.02)
                target_angular = speed * curvature
                self._set_mode('AVOID_BLOCK')
            else:
                speed = lane_speed
                target_angular = lane_angular
                self._set_mode('FOLLOW_LANE')
        else:
            speed = lane_speed
            target_angular = lane_angular
            self._set_mode('FOLLOW_LANE')
        target_angular = float(np.clip(
            target_angular,
            -float(self._p['max_angular_speed']), float(self._p['max_angular_speed']),
        ))
        max_step = float(self._p['max_angular_acceleration']) * 0.05
        angular = float(np.clip(
            target_angular, self._last_angular - max_step,
            self._last_angular + max_step,
        ))
        self._last_angular = angular
        linear_step = float(self._p['max_linear_acceleration']) * 0.05
        speed = float(np.clip(speed, self._last_speed - linear_step, self._last_speed + linear_step))
        self._last_speed = speed
        self._publish(speed, angular)

    def _set_mode(self, mode: str) -> None:
        if mode != self._mode:
            self.get_logger().info(f'Driving mode: {mode}')
            self._mode = mode


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LaneFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._publish(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
