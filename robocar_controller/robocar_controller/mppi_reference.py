"""Publish the observed lane (or an explicit fixture) and drive FollowPath."""

import array
import json
import math
import time
from collections import deque

import cv2
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
import numpy as np
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from tf2_ros import Buffer, TransformException, TransformListener
from action_msgs.msg import GoalStatus

from .timed_samples import TimedSamples
from .lane_memory import FragmentMemory, LaneMemory, extend_edge, paint_fragments
from .mppi_lane import blind_center, inferred_lane
from .lane_geometry import CameraGround, boundary_candidates, choose_boundary
from .mppi_geometry import Corridor, corridor_grid, corridor_polygon, has_connected_progress, route_samples, transform, yaw


class MppiReference(Node):
    def __init__(self):
        super().__init__('mppi_reference')
        defaults = {
            'reference_mode': 'camera', 'fixture_route': '', 'fixture_width': 0.65,
            'follow_path_enabled': True,
            'recovery_radius': 0.12,
            'image_timeout': 0.40, 'cache_timeout': 1.4, 'cache_distance': 0.16,
            'cache_remaining': 0.18, 'lane_width': 0.65, 'grid_resolution': 0.02,
            'camera_height': 0.103, 'camera_pitch': 0.20, 'camera_hfov': math.radians(115),
            'camera_forward': 0.065, 'camera_lateral': -0.00567,
            'white_value_min': 170,
        }
        self.params = {key: self.declare_parameter(key, value).value for key, value in defaults.items()}
        self.mode = self.params['reference_mode']
        if self.mode not in ('camera', 'unet', 'local_road', 'fixture'):
            raise ValueError('reference_mode must be camera, unet, local_road or fixture')
        if self.mode == 'local_road':
            from .local_road import LocalRoad
            self.road = LocalRoad()
        self.fixture = None
        if self.mode == 'fixture':
            points = json.loads(self.params['fixture_route'])
            if self.params['fixture_width'] <= 0.25:
                raise ValueError('fixture_width must exceed the robot width')
            self.fixture = route_samples(points)
            self.fixture_polygon = corridor_polygon(self.fixture, self.params['fixture_width'] / 2, end_extension=0.25)
        self.bridge = CvBridge()
        self.tf = Buffer(node=self)
        self.listener = TransformListener(self.tf, self)
        self.boundaries = (None, None)
        self.pair_anchor = None
        self.resume_hint = None
        self.inferred = False
        self.memory = LaneMemory()
        self.fragments = FragmentMemory()
        self.fragment_used = False
        self.memory_used = False
        self.last_mask = None
        self.pending_images = deque(maxlen=5)
        self.corridor = None
        self.odometry = TimedSamples(12, .30)
        self.mission_allowed = False
        self.mission_time = -math.inf
        self.finished = False
        self.goal = None
        self.pending_goal = False
        self.cancel_sent = False
        self.last_sent = -math.inf
        self.goal_shape = None
        self.blocked_since = None
        self.recovery_map = None
        self.last_checked_map = -1
        self.clear_maps = 0
        self.last_time_ns = 0
        self.last_status = ''
        self.last_grid_pose = None
        self.grid = None
        self.grid_origin = None
        self.subscribe_image = None
        if self.mode != 'fixture':
            topic = '/unet/classes' if self.mode in ('unet', 'local_road') else '/camera/image_raw'
            reliable = self.declare_parameter('reliable_images', False).value
            qos = QoSProfile(depth=2) if reliable else qos_profile_sensor_data
            self.subscribe_image = self.create_subscription(Image, topic, self.on_image, qos)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Bool, '/robocar/mppi/mission_allowed', self.on_mission, 5)
        self.path_pub = self.create_publisher(Path, '/robocar/mppi/reference_path', 5)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(OccupancyGrid, '/robocar/mppi/corridor', map_qos)
        self.mask_pub = self.create_publisher(OccupancyGrid, '/robocar/mppi/costmap_mask', map_qos)
        self.status_pub = self.create_publisher(String, '/robocar/mppi/reference_status', 5)
        self.action = None
        if self.params['follow_path_enabled']:
            from nav2_msgs.action import FollowPath
            from nav2_msgs.msg import Costmap
            self.action_type = FollowPath
            self.action = ActionClient(self, FollowPath, '/follow_path')
            self.hold_pub = self.create_publisher(Bool, '/robocar/mppi/planning_hold', 5)
            self.create_subscription(Costmap, '/local_costmap/costmap_raw', self.on_costmap, 1)
        self.create_timer(0.10, self.tick)

    def on_image(self, message):
        self.pending_images.append((message, time.monotonic()))

    def on_odom(self, message):
        if message.header.frame_id == 'odom' and message.child_frame_id == 'base_footprint':
            pose = message.pose.pose
            self.odometry.add(Time.from_msg(message.header.stamp).nanoseconds, time.monotonic(),
                              (pose.position.x, pose.position.y, yaw(pose.orientation)))

    def on_mission(self, message):
        self.mission_allowed = message.data
        self.mission_time = time.monotonic()

    def on_costmap(self, message):
        self.recovery_map = (message, time.monotonic())

    def recovery_ready(self, route, pose, now_ns, steady):
        if self.recovery_map is None:
            return False
        message, received = self.recovery_map
        meta = message.metadata
        # Nav2 1.5.3 populates the raw costmap header, with update_time left zero.
        stamp = Time.from_msg(message.header.stamp).nanoseconds
        if (steady - received > .75 or not 0 <= now_ns - stamp <= 750_000_000
                or stamp <= self.blocked_since):
            self.clear_maps = 0
            return False
        if stamp <= self.last_checked_map:
            return False
        self.last_checked_map = stamp
        resolution = meta.resolution
        origin = np.array([meta.origin.position.x, meta.origin.position.y])
        if (message.header.frame_id != 'odom' or not np.isfinite(origin).all()
                or not math.isfinite(resolution) or resolution < .005
                or min(meta.size_x, meta.size_y) < 1 or len(message.data) != meta.size_x * meta.size_y):
            self.clear_maps = 0
            return False
        costs = np.asarray(message.data, dtype=np.uint8).reshape((meta.size_y, meta.size_x))
        if not has_connected_progress(costs, origin, resolution, np.asarray(pose[:2]), route,
                                      self.params['recovery_radius']):
            self.clear_maps = 0
            return False
        self.clear_maps += 1
        return self.clear_maps >= 3

    def process_image(self, now_ns, steady):
        for index in reversed(range(len(self.pending_images))):
            message, received = self.pending_images[index]
            stamp = Time.from_msg(message.header.stamp)
            if steady - received > self.params['image_timeout']:
                continue
            if not 0 <= (now_ns - stamp.nanoseconds) * 1e-9 <= self.params['image_timeout']:
                continue
            try:
                tf = self.tf.lookup_transform('odom', 'base_footprint', stamp).transform
            except TransformException:
                continue  # The odometry sample after this image may still be in flight.
            for _ in range(index + 1):
                self.pending_images.popleft()
            pose = tf.translation.x, tf.translation.y, yaw(tf.rotation)
            if not np.isfinite(pose).all():
                return
            self.update_camera_corridor(message, pose, stamp.nanoseconds, received)
            return

    def update_camera_corridor(self, message, pose, stamp_ns, received):
        try:
            unet = self.mode in ('unet', 'local_road')
            if unet and message.encoding != 'mono8':
                return
            image = self.bridge.imgmsg_to_cv2(message, desired_encoding='mono8' if unet else 'bgr8')
            if unet and (image.min() < 1 or image.max() > 5):
                return
            if self.mode == 'local_road':
                if self.last_mask and stamp_ns <= self.last_mask[0]:
                    return
                self.last_mask = stamp_ns, received
                result = self.road.update(image, self.camera_model(image), pose, stamp_ns, received)
                if result is not None:
                    self.corridor = Corridor(*result, pose, stamp_ns, received)
                return
            history = None
            prior, anchor = self.corridor, self.pair_anchor
            if prior is None and self.resume_hint is not None:
                # A cancelled route can validate new paint, never supply a command.
                prior, anchor = self.resume_hint
            if prior is not None:
                if stamp_ns <= prior.stamp_ns:
                    return
                if prior.usable(pose, stamp_ns, received, self.params['cache_timeout'],
                                self.params['cache_distance'], self.params['cache_remaining']):
                    history = transform(prior.route - pose[:2], (0., 0., -pose[2]))
                else:
                    self.resume_hint = None
            predicted = (None, None)
            if unet:
                self.last_mask = stamp_ns, received
                predicted = self.memory.predict(pose, stamp_ns, received)
                self.boundaries = predicted
            self.fragment_points = None
            result = self.camera_corridor(image, history)
            if unet and self.fragment_points is not None:
                confirmed = self.fragments.update(self.fragment_points, pose, stamp_ns, received)
        except (CvBridgeError, cv2.error, ValueError) as error:
            self.get_logger().warning(f'Invalid lane image: {error}', throttle_duration_sec=2.0)
            return
        inferred = result is None
        recovered = False
        extended = False
        if not inferred:
            self.pair_anchor = (pose, stamp_ns)
            if unet:
                self.memory.store(self.boundaries, pose, stamp_ns, received, result[1][:, 0].max())
        elif anchor is not None and history is not None:
            origin, start = anchor
            if (0 <= stamp_ns - start <= 30_000_000_000
                    and math.dist(origin[:2], pose[:2]) <= 2.):
                if unet and self.boundaries.count(None) == 1:
                    pair = tuple(live if live is not None else past
                                 for live, past in zip(self.boundaries, predicted))
                    if all(pair):
                        result = self.paired_corridor(*pair, history, margin=.045)
                        recovered = result is not None
                if result is None:
                    result = inferred_lane(*self.boundaries, self.params['lane_width'], prior.route, pose)
                if (result is None and unet and self.fragment_points is not None
                        and self.boundaries.count(None) == 1):
                    pair = tuple(extend_edge(b, f) for b, f in zip(self.boundaries, confirmed))
                    result = inferred_lane(*pair, self.params['lane_width'], prior.route, pose)
                    extended = result is not None
        if result is not None:
            if inferred:
                self.pair_anchor = anchor
            self.resume_hint = None
            self.fragment_used = extended
            self.memory_used = recovered
            self.inferred = inferred
            route, polygon = result
            self.corridor = Corridor(transform(route, pose), transform(polygon, pose), pose, stamp_ns, received)

    def camera_model(self, image):
        height, width = image.shape[:2]
        return CameraGround(
            width, height, (width / 2) / math.tan(self.params['camera_hfov'] / 2),
            self.params['camera_height'], self.params['camera_pitch'],
            self.params['camera_forward'], self.params['camera_lateral'],
        )

    def camera_corridor(self, image, history=None):
        height, width = image.shape[:2]
        roi_top = int(0.43 * height)
        roi = image[roi_top:int(0.84 * height)]
        camera = MppiReference.camera_model(self, image)
        if image.ndim == 2:
            masks = [cv2.inRange(roi, label, label) for label in (3, 2)]
            self.fragment_points = [paint_fragments(mask, roi_top, camera) for mask in masks]
        else:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            masks = [cv2.inRange(hsv, (15, 70, 130), (40, 255, 255)),
                     cv2.inRange(hsv, (0, 0, self.params['white_value_min']), (180, 70, 255))]
            # Close short breaks in bright paint where shadows cross the stripe.
            gap = max(1, round(height / 60)) | 1
            kernel = np.zeros((gap, gap * 3), np.uint8)
            cv2.line(kernel, (0, 0), (gap * 3 - 1, gap - 1), 1)
            white = masks[1]
            masks[1] = (white | cv2.morphologyEx(white, cv2.MORPH_CLOSE, kernel)
                        | cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.flipud(kernel)))
        choices = [choose_boundary(boundary_candidates(mask, roi_top, camera,
                                                      max_sample_gap=.16 if image.ndim == 2 else None), side,
                                   self.params['lane_width'], previous)
                   for mask, side, previous in zip(masks, (1, -1), self.boundaries)]
        left, right = choices
        self.boundaries = tuple(choices)
        if left is None or right is None:
            return None
        return MppiReference.paired_corridor(self, left, right, history)

    def paired_corridor(self, left, right, history, margin=0.):
        near, far = max(left.near, right.near), min(left.far, right.far)
        # A small change in heading can slide one edge toward the top of
        # the ROI on the straight. Keep the shared visible span as a gate.
        if far - near < .18 or far < .32:
            return None
        angle = math.atan(left.slope(near)) - math.atan(right.slope(near))
        if abs(angle) > math.pi / 4:
            return None
        if near > .32 and (min(left.near, right.near) > .32 or near - min(left.near, right.near) > .25
                           or abs(angle) > .25 or near > .5):
            return None
        # At a bend or junction the far ends of the curves can belong
        # to different road sections. Keep only the contiguous valid prefix.
        sample = np.arange(near, far, .01)
        widths = np.polyval(left.coefficients, sample) - np.polyval(right.coefficients, sample)
        invalid = np.flatnonzero(~((widths >= .30) & (widths <= .95)))
        if invalid.size:
            far = sample[invalid[0]] - .01
            if far - near < .18 or far < .32:
                return None
        x = np.arange(-.34, far, .025)
        # Diverging edge fits can intersect behind the camera. Continue their
        # common tangent through the blind zone, capping width at the lane prior.
        slope = np.clip((left.slope(near) + right.slope(near)) / 2, -.75, .75)
        mid = (left.lateral(near) + right.lateral(near)) / 2 + slope * (x - near)
        if history is not None and np.all(np.diff(history[:, 0]) > 0):
            mid = blind_center(history, x, near, (left.lateral(near) + right.lateral(near)) / 2)
        half = min(widths[0], self.params['lane_width']) / 2
        left_y = np.where(x >= near, np.polyval(left.coefficients, x), mid + half)
        right_y = np.where(x >= near, np.polyval(right.coefficients, x), mid - half)
        if margin:
            midline = (left_y + right_y) / 2
            check = (x >= 0.) & (x <= history[-1, 0])
            if (not np.all(np.diff(history[:, 0]) > 0) or not np.any(check)
                    or np.max(np.abs(midline[check] - np.interp(x[check], *history.T))) > .09):
                return None
            left_y -= margin
            right_y += margin
        if np.min(left_y - right_y) < 0.30:
            return None
        polygon = np.vstack((np.column_stack((x, left_y)), np.column_stack((x, right_y))[::-1]))
        # Leave observed road beyond the action goal for the front of the body.
        route = np.column_stack((x, (left_y + right_y) / 2))[:-6]
        if route[-1, 0] < 0.17:
            return None
        return route, polygon

    def tick(self):
        now = self.get_clock().now()
        steady = time.monotonic()
        if now.nanoseconds <= 0 or now.nanoseconds < self.last_time_ns:
            self.corridor = None
            self.odometry.clear()
            self.pair_anchor = None
            self.resume_hint = None
            self.memory.frames.clear()
            self.fragments.frames.clear()
            self.last_mask = None
            if self.mode == 'local_road':
                self.road.reset()
            self.pending_images.clear()
            self.boundaries = (None, None)
            self.finished = False
            self.mission_allowed = False
            self.blocked_since = None
            self.recovery_map = None
            self.cancel_goal()
        self.last_time_ns = now.nanoseconds
        if self.action is not None:
            self.hold_pub.publish(Bool(data=self.blocked_since is not None))
        pose = self.odometry.latest(now.nanoseconds, steady)
        if pose is None:
            self.cancel_goal()
            self.publish_status('odom_unavailable')
            return
        if not np.isfinite(pose).all():
            self.cancel_goal()
            return
        if self.mode != 'fixture':
            if self.corridor is not None and (now.nanoseconds - self.corridor.stamp_ns) * 1e-9 > self.params['cache_timeout']:
                self.boundaries = (None, None)
            self.process_image(now.nanoseconds, steady)
            current = self.corridor
            mask_stale = self.mode in ('unet', 'local_road') and (self.last_mask is None
                    or now.nanoseconds - self.last_mask[0] > self.params['image_timeout'] * 1e9
                    or steady - self.last_mask[1] > self.params['image_timeout'])
            if mask_stale:
                self.memory.frames.clear()
                self.fragments.frames.clear()
                if current is not None:
                    self.resume_hint = current, self.pair_anchor
                current = self.corridor = self.pair_anchor = None
            if current is not None and current.usable(
                pose, now.nanoseconds, steady, self.params['cache_timeout'],
                self.params['cache_distance'], self.params['cache_remaining'],
            ):
                route, polygon = current.route, current.polygon
                state = 'inferred_camera' if self.inferred else 'camera'
                if self.mode == 'unet':
                    state = 'unet_memory' if self.memory_used else ('unet_inferred' if self.inferred else 'unet')
                    if self.fragment_used:
                        state = 'unet_fragments'
                if now.nanoseconds - current.stamp_ns >= 250_000_000:
                    state = 'cached_camera'
                if self.mode == 'local_road':
                    state = 'unet_local'
            else:
                route = polygon = None
                state = 'mask_unavailable' if mask_stale else 'lane_lost'
        else:
            route, polygon, state = self.fixture, self.fixture_polygon, 'fixture'
        if self.blocked_since is not None:
            state = 'blocked_waiting_for_path'
        self.publish_status(state)
        self.publish_map(polygon, pose, now.to_msg())
        path = self.make_path(route, now.to_msg())
        self.path_pub.publish(path)
        if self.action is None:
            return
        allowed = self.mission_allowed and steady - self.mission_time < 0.5
        if route is None or not allowed or self.finished:
            self.cancel_goal()
            return
        if self.blocked_since is not None:
            self.cancel_goal()
            if self.pending_goal or self.goal is not None:
                return
            if not self.recovery_ready(route, pose, now.nanoseconds, steady):
                return
            self.blocked_since = None
            self.hold_pub.publish(Bool(data=False))
            self.get_logger().info('Local path reopened; retrying FollowPath')
        self.follow(path, route, steady)

    def make_path(self, route, stamp):
        path = Path()
        path.header.frame_id = 'odom'
        path.header.stamp = stamp
        if route is not None:
            tangents = np.gradient(route, axis=0)
            for point, tangent in zip(route, tangents):
                pose = PoseStamped()
                pose.header = path.header
                pose.pose.position.x, pose.pose.position.y = (float(value) for value in point)
                heading = math.atan2(tangent[1], tangent[0])
                pose.pose.orientation.z = math.sin(heading / 2)
                pose.pose.orientation.w = math.cos(heading / 2)
                path.poses.append(pose)
        return path

    def publish_map(self, polygon, pose, stamp):
        resolution = self.params['grid_resolution']
        cells = math.ceil(3.0 / resolution)
        origin = self.grid_origin
        center = np.asarray(pose[:2])
        if origin is None or np.max(np.abs(center - (origin + cells * resolution / 2))) > 0.35:
            origin = np.rint(center / resolution) * resolution - cells * resolution / 2
        changed = False
        if self.grid is None or self.last_grid_pose is not polygon or np.any(origin != self.grid_origin):
            grid = array.array('b', corridor_grid(polygon, origin, resolution, cells).tobytes())
            changed = grid != self.grid or self.grid_origin is None or np.any(origin != self.grid_origin)
            self.grid = grid
            self.grid_origin = origin
            self.last_grid_pose = polygon
        message = OccupancyGrid()
        message.header.frame_id = 'odom'
        message.header.stamp = stamp
        message.info.resolution = resolution
        message.info.width = message.info.height = cells
        message.info.origin.position.x, message.info.origin.position.y = (float(value) for value in origin)
        message.info.origin.orientation.w = 1.0
        message.data = self.grid
        self.map_pub.publish(message)
        if changed:
            self.mask_pub.publish(message)

    def publish_status(self, state):
        self.status_pub.publish(String(data=state))
        if state != self.last_status:
            self.get_logger().info(f'Reference: {state}')
            self.last_status = state

    def follow(self, path, route, now):
        if self.pending_goal or self.cancel_sent or now - self.last_sent < 0.55 or not self.action.server_is_ready():
            return
        shape = route[[len(route) // 2, -1]]
        if self.goal is not None and self.goal_shape is not None and np.max(np.linalg.norm(shape - self.goal_shape, axis=1)) < 0.06:
            return
        goal = self.action_type.Goal()
        goal.path = path
        goal.controller_id = 'MPPI'
        goal.goal_checker_id = 'goal_checker'
        goal.progress_checker_id = 'progress_checker'
        goal.path_handler_id = 'path_handler'
        self.pending_goal = True
        self.last_sent = now
        self.action.send_goal_async(goal).add_done_callback(lambda future: self.on_goal(future, shape))

    def on_goal(self, future, shape):
        self.pending_goal = False
        handle = future.result()
        if handle.accepted:
            self.goal = handle
            self.goal_shape = shape
            handle.get_result_async().add_done_callback(lambda result: self.on_result(handle, result))
        else:
            self.get_logger().warning('FollowPath goal rejected', throttle_duration_sec=2.0)

    def on_result(self, handle, future):
        if handle is not self.goal:
            return
        outcome = future.result()
        self.goal = None
        self.cancel_sent = False
        if outcome.status == GoalStatus.STATUS_SUCCEEDED:
            if self.mode == 'fixture':
                self.finished = True
        elif outcome.result.error_code:
            if outcome.result.error_code == self.action_type.Result.FAILED_TO_MAKE_PROGRESS:
                self.blocked_since = self.get_clock().now().nanoseconds
                self.last_checked_map = -1
                self.clear_maps = 0
                self.hold_pub.publish(Bool(data=True))
            self.get_logger().warning(f'FollowPath {outcome.result.error_code}: {outcome.result.error_msg}',
                                      throttle_duration_sec=2.0)

    def cancel_goal(self):
        if self.goal is not None and not self.cancel_sent:
            self.cancel_sent = True
            self.goal.cancel_goal_async()


def main():
    rclpy.init()
    node = MppiReference()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
