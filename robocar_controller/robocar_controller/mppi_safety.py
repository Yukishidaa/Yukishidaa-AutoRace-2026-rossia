"""Mission permits and an independent laser/footprint braking guard."""

import json
import math
import time
from collections import deque

from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformException, TransformListener

from .mppi_geometry import braking_poses, footprint_hits, footprint_in_grid, transform, yaw
from .finish import Finish
from .gate import CameraGate
from .timed_samples import TimedSamples
from .traffic_light import StartTrafficLight


def cruise_command(v, w, actual, nearest, ceiling=.18, bend_limit=.12):
    """Shape only fresh motion requests, before the independent braking checks."""
    if v <= 0.:
        return v, w
    # Retain low speed near lidar returns and on tight turns. Scale both
    # components together to preserve the controller's requested curvature.
    clearance = max(0., min(1., (nearest - .45) / .25))
    bend = max(0., min(1., (2. - abs(w/v)) / 1.25))
    limit = min(.12 + (ceiling-.12) * clearance,
                bend_limit + (ceiling-bend_limit) * bend, max(0., actual[0]) + .025)
    scale = min(1., limit/v)
    turn = w * scale
    # Dampen increasing steering demands using measured yaw rate. A request
    # to stop or brake must never be delayed by a stored previous command.
    if actual[1]*turn > 0. and abs(turn) > abs(actual[1]):
        turn = actual[1] + .55 * (turn - actual[1])
    return v * scale, turn


# Cross-sections in the robot frame, sampled on both sides of the axis.
_FORWARD = np.arange(.15, .601, .05)
_SIDE = np.arange(0., .501, .02)
_SECTIONS = np.array([(x, sign*y) for x in _FORWARD for sign in (-1, 1) for y in _SIDE])


_PREVIEW = _SECTIONS[np.abs(_SECTIONS[:, 1]) <= .14]
_ARC = _PREVIEW[_PREVIEW[:, 0] <= .36]


def free_samples(samples, pose, grid, origin, resolution):
    cells = np.floor((transform(samples, pose)-origin)/resolution).astype(int)
    valid = ((cells >= 0) & (cells < grid.shape[::-1])).all(axis=1)
    free = np.zeros(len(cells), dtype=bool)
    free[valid] = grid[cells[valid, 1], cells[valid, 0]] == 0
    return free


def clear_bend_limit(curvature, pose, grid, origin, resolution):
    """Only raise the speed preference if the proposed arc is inside the road."""
    if abs(curvature) < .75 or abs(curvature) >= 3.:
        return .12
    distance, side = _ARC.T
    theta = distance * curvature
    radius = 1. / curvature
    arc = np.column_stack(((radius-side)*np.sin(theta),
                           radius-(radius-side)*np.cos(theta)))
    if not free_samples(arc, pose, grid, origin, resolution).all():
        return .12
    return .12 + .04 * min(1., (3.-abs(curvature))/.8)


def flow_command(v, w, actual, points, pose, grid, origin, resolution, peak=.16):
    """Preview the straight-ahead road and shape only fresh MPPI requests."""
    if v <= 0.:
        return v, w
    local = transform(points - pose[:2], (0., 0., -pose[2]))
    distance = np.linalg.norm(local, axis=1)
    all_clear = distance.min(initial=np.inf) >= .65
    # A distant lateral return should not slow a straight pass. Include all
    # near returns, and the whole scan when steering. The brake uses all points.
    if abs(w) < .08 and abs(actual[1]) < .08:
        distance = distance[(distance < .32) | (np.abs(local[:, 1]) < .30)]
    nearest = distance.min(initial=np.inf)
    bend_limit = .12
    if peak > .16 and all_clear and v > .12:
        bend_limit = clear_bend_limit(w/v, pose, grid, origin, resolution)
    v, w = cruise_command(v, w, actual, nearest, max(.18, peak), bend_limit)
    # Look ahead for the end of the straight free strip. This is a soft speed
    # target only. Unknown or off-grid samples count as blocked.
    free = free_samples(_PREVIEW, pose, grid, origin, resolution)
    clear = _PREVIEW[~free, 0].min(initial=.60)
    target = .12 + (peak-.12) * np.clip((clear-.30)/.30, 0., 1.)
    # Anticipate lateral acceleration using measured and requested yaw rate.
    turn = max(abs(actual[1]), abs(w))
    target = min(target, peak - (peak-.12) * np.clip((turn-.06)/.14, 0., 1.))
    target = max(target, bend_limit)
    # Extra acceleration is reserved for a clear, straight approach.
    recovery = .008 if peak > .16 and nearest >= .70 and target >= .18 else .004
    limit = min(v, peak, max(target, actual[0]-.004), max(.025, actual[0]+recovery))
    return limit, w * (limit/v)


def steady_command(v, w, actual, points, pose, grid, origin, resolution, fast=False):
    """Only reduce fresh cruise requests. Braking and footprint checks follow."""
    if v <= 0.:
        return v, w
    # Limit speed recovery, never braking. Preserve the requested curvature.
    if v > .12:
        # On sustained turns approach a stable ceiling instead of accelerating
        # on every small reduction of the requested curvature.
        recovery = .008 if fast else .002
        if abs(actual[1]) > .14 and not fast:
            recovery = min(recovery, max(-.003, .135 - actual[0]))
        limited = min(v, max(.12, actual[0] + recovery))
        w *= limited/v
        v = limited
    if v < .10 or abs(w/v) >= .80 or abs(actual[1]) > .16:
        return v, w
    # Do not damp avoidance or steering into a bend.
    local = transform(points - pose[:2], (0., 0., -pose[2]))
    if np.any((local[:, 0] > -.22) & (local[:, 0] < .85) & (np.abs(local[:, 1]) < .30)):
        return v, w
    cells = np.floor((transform(_SECTIONS, pose) - origin) / resolution).astype(int)
    if np.any(cells < 0) or np.any(cells >= grid.shape[::-1]):
        return v, w
    free = (grid[cells[:, 1], cells[:, 0]] == 0).reshape(len(_FORWARD), 2, -1)
    sides = np.logical_and.accumulate(free, axis=2).sum(axis=2) * .02
    if sides.min() < .18 or sides.max() >= .50 or np.ptp(sides, axis=0).max() > .08:
        return v, w
    offsets = (sides[:, 1] - sides[:, 0]) / 2
    # Ignore an isolated rough edge, and preserve corrections back towards
    # the centre when the projected axis starts drifting to one side.
    offset = float(np.median(offsets))
    error = abs(offset) if w * offset > 0 else 0.
    gain = np.clip(max((abs(w/v)-.40)/.40, (error-.01)/.035,
                       (abs(offset)-.045)/.025), 0., 1.)
    return v, w * (.10 + .90 * gain)


class MppiMission(Node):
    def __init__(self):
        super().__init__('mppi_mission')
        self.wait_for_green = self.declare_parameter('wait_for_green', True).value
        self.auto_gate = self.declare_parameter('auto_gate', False).value
        self.fast_approach = self.declare_parameter('fast_approach', False).value
        self.camera_gate = CameraGate(self.fast_approach)
        self.auto_finish = self.declare_parameter('auto_finish', False).value
        self.finish = Finish()
        self.poses = deque(maxlen=50)
        self.holds = {
            'gate': self.declare_parameter('start_with_gate_hold', False).value,
            'mandatory_stop': False,
            'finish': False,
        }
        self.traffic = StartTrafficLight()
        self.last_clock = 0
        self.bridge = CvBridge()
        self.allowed = self.create_publisher(Bool, '/robocar/mppi/mission_allowed', 5)
        self.status = self.create_publisher(String, '/robocar/mppi/mission_status', 5)
        if self.auto_finish:
            self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        if self.wait_for_green or self.auto_gate or self.auto_finish:
            self.images = TimedSamples(3, .40)
            reliable = self.declare_parameter('reliable_images', False).value
            self.create_subscription(Image, '/camera/image_raw', self.on_image,
                                     QoSProfile(depth=2) if reliable else qos_profile_sensor_data)
            self.create_timer(.01, self.process_image)
        for name in self.holds:
            self.create_service(SetBool, f'~/hold_{name}', self.hold_callback(name))
        self.create_timer(0.10, self.publish_state, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_odom(self, message):
        stamp = Time.from_msg(message.header.stamp).nanoseconds
        if message.header.frame_id != 'odom' or message.child_frame_id != 'base_footprint':
            return
        if self.poses and stamp <= self.poses[-1][0]:
            return
        pose = message.pose.pose
        current = (pose.position.x, pose.position.y, yaw(pose.orientation))
        if not all(map(math.isfinite, current)):
            return
        self.poses.append((stamp, current))
        if not self.finish.done:
            self.finish.advance(current)
            if self.finish.done:
                self.publish_state()
                self.get_logger().info('Finish crossed, holding position')

    def on_image(self, image):
        self.images.add(Time.from_msg(image.header.stamp).nanoseconds, time.monotonic(), image)
        self.process_image()

    def process_image(self):
        image = self.images.latest(self.get_clock().now().nanoseconds, time.monotonic(), consume=True)
        if image is None:
            return
        stamp = Time.from_msg(image.header.stamp).nanoseconds
        check_light = self.wait_for_green and not self.traffic.green_latched
        check_finish = self.auto_finish and self.finish.armed and self.finish.line is None
        if not (check_light or self.auto_gate or check_finish):
            return
        try:
            frame = self.bridge.imgmsg_to_cv2(image, desired_encoding='bgr8')
            if check_light:
                self.traffic.update(frame)
            if self.auto_gate:
                previous = self.camera_gate.hold
                self.camera_gate.update(frame, stamp)
                if self.camera_gate.hold != previous:
                    self.publish_state()
            if check_finish and self.poses:
                when, pose = min(self.poses, key=lambda pair: abs(pair[0] - stamp))
                if abs(when - stamp) <= 80_000_000:
                    self.finish.observe(frame, stamp, pose)
                    if self.finish.line is not None:
                        self.get_logger().info('Finish stripe confirmed in odom')
        except CvBridgeError as error:
            self.get_logger().warning(str(error), throttle_duration_sec=2.0)

    def hold_callback(self, name):
        def set_hold(request, response):
            self.holds[name] = request.data
            self.publish_state()
            response.success = True
            response.message = f'{name} hold={request.data}'
            return response
        return set_hold

    def publish_state(self):
        now = self.get_clock().now().nanoseconds
        if now < self.last_clock:
            self.traffic = StartTrafficLight()
            self.camera_gate = CameraGate(self.fast_approach)
            self.finish = Finish()
            self.poses.clear()
            if self.wait_for_green or self.auto_gate or self.auto_finish:
                self.images.clear()
        self.last_clock = now
        reasons = [name for name, hold in self.holds.items() if hold]
        if self.wait_for_green and not self.traffic.green_latched:
            reasons.append(f'start_light:{self.traffic.color}')
        if self.auto_gate:
            if self.camera_gate.hold:
                reasons.append('gate_camera')
            if not self.camera_gate.last or now - self.camera_gate.last >= 400_000_000:
                reasons.append('gate_camera_stale')
        if self.auto_finish and self.finish.done:
            reasons.append('finish_camera')
        if now <= 0:
            reasons.append('clock_unavailable')
        self.allowed.publish(Bool(data=not reasons))
        self.status.publish(String(data=', '.join(reasons) or 'run'))


class MppiGuard(Node):
    def __init__(self):
        super().__init__('mppi_guard')
        defaults = {
            'footprint': '', 'padding': 0.012, 'scan_timeout': 0.40, 'data_timeout': 0.40,
            'command_timeout': 0.25, 'max_linear': 0.12, 'max_angular': 0.80,
            'linear_brake': 0.25, 'angular_brake': 1.60, 'reaction_time': 0.13,
            'require_planning_hold': False, 'cruise': False, 'steady_motion': False,
            'flow_motion': False, 'fast_motion': False,
        }
        self.params = {key: self.declare_parameter(key, value).value for key, value in defaults.items()}
        footprint = np.asarray(json.loads(self.params['footprint']), dtype=float)
        if footprint.ndim != 2 or footprint.shape[1] != 2 or len(footprint) < 3 or not np.isfinite(footprint).all():
            raise ValueError('A finite CCW footprint polygon is required from the costmap configuration')
        self.hull = footprint + np.sign(footprint) * self.params['padding']
        self.tf = Buffer(node=self)
        self.tf_listener = TransformListener(self.tf, self)
        self.inputs = {}
        self.scans = deque(maxlen=6)
        self.emergency = False
        self.last_reason = ''
        self.last_sample = None
        self.points = None
        self.clock_ns = 0
        self.clock_changed = time.monotonic()
        self.release_after = 0
        self.command_pub = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.status_pub = self.create_publisher(String, '/robocar/mppi/guard_status', 10)
        self.create_subscription(TwistStamped, '/robocar/mppi/candidate_cmd_vel', self.on_command, 5)
        self.create_subscription(Odometry, '/odom', self.receive('odom'), qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        map_qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(OccupancyGrid, '/robocar/mppi/corridor', self.receive('corridor'), map_qos)
        self.create_subscription(Bool, '/robocar/mppi/mission_allowed', self.on_mission, 5)
        if self.params['require_planning_hold']:
            self.create_subscription(Bool, '/robocar/mppi/planning_hold', self.on_planning_hold, 5)
        self.create_service(SetBool, '~/emergency_stop', self.set_emergency)
        self.create_timer(0.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def receive(self, name):
        def store(message):
            self.inputs[name] = message, time.monotonic()
        return store

    def on_command(self, message):
        if Time.from_msg(message.header.stamp).nanoseconds > self.release_after:
            self.inputs['command'] = message, time.monotonic()

    def on_scan(self, message):
        sample = message, time.monotonic()
        self.inputs['scan'] = sample
        self.scans.append(sample)

    def on_mission(self, message):
        previous = self.inputs.get('mission')
        if previous is None or previous[0].data != message.data:
            self.discard_command()
        self.inputs['mission'] = message, time.monotonic()
        if not message.data:
            self.publish(0.0, 0.0, 'mission_hold')

    def set_emergency(self, request, response):
        self.emergency = request.data
        self.discard_command()
        self.publish(0.0, 0.0, 'emergency_stop' if self.emergency else 'waiting_for_fresh_command')
        response.success = True
        response.message = 'Emergency stop latched' if self.emergency else 'Emergency stop cleared'
        return response

    def on_planning_hold(self, message):
        previous = self.inputs.get('planning_hold')
        if previous is None or previous[0].data != message.data:
            self.discard_command()
        self.inputs['planning_hold'] = message, time.monotonic()

    def discard_command(self):
        self.inputs.pop('command', None)
        self.release_after = self.get_clock().now().nanoseconds

    def fresh(self, key, now, steady, limit):
        item = self.inputs.get(key)
        if item is None or steady - item[1] > limit:
            return None
        message = item[0]
        if hasattr(message, 'header'):
            stamp = Time.from_msg(message.header.stamp).nanoseconds
            if stamp <= 0 or not -0.02 <= (now - stamp) * 1e-9 <= limit:
                return None
        return message

    def tick(self):
        now = self.get_clock().now().nanoseconds
        steady = time.monotonic()
        if now < self.clock_ns:
            self.inputs.clear()
            self.scans.clear()
            self.release_after = now
            self.last_sample = self.points = None
        if now != self.clock_ns:
            self.clock_changed = steady
            self.clock_ns = now
        if now <= 0 or steady - self.clock_changed > self.params['data_timeout']:
            self.discard_command()
            self.publish(0.0, 0.0, 'clock_unavailable')
            return
        v, w, reason = self.check(now, steady)
        self.publish(v, w, reason)

    def check(self, now, steady):
        if self.emergency:
            return 0.0, 0.0, 'emergency_stop'
        mission = self.fresh('mission', now, steady, self.params['data_timeout'])
        if mission is None or not mission.data:
            return 0.0, 0.0, 'mission_hold'
        if self.params['require_planning_hold']:
            hold = self.fresh('planning_hold', now, steady, self.params['data_timeout'])
            if hold is None or hold.data:
                return 0.0, 0.0, 'planning_hold'
        scan = self.fresh('scan', now, steady, self.params['scan_timeout'])
        odom = self.fresh('odom', now, steady, self.params['data_timeout'])
        corridor = self.fresh('corridor', now, steady, self.params['data_timeout'])
        command = self.fresh('command', now, steady, self.params['command_timeout'])
        if scan is None:
            return 0.0, 0.0, 'scan_stale'
        if odom is None or odom.header.frame_id != 'odom' or odom.child_frame_id != 'base_footprint':
            return 0.0, 0.0, 'odom_stale'
        if corridor is None or corridor.header.frame_id != 'odom':
            return 0.0, 0.0, 'corridor_stale'
        if command is None:
            return 0.0, 0.0, 'no_fresh_command'
        if command.header.frame_id not in ('base_footprint', 'base_link'):
            return 0.0, 0.0, 'invalid_command_frame'
        v, w = command.twist.linear.x, command.twist.angular.z
        actual = odom.twist.twist.linear.x, odom.twist.twist.angular.z
        pose = odom.pose.pose.position.x, odom.pose.pose.position.y, yaw(odom.pose.pose.orientation)
        if not all(map(math.isfinite, (v, w, *actual, *pose))) or abs(actual[0]) > 0.42 or abs(actual[1]) > 1.30:
            return 0.0, 0.0, 'invalid_motion'
        v = float(np.clip(v, 0.0, self.params['max_linear']))
        w = float(np.clip(w, -self.params['max_angular'], self.params['max_angular']))
        if abs(v) + abs(w) < 1e-6:
            return 0.0, 0.0, 'controller_zero'
        sample = self.last_resolved_scan(now, steady)
        if sample is None:
            return 0.0, 0.0, 'scan_or_tf_unavailable'
        scan, points = sample
        info = corridor.info
        if (info.width < 1 or info.height < 1 or len(corridor.data) != info.width * info.height
                or not math.isfinite(info.resolution) or info.resolution <= 0):
            return 0.0, 0.0, 'invalid_corridor'
        grid = np.asarray(corridor.data, dtype=np.int8).reshape((info.height, info.width))
        origin = np.asarray([info.origin.position.x, info.origin.position.y])
        if not np.isfinite(origin).all():
            return 0.0, 0.0, 'invalid_corridor'
        points = points[np.linalg.norm(points - pose[:2], axis=1) < 1.2]
        if self.params['cruise']:
            if self.params.get('flow_motion'):
                peak = self.params['max_linear'] if self.params.get('fast_motion') else .16
                v, w = flow_command(v, w, actual, points, pose, grid, origin, info.resolution, peak)
            else:
                nearest = np.linalg.norm(points - pose[:2], axis=1).min(initial=np.inf)
                v, w = cruise_command(v, w, actual, nearest)
            if self.params.get('steady_motion'):
                v, w = steady_command(v, w, actual, points, pose, grid, origin, info.resolution,
                                      fast=self.params.get('fast_motion', False))
        scan_age = max(0.0, (now - Time.from_msg(scan.header.stamp).nanoseconds) * 1e-9)
        delay = self.params['reaction_time'] + scan_age
        for linear, angular in (actual, (v, w)):
            for projected in braking_poses(pose, linear, angular, delay,
                                           self.params['linear_brake'], self.params['angular_brake']):
                hull = transform(self.hull, projected)
                if not footprint_in_grid(hull, grid, origin, info.resolution):
                    return 0.0, 0.0, 'braking_corridor'
                if footprint_hits(points, hull):
                    return 0.0, 0.0, 'braking_obstacle'
        return v, w, 'run'

    def last_resolved_scan(self, now, steady):
        # A scan can arrive before its bracketing odometry transform. Keep the
        # newest transformable sample within the same freshness limit.
        limit = self.params['scan_timeout']
        for scan, received in reversed(self.scans):
            age = (now - Time.from_msg(scan.header.stamp).nanoseconds) * 1e-9
            if not 0 <= age <= limit or steady - received > limit:
                continue
            points = self.scan_points(scan)
            if points is not None:
                return scan, points
        return None

    def scan_points(self, scan):
        if self.last_sample is scan:
            return self.points
        lengths = np.asarray(scan.ranges, dtype=float)
        if (len(lengths) < 2 or not math.isfinite(scan.angle_increment)
                or abs(scan.angle_increment) * (len(lengths) - 1) < 6.0):
            return None
        usable = np.isfinite(lengths) & (lengths >= scan.range_min) & (lengths <= scan.range_max)
        valid = usable | np.isposinf(lengths)
        if np.mean(valid) < 0.90:
            return None
        try:
            tf = self.tf.lookup_transform('odom', scan.header.frame_id, Time.from_msg(scan.header.stamp)).transform
        except TransformException:
            # In the next tick the transform for this scan may have arrived.
            return None
        angles = scan.angle_min + np.flatnonzero(usable) * scan.angle_increment
        local = np.column_stack((np.cos(angles), np.sin(angles))) * lengths[usable, None]
        self.points = transform(local, (tf.translation.x, tf.translation.y, yaw(tf.rotation)))
        self.last_sample = scan
        return self.points

    def publish(self, v, w, reason):
        message = TwistStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id = 'base_footprint'
        message.twist.linear.x = v
        message.twist.angular.z = w
        self.command_pub.publish(message)
        self.status_pub.publish(String(data=reason))
        if self.last_reason != reason:
            self.get_logger().info(f'Guard: {reason}', throttle_duration_sec=0.5)
            self.last_reason = reason


def run(node_type):
    rclpy.init()
    node = node_type()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def guard_main():
    run(MppiGuard)


def mission_main():
    run(MppiMission)
