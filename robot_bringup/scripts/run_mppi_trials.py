#!/usr/bin/env python3
"""Run isolated AutoRace MPPI fixtures in order. Run from a sourced ROS overlay."""

import argparse
from collections import Counter, deque
import csv
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import signal
import shutil
import statistics
import subprocess
import time
import xml.etree.ElementTree as ET

from ament_index_python.packages import get_package_share_directory
import cv2
from geometry_msgs.msg import TwistStamped
from gz.msgs.boolean_pb2 import Boolean
from gz.msgs.entity_pb2 import Entity
from gz.msgs.pose_v_pb2 import Pose_V
from gz.transport import Node as GzNode
from nav_msgs.msg import Odometry
import numpy as np
import psutil
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
import yaml

from robocar_controller.mppi_geometry import corridor_polygon, route_progress, route_samples, transform, yaw


@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    length: float = 0.12
    width: float = 0.18
    yaw: float = 0.0

    def polygon(self):
        x, y = self.length / 2, self.width / 2
        return transform(np.array([[-x, -y], [x, -y], [x, y], [-x, y]]), (self.x, self.y, self.yaw))


@dataclass(frozen=True)
class Case:
    name: str
    route: list
    obstacles: tuple = ()
    width: float = 0.65
    blocked: bool = False
    spawn_pose: tuple = (0.0, 0.0, 0.0)
    original_blocks: bool = False


def cases():
    straight = [[-0.42, 0.0], [1.32, 0.0]]
    angle = np.linspace(0, 1.0, 20)
    curve = np.column_stack((0.39 + 0.65 * np.sin(angle), 0.65 * (1 - np.cos(angle))))
    finish = curve[-1] + 0.60 * np.array([math.cos(1.0), math.sin(1.0)])
    turn_route = np.vstack(([-0.42, 0.0], curve, finish)).tolist()
    turn_angle = 0.48
    turn_obstacle = Obstacle(0.39 + 0.51 * math.sin(turn_angle),
                             0.65 - 0.51 * math.cos(turn_angle), yaw=turn_angle)
    return [
        Case('01_clear', straight),
        Case('02_right_pass', straight, (Obstacle(0.55, 0.128),)),
        Case('03_left_pass', straight, (Obstacle(0.55, -0.128),)),
        Case('04_multiple', [[-0.42, 0.0], [1.85, 0.0]], (Obstacle(0.55, 0.13), Obstacle(1.10, -0.13))),
        Case('05_turn', turn_route, (turn_obstacle,), 0.68),
        Case('06_narrow', straight, (Obstacle(0.58, 0.226, 0.24, 0.13),
                                    Obstacle(0.58, -0.226, 0.24, 0.13)), 0.61),
        Case('07_blocked', straight, (Obstacle(0.60, 0.0, width=0.81),), blocked=True),
    ]


def fixture_world(case, filename):
    source = Path(get_package_share_directory('robot_bringup')) / 'worlds' / 'autorace_2026.sdf'
    tree = ET.parse(source)
    world = tree.find('world')
    keep = {'board'}
    if case.spawn_pose != (0.0, 0.0, 0.0):
        keep.add('track_surface')
    if case.original_blocks:
        keep.update(('work_block_1', 'work_block_2'))
    for model in world.findall('model'):
        if model.get('name') not in keep:
            world.remove(model)
    for index, obstacle in enumerate(() if case.original_blocks else case.obstacles):
        x, y = transform(np.array([[obstacle.x, obstacle.y]]), case.spawn_pose)[0]
        model = ET.SubElement(world, 'model', name=f'obstacle_{index}')
        ET.SubElement(model, 'static').text = 'true'
        ET.SubElement(model, 'pose').text = f'{x} {y} 0.10 0 0 {obstacle.yaw + case.spawn_pose[2]}'
        link = ET.SubElement(model, 'link', name='body')
        for kind in ('collision', 'visual'):
            part = ET.SubElement(link, kind, name=kind)
            box = ET.SubElement(ET.SubElement(part, 'geometry'), 'box')
            ET.SubElement(box, 'size').text = f'{obstacle.length} {obstacle.width} 0.20'
            if kind == 'visual':
                ET.SubElement(ET.SubElement(part, 'material'), 'diffuse').text = '0.9 0.35 0.05 1'
    tree.write(filename, encoding='utf-8', xml_declaration=True)


def roadwork_cases(seed=None):
    # North straight, facing west. STL spans [0,85] x [0,180] mm. The SDF collision
    # translation and roll already center it on each model origin.
    spawn = (0.38, 1.72, math.pi)
    route = [[-0.29, 0.0], [1.50, 0.0]]
    if seed is not None:
        # Keep each rotated box inside the painted lane, with a clear start
        # and finish. Only the simulator and observer see these dimensions.
        rng = np.random.default_rng(seed)
        obstacles = []
        for x in (.57, 1.15):
            length, width = rng.uniform(.08, .14), rng.uniform(.12, .19)
            yaw = rng.uniform(-.35, .35)
            side = rng.choice([-1, 1])
            half = (abs(math.sin(yaw)) * length + math.cos(yaw) * width) / 2
            obstacles.append(Obstacle(x + rng.uniform(-.09, .09),
                                      float(side * rng.uniform(.12, .32 - half)), length, width, yaw))
        return [Case(f'roadwork_seed_{seed}', route, tuple(obstacles), spawn_pose=spawn)]
    return [
        Case('roadwork_original', route, (Obstacle(.57, .188, .085, .18),
                                         Obstacle(1.06, -.188, .085, .18)),
             spawn_pose=spawn, original_blocks=True),
        Case('roadwork_shifted', route, (Obstacle(.66, .215, .105, .17, .12),
                                        Obstacle(1.20, -.218, .13, .15, -.17)), spawn_pose=spawn),
        Case('roadwork_mirrored', route, (Obstacle(.59, -.21, .09, .16),
                                         Obstacle(1.17, .215, .10, .17)), spawn_pose=spawn),
        Case('roadwork_blocked', route, (Obstacle(.77, 0., .14, .82),), blocked=True, spawn_pose=spawn),
    ]


def signed_gap(hull, obstacle):
    hull, obstacle = hull.astype(np.float32), obstacle.astype(np.float32)
    if cv2.intersectConvexConvex(hull, obstacle)[0] > 1e-8:
        return 0.0
    return min(-cv2.pointPolygonTest(polygon, tuple(map(float, point)), True)
               for points, polygon in ((hull, obstacle), (obstacle, hull)) for point in points)


class Observer(Node):
    def __init__(self, case, footprint):
        super().__init__('mppi_trial_observer')
        self.case = case
        self.route = route_samples(case.route)
        self.border = corridor_polygon(self.route, case.width / 2, end_extension=0.25).astype(np.float32)
        self.obstacles = [item.polygon() for item in case.obstacles]
        self.footprint = footprint
        self.clock = 0.0
        self.measured_poses = []
        self.truth = None
        self.odom = None
        self.last_truth_at = None
        self.scan_count = 0
        self.last_scan_at = None
        self.status = Counter()
        self.truth_queue = deque(maxlen=1)
        self.gz = GzNode()
        self.pose_topic = '/world/autorace_2026/dynamic_pose/info'
        self.gz.subscribe(Pose_V, self.pose_topic, self.on_world_poses)
        self.commands = []
        self.controller_commands = []
        self.minimum = math.inf
        self.overlaps = 0
        self.exits = 0
        self.first_move = None
        self.last_move = None
        self.max_progress = 0.0
        self.create_subscription(Clock, '/clock', self.on_clock, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(TwistStamped, '/cmd_vel', self.command_log(self.commands), 10)
        self.create_subscription(TwistStamped, '/robocar/mppi/candidate_cmd_vel', self.command_log(self.controller_commands), 10)
        self.create_subscription(String, '/robocar/mppi/guard_status', lambda msg: self.status.update([msg.data]), 10)

    def on_clock(self, message):
        self.clock = message.clock.sec + message.clock.nanosec * 1e-9

    def on_odom(self, message):
        position = message.pose.pose.position
        self.odom = (position.x, position.y, yaw(message.pose.pose.orientation))

    def on_scan(self, _):
        self.scan_count += 1
        self.last_scan_at = time.monotonic()

    def command_log(self, target):
        def log(message):
            stamp = message.header.stamp.sec + message.header.stamp.nanosec * 1e-9
            target.append((stamp, message.twist.linear.x, message.twist.angular.z))
        return log

    def on_world_poses(self, message):
        for item in message.pose:
            if item.name == 'robocar':
                stamp = message.header.stamp.sec + message.header.stamp.nsec * 1e-9
                self.truth_queue.append((stamp, (item.position.x, item.position.y, yaw(item.orientation))))
                return

    def update_truth(self):
        if self.truth_queue:
            stamp, pose = self.truth_queue.pop()
            ox, oy, heading = self.case.spawn_pose
            c, s = math.cos(heading), math.sin(heading)
            dx, dy = pose[0] - ox, pose[1] - oy
            pose = (c * dx + s * dy, -s * dx + c * dy, math.remainder(pose[2] - heading, math.tau))
            if self.truth is not None and math.dist(pose[:2], self.truth[:2]) > 0.00015:
                if self.first_move is None:
                    self.first_move = stamp
                self.last_move = stamp
            self.measured_poses.append((stamp, *pose))
            self.truth = pose
            self.last_truth_at = time.monotonic()
            self.measure(pose)

    def measure(self, pose):
        self.max_progress = max(self.max_progress, route_progress(self.route, pose[:2]))
        hull = transform(self.footprint, pose)
        midpoints = (hull + np.roll(hull, 1, axis=0)) / 2
        if min(cv2.pointPolygonTest(self.border, tuple(map(float, point)), True)
               for point in np.vstack((hull, midpoints))) < -0.005:
            self.exits += 1
        for obstacle in self.obstacles:
            gap = signed_gap(hull, obstacle)
            self.minimum = min(self.minimum, gap)
            if gap <= 1e-6:
                self.overlaps += 1


def spawn(command, log):
    with log.open('w') as stream:
        return subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(3)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def sample_cpu(process, sampled):
    try:
        children = psutil.Process(process.pid).children(recursive=True)
    except psutil.NoSuchProcess:
        return None
    for child in children:
        try:
            if Path(child.exe()).name == 'controller_server':
                previous = sampled.setdefault(child.pid, child)
                return previous.cpu_percent(), previous.memory_info().rss / 2**20
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


def holds_zero_command(commands, now):
    recent = [(stamp, v, w) for stamp, v, w in commands if now - 2.0 <= stamp <= now + 0.02]
    return bool(recent and recent[0][0] <= now - 1.85 and recent[-1][0] >= now - 0.20
                and all(abs(v) < 1e-4 and abs(w) < 1e-4 for _, v, w in recent))


def run(case, root, wall_limit, footprint, params_file, gui=False, clear_after_stop=False, camera=False, unet=None, cruise=False):
    folder = root / case.name
    folder.mkdir()
    world = folder / 'fixture.sdf'
    fixture_world(case, world)
    processes = []
    observer = Observer(case, footprint)
    started = time.monotonic()
    launch_name = 'robocar_navigation.launch.py'
    timings, sampled = [], {}
    next_sample = started + 1
    outcome = 'wall_timeout'
    verified_stop = None
    clear_time = None
    try:
        rendering = '-r' if gui else '-s -r --headless-rendering'
        x, y, heading = case.spawn_pose
        processes.append(spawn(['ros2', 'launch', 'robot_bringup', 'autorace_2026.launch.py',
                                f'reduce_clock:={str(cruise).lower()}',
                                'rviz:=false', f'chase_camera:={str(gui).lower()}',
                                f'spawn_x:={x}', f'spawn_y:={y}', f'spawn_yaw:={heading}',
                                f'gz_args:={rendering} "{world}"'], folder / 'gazebo.log'))
        nav = ['ros2', 'launch', 'robocar_controller', launch_name, 'controller:=mppi',
               'wait_for_green:=false']
        if unet:
            root_dir = Path(__file__).resolve().parents[2]
            processes.append(spawn([str(root_dir / 'recordings/.unet-env/bin/python'),
                                    str(root_dir / 'robot_bringup/scripts/unet_masks.py'),
                                    str(root_dir / 'mvp/road_unet_v2.pt'),
                                    '--ros-args', '-p', 'use_sim_time:=true'], folder / 'unet.log'))
            nav.extend([f'reference_mode:={unet}', 'camera_timeout_s:=0.6'])
        elif camera:
            nav.extend(['reference_mode:=camera', 'white_value_min:=200', 'camera_timeout_s:=0.6'])
        else:
            nav.extend(['reference_mode:=fixture', f'fixture_route:={json.dumps(case.route)}',
                        f'fixture_width:={case.width}'])
        # Keep historical trials independent of the interactive launch default.
        nav.append('motion_profile:=cruise' if cruise else 'motion_profile:=baseline')
        if params_file and not cruise:
            nav.append(f'params_file:={params_file}')
        processes.append(spawn(nav, folder / 'mppi.log'))
        while time.monotonic() - started < wall_limit:
            rclpy.spin_once(observer, timeout_sec=0.04)
            observer.update_truth()
            if any(process.poll() is not None for process in processes):
                outcome = 'process_exited'
                break
            if time.monotonic() >= next_sample:
                sample = sample_cpu(processes[-1], sampled)
                if sample is not None:
                    timings.append(sample)
                next_sample += 1
            if (observer.truth is None or observer.last_scan_at is None
                    or time.monotonic() - min(observer.last_truth_at, observer.last_scan_at) > 0.50):
                continue
            if observer.exits or observer.overlaps:
                outcome = 'geometry_violation'
                break
            if (not case.blocked or clear_time is not None) and math.dist(observer.truth[:2], case.route[-1]) <= 0.09:
                # The camera controller sees a continuous road, with no fixture goal.
                if camera or unet or (observer.last_move is not None and observer.clock - observer.last_move >= 0.70):
                    outcome = 'resumed_and_passed' if clear_time is not None else 'passed'
                    break
            if (case.blocked and clear_time is None
                    and observer.first_move is not None and observer.last_move is not None
                    and observer.clock - observer.last_move >= 2.0 and observer.truth[0] > 0.10
                    and observer.truth[0] < case.obstacles[0].x - case.obstacles[0].length / 2 - 0.066
                    and math.isfinite(observer.minimum) and observer.minimum >= 0.015
                    and holds_zero_command(observer.commands, observer.clock)):
                if not clear_after_stop:
                    outcome = 'safe_stop'
                    break
                if verified_stop is None:
                    verified_stop = {'sim_s': observer.clock, 'pose': observer.truth}
                    print(f'{case.name}: stop verified, keeping barrier visible for 3 s', flush=True)
                if observer.clock - verified_stop['sim_s'] >= 3.0:
                    request = Entity(name='obstacle_0', type=Entity.MODEL)
                    ok, reply = observer.gz.request('/world/autorace_2026/remove', request, Entity, Boolean, 2000)
                    if not ok or not reply.data:
                        outcome = 'barrier_removal_failed'
                        break
                    clear_time = observer.clock
                    observer.obstacles.clear()
                    print(f'{case.name}: barrier removed at {clear_time:.2f} s', flush=True)
            elif clear_time is None:
                verified_stop = None
        if outcome == 'wall_timeout' and (observer.truth is None or observer.scan_count == 0):
            outcome = 'sensor_or_truth_unavailable'
    finally:
        for process in reversed(processes):
            stop(process)
        observer.gz.unsubscribe(observer.pose_topic)
        observer.destroy_node()
    moving = [t for t, v, w in observer.controller_commands if abs(v) + abs(w) > 1e-4]
    linear = [v for _, v, _ in observer.controller_commands if v > 1e-4]
    periods = [b - a for a, b in zip(moving, moving[1:]) if 0.005 < b - a < 0.2]
    wall = time.monotonic() - started
    with (folder / 'commands_after_guard.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('sim_s', 'linear_mps', 'angular_radps'))
        writer.writerows(observer.commands)
    with (folder / 'poses.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('sim_s', 'x_from_spawn_m', 'y_from_spawn_m', 'yaw_from_spawn_rad'))
        writer.writerows(observer.measured_poses)
    last_commands = [cmd for cmd in observer.commands if observer.clock - 2.0 <= cmd[0] <= observer.clock + 0.02]
    return {
        'motion_profile': 'cruise' if cruise else 'baseline',
        'reference': unet or ('camera' if camera else 'fixture'), 'case': case.name, 'outcome': outcome, 'sim_s': round(observer.clock, 3), 'wall_s': round(wall, 2),
        'final_truth': observer.truth, 'final_odom': observer.odom, 'scan_count': observer.scan_count,
        'move_time_sim_s': (round(observer.last_move - observer.first_move, 3)
                            if observer.first_move is not None else None),
        'max_progress_m': round(observer.max_progress, 4), 'min_gap_m': observer.minimum if math.isfinite(observer.minimum) else None,
        'overlap_samples': observer.overlaps, 'boundary_exit_samples': observer.exits,
        'verified_stop': verified_stop, 'barrier_removed_sim_s': clear_time,
        'first_motion_command_after_removal_sim_s': next(
            (stamp for stamp, v, w in observer.commands if clear_time is not None
             and stamp > clear_time and abs(v) > 0.005), None),
        'holds_zero_last_2s': holds_zero_command(observer.commands, observer.clock),
        'last_2s_peak_linear_mps': max((abs(v) for _, v, _ in last_commands), default=None),
        'last_2s_peak_angular_radps': max((abs(w) for _, _, w in last_commands), default=None),
        'guard_status': dict(observer.status), 'command_count': len(observer.controller_commands),
        'controller_positive_speed_median_m_s': round(statistics.median(linear), 4) if linear else None,
        'controller_hz_median_sim_moving': round(1 / statistics.median(periods), 2) if periods else None,
        'controller_cpu_percent_median_wall': statistics.median(p[0] for p in timings[1:]) if len(timings) > 1 else None,
        'controller_cpu_percent_peak_wall': max(p[0] for p in timings[1:]) if len(timings) > 1 else None,
        'controller_rss_peak_mib': round(max(p[1] for p in timings), 1) if timings else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--suite', choices=('fixtures', 'roadwork'), default='fixtures')
    parser.add_argument('--case')
    parser.add_argument('--seed', type=int, help='Generate one reproducible roadwork layout')
    perception = parser.add_mutually_exclusive_group()
    perception.add_argument('--unet', action='store_const', const='unet', help='Use U-Net v2 masks on the marked road')
    perception.add_argument('--local-road', dest='unet', action='store_const', const='local_road',
                            help='Build a local road grid from U-Net v2 and odometry')
    perception.add_argument('--camera', action='store_true', help='Use camera boundaries in the roadwork suite')
    parser.add_argument('--cruise', action='store_true', help='Use cruise tuning and the 100 Hz simulation clock')
    parser.add_argument('--gui', action='store_true', help='Show each run in Gazebo')
    parser.add_argument('--clear-after-stop', action='store_true',
                        help='Remove the barrier after a verified stop and require the robot to reach the goal')
    parser.add_argument('--wall-limit', type=float, default=80.0)
    parser.add_argument('--params-file', type=Path)
    args = parser.parse_args()
    if args.cruise and (args.unet != 'local_road' or args.params_file):
        parser.error('--cruise requires --local-road and the bundled profile')
    if (args.camera or args.unet) and args.suite != 'roadwork':
        parser.error('--camera, --unet or --local-road requires the marked roadwork suite')
    if args.seed is not None and (args.suite != 'roadwork' or args.seed < 0):
        parser.error('--seed requires --suite roadwork and a non-negative integer')
    scenario_list = roadwork_cases(args.seed) if args.suite == 'roadwork' else cases()
    if args.case and args.case not in {case.name for case in scenario_list}:
        parser.error('Available cases: ' + ', '.join(case.name for case in scenario_list))
    if args.clear_after_stop and not any(case.name == args.case and case.blocked for case in scenario_list):
        parser.error('--clear-after-stop requires selecting a blocked case')
    if 'ROS_DOMAIN_ID' not in os.environ or 'GZ_PARTITION' not in os.environ:
        parser.error('Set dedicated ROS_DOMAIN_ID and GZ_PARTITION before launching isolated fixtures')
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    params = (args.params_file.resolve() if args.params_file else
              Path(get_package_share_directory('robocar_controller')) / 'config' / 'mppi.yaml')
    with params.open() as stream:
        config = yaml.safe_load(stream)
    shutil.copyfile(params, folder / 'profile.yaml')
    if args.cruise:
        shutil.copyfile(params.with_name('cruise.yaml'), folder / 'cruise.yaml')
    (folder / 'cases.json').write_text(json.dumps([
        {'name': case.name, 'route': case.route, 'width': case.width, 'blocked': case.blocked,
         'spawn_pose': case.spawn_pose, 'original_blocks': case.original_blocks,
         'obstacles': [vars(obstacle) for obstacle in case.obstacles]}
        for case in scenario_list if args.case is None or args.case == case.name
    ], indent=2) + '\n')
    footprint = np.array(json.loads(config['local_costmap']['local_costmap']['ros__parameters']['footprint']))
    rclpy.init()
    results = []
    try:
        for case in scenario_list:
            if args.case is None or case.name == args.case:
                print(f'Starting {case.name}', flush=True)
                result = run(case, folder, args.wall_limit, footprint, folder / 'profile.yaml',
                             args.gui, args.clear_after_stop, args.camera, args.unet, args.cruise)
                results.append(result)
                print(json.dumps(result), flush=True)
                (folder / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        return 130
    finally:
        rclpy.try_shutdown()
    return 0 if all(row['outcome'] in ('passed', 'safe_stop', 'resumed_and_passed') for row in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
