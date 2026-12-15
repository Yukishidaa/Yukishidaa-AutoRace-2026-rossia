#!/usr/bin/env python3
"""Measure synchronous Gazebo transitions on the AutoRace robot."""
import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
from threading import Condition
import time
import uuid
import xml.etree.ElementTree as ET

WORLD = '/world/autorace_2026'
PHYSICS_STEPS = 100
WARMUP = 8


def nanoseconds(stamp):
    return stamp.sec * 10**9 + stamp.nsec


def benchmark(args, log):
    os.environ.update(GZ_PARTITION=f'robocar_rl_{uuid.uuid4().hex}', GZ_IP='127.0.0.1',
                      ROS_DOMAIN_ID=str(args.ros_domain), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
    from gz.transport import Node
    from gz.msgs.boolean_pb2 import Boolean
    from gz.msgs.clock_pb2 import Clock
    from gz.msgs.image_pb2 import Image
    from gz.msgs.laserscan_pb2 import LaserScan
    from gz.msgs.odometry_pb2 import Odometry
    from gz.msgs.twist_pb2 import Twist
    from gz.msgs.world_control_pb2 import WorldControl
    from gz.msgs.world_stats_pb2 import WorldStatistics

    if args.unet:
        import sys
        import cv2
        import numpy as np
        import torch
        root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root / 'robot_bringup/scripts'))
        from train_road_unet import RoadUNet
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        model = RoadUNet().eval()
        checkpoint = torch.load(root / 'mvp/road_unet_v2.pt', map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['weights'])

    condition = Condition()
    latest = {}

    def callback(name, get_stamp):
        def receive(msg):
            with condition:
                latest[name] = (get_stamp(msg), msg)
                condition.notify_all()
        return receive

    node = Node()
    node.subscribe(WorldStatistics, WORLD + '/stats', callback('stats', lambda m: m.iterations))
    if args.clock_barrier:
        node.subscribe(Clock, WORLD + '/clock', callback('clock', lambda m: nanoseconds(m.sim)))
    node.subscribe(Odometry, '/model/robocar/odometry', callback('odom', lambda m: nanoseconds(m.header.stamp)))
    node.subscribe(LaserScan, '/robocar/scan', callback('scan', lambda m: nanoseconds(m.header.stamp)))
    if args.unet:
        node.subscribe(Image, '/robocar/rgb', callback('rgb', lambda m: nanoseconds(m.header.stamp)))
    publisher = node.advertise('/model/robocar/cmd_vel', Twist)
    sensors = ['scan', 'odom'] + (['rgb'] if args.unet else [])

    def control(**fields):
        ok, reply = node.request(WORLD + '/control', WorldControl(**fields), WorldControl, Boolean, 2000)
        if not ok or not reply.data:
            raise RuntimeError(f'Gazebo rejected WorldControl {fields}')

    world = 'autorace_2026.sdf'
    if args.unlimited:
        from ament_index_python.packages import get_package_share_directory
        source = Path(get_package_share_directory('robot_bringup')) / 'worlds' / world
        tree = ET.parse(source)
        tree.find('world/physics/real_time_factor').text = '0'
        tree.find('world/physics/real_time_update_rate').text = '0'
        world_path = args.output.resolve() / 'unlimited.sdf'
        tree.write(world_path, encoding='utf-8', xml_declaration=True)
        world = f'"{world_path}"'
    launch = ['ros2', 'launch', 'robot_bringup', 'autorace_2026.launch.py', 'rviz:=false',
              'chase_camera:=false', f'gz_args:=-r -s --headless-rendering {world}']
    process = subprocess.Popen(launch, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        with condition:
            ready = condition.wait_for(lambda: all(k in latest for k in ['stats', *sensors]), timeout=35)
        if not ready:
            raise RuntimeError(f'Sensors unavailable: {sorted(latest)}')
        control(pause=True)
        with condition:
            if not condition.wait_for(lambda: latest['stats'][1].paused, timeout=3):
                raise RuntimeError('Gazebo did not pause')
            previous_ns = nanoseconds(latest['stats'][1].sim_time)

        durations = []
        first_position = None
        for index in range(WARMUP + args.steps):
            with condition:
                iteration = latest['stats'][0]
            target_ns = previous_ns + 100_000_000
            started = time.perf_counter()
            command = Twist()
            command.linear.x = .06
            # Mild variation gives the simulator the same action traffic as a policy.
            command.angular.z = .04 if (index // 10) % 2 else -.04
            if not publisher.publish(command):
                raise RuntimeError('Command publication failed')
            control(pause=True, multi_step=PHYSICS_STEPS)
            def reached():
                if args.clock_barrier:
                    return latest.get('clock', (0,))[0] >= target_ns
                return latest['stats'][0] >= iteration + PHYSICS_STEPS

            with condition:
                finished = condition.wait_for(
                    lambda: reached() and all(previous_ns < latest[k][0] <= target_ns for k in sensors),
                    timeout=4)
                end_iteration, end_stats = latest['stats']
                if not finished or (not args.clock_barrier and end_iteration != iteration + PHYSICS_STEPS):
                    current = {k: latest[k][0] - previous_ns for k in sensors}
                    raise RuntimeError(f'Step {index}: iterations {iteration}->{end_iteration}, sensor deltas ns {current}')
                end_ns = latest['clock'][0] if args.clock_barrier else nanoseconds(end_stats.sim_time)
                sim_advance = end_ns - previous_ns
                if sim_advance != 100_000_000:
                    raise RuntimeError(f'Expected 100 ms of simulation, got {sim_advance} ns')
                scan = latest['scan'][1]
                odom = latest['odom'][1]
                if args.unet:
                    image = latest['rgb'][1]
                previous_ns = end_ns

            observation = (tuple(scan.ranges), odom.pose.position.x, odom.pose.position.y,
                           odom.twist.linear.x, odom.twist.angular.z)
            if args.unet:
                # Gazebo RGB is packed RGB8, backed by the protobuf byte buffer.
                if image.pixel_format_type != 3 or image.step != image.width * 3:
                    raise RuntimeError(f'Unexpected Gazebo RGB format: {image.pixel_format_type}')
                rgb = np.frombuffer(image.data, dtype=np.uint8).reshape(image.height, image.width, 3)
                small = cv2.resize(rgb, (256, 192), interpolation=cv2.INTER_AREA)
                tensor = torch.from_numpy(small).permute(2, 0, 1).float().unsqueeze(0) / 255
                with torch.inference_mode():
                    model(tensor).argmax(1)
            if index >= WARMUP:
                durations.append(time.perf_counter() - started)
                if first_position is None:
                    first_position = observation[1:3]

        rate = len(durations) / sum(durations)
        return {'mode': 'lidar_odom_unet' if args.unet else 'lidar_odom', 'steps': len(durations),
                'warmup_steps': WARMUP, 'sim_seconds_per_step': .1,
                'barrier': 'clock' if args.clock_barrier else 'world_stats',
                'unlimited': args.unlimited,
                'steps_per_second': rate, 'measured_wall_seconds': sum(durations),
                'step_median_ms': statistics.median(durations)*1000,
                'step_p95_ms': statistics.quantiles(durations, n=20, method='inclusive')[18]*1000,
                'odom_displacement_m': sum((a-b)**2 for a, b in zip(first_position, observation[1:3]))**.5,
                'estimated_collection_hours': {str(n): n/rate/3600 for n in (100_000, 300_000)}}
    finally:
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--steps', type=int, default=100)
    parser.add_argument('--unet', action='store_true')
    parser.add_argument('--clock-barrier', action='store_true', help='Wait for simulation clock instead of world statistics')
    parser.add_argument('--unlimited', action='store_true', help='Use a copy of the world without real-time pacing')
    parser.add_argument('--ros-domain', type=int, default=87)
    args = parser.parse_args()
    if args.steps < 2:
        parser.error('--steps must be at least 2')
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'gazebo.log').open('w') as log:
        result = benchmark(args, log)
    data = json.dumps(result, indent=2) + '\n'
    (args.output / 'result.json').write_text(data)
    print(data, end='')


if __name__ == '__main__':
    main()
