#!/usr/bin/env python3
"""Forward actual Gazebo timestamps at most once per 10 ms of simulation."""
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock


def main():
    rclpy.init()
    node = rclpy.create_node('sim_clock_relay')
    output = node.create_publisher(Clock, '/clock', 1)
    last = None

    def forward(message):
        nonlocal last
        stamp = message.clock.sec * 1_000_000_000 + message.clock.nanosec
        if last is None or stamp < last or stamp - last >= 10_000_000:
            output.publish(message)
            last = stamp

    node.create_subscription(Clock, '/gazebo/raw_clock', forward, QoSProfile(
        depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
