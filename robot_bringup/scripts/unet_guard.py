#!/usr/bin/env python3
"""Independent fail-closed scan and command watchdog for the experimental drive."""
import math
import time

from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from std_srvs.srv import SetBool


class Guard(Node):
    def __init__(self):
        super().__init__('unet_guard')
        self.scan = None
        self.cmd = None
        self.stopped = False
        self.clock_value = 0
        self.clock_changed = time.monotonic()
        self.out = self.create_publisher(TwistStamped, '/cmd_vel', 10)
        self.status = self.create_publisher(String, '/unet/guard_status', 10)
        self.create_subscription(TwistStamped, '/unet/candidate_cmd_vel', self.command, 10)
        self.create_subscription(LaserScan, '/scan', self.on_scan, qos_profile_sensor_data)
        self.create_service(SetBool, '~/emergency_stop', self.emergency)
        self.create_timer(.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def command(self, msg):
        self.cmd = msg, time.monotonic()

    def on_scan(self, msg):
        self.scan = msg, time.monotonic()

    def emergency(self, request, response):
        self.stopped = request.data
        self.cmd = None
        self.publish(0., 0., 'emergency_stop' if self.stopped else 'waiting_for_command')
        response.success = True
        return response

    def publish(self, linear, angular, reason):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x, msg.twist.angular.z = linear, angular
        self.out.publish(msg)
        self.status.publish(String(data=reason))

    def tick(self):
        now = self.get_clock().now().nanoseconds
        steady = time.monotonic()
        if now < self.clock_value:
            self.cmd = self.scan = None
        if now != self.clock_value:
            self.clock_changed = steady
            self.clock_value = now
        reason = None
        if self.stopped:
            reason = 'emergency_stop'
        elif now <= 0 or steady-self.clock_changed > .4:
            reason = 'clock_stale'
        elif self.cmd is None or steady-self.cmd[1] > .3:
            reason = 'command_stale'
        elif self.scan is None or steady-self.scan[1] > .4:
            reason = 'scan_stale'
        if reason is None:
            cmd, scan = self.cmd[0], self.scan[0]
            cmd_age = (now-Time.from_msg(cmd.header.stamp).nanoseconds)*1e-9
            scan_age = (now-Time.from_msg(scan.header.stamp).nanoseconds)*1e-9
            valid = [math.isfinite(d) and scan.range_min <= d <= scan.range_max or math.isinf(d) and d > 0 for d in scan.ranges]
            if not (0 <= cmd_age <= .3 and 0 <= scan_age <= .4) or len(valid) < 100 or sum(valid)/len(valid) < .9:
                reason = 'sensor_or_command_invalid'
            elif not all(math.isfinite(x) for x in (cmd.twist.linear.x, cmd.twist.angular.z)):
                reason = 'command_invalid'
            else:
                # Same conservative front sector as the baseline. The lidar is 0.13 m behind the wheel axis.
                front = [d for i,d in enumerate(scan.ranges) if math.isfinite(d)
                         and scan.range_min <= d <= scan.range_max
                         and abs(math.atan2(math.sin(scan.angle_min+i*scan.angle_increment-math.pi),
                                            math.cos(scan.angle_min+i*scan.angle_increment-math.pi))) <= .35]
                if front and min(front) < .35:
                    reason = 'front_obstacle'
        if reason:
            self.publish(0.,0.,reason)
        else:
            self.publish(max(0.,min(.06,cmd.twist.linear.x)),max(-.8,min(.8,cmd.twist.angular.z)),'run')


def main():
    rclpy.init()
    node = Guard()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if rclpy.ok(): node.publish(0.,0.,'shutdown')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__': main()
