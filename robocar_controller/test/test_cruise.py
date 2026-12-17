"""Cruise never carries a stale command through the braking guard."""
from types import SimpleNamespace

import numpy as np
import pytest
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import Odometry, OccupancyGrid
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool

from robocar_controller.mppi_safety import cruise_command, MppiGuard


def test_cruise_caps_and_zero():
    assert cruise_command(0., 0., (.18, .4), 2.) == (0., 0.)
    assert cruise_command(.18, 0., (.18, 0.), 1.) == (.18, 0.)
    assert cruise_command(.18, 0., (.18, 0.), .4) == (.12, 0.)
    assert cruise_command(.18, .45, (.18, 0.), 1.)[0] == .12
    assert cruise_command(.18, 0., (0., 0.), 1.)[0] == .025
    assert cruise_command(.03, 0., (.18, 0.), 1.)[0] == .03


def guard_inputs():
    odom = Odometry()
    odom.header.frame_id = 'odom'
    odom.child_frame_id = 'base_footprint'
    odom.pose.pose.orientation.w = 1.
    odom.twist.twist.linear.x = .18
    cmd = TwistStamped()
    cmd.header.frame_id = 'base_footprint'
    cmd.twist.linear.x = .18
    grid = OccupancyGrid()
    grid.header.frame_id = 'odom'
    grid.info.width = grid.info.height = 100
    grid.info.resolution = .02
    grid.info.origin.position.x = grid.info.origin.position.y = -1.
    grid.data = [0]*10000
    scan = LaserScan()
    messages = dict(odom=odom, scan=scan, command=cmd, corridor=grid,
                    mission=Bool(data=True), planning_hold=Bool(data=False))
    for msg in (odom, scan, cmd, grid):
        msg.header.stamp.sec = 1
    node = SimpleNamespace(
        params=dict(cruise=True, max_linear=.18, max_angular=.8, reaction_time=.13,
                    command_timeout=.25, scan_timeout=.4, data_timeout=.4,
                    require_planning_hold=True, linear_brake=.25, angular_brake=1.6),
        emergency=False, inputs={k: (v, 1.) for k, v in messages.items()},
        hull=np.array([[-.225, -.12], [.078, -.12], [.078, .12], [-.225, .12]]),
        last_resolved_scan=lambda *_: (scan, np.empty((0, 2))),
    )
    node.fresh = lambda *args: MppiGuard.fresh(node, *args)
    return node


@pytest.mark.parametrize('key', ['command', 'scan', 'odom', 'corridor', 'mission', 'planning_hold'])
def test_guard_stops_on_stale_inputs(key):
    node = guard_inputs()
    assert MppiGuard.check(node, 1_000_000_000, 1.)[0] == .18
    node.inputs[key] = node.inputs[key][0], .5
    assert MppiGuard.check(node, 1_000_000_000, 1.)[:2] == (0., 0.)


def test_guard_checks_current_braking_distance_after_cruise_reduction():
    node = guard_inputs()
    node.last_resolved_scan = lambda *_: (node.inputs['scan'][0], np.array([[.15, 0.]]))
    assert MppiGuard.check(node, 1_000_000_000, 1.) == (0., 0., 'braking_obstacle')
    node.emergency = True
    assert MppiGuard.check(node, 1_000_000_000, 1.) == (0., 0., 'emergency_stop')
