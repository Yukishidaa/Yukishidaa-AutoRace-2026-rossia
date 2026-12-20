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


def test_steady_damps_only_in_clear_corridor_and_limits_recovery():
    from robocar_controller.mppi_safety import steady_command
    grid = np.zeros((150, 150), dtype=np.int8)
    grid[:59] = grid[92:] = 100

    def shape(v, w, speed=.18, points=()):
        return steady_command(v, w, (speed, 0.), np.array(points).reshape(-1, 2),
                              np.zeros(3), grid, np.array([-1.5, -1.5]), .02)

    assert shape(0., 0.) == (0., 0.)
    assert shape(.08, .02) == (.08, .02)
    assert shape(.18, .0, .13)[0] == pytest.approx(.132)
    assert 0 < shape(.18, .04)[1] < .02
    assert shape(.18, .04, points=[(.6, .05)]) == (.18, .04)
    assert shape(.12, .21) == (.12, .21)
    grid[80:, 95:] = 100
    assert shape(.18, .04) == (.18, .04)


def test_steady_keeps_emergency_and_stale_stop():
    node = guard_inputs()
    node.params['steady_motion'] = True
    node.emergency = True
    assert MppiGuard.check(node, 1_000_000_000, 1.) == (0., 0., 'emergency_stop')
    node.emergency = False
    node.inputs['scan'] = node.inputs['scan'][0], .5
    assert MppiGuard.check(node, 1_000_000_000, 1.) == (0., 0., 'scan_stale')


def test_steady_turn_keeps_curvature_and_brakes_immediately():
    from robocar_controller.mppi_safety import steady_command
    for sign in (-1, 1):
        for request, expected in ((.17, .157), (.11, .11)):
            v, w = steady_command(request, sign*request, (.16, sign*.17),
                                  None, None, None, None, None)
            assert v == pytest.approx(expected)
            assert w == pytest.approx(sign*v)


def flow_guard(points=()):
    node = guard_inputs()
    node.params.update(flow_motion=True, steady_motion=True)
    node.inputs['odom'][0].twist.twist.linear.x = .16
    node.last_resolved_scan = lambda *_: (node.inputs['scan'][0], np.array(points).reshape(-1, 2))
    return node


def test_flow_side_clearance_and_forward_obstacle():
    side = flow_guard([(.02, -.42)])
    assert MppiGuard.check(side, 1_000_000_000, 1.) == (.16, 0., 'run')
    assert MppiGuard.check(flow_guard([(.42, 0.)]), 1_000_000_000, 1.)[0] == .12
    assert MppiGuard.check(flow_guard([(.14, 0.)]), 1_000_000_000, 1.)[2] == 'braking_obstacle'
    side.inputs['command'][0].twist.angular.z = -.19
    assert MppiGuard.check(side, 1_000_000_000, 1.)[0] == .12


def test_flow_preview_and_priority():
    node = flow_guard()
    grid = node.inputs['corridor'][0]
    cells = np.zeros((100, 100), dtype=np.int8)
    cells[:, 70:] = 100
    grid.data = cells.ravel().tolist()
    assert MppiGuard.check(node, 1_000_000_000, 1.)[0] == pytest.approx(.156)
    node.inputs['command'][0].twist.linear.x = .05
    assert MppiGuard.check(node, 1_000_000_000, 1.)[0] == .05
    node.inputs['command'][0].twist.linear.x = 0.
    assert MppiGuard.check(node, 1_000_000_000, 1.) == (0., 0., 'controller_zero')
    node.inputs['command'][0].twist.linear.x = .16
    node.inputs['mission'][0].data = False
    assert MppiGuard.check(node, 1_000_000_000, 1.) == (0., 0., 'mission_hold')
    node.emergency = True
    assert MppiGuard.check(node, 1_000_000_000, 1.) == (0., 0., 'emergency_stop')


def test_fast_only_accelerates_on_clear_road_and_checks_longer_braking_path():
    node = flow_guard()
    node.params.update(max_linear=.22, fast_motion=True)
    node.inputs['command'][0].twist.linear.x = .22
    node.inputs['odom'][0].twist.twist.linear.x = .22
    assert MppiGuard.check(node, 1_000_000_000, 1.) == (.22, 0., 'run')
    node.last_resolved_scan = lambda *_: (node.inputs['scan'][0], np.array([[.4, 0.]]))
    assert MppiGuard.check(node, 1_000_000_000, 1.)[0] == .12
    node.last_resolved_scan = lambda *_: (node.inputs['scan'][0], np.array([[.20, 0.]]))
    assert MppiGuard.check(node, 1_000_000_000, 1.)[2] == 'braking_obstacle'


def test_fast_recovery_only_on_open_road():
    node = flow_guard()
    node.params.update(max_linear=.22, fast_motion=True)
    node.inputs['command'][0].twist.linear.x = .22
    assert MppiGuard.check(node, 1_000_000_000, 1.)[0] == pytest.approx(.168)
    node.last_resolved_scan = lambda *_: (node.inputs['scan'][0], np.array([[.64, 0.]]))
    assert MppiGuard.check(node, 1_000_000_000, 1.)[0] == pytest.approx(.164)
    node.inputs['command'][0].twist.linear.x = 0.
    assert MppiGuard.check(node, 1_000_000_000, 1.) == (0., 0., 'controller_zero')


@pytest.mark.parametrize('key', ['command', 'scan', 'odom', 'corridor', 'mission', 'planning_hold'])
def test_fast_obeys_stale_inputs_at_speed(key):
    node = flow_guard()
    node.params.update(max_linear=.22, fast_motion=True)
    node.inputs['command'][0].twist.linear.x = .22
    node.inputs['odom'][0].twist.twist.linear.x = .22
    node.inputs[key] = node.inputs[key][0], .5
    assert MppiGuard.check(node, 1_000_000_000, 1.)[:2] == (0., 0.)


def test_fast_low_request_and_emergency_take_priority():
    node = flow_guard()
    node.params.update(max_linear=.22, fast_motion=True)
    node.inputs['command'][0].twist.linear.x = .06
    assert MppiGuard.check(node, 1_000_000_000, 1.) == (.06, 0., 'run')
    node.emergency = True
    assert MppiGuard.check(node, 1_000_000_000, 1.) == (0., 0., 'emergency_stop')


@pytest.mark.parametrize('sign', [-1., 1.])
def test_fast_bend_uses_both_road_and_lidar(sign):
    from robocar_controller.mppi_safety import flow_command
    grid = np.zeros((100, 100), dtype=np.int8)

    def bend(points=(), curvature=2.):
        return flow_command(.20, sign*curvature*.20, (.16, sign*.32),
                            np.array(points).reshape(-1, 2), np.zeros(3), grid,
                            np.array([-1., -1.]), .02, peak=.22)[0]

    assert bend() == pytest.approx(.16)
    assert bend([(.30, .30)]) == pytest.approx(.12)
    assert bend(curvature=3.1) == pytest.approx(.12)
    grid[:, 60:] = -1
    assert bend() == pytest.approx(.12)
