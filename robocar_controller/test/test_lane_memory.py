import math

import numpy as np

from robocar_controller.lane_geometry import Boundary
from robocar_controller.lane_memory import FragmentMemory, LaneMemory
from robocar_controller.mppi_geometry import transform


def paint(y):
    x = np.arange(.22, 1., .01)
    return Boundary(np.array([0., y]), x[0], x[-1], len(x), .001, np.column_stack((x, x*0 + y)))


def test_memory_reprojects_observations_and_expires():
    mem = LaneMemory()
    pair = paint(.325), paint(-.325)
    origin = (3., -2., math.pi/2)
    for i in [1, 2]:
        mem.store(pair, origin, i * 100_000_000, i/10, .78)
    pose = (2.96, -1.90, math.pi/2 + .12)
    left, right = mem.predict(pose, 500_000_000, .5)
    for side, b in [(1, left), (-1, right)]:
        world = transform(np.array([[.4, b.lateral(.4)]]), pose)
        np.testing.assert_allclose(world[0, 0], 3. - side*.325, atol=.002)
    for p, stamp, received in [(origin, 3_000_000_000, .5), (origin, 500_000_000, 3.),
                               ((3., -1.7, math.pi/2), 500_000_000, .5), (origin, 0, .5)]:
        assert mem.predict(p, stamp, received) == (None, None)


def test_memory_rejects_partial_and_inconsistent_observations():
    mem = LaneMemory()
    pose = (0., 0., 0.)
    mem.store((paint(.325), None), pose, 1, .1, .75)
    assert not mem.frames
    for i in (1, 2):
        mem.store((paint(.2*i), paint(-.325)), pose, i, i*.1, .75)
    left, right = mem.predict(pose, 3, .3)
    assert left is None
    assert right is not None


def test_partial_mask_uses_only_original_observations_and_blank_does_not_refresh():
    from types import SimpleNamespace
    from robocar_controller.mppi_reference import MppiReference

    node = SimpleNamespace(
        params=dict(cache_timeout=1.4, cache_distance=.16, cache_remaining=.18, lane_width=.65),
        bridge=SimpleNamespace(imgmsg_to_cv2=lambda *a, **k: np.ones((8, 8), np.uint8)),
        mode='unet', memory=LaneMemory(), resume_hint=None, corridor=None, pair_anchor=None,
    )
    node.paired_corridor = lambda *a, **kw: MppiReference.paired_corridor(node, *a, **kw)
    msg = SimpleNamespace(encoding='mono8')
    pose = (0., 0., 0.)
    for i, pair in enumerate([(paint(.325), paint(-.325)), (paint(.325), paint(-.325)),
                              (None, paint(-.325)), (None, None)], 1):
        def read_frame(image, history):
            node.boundaries = pair
            return node.paired_corridor(*pair, history) if all(pair) else None
        node.camera_corridor = read_frame
        MppiReference.update_camera_corridor(node, msg, pose, i*100_000_000, i/10.)
    assert node.memory_used
    assert len(node.memory.frames) == 2
    assert node.pair_anchor[1] == 200_000_000
    assert node.corridor.stamp_ns == 300_000_000
    assert np.max(np.abs(node.corridor.polygon[:, 1])) < .29


def test_stale_mask_cancels_follow_path_and_forbids_motion():
    import time
    from types import SimpleNamespace
    from unittest.mock import Mock
    from rclpy.time import Time
    from robocar_controller.mppi_reference import MppiReference

    now = Time(seconds=3)
    node = SimpleNamespace(
        get_clock=lambda: SimpleNamespace(now=lambda: now), last_time_ns=2_900_000_000,
        action=Mock(), hold_pub=Mock(), blocked_since=None, mode='unet', fragments=FragmentMemory(),
        odometry=Mock(latest=Mock(return_value=(0., 0., 0.))), memory=LaneMemory(), pair_anchor=Mock(),
        process_image=Mock(), corridor=SimpleNamespace(stamp_ns=2_300_000_000),
        last_mask=(2_300_000_000, time.monotonic()), params=dict(image_timeout=.6, cache_timeout=1.4),
        publish_status=Mock(), publish_map=Mock(), make_path=Mock(), path_pub=Mock(),
        mission_allowed=True, mission_time=time.monotonic(), cancel_goal=Mock(),
    )
    MppiReference.tick(node)
    node.cancel_goal.assert_called_once()
    node.publish_status.assert_called_once_with('mask_unavailable')
    assert node.publish_map.call_args.args[0] is None
    assert node.make_path.call_args.args[0] is None
    assert node.corridor is node.pair_anchor is None


def test_fragments_require_fresh_same_color_support_after_rotation():
    from robocar_controller.lane_memory import extend_edge

    mem = FragmentMemory()
    line = paint(.325)
    pts = np.array([[1.03, .325], [1.06, .325], [1.09, .325]])
    blank = np.empty((0, 2))
    pose = (1., 2., math.pi / 2)
    moved = (1., 2.04, math.pi / 2 + .05)
    original = transform(transform(pts, moved) - pose[:2], (0., 0., -pose[2]))
    first = mem.update((original, blank), pose, 1, 0.)
    assert not len(first[0])
    confirmed = mem.update((pts, pts), moved, 100000001, .1)
    assert not len(confirmed[1])
    extended = extend_edge(line, confirmed[0])
    assert extended is not None and extended.far == 1.09
    assert line.far < 1.
    assert extend_edge(line, pts + [0., .1]) is None
    assert extend_edge(line, pts + [.2, 0.]) is None
    assert not len(mem.update((pts, blank), moved, 900000001, .9)[0])


def test_fragments_do_not_survive_pose_jump_or_missing_live_points():
    pts = np.array([[.4, -.31], [.46, -.32]])
    blank = np.empty((0, 2))
    mem = FragmentMemory()
    mem.update((pts, blank), (0., 0., 0.), 1, 0.)
    assert not len(mem.update((blank, blank), (0., 0., 0.), 2, .1)[0])
    assert not len(mem.update((pts - [.2, 0.], blank), (.2, 0., 0.), 3, .2)[0])


def test_resume_requires_live_edge_and_unexpired_hint():
    from types import SimpleNamespace
    from robocar_controller.mppi_reference import MppiReference
    from robocar_controller.mppi_geometry import Corridor

    pose = (0., 0., 0.)
    route = paint(0.).samples - [.5, 0.]
    prior = Corridor(route, None, pose, 100000000, .1)
    msg = SimpleNamespace(encoding='mono8')
    for age, edge, valid in [(.8, None, False), (1.6, paint(.325), False), (.8, paint(.325), True)]:
        node = SimpleNamespace(
            params=dict(cache_timeout=1.4, cache_distance=.16, cache_remaining=.18, lane_width=.65),
            bridge=SimpleNamespace(imgmsg_to_cv2=lambda *a, **k: np.ones((8, 8), np.uint8)),
            mode='unet', memory=LaneMemory(), corridor=None, pair_anchor=None,
            resume_hint=(prior, (pose, 100000000)),
        )
        node.camera_corridor = lambda *_: setattr(node, 'boundaries', (edge, None))
        MppiReference.update_camera_corridor(node, msg, pose, int((age + .1)*1e9), age + .1)
        assert (node.corridor is not None) == valid
        if valid:
            assert node.corridor.stamp_ns > prior.stamp_ns
            assert node.pair_anchor[1] == prior.stamp_ns
