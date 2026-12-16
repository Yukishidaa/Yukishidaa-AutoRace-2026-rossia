import math

import numpy as np

from robocar_controller.lane_geometry import Boundary
from robocar_controller.mppi_geometry import route_samples, transform
from robocar_controller.mppi_lane import inferred_lane


def edge(y, slope=0., residual=.002):
    return Boundary(np.array([slope, y]), .22, .82, 35, residual)


def test_single_edge_is_symmetric_and_narrower_in_arbitrary_odom_frame():
    for pose in [(0., 0., 0.), (3., -4., math.pi / 2), (-.8, 1., -2.)]:
        history = transform(route_samples([[-.35, 0.], [.55, 0.]]), pose)
        for pair in [(edge(.325), None), (None, edge(-.325))]:
            route, polygon = inferred_lane(*pair, .65, history, pose)
            np.testing.assert_allclose(route[:, 1], 0., atol=1e-8)
            assert np.max(np.abs(polygon[:, 1])) < .325
            assert route[-1, 0] < np.max(polygon[:, 0]) <= .82


def test_reject_missing_inconsistent_or_short_measurements():
    pose = (0., 0., 0.)
    old = route_samples([[-.35, 0.], [.55, 0.]])
    assert inferred_lane(None, edge(-.325), .65, None, pose) is None
    short = edge(.325)
    short.far = .36
    for pair in [(None, None), (short, None), (edge(.6), None),
                 (edge(.325), edge(.1)), (None, edge(-.325, residual=.1))]:
        assert inferred_lane(*pair, .65, old, pose) is None


def test_curved_outer_edge_yields_mirrored_paths():
    old = route_samples([[-.35, 0.], [.4, 0.]])
    routes = []
    for side in (-1, 1):
        outside = Boundary(side * np.array([-.45, .05, .325]), .22, .85, 38, .005)
        pair = (outside, None) if side > 0 else (None, outside)
        route, _ = inferred_lane(*pair, .65, old, (0., 0., 0.))
        assert side * route[-1, 1] < -.025
        routes.append(route)
    np.testing.assert_allclose(routes[0], routes[1] * [1, -1])


def test_valid_prefix_stops_before_divergent_section():
    from types import SimpleNamespace
    from unittest.mock import patch
    from robocar_controller import mppi_reference as ref

    node = SimpleNamespace(
        params=dict(camera_hfov=2., camera_height=.1, camera_pitch=.2, camera_forward=.065,
                    camera_lateral=0., white_value_min=200, lane_width=.65),
        boundaries=(None, None),
    )
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    # Lines diverge beyond the initial straight section.
    left = Boundary(np.array([1.5, -.66, .3976]), .22, .9, 36, .005)
    with patch.object(ref, 'choose_boundary', side_effect=[left, edge(-.325)]):
        route, polygon = ref.MppiReference.camera_corridor(node, image)
    assert .35 < route[-1, 0] < .52
    assert np.max(polygon[:, 0]) < .68
    # A near-field mismatch cannot be bypassed by selecting a farther segment.
    with patch.object(ref, 'choose_boundary', side_effect=[edge(.65), edge(-.325)]):
        assert ref.MppiReference.camera_corridor(node, image) is None


def test_repeated_partial_frames_do_not_refresh_the_pair_anchor():
    from types import SimpleNamespace
    from robocar_controller.mppi_geometry import Corridor
    from robocar_controller.mppi_reference import MppiReference

    pose = (0., 0., 0.)
    old = route_samples([[-.35, 0.], [.55, 0.]])
    node = SimpleNamespace(
        mode="camera", params=dict(cache_timeout=1.4, cache_distance=.16, cache_remaining=.18, lane_width=.65),
        bridge=SimpleNamespace(imgmsg_to_cv2=lambda *a, **k: None),
        camera_corridor=lambda *a: None, boundaries=(None, edge(-.325)),
        corridor=Corridor(old, None, pose, 0, 0.), pair_anchor=(pose, 0),
    )
    for second in range(1, 33):
        MppiReference.update_camera_corridor(node, None, pose, second * 10**9, float(second))
    assert node.pair_anchor == (pose, 0)
    assert node.corridor.stamp_ns == 30 * 10**9
    assert not node.corridor.usable(pose, 32 * 10**9, 32., 1.4, .16, .18)


def test_wrong_side_marking_does_not_override_observed_lane():
    old = route_samples([[-.35, 0.], [.55, 0.]])
    pose = (0., 0., 0.)
    assert inferred_lane(edge(.325), edge(.5), .65, old, pose) is not None
    assert inferred_lane(edge(-.5), edge(-.325), .65, old, pose) is not None
    assert inferred_lane(edge(-.325), edge(.325), .65, old, pose) is None


def test_outer_arcs_use_paint_samples_on_both_turn_directions():
    from robocar_controller.mppi_lane import outer_arc

    old = route_samples([[-.35, 0.], [.25, 0.]])
    angles = np.linspace(.3, 1.4, 42)
    for side in (-1, 1):
        for r in (.42, .55, .8):
            paint = np.column_stack(((r + .325) * np.sin(angles),
                                     side * ((r + .325) * np.cos(angles) - r)))
            route, polygon = outer_arc(paint, side, .65, old)
            assert np.all(np.diff(route[:, 0]) > 0)
            assert route[-1, 1] * side < -.12
            assert np.isfinite(polygon).all()
            assert outer_arc(paint, -side, .65, old) is None
            assert outer_arc(paint, side, .65, old + [0., .4]) is None
            paint[::3, 1] += .15
            assert outer_arc(paint, side, .65, old) is None


def test_rear_cap_extension_keeps_side_clearance():
    from robocar_controller.mppi_lane import inferred_corridor

    for slope in [-.8, .8]:
        x = np.arange(-.34, .6, .025)
        center = np.column_stack((x, slope * x))
        route, polygon = inferred_corridor(center, .65)
        np.testing.assert_allclose(route, center[:-6])
        assert max(polygon[0, 0], polygon[-1, 0]) <= -.34 + 1e-8
        distance = np.abs(polygon[:, 1] - slope * polygon[:, 0]) / math.hypot(1., slope)
        np.testing.assert_allclose(distance, .26)


def test_divergent_tail_cannot_expand_or_hide_narrowing():
    old = route_samples([[-.35, 0.], [.4, 0.]])
    pose = (0., 0., 0.)
    left = Boundary(np.array([2., -.88, .4218]), .22, .7, 25, .01)
    _, polygon = inferred_lane(left, edge(-.325), .65, old, pose)
    assert np.max(np.abs(polygon[:, 1])) <= .26 + 1e-8
    narrow = Boundary(np.array([-2., .88, .2282]), .22, .7, 25, .01)
    assert inferred_lane(narrow, edge(-.325), .65, old, pose) is None


def test_stationary_blind_zone_does_not_accumulate_a_kink_at_axle():
    from robocar_controller.mppi_lane import blind_center

    x = np.arange(-.34, .6, .025)
    previous = np.column_stack((x, .1 + .11 * np.exp(-(x / .06)**2)))
    first = blind_center(previous, x, .32, .03)
    assert np.interp(0., x, first) < .1
    for _ in range(100):
        previous[:, 1] = blind_center(previous, x, .32, .03)
    np.testing.assert_allclose(previous[:, 1], first)
