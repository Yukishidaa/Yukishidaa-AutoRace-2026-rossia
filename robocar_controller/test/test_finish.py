import math

import cv2
import numpy as np

from robocar_controller.finish import Finish, checker_line
from robocar_controller.lane_geometry import CameraGround


def render(distance=.3, angle=0., stagger=True):
    camera = CameraGround(640, 480, 320 / math.tan(math.radians(57.5)),
                          .103, .20, .065, -.00567)
    image = np.zeros((480, 640, 3), np.uint8)
    c, s = math.cos(angle), math.sin(angle)
    for i in range(8):
        x = distance + (.018 if stagger and i % 2 else -.018)
        y = (i - 3.5)*.053
        corners = [(x+dx, y+dy) for dx, dy in
                   [(-.018, -.0265), (-.018, .0265), (.018, .0265), (.018, -.0265)]]
        poly = [camera.to_pixel(c*u - s*v, s*u + c*v) for u, v in corners]
        cv2.fillConvexPoly(image, np.array(poly), (220, 230, 240))
    return image


def test_oblique_finish_and_solid_stop_bar():
    assert checker_line(render(stagger=False)) is None
    for angle in (-.35, 0., .35):
        direction, distance = checker_line(render(angle=angle))
        assert abs(direction-angle) < .06
        assert abs(distance-.30) < .01


def test_ignore_start_duplicate_and_inconsistent_frames():
    f = Finish()
    pose = (0., 0., 0.)
    f.advance(pose)
    for t in range(1, 5):
        f.observe(render(), t, pose)
    assert f.line is None
    f.advance((1.1, 0., 0.))
    for _ in range(4):
        f.observe(render(), 5, pose)
    f.observe(render(.22), 6, pose)
    f.observe(render(), 7, pose)
    assert f.line is None
    f.observe(render(), 500_000_000, pose)
    assert f.line is None


def test_follow_odom_after_stripe_leaves_view_and_latch():
    f = Finish()
    f.advance((0., 0., 0.))
    for i in range(3):
        pose = (2., .02*i, math.pi/2)
        f.advance(pose)
        f.observe(render(.3 - .02*i), (i+1)*100_000_000, pose)
    assert f.line is not None
    f.advance((2., .31, math.pi/2))
    assert not f.done
    f.advance((2., .60, math.pi/2))
    assert f.done
    f.advance((2., .25, math.pi/2))
    assert f.done


def test_missed_frame_breaks_confirmation_and_reverse_motion_is_not_progress():
    f = Finish()
    f.advance((0., 0., 0.))
    pose = (1.5, 0., 0.)
    f.advance(pose)
    for t, image in enumerate([render(), render(), render(stagger=False), render(), render()], 1):
        f.observe(image, t*60_000_000, pose)
    assert f.line is None
    f.observe(render(), 360_000_000, pose)
    assert f.line is not None
    f.advance((.8, 0., 0.))
    assert not f.done
