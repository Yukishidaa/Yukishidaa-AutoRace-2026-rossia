"""Analytic roads unrelated to any Gazebo mesh or start pose."""
import math

import numpy as np
import pytest

from robocar_controller.lane_geometry import CameraGround
from robocar_controller.local_road import LocalRoad
from robocar_controller.mppi_geometry import transform

CAM = CameraGround(640, 480, 320/math.tan(math.radians(115)/2), .103, .20, .065, -.00567)


def scene(width, curvature):
    v, u = np.indices((480, 640))
    c, s = math.cos(CAM.pitch), math.sin(CAM.pitch)
    q = (v - 240)/CAM.focal
    ray = CAM.camera_height/np.maximum(s + q*c, .01)
    x = CAM.forward_offset + ray*(c-q*s)
    y = CAM.lateral_offset - ray*(u-320)/CAM.focal
    distance = y - .5 * curvature*x*x
    image = np.where(np.abs(distance) < width/2, 1, 4).astype('uint8')
    image[np.abs(distance - width/2) < .015] = 3
    image[np.abs(distance + width/2) < .015] = 2
    return image


@pytest.mark.parametrize('width', [.42, .53, .68])
@pytest.mark.parametrize('curve', [-1.6, 0., 1.6])
def test_unseen_lane_width_and_turn(width, curve):
    pose = (4.2, -2.7, 1.25)
    path, _ = LocalRoad().update(scene(width, curve), CAM, pose, 1, .1)
    x, y = transform(path - pose[:2], (0., 0., -pose[2])).T
    assert x[-1] > .3
    assert np.max(np.abs(y - .5*curve*x*x)) < .10
    assert abs(y[-1]) < .03 if not curve else y[-1]*curve > .08


def test_loss_jump_and_rewind():
    model = LocalRoad()
    im = scene(.53, 0.)
    pose = (1., 1., 0.)
    assert model.update(im, CAM, pose, 1, .1)
    for i, label in enumerate([1, 2, 4, 5], 2):
        assert model.update(np.full_like(im, label), CAM, pose, i, .2) is None
    assert model.update(im, CAM, (1.3, 1., 0.), 6, .3) is None
    assert not model.frames
    assert model.update(im, CAM, pose, 10, .4)
    assert model.update(im, CAM, pose, 9, .5) is None
