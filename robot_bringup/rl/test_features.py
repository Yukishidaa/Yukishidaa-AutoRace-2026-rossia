"""Offline regression checks for the Gymnasium bridge."""

from types import SimpleNamespace
import numpy as np
import pytest

from features import sections, lidar, frame, protect

GRID = np.zeros((150, 150), np.int8)
GRID[:60] = GRID[90:] = 100
ORIGIN = np.array([-1.5, -1.5])
POSE = np.zeros(3)


def test_partial_path_and_observation_size():
    road = sections(np.array([[0.0, 0.0], [0.35, 0.0]]), POSE, GRID, ORIGIN)
    assert road[:, 4].sum() == 4
    assert not road[4:].any()
    assert np.allclose(road[:4, 2:4], 0.3, atol=0.021)
    obs = frame(np.ones(72), road, (0.1, 0.2), (0.1, 0.2))
    assert obs.shape == (116,) and obs.dtype == np.float32


def test_scan_direction_and_invalid_data():
    scan = SimpleNamespace(
        ranges=np.full(720, np.inf),
        range_min=0.05,
        range_max=12.0,
        angle_min=-np.pi,
        angle_step=2 * np.pi / 719,
    )
    scan.ranges[0] = 0.4
    sectors, points = lidar(scan, POSE)
    assert sectors[0] == 0.2
    assert np.allclose(points, [[0.27, 0.0]])
    scan.ranges[:80] = np.nan
    with pytest.raises(ValueError):
        lidar(scan, POSE)


def test_protection_uses_actual_motion_and_priorities():
    hull = np.array([[-0.22, -0.12], [0.08, -0.12], [0.08, 0.12], [-0.22, 0.12]])

    def check(points=(), age=0.05, hold="", stop=False):
        return protect(
            (0.04, 0.0),
            (0.22, 0.0),
            POSE,
            hull,
            np.array(points).reshape(-1, 2),
            GRID,
            ORIGIN,
            age,
            hold,
            stop,
        )

    assert check() == (0.04, 0.0, "run")
    assert check([(0.18, 0.0)]) == (0.0, 0.0, "braking_obstacle")
    assert check(age=0.5)[2] == "scan_stale"
    assert check(hold="red")[2] == "red"
    assert check(hold="red", stop=True)[2] == "emergency_stop"


def test_wall_hold_requires_continuous_returns():
    from features import frontal_wall

    wall = np.column_stack((np.full(81, 0.4), np.linspace(-0.25, 0.25, 81)))
    assert frontal_wall(wall, POSE)
    assert not frontal_wall(wall[np.abs(wall[:, 1]) > 0.10], POSE)
    assert not frontal_wall(wall + [0.2, 0.0], POSE)
