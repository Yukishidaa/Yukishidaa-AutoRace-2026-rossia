import numpy as np
from train_laps import FullLap
from lane_reward import return_window, shaping, LaneReward
from track2d import Track2D


def test_rear_corner_close_even_with_centered_axle():
    env = Track2D(stage="lap", layout="empty")
    env.reset(seed=5)
    score = LaneReward(env, np.array([1.0]))
    pose = env.at(0.85)
    straight = score.measures(pose, 1.4)
    pose[2] = 1.25
    rotated = score.measures(pose, 1.4)
    assert straight[0] > rotated[0] + 0.08
    assert rotated[1] == straight[1] and rotated[2]
    assert shaping(0.02, 0.02, False, 0) < shaping(0.09, 0.02, False, 0)


def test_return_timing_and_reward():
    pos = np.array([0.7, 1.27, 3.0])
    assert not any(return_window(s, pos) for s in [0.3, 1.1, 1.45, 2.52, 4.3])
    assert return_window(1.7, pos) and return_window(3.5, pos)
    assert shaping(0.10, 0, True, 0.01) > shaping(0.10, 0.12, True, 0.01)
    assert shaping(0.10, 0, True, 0) == 0
    assert shaping(0.10, 0.12, False, 0.01) == 0


def test_identical_observations_and_protection():
    a, b = FullLap(), FullLap(lane=True)
    assert np.array_equal(a.reset(seed=1701)[0], b.reset(seed=1701)[0])
    for env in (a, b):
        env.env.emergency = True
    for cmd in ([1.0, 0.0], [1.0, 1.0]):
        x = a.step(np.array(cmd))
        y = b.step(np.array(cmd))
        assert np.array_equal(x[0], y[0])
        assert a.env.applied == b.env.applied == (0.0, 0.0)
        assert x[4]["reason"] == y[4]["reason"] == "emergency_stop"


def test_matched_distance_ignores_waiting():
    from lane_metrics import aligned

    progress = np.array([0, 0.01, 0.02, 0.02, 0.02, 0.04])
    assert np.array_equal(aligned(np.arange(6), progress, np.array([0.02, 0.04])), [2, 5])
