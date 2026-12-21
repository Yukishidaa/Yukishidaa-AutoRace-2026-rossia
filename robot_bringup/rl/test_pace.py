from pathlib import Path
import numpy as np
from track2d import Track2D
from pace import Pace

WEIGHTS = Path(__file__).parent / "examples/ppo-pace/pace.npz"


def test_recovery_mirror_and_budget():
    env = Track2D(stage="blocks", layout="empty")
    env.reset(seed=1)
    env.pose = np.zeros(3)
    env.count = 1
    env.reason = "braking_obstacle"
    pace = Pace(WEIGHTS)
    for sign in (-1, 1):
        env.points = np.array([[0.12, sign * 0.10]])
        cmd = pace.action(env, np.array([1.0, 0.0]))
        assert cmd[0] == -1 and sign * cmd[1] < 0
    for _ in range(10):
        cmd = pace.action(env, np.ones(2))
    assert np.array_equal(cmd, [-1.0, 0.0])


def test_emergency_and_wall():
    pace = Pace(WEIGHTS)
    env = Track2D(stage="blocks", layout="blocked")
    env.reset(seed=22)
    env.pose[:] = env.at(env.start)
    env.observe()
    for _ in range(5):
        env.step(pace.action(env, np.ones(2)))
        assert env.reason == "blocked" and env.applied == (0.0, 0.0)
    env.emergency = True
    env.step(pace.action(env, np.ones(2)))
    assert env.reason == "emergency_stop" and env.applied == (0.0, 0.0)


def test_clear_track():
    env = Track2D(stage="blocks", layout="empty")
    env.reset(seed=22)
    cmd = np.array([1.0, 0.04])
    assert np.array_equal(Pace(WEIGHTS).action(env, cmd), cmd)
