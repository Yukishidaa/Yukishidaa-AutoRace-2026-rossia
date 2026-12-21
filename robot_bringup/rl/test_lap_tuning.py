import numpy as np
from compare_laps import score
from lap_report import location
from train_laps import FullLap


def test_training_course_distribution_and_guard():
    env = FullLap()
    first, _ = env.reset(seed=1701)
    for _ in range(5):
        e = env.env
        assert e.goal == e.length and e.guard_hull.shape == e.hull.shape
        pos = env.positions
        assert min(np.diff(pos)) < 0.95 or len(pos) >= 5
        assert (
            sum(location(e.route, int((e.start + s) / e.spacing)) != "straight" for s in pos) >= 2
        )
        e.emergency = True
        _, _, _, _, info = env.step(np.array([1.0, 0.5], dtype=np.float32))
        assert info["reason"] == "emergency_stop" and e.applied == (0.0, 0.0)
        env.reset()
    assert len(set(env.episodes)) == len(env.episodes)
    assert np.array_equal(first, env.reset(seed=1701)[0])


def test_lap_selection_priority():
    ok = dict(result="success", braking_steps=2, steps=1100)
    held = dict(result="held", braking_steps=12, steps=60)
    unsafe = dict(result="outside", braking_steps=0, steps=20)
    assert score([held, held]) > score([unsafe, ok])
    assert score([ok, ok]) > score([ok, held])
    assert score([dict(ok, braking_steps=1)]) > score([ok])
