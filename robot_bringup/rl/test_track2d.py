import numpy as np
import pytest
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env
from track2d import Track2D, scan_blocks
from demo2d import follow


def test_gym_api_and_seed():
    env = Track2D()
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=52)
    assert obs.shape == (232,) and np.array_equal(obs[:116], obs[116:])
    original = env.step([0.2, 0.3])
    assert np.array_equal(env.reset(seed=52)[0], obs)
    repeated = env.step([0.2, 0.3])
    assert np.array_equal(original[0], repeated[0]) and original[1:] == repeated[1:]
    with pytest.raises(ValueError):
        env.step([np.nan, 1])


def test_lidar_and_occlusion():
    sectors, points = scan_blocks(np.zeros(3), [(0.5, 0, 0), (0.9, 0, 0)])
    assert np.isclose(2 * sectors[0], 0.5 + 0.13 - 0.0425)
    assert np.all(points[:, 0] < 0.55)


def test_stop_and_restart():
    env = Track2D(layout="blocked")
    env.reset(seed=42)
    for _ in range(20):
        _, r, _, _, info = env.step([1, 0])
        assert r == 0 and info["reason"] == "blocked" and info["applied"] == (0, 0)
    assert env.step([1, 0])[-1]["applied"] == (0.025, 0)
    env.emergency = True
    env.reset(seed=52)
    assert env.step([1, 0])[-1]["reason"] == "emergency_stop"


def test_turn_and_lap():
    for stage in ("turn", "lap"):
        env = Track2D(stage=stage, layout="empty")
        obs, _ = env.reset(seed=43)
        while not env.done:
            obs, r, end, cut, info = env.step(follow(obs))
        assert end and not cut and info["result"] == "success"
        assert info["progress"] >= env.goal - 0.03
        with pytest.raises(ResetNeeded):
            env.step([0, 0])


def test_render_and_timeout():
    env = Track2D(max_steps=1, render_mode="rgb_array")
    env.reset(seed=72)
    _, _, end, cut, _ = env.step([-1, 0])
    assert cut and not end
    frame = env.render()
    assert frame.shape == (680, 1100, 3) and frame.dtype == np.uint8
    env.close()


def test_braking_before_block():
    env = Track2D(stage="blocks", layout="single")
    env.reset(seed=42)
    for _ in range(65):
        _, _, _, _, info = env.step([1, 0])
    assert info["reason"] == "braking_obstacle" and info["applied"] == (0.0, 0.0)
