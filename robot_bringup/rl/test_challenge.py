import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env
from challenge import Challenge
from train_challenge import Practice


@pytest.mark.parametrize("kind,n", [("tight", 2), ("triple", 3), ("turn", 1), ("single", 1)])
def test_scenario(kind, n):
    env = Challenge(kind)
    check_env(env, skip_render_check=True)
    for seed in range(10):
        obs, _ = env.reset(seed=seed)
        assert len(env.blocks) == n
        assert env.goal > env.distances[-1] + 0.35
        blocks = np.array(env.blocks)
        for i, s in enumerate(env.distances):
            pose = env.at(env.start + s)
            normal = np.array([-np.sin(pose[2]), np.cos(pose[2])])
            assert 0.135 <= env.side * (-1) ** i * ((blocks[i, :2] - pose[:2]) @ normal) <= 0.195
        assert np.array_equal(obs, env.reset(seed=seed)[0])
        assert np.array_equal(blocks, env.blocks)
        env.emergency = True
        env.step([1, 0])
        assert env.applied == (0, 0)
        env.emergency = False


def test_practice_replay():
    env = Practice()
    check_env(env, skip_render_check=True)
    env.reset(seed=912)
    kinds = set()
    for _ in range(100):
        env.reset()
        kinds.add(env.kind)
    assert kinds == {"tight", "turn", "triple", "single"}
