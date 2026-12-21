import numpy as np
from obstacle_laps import scene
from track2d import BOX, footprint_in_grid, transform


def test_obstacle_start_repeatable():
    for seed in (71000, 71001):
        env, obs, pos = scene(seed)
        replay, repeated, positions = scene(seed)
        assert np.array_equal(obs, repeated)
        assert np.array_equal(env.blocks, replay.blocks)
        assert np.array_equal(pos, positions)
        assert 3 <= len(pos) <= 6 and min(np.diff(pos)) >= 0.45
        assert pos[0] >= 0.65 and env.length - pos[-1] >= 0.6
        assert env.progress < 0.02 and env.count == 0
        assert np.any(obs[-116:-44] < 1)
        for block in env.blocks:
            assert footprint_in_grid(transform(BOX, block), env.grid, env.origin, 0.02)
