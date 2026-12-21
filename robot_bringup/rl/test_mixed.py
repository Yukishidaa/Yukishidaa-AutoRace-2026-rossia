import numpy as np
from gymnasium.utils.env_checker import check_env
from train_mixed import GAPS, Mixed
from select_mixed import score


def test_curriculum():
    env = Mixed()
    check_env(env, skip_render_check=True)
    for i, (low, high) in enumerate(GAPS):
        env.phase = i
        counts = set()
        for seed in range(20):
            obs, _ = env.reset(seed=seed)
            counts.add(len(env.blocks))
            if len(env.blocks) == 2:
                gap = env.blocks[1][0] - env.blocks[0][0]
                assert low - 0.015 < gap < high + 0.015
            assert np.array_equal(obs, env.reset(seed=seed)[0])
        assert counts == {1, 2}


def test_selection():
    success = dict(result="success", braking_steps=0, end_offset_cm=2)
    stall = dict(result="stalled", braking_steps=20)
    collision = dict(result="collision", braking_steps=0)
    assert score({"pair": [stall, stall]}) > score({"pair": [success, collision]})
    assert score({"pair": [success, success]}) > score({"pair": [success, stall]})
    assert score({"pair": [success]}) > score({"pair": [dict(success, end_offset_cm=5)]})
