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


@pytest.mark.parametrize("course", ["single_s", "double_s"])
def test_technical_course(course):
    env = Track2D(course=course, layout="empty")
    obs, _ = env.reset(seed=11001)
    route = env.route.copy()
    assert env.observation_space.contains(obs)
    assert np.array_equal(route[0], route[-1])
    assert np.array_equal(obs, env.reset(seed=11001)[0])
    assert np.array_equal(route, env.route)
    assert not env.blocks and 0.38 <= env.geometry["hairpin_m"] <= 0.57
    assert 45 <= env.geometry["max_s_angle_deg"] <= 85
    # Both curvature signs, including the transitions through each chicane.
    delta = np.diff(route, axis=0)
    angles = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    assert np.abs(np.diff(angles)).sum() > 2 * np.pi + (3 if course == "single_s" else 6)
    assert env.observation_space.contains(env.step([1, 0])[0])
    env.reset(seed=11002)
    assert not np.array_equal(route, env.route)
    env.close()


def test_technical_validation_rejects_broken_strip():
    from technical import validate_road

    env = Track2D(course="single_s", layout="empty")
    env.reset(seed=11000)
    env.grid[:, env.grid.shape[1] // 2] = 100
    with pytest.raises(ValueError):
        validate_road(env)


def test_one_random_block_geometry_and_seeds():
    from track2d import BOX, transform

    env = Track2D(stage="blocks", layout="single_random")
    sides = set()
    for seed in range(50):
        obs, _ = env.reset(seed=seed)
        assert len(env.blocks) == 1
        b = env.blocks[0].copy()
        start = env.at(env.start)
        assert 0.56 < b[0] - start[0] < 1.0
        assert 0.135 <= env.side * (b[1] - start[1]) <= 0.195
        assert np.max(abs(transform(BOX, b)[:, 1] - start[1])) < env.width / 2
        assert np.array_equal(obs, env.reset(seed=seed)[0])
        assert np.array_equal(b, env.blocks[0])
        sides.add(env.side)
    assert sides == {-1, 1}


def test_block_stall_stops_and_records(tmp_path):
    env = Track2D(stage="blocks", layout="single_random", trace_dir=tmp_path)
    env.reset(seed=117)
    env.pose[1:] = env.at(env.start)[1:]
    env.observe()
    while not env.done:
        _, _, _, _, info = env.step([1, 0])
    assert info["result"] == "stalled" and info["applied"] == (0.0, 0.0)
    assert not env.cleared and env.stalled == 20
    with np.load(tmp_path / "episode-0001.npz") as data:
        assert len(data["states"]) == env.count
        assert np.all(data["states"][-20:, 3:5] == 0)
    env.reset(seed=117)
    assert env.stalled == env.brakes == 0 and not env.record


def test_pair_random_mirrors_and_replays():
    env = Track2D(stage="blocks", layout="pair_random")
    sides = set()
    for seed in range(50):
        obs, _ = env.reset(seed=seed)
        first, second = env.blocks
        y = env.at(env.start)[1]
        assert 0.70 < second[0] - first[0] < 1.02
        assert 0.135 <= (first[1] - y) * env.side <= 0.195
        assert 0.135 <= (y - second[1]) * env.side <= 0.195
        sides.add(env.side)
        assert np.array_equal(obs, env.reset(seed=seed)[0])
        assert np.array_equal([first, second], env.blocks)
    assert sides == {-1, 1}


def test_pair_credits_each_block_once():
    env = Track2D(stage="blocks", layout="pair_random")
    env.reset(seed=23)
    for i, edge in enumerate(env.back_edges):
        env.pose[:] = (edge + 0.3, env.at(env.start)[1], 0)
        env.observe()
        env.step([0, 0])
        assert env.reward > 3
        env.step([0, 0])
        assert env.reward < 1
        assert env.passed == i + 1 and env.cleared == (i == 1)
    env.reset(seed=23)
    assert env.passed == 0 and not env.cleared


def test_tight_pair_changes_only_spacing():
    env = Track2D(stage="blocks", layout="pair_random", tight_pair=True)
    normal = Track2D(stage="blocks", layout="pair_random")
    for seed in range(10):
        env.reset(seed=seed)
        normal.reset(seed=seed)
        first, second = env.blocks
        assert np.array_equal(first, normal.blocks[0])
        assert np.allclose(second[1:], normal.blocks[1][1:])
        assert 0.43 < second[0] - first[0] < 0.72
