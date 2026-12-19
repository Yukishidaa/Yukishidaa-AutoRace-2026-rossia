from robocar_controller.timed_samples import TimedSamples


def test_clock_lag_and_newest_eligible_sample():
    s = TimedSamples(3, .40)
    s.add(100_000_000, 1., 'first')
    s.add(120_000_000, 1.02, 'second')
    assert s.latest(90_000_000, 1.03) is None
    assert s.latest(110_000_000, 1.03) == 'first'
    assert s.latest(120_000_000, 1.04, consume=True) == 'second'
    s.add(100_000_000, 1.05, 'late')
    assert s.latest(130_000_000, 1.06, consume=True) is None


def test_no_stale_replay_or_zero_stamp_after_pause_or_reset():
    s = TimedSamples(3, .40)
    s.add(0, 0., 'invalid')
    assert s.latest(10, .01) is None
    s.add(80_000_000, 0., 'frame')
    assert s.latest(480_000_000, .20) is None
    assert s.latest(90_000_000, .41) is None
    s.clear()
    assert s.latest(100_000_000, .01) is None
    s.add(5, 1., 'new')
    assert s.latest(5, 1.01, consume=True) == 'new'
