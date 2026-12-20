import numpy as np

from robocar_controller.gate import CameraGate


def frame(bar=None, raised=False):
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    if bar:
        image[bar:bar+12, 160:480] = 220
    for i in range(5):
        if raised:
            image[80:100, 400+9*i:405+9*i] = (0, 0, 130)
        else:
            image[160+9*i:165+9*i, 290:310] = (0, 0, 130)
    return image


def test_line_triggers_hold_even_without_flag():
    gate = CameraGate()
    gate.update(frame(260), 1)
    assert gate.approaching and not gate.hold
    near = frame(350)
    near[:235] = 0
    gate.update(near, 2)
    assert gate.hold
    for i in range(3, 10):
        gate.update(frame(), i)
    assert gate.hold


def test_lost_line_is_a_stop_and_duplicates_cannot_release():
    gate = CameraGate()
    gate.update(frame(260), 1)
    gate.update(frame(), 2)
    assert gate.hold
    for _ in range(10):
        gate.update(frame(raised=True), 3)
    assert gate.hold
    for i in range(4):
        gate.update(frame(raised=True), 500_000_000 + i)
    assert gate.hold
    gate.update(frame(), 500_000_004)
    assert gate.hold


def test_open_confirmed_once_per_crossing():
    gate = CameraGate()
    gate.update(frame(350), 1)
    for i in range(2, 6):
        gate.update(frame(350, True), i)
        assert gate.hold
    gate.update(frame(350, True), 6)
    assert not gate.hold
    gate.update(frame(365, True), 7)
    assert not gate.hold
    for i in range(8, 14):
        gate.update(frame(), i)
    gate.update(frame(350), 14)
    assert gate.hold


def test_longitudinal_line_and_checkerboard_do_not_trigger():
    image = frame()
    image[240:, 400:430] = 220
    for x in range(0, 640, 60):
        image[340:360, x:x+30] = 220
    gate = CameraGate()
    gate.update(image, 1)
    assert not gate.hold and not gate.approaching


def test_mission_holds_are_independent():
    from types import SimpleNamespace
    from unittest.mock import Mock

    from robocar_controller.mppi_safety import MppiMission

    mission = SimpleNamespace(
        get_clock=Mock(), last_clock=0, holds={'gate': True}, auto_gate=True, auto_finish=False,
        wait_for_green=False, camera_gate=CameraGate(), allowed=Mock(), status=Mock(),
    )
    mission.get_clock().now.return_value.nanoseconds = 1_000_000_000
    mission.camera_gate.update(frame(350), 100_000_000)
    MppiMission.publish_state(mission)
    assert mission.status.publish.call_args.args[0].data == 'gate, gate_camera, gate_camera_stale'
    assert not mission.allowed.publish.call_args.args[0].data
    for i in range(5):
        mission.camera_gate.update(frame(350, True), 700_000_000 + i*60_000_000)
    MppiMission.publish_state(mission)
    assert mission.status.publish.call_args.args[0].data == 'gate'
    assert not mission.allowed.publish.call_args.args[0].data
    mission.holds['gate'] = False
    MppiMission.publish_state(mission)
    assert mission.allowed.publish.call_args.args[0].data
    mission.get_clock().now.return_value.nanoseconds += 500_000_000
    MppiMission.publish_state(mission)
    assert not mission.allowed.publish.call_args.args[0].data


def test_clipped_finish_tile_is_not_a_stop_bar():
    image = frame()
    image[447:, 235:405] = 220
    gate = CameraGate()
    gate.update(image, 1)
    assert not gate.hold and not gate.approaching
    image[447:, 50:590] = 220
    gate.update(image, 2)
    assert gate.hold


def test_fast_gate_stops_earlier(monkeypatch):
    monkeypatch.setattr('robocar_controller.gate.stop_bar_distance', lambda hsv: .25)
    normal, fast = CameraGate(), CameraGate(fast=True)
    for gate in (normal, fast):
        gate.update(frame(), 1)
    assert fast.hold and not normal.hold
