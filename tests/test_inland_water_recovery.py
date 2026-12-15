"""Water availability, model ownership and passive short-leg diagnostics for pond fishing."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from maapetit.agent.action import inland_lake_fishing as pond
from maapetit.agent.task_control import TaskStopped

from . import test_inland_lake_fishing as lake
from ._fishing_fakes import FakeFishingVision
from .test_inland_recovery import run_world, straight


def _model(segment):
    return SimpleNamespace(backend="test", ready=True, segment=segment, close=Mock())


def _run(world, model, *, x=965, strategy="center_recheck", reel=None, goal=1):
    vision = FakeFishingVision(rod_action_ready=True, tool_tab_ready=True,
                               rod_equipped_fn=lambda _: True, tool_visible_fn=lambda _: True)
    aim = Mock(side_effect=lambda *a, **kw: lake.AimResult("hit_cast", world.capture(), drop_xy=(x, 410)))
    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(pond, "_hold_keys_pulse", wraps=pond._hold_keys_pulse) as pulse):
        result = run_world(
            world, vision, params={"max_grid_steps": 3, "max_catches": goal, "cast_strategy": strategy},
            fish_detector_fn=lambda _: [lake._shadow(x, 410)], inland_segmenter=model, aim_side_effect=aim,
            reel_side_effect=reel or (lambda *a, **kw: lake.CastCaught(name="草鱼")),
        )
    assert not world._active_key_codes
    return result, pulse, aim


@pytest.mark.parametrize("strategy", ["center_recheck", "flick_cast"])
@pytest.mark.parametrize("near", [False, True])
def test_line_only_mode_never_moves_towards_a_shadow(near, strategy):
    result, pulse, aim = _run(straight(), None, x=875 if near else 965, strategy=strategy)
    pulse.assert_not_called()
    assert result.catches == aim.call_count == int(near)


def test_no_measurable_bank_cannot_authorize_a_direction_key():
    world = straight()
    for mask in (None, np.zeros((720, 1280), np.uint8)):
        step = pond._approach_shore_airwall(
            world, world, lake._shadow(965, 410), world.capture(), detect_fish=lambda _: [],
            plan_line_fn=pond.plan_white_line_contour_2d, target_quality="all", skip_zones=[], water_mask=mask,
        )
        assert not step.keys and not world.key_holds


@pytest.mark.parametrize("lost", ["patrol", "confirm", "persistent"])
def test_missing_water_waits_for_a_fresh_mask_without_reloading(lost):
    world = straight()
    captures = []
    real, empty = lake._right_bank(755), lake._right_bank(1280)

    def segment(frame, **kwargs):
        captures.append(frame)
        if lost == "persistent" or len(captures) == (2 if lost == "patrol" else 3):
            return empty
        return real

    with patch.object(pond, "InlandSegmenterAI") as reload:
        result, pulse, aim = _run(world, _model(segment), x=875)
    reload.assert_not_called()
    pulse.assert_not_called()
    assert result.catches == aim.call_count == int(lost != "persistent")
    if lost != "persistent":
        assert len(captures) >= 4 and captures[2] is not captures[3]
    else:
        assert result.grid_steps >= 3 and len(captures) < 20


def test_lost_confirmation_must_not_reuse_water_across_a_land_bridge():
    open_water, empty, blocked = lake._right_bank(740), lake._right_bank(1280), lake._right_bank(740)
    blocked.water_mask[:, 805:870] = 0
    frames = iter([open_water, open_water, empty])
    result, pulse, aim = _run(straight(), _model(lambda *a, **kw: next(frames, blocked)))
    assert result.catches == 0
    pulse.assert_not_called()
    aim.assert_not_called()


def test_single_inference_error_retries_on_a_new_guarded_frame():
    world = straight()
    frames = []

    def segment(frame, **kw):
        frames.append(frame)
        if len(frames) == 2:
            raise OSError("transient")
        return lake._right_bank(755)

    primary = _model(segment)
    with patch.object(pond, "InlandSegmenterAI") as reload:
        result, pulse, _ = _run(world, primary, x=875)
    reload.assert_not_called()
    primary.close.assert_not_called()
    assert result.catches == 1 and len(frames) >= 4 and frames[2] is not frames[1]
    pulse.assert_not_called()


@pytest.mark.parametrize("fallback", ["ok", "unavailable", "failure"])
def test_persistent_errors_only_load_one_private_cpu_model(fallback):
    world = straight()
    primary = _model(Mock(side_effect=OSError("inference")))
    cpu = _model(Mock(return_value=lake._right_bank(740)))
    if fallback == "unavailable":
        cpu.ready = False
    elif fallback == "failure":
        cpu.segment.side_effect = OSError("cpu inference")
    with patch.object(pond, "InlandSegmenterAI", return_value=cpu) as load:
        result, pulse, aim = _run(world, primary)
    assert primary.segment.call_count == 2
    primary.close.assert_not_called()
    load.assert_called_once_with(prefer_ort=False)
    cpu.close.assert_called_once()
    if fallback == "ok":
        assert result.catches == 1 and pulse.called
    else:
        pulse.assert_not_called()
        aim.assert_not_called()
        assert any("保守" in line for line in world.logs)


@pytest.mark.parametrize("problem", ["missing", "load_error", "both_failed"])
def test_startup_fallback_is_private_and_does_not_benchmark_a_failed_model(problem):
    world = straight()
    cpu = _model(Mock(return_value=lake._right_bank(755)))
    primary = Mock(return_value=None)
    if problem != "missing":
        primary.side_effect = OSError("load")
    fallback = Mock(return_value=cpu)
    if problem == "both_failed":
        fallback.side_effect = OSError("cpu load")
    with (lake._patrol_clock(world), patch.object(pond, "get_inland_segmenter", primary),
          patch.object(pond, "InlandSegmenterAI", fallback), patch.object(pond, "choose_pond_plan") as tune,
          patch.object(pond, "get_fish_detector", return_value=object()),
          patch.object(pond, "get_reticle_classifier", return_value=None),
          patch.object(pond, "detect_inland_fish_shadows", return_value=[lake._shadow(875, 410)]),
          patch.object(pond, "_hold_keys_pulse") as pulse):
        result = run_world(
            world, lake._DummyFishingVision(), params={"max_catches": 1, "max_grid_steps": 2},
            fish_detector_fn=None, aim_side_effect=lambda *a, **kw: lake.AimResult("hit_cast", world.capture()),
            reel_side_effect=lambda *a, **kw: lake.CastCaught(name="草鱼"),
        )
    assert result.catches == 1
    primary.assert_called_once()
    fallback.assert_called_once_with(prefer_ort=False)
    assert cpu.close.call_count == int(problem != "both_failed")
    tune.assert_not_called()
    pulse.assert_not_called()


def test_v4_failure_falls_back_once_and_restores_v6_dead_end_checks():
    world = straight()
    broken = _model(Mock(side_effect=OSError("v4")))
    private = _model(Mock(side_effect=OSError("v4 cpu")))
    stable = _model(Mock(return_value=lake._right_bank(755)))
    ticks = []
    step = pond._ContinuousLinePatrol.step

    def record(patrol, *args, **kwargs):
        ticks.append(patrol._dead_end_confirm_ticks)
        return step(patrol, *args, **kwargs)

    with (lake._patrol_clock(world), patch.object(pond, "InlandSegmenterAI") as model,
          patch.object(pond, "get_inland_segmenter", return_value=stable) as load,
          patch.object(pond._ContinuousLinePatrol, "step", record)):
        model.for_model.return_value = private
        result = run_world(world, lake._DummyFishingVision(), params={"line_model": "v4", "max_grid_steps": 4},
                           inland_segmenter=broken, fish_detector_fn=lambda _: [], aim_side_effect=None)
    assert result.succeeded and ticks[-1] == pond.DEAD_END_CONFIRM_TICKS
    model.for_model.assert_called_once_with("v4", prefer_ort=False)
    load.assert_called_once_with()
    private.close.assert_called_once()
    stable.close.assert_not_called()
    assert stable.segment.called


@pytest.mark.parametrize("failures", [1, 2])
def test_startup_retries_before_turning_when_only_the_model_can_see_the_line(failures):
    world = straight()
    # Uniform pixels have no CV line. Only the restored model can provide the route.
    blank = np.full((720, 1280, 3), (110, 135, 75), np.uint8)
    bank = lake._right_bank(755)
    bank.white_line_mask[:, 632:649] = 255
    valid = lake.InlandSegResult(bank.white_line_mask, bank.water_mask, 720 * 17, bank.water_px)
    attempts = 0

    def segment(*a, **kw):
        nonlocal attempts
        attempts += 1
        if attempts <= failures:
            raise OSError("startup")
        return valid

    cpu = _model(Mock(return_value=valid))
    with (patch.object(world, "capture", side_effect=blank.copy),
          patch.object(pond, "InlandSegmenterAI", return_value=cpu) as load):
        result, pulse, aim = _run(world, _model(segment), x=875)
    assert result.catches == aim.call_count == 1
    assert load.call_count == cpu.close.call_count == int(failures == 2)
    assert not world.camera_yaw_deg
    pulse.assert_not_called()


@pytest.mark.parametrize("fault", [pond.OrtCtypesError, OSError])
def test_fish_model_failure_keeps_real_bite_deadline_and_defers_cpu_until_idle(fault):
    world = straight()
    cpu = Mock(ready=True)
    waiting = False
    attempts = []
    load_times = []
    failures = []

    def idle(_):
        return not waiting or bool(world.swings)

    def aim(*a, **kw):
        nonlocal waiting
        attempts.append(clock.perf_counter())
        waiting = True
        return lake.AimResult("hit_cast", world.capture(), drop_xy=(875, 410))

    def detect(img, *, detector, **kw):
        if not idle(img):
            failures.append(clock.perf_counter())
            raise fault("fish model offline")
        if waiting:
            assert detector is cpu
            return []
        return [lake._shadow(875, 410)]

    def load(*, prefer_ort):
        assert not prefer_ort and world.swings == 1
        load_times.append(clock.perf_counter())
        return cpu

    vision = FakeFishingVision(rod_action_ready=True, tool_tab_ready=True, tool_visible_fn=idle,
                               rod_equipped_fn=idle, rod_active_fn=lambda f: not idle(f))
    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          lake._paint_rod_status(world, idle), patch.object(pond, "get_fish_detector", return_value=Mock(ready=True)),
          patch.object(pond, "get_reticle_classifier"), patch.object(pond, "FishDetectorAI", side_effect=load),
          patch.object(pond, "detect_inland_fish_shadows", side_effect=detect),
          patch.dict(pond.os.environ, MAAPETIT_POND_PERFORMANCE="0")):
        result = run_world(world, vision, params={"max_grid_steps": 2, "bite_timeout": 8}, fish_detector_fn=None,
                           inland_segmenter=_model(lambda *a, **kw: lake._right_bank(755)), aim_side_effect=aim)
    assert result.succeeded and result.casts == world.swings == len(attempts) == 1
    assert len(failures) == len(load_times) == 1 and 8 <= load_times[0] - attempts[0] < 11
    assert not world.rod.recovery.restart_count and not world._active_key_codes
    cpu.close.assert_called_once()


def test_failure_while_waiting_for_bite_finishes_the_cast_before_retrying():
    world = straight()
    phase = "patrol"
    checks = []

    def segment(frame, **kw):
        checks.append(phase)
        if phase == "waiting":
            raise OSError("temporary")
        return lake._right_bank(755)

    def reel(*args, **kw):
        nonlocal phase
        if phase == "patrol":
            phase = "waiting"
            with patch.object(pond, "_frame_crc", wraps=pond._frame_crc) as crc:
                assert not kw["check_escape"](world.capture(), 6.0, 0.0)
                crc.assert_called_once()
            assert not kw["check_escape"](world.capture(), 7.0, 0.0)
            phase = "settled"
        return lake.CastCaught(name="草鱼")

    with patch.object(pond, "InlandSegmenterAI") as load:
        result, pulse, aim = _run(world, _model(segment), x=875, reel=reel, goal=2)
    assert result.catches == result.casts == aim.call_count == 2
    assert checks.count("waiting") == 1 and "settled" in checks
    load.assert_not_called()
    pulse.assert_not_called()


def test_rechecked_water_never_reuses_a_mask_from_the_moving_frame():
    world = straight()
    raw = world.capture
    buffer = raw()
    calls = []

    def capture():
        np.copyto(buffer, raw())
        # Change after startup, then reuse identical pixels through the stopped recheck.
        buffer[0, 0, 0] = int(bool(calls))
        return buffer

    def segment(frame, **kw):
        assert frame is buffer
        calls.append(int(frame[0, 0, 0]))
        if len(calls) == 2:
            return lake._right_bank(1280)
        return lake._right_bank(755)

    with patch.object(world, "capture", side_effect=capture):
        result, pulse, _ = _run(world, _model(segment), x=875)
    assert result.catches == 1 and calls[:3] == [0, 1, 1]
    pulse.assert_not_called()


def test_segmentation_stop_is_not_a_model_failure():
    with patch.object(pond, "InlandSegmenterAI") as load, pytest.raises(TaskStopped):
        _run(straight(), _model(Mock(side_effect=TaskStopped("manual"))))
    load.assert_not_called()


@pytest.mark.parametrize("duration,short", [(0.36, True), (3.0, False)])
@pytest.mark.parametrize("turn", [False, True])
def test_short_end_only_logs_without_changing_turn_or_stop(duration, short, turn):
    world = straight()
    world.generation = 0
    patrol = pond._ContinuousLinePatrol()
    patrol.walk_seconds = duration
    plan = pond.LineContour2DPlan(False, True, rear_px=1344, mask_px=1856)
    with patch.object(pond, "smooth_white_line_turnaround", return_value=True) as rotate:
        statuses = [patrol.step(world, world, world.capture(), plan, now=1.0, align_camera=True,
                                loop_at_end=turn, brake=False, enable_sprint=False, scan_started=1.0,
                                tracking_fish=False)[0] for _ in range(3)]
    assert statuses == ["pivoted", "pivoted", "turned_around" if turn else "route_end"]
    assert rotate.call_count == int(turn) and not world.key_holds
    assert sum("疑似短线" in msg and "1344" in msg for msg in world.logs) == int(short)
