"""Bounded, end-to-end pond regressions from the worktree review."""
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import cv2
import numpy as np
import pytest

from maapetit.agent import fishing_shared as shared
from maapetit.agent.action import inland_lake_fishing as pond

from . import test_inland_lake_fishing as lake
from ._fishing_fakes import FakeFishingVision
from .test_inland_action_guards import idle_rod
from .test_inland_early_reel import FLOAT, Water
from .test_inland_recovery import run_world, straight


@pytest.mark.parametrize("persistent", [True, False])
def test_conflicting_map_cue_stops_selection_until_safe_even_without_no_catch_timer(persistent):
    world = straight()
    raw = world.capture
    scans = 0
    obstructed = 0

    def capture():
        nonlocal obstructed
        frame = raw()
        if scans and (persistent or obstructed < 2):
            obstructed += 1
            frame[655:706, 102:1088] = (59, 64, 65)  # Map bar, but tool templates still say idle.
        return frame

    def fish(_):
        nonlocal scans
        scans += 1
        assert scans <= 16, "same blocked target selected forever"
        return [lake._shadow(875, 405)]

    def aim(*args, **kwargs):
        assert not persistent and obstructed >= 2
        return lake.AimResult("hit_cast", world.capture())

    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(world, "capture", side_effect=capture)):
        result = run_world(world, idle_rod(), fish_detector_fn=fish, aim_side_effect=aim,
                           reel_side_effect=lambda *a, **kw: lake.CastCaught(name="草鱼"),
                           params={"no_catch_stop_minutes": 0, "max_grid_steps": 2, "max_catches": 1})
    assert not world.forward_yaws and not world._active_key_codes and not world.swings
    if persistent:
        assert not result.succeeded and result.stop_reason == "overlay_blocked"
        assert obstructed < 24 and not result.casts
    else:
        assert result.succeeded and result.catches == 1


@pytest.mark.parametrize("stalled", [False, True])
def test_failed_school_must_make_visual_progress_before_retry_even_after_cooldown(stalled):
    world = straight()
    raw, walk = world.capture, world.wait
    scene = raw()
    attempts = []
    ordinary = lake._shadow(875, 405)

    def advance(seconds, **kw):
        clock.sleep(seconds)
        if not stalled:
            walk(seconds, **kw)

    def capture():
        if not stalled:
            return raw()
        # Animate the HUD over frozen ground; issuing W is not evidence of movement.
        img = scene.copy()
        img[0, 0, 0] = int(clock.perf_counter() * 100) % 255
        return img

    def aim(*args, **kwargs):
        attempts.append(world.wy)
        if len(attempts) > 2:
            assert not stalled and world.wy < -0.1, "a key press alone must not unlock fishing"
            return lake.AimResult("hit_cast", world.capture())
        clock.sleep(0.4)
        img = world.capture()
        # A bad projection leaves the failed shadow outside the local cooldown.
        return lake.AimResult("cancelled", img, cancel_reason="on_target_miss", aim_frame=img,
                              target_box=lake._shadow(955, 405).box, target_live_synced=True)

    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(world, "capture", side_effect=capture)):
        world.wait.side_effect = advance
        result = run_world(world, idle_rod(), params={"max_grid_steps": 45, "max_catches": 1,
                                                     "no_catch_stop_minutes": 0}, fish_detector_fn=lambda _: [ordinary],
                           inland_segmenter=SimpleNamespace(backend="test", segment=lambda *a, **kw: lake._right_bank(755)),
                           aim_side_effect=aim, reel_side_effect=lambda *a, **kw: lake.CastCaught(name="草鱼"))
    assert attempts[:2] == [0, 0] and not world._active_key_codes
    if stalled:
        assert not result.succeeded and result.stop_reason == "no_progress" and len(attempts) == 2
    else:
        assert result.succeeded and result.catches == 1 and len(attempts) == 3


def test_interrupted_trim_requires_live_return_before_any_new_shore_pulse():
    world = straight()
    pulses = []
    waiting_for_trim = False

    def press(_world, keys, _duration):
        nonlocal waiting_for_trim
        pulses.append(keys)
        assert len(pulses) == 1, "reselected the bank before returning to the line"
        waiting_for_trim = True

    def safe(_frame):
        nonlocal waiting_for_trim
        if waiting_for_trim:
            waiting_for_trim = False
            return False  # A one-frame overlay cancels the optional second step.
        return True

    def fish(_):
        return [] if world.forward_yaws else [lake._shadow(965 if waiting_for_trim else 985, 405)]

    model = SimpleNamespace(backend="test", segment=lambda *a, **kw: lake._right_bank(770 if waiting_for_trim else 790))
    plan = pond.LineContour2DPlan(True, False, reach_px=360, dist_to_line_px=20, mask_px=2000)
    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(pond, "_measure_ground_shift_px", return_value=(-20, 0)),
          patch.object(pond, "_hold_keys_pulse", side_effect=press),
          patch.object(pond, "make_pre_eat_ready_fn", return_value=safe),
          patch.object(pond, "_plan_pond_line", return_value=plan)):
        result = run_world(world, idle_rod(), params={"max_grid_steps": 2, "no_catch_stop_minutes": 0},
                           fish_detector_fn=fish, inland_segmenter=model)
    assert result.succeeded and world.forward_yaws and pulses == [("right",)]
    assert not world._active_key_codes


@pytest.mark.parametrize("fault_during_pause", [True, False])
def test_resume_then_fault_must_not_restore_previous_bank(fault_during_pause):
    from maapetit.agent.inland_motion import Bank

    world = straight()
    faulted = False

    def fail():
        nonlocal faulted
        faulted = True
        raise pond.PondFault("vision", "lost the old view")

    def fish(_):
        if not world.generation:
            return [lake._shadow(875, 405)]
        if not faulted:
            fail()
        return []

    def aim(*a, **kw):
        world.release()
        world.generation += 1
        if fault_during_pause:
            fail()
        return lake.AimResult("cancelled", world.capture(), cancel_reason="input_interrupted")

    def shore(_):
        return Bank(-1 if world.generation else 1, 130, 0)

    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(pond, "shoreline", side_effect=shore)):
        result = run_world(world, idle_rod(), params={"max_grid_steps": 3, "approach_shore": False},
                           fish_detector_fn=fish, aim_side_effect=aim)
    assert faulted and result.succeeded and world.forward_yaws
    assert not world._active_key_codes


def test_motion_budget_starts_after_second_failure_not_during_ordinary_scanning():
    world = straight()
    raw, walk = world.capture, world.wait
    frozen = raw()
    aims = 0
    scans = 0

    def capture():
        if aims >= 2:
            return raw()
        img = frozen.copy()
        img[0, 0, 0] = int(clock.perf_counter() * 100) % 255
        return img

    def advance(seconds, **kw):
        clock.sleep(seconds)
        if aims >= 2:
            walk(seconds, **kw)

    def fish(_):
        nonlocal scans
        scans += 1
        if aims == 1 and scans < 50:
            return []  # No usable ground features for a while after the first failure.
        return [lake._shadow(875, 405)]

    def aim(*args, **kwargs):
        nonlocal aims
        aims += 1
        if aims <= 2:
            return lake.AimResult("cancelled", world.capture(), cancel_reason="target_lost")
        assert world.wy < -0.1
        return lake.AimResult("hit_cast", world.capture())

    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(world, "capture", side_effect=capture)):
        world.wait.side_effect = advance
        result = run_world(world, idle_rod(), params={"max_grid_steps": 40, "max_catches": 1},
                           fish_detector_fn=fish, aim_side_effect=aim,
                           reel_side_effect=lambda *a, **kw: lake.CastCaught(name="草鱼"))
    assert result.succeeded and result.catches == 1 and aims == 3


def test_range_retry_expiry_cannot_renew_failed_casts_on_frozen_ground():
    world = straight()
    scene = world.capture()
    attempts = 0

    def capture():
        img = scene.copy()
        img[0, 0, 0] = int(clock.perf_counter() * 100) % 255
        return img

    def aim(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        assert attempts <= 2, "route timeout made a failed target new again"
        return lake.AimResult("cancelled", world.capture(), cancel_reason="out_of_range")

    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(world, "capture", side_effect=capture)):
        result = run_world(world, idle_rod(), params={"max_grid_steps": 70, "no_catch_stop_minutes": 0,
                                                      "approach_shore": False}, aim_side_effect=aim,
                           fish_detector_fn=lambda _: [lake._shadow(875, 405)])
    assert result.stop_reason == "no_progress" and attempts == 2
    assert not world._active_key_codes


def test_focus_loss_during_first_shore_hold_does_not_repeat_departure():
    world = straight()
    banks = []

    def pause(seconds, **kw):
        clock.sleep(seconds)
        if ord("D") in world._active_key_codes:
            banks.append(world.generation)
            assert len(banks) == 1, "bank movement repeated before verifying route progress"
            world.release()
            world.generation += 1

    with lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep):
        world.wait.side_effect = pause
        result = run_world(world, idle_rod(), params={"max_grid_steps": 2, "no_catch_stop_minutes": 0},
                           fish_detector_fn=lambda _: [] if world.forward_yaws else [lake._shadow(965, 405)],
                           inland_segmenter=SimpleNamespace(backend="test", segment=lambda *a, **kw: lake._right_bank(755)))
    assert result.succeeded and banks == [0] and world.forward_yaws
    assert not world._active_key_codes


@pytest.mark.parametrize("row", [451, 452])
def test_grazing_shore_is_skipped_without_movement_or_reselecting_forever(row):
    world = straight()
    bank = lake._right_bank(750)
    bank.water_mask[:row] = 0
    fish = lake._shadow(910, 450)
    assert not pond.is_fish_separated_by_land_barrier(fish, bank.water_mask)
    assert pond._measure_shore_distance_px((fish.cx, fish.cy), bank.water_mask) is None
    scans = 0

    def detect(_):
        nonlocal scans
        scans += 1
        assert scans <= 24, "unbounded selection of an unmeasurable bank"
        return [fish]

    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(pond, "_hold_keys_pulse") as pulse):
        result = run_world(world, idle_rod(), params={"max_grid_steps": 2, "no_catch_stop_minutes": 0},
                           fish_detector_fn=detect,
                           inland_segmenter=SimpleNamespace(backend="test", segment=lambda *a, **k: bank))
    pulse.assert_not_called()
    assert result.grid_steps >= 2 and world.forward_yaws


@pytest.mark.parametrize("when", ["bank", "flick", "limit_ocr"])
def test_new_choice_during_work_cancels_the_actual_input(when):
    world = straight()
    capture = world.capture
    visible = False
    scans = 0

    def frame():
        img = capture()
        img[0, 0, 0] = int(visible)
        return img

    def detect(_):
        nonlocal visible, scans
        scans += 1
        if scans == 2 and when != "limit_ocr":
            clock.sleep(0.5)
            visible = True
        return [lake._shadow(965 if when == "bank" else 875, 405)]

    def find(*args, **kwargs):
        nonlocal visible
        if scans >= 2 and when == "limit_ocr":
            clock.sleep(0.05)
            visible = True

    def dialogue(img):
        return SimpleNamespace(kind="choice") if img[0, 0, 0] else None

    with (lake._patrol_clock(world) as clock, patch.object(world, "capture", side_effect=frame),
          patch.object(world, "find_text", side_effect=find), patch.object(pond, "_hold_keys_pulse") as pulse,
          patch.object(lake._DummyDialogueDetector, "detect", side_effect=dialogue)):
        result = run_world(world, idle_rod(), fish_detector_fn=detect,
                           params={"max_grid_steps": 1, "cast_strategy": "flick_cast" if when == "flick" else "center_recheck"},
                           inland_segmenter=SimpleNamespace(backend="test", segment=lambda *a, **k: lake._right_bank(755)))
    assert result.stop_reason == "overlay_blocked"
    pulse.assert_not_called()
    assert not world._active_key_codes


@pytest.mark.parametrize("message", ["背包已满", "联机生机值已耗尽"])
@pytest.mark.parametrize("miss", [False, True])
def test_limit_visible_only_on_retraction_receipt_prevents_recast(message, miss):
    world = straight()
    receipt = world.capture()
    world.find_text = lambda words, *, frame, **kw: SimpleNamespace(text=message) if frame is receipt and message in words else None
    first = shared.CastMiss(frame=receipt, cause="bite_timeout") if miss else shared.CastEscaped(frame=receipt)
    aim = Mock(side_effect=lambda *a, **kw: lake.AimResult("hit_cast", world.capture()))
    with lake._patrol_clock(world):
        result = run_world(world, idle_rod(), params={"max_catches": 1, "approach_shore": False},
                           fish_detector_fn=lambda _: [lake._shadow(875, 405)], aim_side_effect=aim,
                           reel_side_effect=[first, shared.CastCaught(name="草鱼")])
    assert result.stop_reason == message and result.casts == aim.call_count == 1


@pytest.mark.parametrize("hz", [10, 20, 25, 30, 60])
def test_slow_inbound_fish_entering_during_the_burst_waits_for_a_bite(hz):
    water = Water()
    for i in range(hz, 8 * hz):
        t = i / hz
        x = FLOAT[0] + round(172 - 12 * (t - 2.6))
        water.hits = [lake._shadow(x, 400)] if t >= 2.6 else []
        frame = water.render(t, shadow=(x, 400) if water.hits else None)
        frame[0, 0, 0] = i % 256
        assert not water.check(frame, t, 0), (hz, t)


@pytest.mark.parametrize("scene", ["glare", "texture", "shore", "other_pond"])
def test_stationary_scenery_cannot_force_a_full_empty_timeout(scene):
    water = Water(edge=810 if scene == "shore" else 710)
    hits = []
    if scene == "glare":
        cv2.circle(water.background, (905, 470), 20, (252, 252, 252), -1)
    elif scene == "shore":
        water.background[:, :810] = (215, 230, 245)
    elif scene == "texture":
        cv2.rectangle(water.background, (938, 445), (953, 462), (60, 74, 42), -1)
    else:
        water.seg.water_mask[:, 915:960] = 0
        cv2.ellipse(water.background, (985, 400), (16, 9), 0, 0, 360, (59, 79, 42), -1)
        hits = [lake._shadow(985, 400)]
    at = water.trigger(lambda t: {"hits": hits})
    assert at is not None and 6 <= at < 14


@pytest.mark.parametrize("arrival,stop_at", [(6.5, 9), (6.5, 22), (None, 9)])
def test_first_actual_retract_click_rechecks_the_live_fish(arrival, stop_at):
    world = straight()
    raw = world.capture
    water = Water()
    cast_at = None
    clicks = []

    def elapsed():
        return clock.perf_counter() - cast_at if cast_at is not None else -1

    def fish_near():
        return arrival is not None and elapsed() >= arrival

    def capture():
        if cast_at is None or clicks:
            return raw()
        t = elapsed()
        if t > stop_at:
            world.stopped = True
        return water.render(t, shadow=(893, 406) if fish_near() else None)

    def aim(*args, **kw):
        nonlocal cast_at
        cast_at = clock.perf_counter()
        return lake.AimResult("hit_cast", raw(), drop_xy=FLOAT)

    def scan(_):
        if cast_at is None:
            return [lake._shadow(*FLOAT)]
        return [lake._shadow(893, 406)] if fish_near() else []

    def click(*args, **kw):
        clicks.append(elapsed())
        world.stopped = True
        return True

    def idle(_):
        return cast_at is None or bool(clicks)

    rod = FakeFishingVision(rod_action_ready=True, tool_tab_ready=True, rod_equipped_fn=idle,
                            tool_visible_fn=idle, rod_active_fn=lambda frame: not idle(frame))
    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(world, "capture", side_effect=capture), patch.object(world, "click_mouse", side_effect=click),
          patch.object(pond._PondPerformance, "responsive", new_callable=PropertyMock, return_value=True)):
        run_world(world, rod, fish_detector_fn=scan, aim_side_effect=aim,
                  params={"max_grid_steps": 1, "approach_shore": False},
                  inland_segmenter=SimpleNamespace(backend="test", segment=lambda *a, **kw: water.seg))
    if arrival is None:
        assert len(clicks) == 1 and 6 <= clicks[0] < 7
    elif stop_at > 20:
        # Deferring the early click must not restart the original 20-second timeout.
        assert len(clicks) == 1 and 20 <= clicks[0] < 21
    else:
        assert not clicks
