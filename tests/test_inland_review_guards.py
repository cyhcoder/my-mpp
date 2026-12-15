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
