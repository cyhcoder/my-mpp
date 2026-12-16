"""Pond aim budgets and bounded, verified hand-off during a range retry."""
from types import SimpleNamespace
from unittest.mock import PropertyMock, patch

import numpy as np
import pytest

from maapetit.agent.action import inland_lake_fishing as pond

from . import test_inland_lake_fishing as lake
from .test_inland_action_guards import idle_rod
from .test_inland_recovery import run_world, straight


@pytest.mark.parametrize(("strategy", "x", "y", "gold", "busy", "latency", "expected"), [
    ("flick_cast", 850, 390, False, False, 0, 3.4),
    ("flick_cast", 935, 390, False, False, 0, 3.9),
    ("flick_cast", 1010, 390, False, False, 0, 4.5),  # Marginal cast range.
    ("flick_cast", 850, 390, True, False, 0, 4.5),
    ("flick_cast", 850, 390, False, True, 0, 4.5),
    ("flick_cast", 850, 390, False, False, 0.18, 4.5),
    ("center_recheck", 850, 390, False, False, 0, 4.5),
])
def test_only_responsive_ordinary_flicks_use_the_distance_budget(strategy, x, y, gold, busy, latency, expected):
    world = straight()
    fish = lake._shadow(x, y, gold=gold)
    budgets = []

    def detect(_):
        clock.sleep(latency)
        return [fish]

    def aim(*args, timeout_s=4.5, soft_timeout_s=None, **kwargs):
        assert timeout_s == 4.5
        budgets.append(soft_timeout_s or timeout_s)
        return lake.AimResult("hit_cast", world.capture())

    def reel(*args, policy, **kwargs):
        assert policy.dim_bite_fallback and policy.recheck_before_retract and policy.guard_recast
        return lake.CastCaught(name="fish")

    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(pond._PondPerformance, "responsive", new_callable=PropertyMock, return_value=not busy)):
        result = run_world(world, idle_rod(), params={"cast_strategy": strategy, "approach_shore": False,
                                                     "max_grid_steps": 3, "max_catches": 1},
                           fish_detector_fn=detect, aim_side_effect=aim, reel_side_effect=reel,
                           inland_segmenter=SimpleNamespace(backend="test", segment=lambda *a, **k: lake._right_bank(740)))
    assert result.catches == 1 and budgets == [expected]


@pytest.mark.parametrize("scenario", ["clear", "original", "stationary", "closing", "returned", "gold", "frozen", "repeated", "chain"])
def test_route_switch_uses_fresh_ground_and_stopped_evidence_without_chaining(scenario):
    world = straight()
    world.key_dead_s = 0.01
    walk, capture = world.wait, world.capture
    bank = lake._right_bank(735)
    original = lake._shadow(985, 360, gold=scenario == "gold")
    closer = lake._shadow(945, 380)
    near = lake._shadow(820, 435)
    other = lake._shadow(875, 280)
    aimed = []
    ages = []
    # Land texture moves only during a real step. The HUD can change on frozen ground.
    texture = np.random.default_rng(4).integers(30, 130, (460, 180, 1), dtype=np.uint8)
    sequence = 0

    def advance(seconds, **kw):
        clock.sleep(seconds)
        if scenario != "frozen":
            walk(seconds, **kw)

    def frame():
        nonlocal sequence
        img = capture()
        sequence += 1
        img[0, 0, 0] = sequence % 255
        img[140:600, 300:480] = np.roll(texture, round(-world.wy * 75), axis=0)
        if scenario not in ("frozen", "repeated"):
            img[400:410, 810:820] = sequence % 255
        return img

    returned = False

    def fish(_):
        nonlocal returned
        if not aimed:
            return [original]
        if len(aimed) > 1:
            return [other] if scenario == "chain" else []
        if scenario == "returned" and world.forward_yaws and not world._active_key_codes:
            returned = True
        if scenario == "stationary":
            return [near, original]
        if scenario == "closing":
            return [near, lake._shadow(975, 360)]
        if scenario == "original" or returned:
            return [near, closer]
        return [near]

    def aim(*args, initial_target, soft_timeout_s=None, **kw):
        aimed.append((initial_target, soft_timeout_s))
        ages.append(clock.perf_counter())
        if len(aimed) == 1 or scenario == "chain":
            return lake.AimResult("cancelled", world.capture(), cancel_reason="out_of_range")
        return lake.AimResult("hit_cast", world.capture())

    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(world, "capture", side_effect=frame),
          patch.object(pond._PondPerformance, "responsive", new_callable=PropertyMock, return_value=True)):
        world.wait.side_effect = advance
        steps = 7 if scenario == "chain" else 5
        result = run_world(world, idle_rod(), params={"max_catches": 1, "max_grid_steps": steps, "enable_sprint": False,
                                                     "approach_shore": False, "cast_strategy": "flick_cast"},
                           fish_detector_fn=fish, aim_side_effect=aim,
                           inland_segmenter=SimpleNamespace(backend="test", segment=lambda *a, **k: bank),
                           reel_side_effect=lambda *a, **k: lake.CastCaught(name="fish"))
    assert not world._active_key_codes
    if scenario in ("clear", "stationary", "chain"):
        assert aimed == [(original, None), (near, 3.4)], world.logs[-12:]
        assert ages[1] - ages[0] >= 0.50 + pond.FISH_CONFIRM_SETTLE_S
        assert result.catches == int(scenario != "chain")
        assert not any("补抛一次" in msg for msg in world.logs)
        assert sum("越界，继续沿白线" in msg for msg in world.logs) == (2 if scenario == "chain" else 1)
    elif scenario in ("original", "returned"):
        assert aimed == [(original, None), (closer, None)] and result.catches == 1
    else:
        assert aimed == [(original, None)] and result.catches == 0


def test_alternate_requires_visible_open_water_and_same_bank_without_a_land_bridge():
    origin = lake._shadow(985, 360)
    near = lake._shadow(820, 435)
    mask = lake._right_bank(735).water_mask
    mask[:, :540] = 255
    assert pond._range_alternatives(origin, [near], mask) == [near]
    assert not pond._range_alternatives(origin, [near], None)
    assert not pond._range_alternatives(origin, [near, origin], mask)
    assert not pond._range_alternatives(origin, [lake._shadow(435, 435)], mask)
    assert not pond._range_alternatives(origin, [lake._shadow(835, 625)], mask)
    assert not pond._range_alternatives(origin, [lake._shadow(900, 555)], mask)
    mask[:, 880:940] = 0
    assert pond._ready_from_here(near, mask) and not pond._range_alternatives(origin, [near], mask)
    mask[:, 880:940] = 255
    mask[429:434, 814:827] = 0
    assert pond._ready_from_here(near, mask) and not pond._range_alternatives(origin, [near], mask)


def test_alternate_must_pass_cooldown_and_live_water_again_at_rest():
    origin = lake._shadow(985, 360)
    near = lake._shadow(820, 435)
    bank = lake._right_bank(735)
    world = straight()
    moving = world.capture()
    moving[432:436, 820:830] = 0
    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep)):
        def confirm(skip=()):
            return pond._confirm_inland_fish(
                world, [near], lambda _: [near], moving_frame=moving, skip_zones=list(skip),
                target_quality="all", segment_frame=lambda _: bank, require_water=True, switch_from=pond._RangeSwitch(origin),
            )

        assert confirm()[0] == near
        assert confirm([pond.FishCooldown.from_fish(near, 8)]) is None
        bank.water_mask[435, 820] = 0
        assert confirm() is None


def test_stopping_motion_projects_the_missing_original_before_approving_a_switch():
    world = straight()
    original = lake._shadow(985, 360)
    near = lake._shadow(820, 435)
    bank = lake._right_bank(735)
    moving = world.capture()
    moving[200:240, 400:440] = 123
    # The returning fish is >145px from its old coordinates but close to its projected position.
    stopped = [lake._shadow(820, 515), lake._shadow(952, 506)]
    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(pond, "_measure_ground_shift_px", return_value=(0.0, 80.0))):
        choice = pond._confirm_inland_fish(
            world, [near], lambda _: stopped, moving_frame=moving, skip_zones=[],
            target_quality="all", segment_frame=lambda _: bank, require_water=True, switch_from=pond._RangeSwitch(original),
        )
    assert choice is None
