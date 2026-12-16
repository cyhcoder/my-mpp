"""Offline pond replays: short ribbons, startup alignment and walking through a bend."""
from dataclasses import replace
from unittest.mock import patch

import cv2
import numpy as np
import pytest

from maapetit.agent.action import inland_lake_fishing as pond
from maapetit.agent.inland_ai import InlandSegResult
from maapetit.agent.inland_motion import Bank
from maapetit.agent.inland_patrol import PatrolGuide, Phase
from maapetit.agent.navigation.line_contour import LineContour2DPlan as Plan

from .test_inland_patrol import straight


def test_return_hold_stops_walking_before_the_next_observation():
    from .test_inland_patrol import replay
    from .test_inland_lake_fishing import _patrol_clock

    world = straight()
    original = PatrolGuide.observe
    states = []

    def observe(guide, plan, now, *, walking, **kwargs):
        if walking and not states:
            guide.leave_line()
            guide.return_to_line(("right",))
            states.append(walking)
            return pond.Decision(hold=True)
        if len(states) == 1:
            states.append(walking)
            assert not world._active_key_codes
        return original(guide, plan, now, walking=walking, **kwargs)

    with _patrol_clock(world), patch.object(PatrolGuide, "observe", observe):
        result = replay(world)
    assert states == [True, False]
    assert result.stop_reason == "max_steps_reached"
    assert not world._active_key_codes


def _snowy_bend(side, stop, block=False):
    frame = np.full((720, 1280, 3), (234, 187, 148), np.uint8)
    path = np.array([(764, 719), (676, 384), (1279, 324)], np.int32)
    path[:, 0] = 640 + side * (path[:, 0] - 640)
    cv2.polylines(frame, [path], False, (104, 78, 88), 92)
    cv2.polylines(frame, [path], False, (234, 188, 150), 12)
    stripe = np.zeros(frame.shape[:2], np.uint8)
    cv2.polylines(stripe, [path], False, 255, 12)
    stripe[:, (np.arange(1280) - 640) * side >= stop] = 0
    water = np.zeros_like(stripe)
    if block:
        water[:, (np.arange(1280) - 640) * side >= stop] = 255
    return frame, InlandSegResult(stripe, water, cv2.countNonZero(stripe), cv2.countNonZero(water))


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("block", [False, True])
@pytest.mark.parametrize("fuse", [False, True])
def test_short_neural_corner_only_extends_along_dry_paint(side, block, fuse):
    frame, seg = _snowy_bend(side, 104, block)
    stub = pond.plan_white_line_contour_2d(frame, line_mask=seg.white_line_mask)
    assert stub.found and 100 < stub.reach_px < 130
    plan = pond._plan_pond_line(frame, seg, side, fuse_cv_white_line=fuse)
    assert plan.bearing_deg * side > 0
    if block:
        assert plan == stub
    else:
        assert plan.reach_px > 500


@pytest.mark.parametrize("scene", ["different_road", "water_at_feet", "opposite_lock"])
def test_short_corner_never_reconnects_across_water_or_onto_another_road(scene):
    frame, seg = _snowy_bend(1, 104)
    stub = pond.plan_white_line_contour_2d(frame, line_mask=seg.white_line_mask)
    if scene == "different_road":
        frame, _ = _snowy_bend(-1, 104)
    if scene == "water_at_feet":
        water = seg.water_mask.copy()
        water[420:440, 612:668] = 255
        seg = replace(seg, water_mask=water, water_px=cv2.countNonZero(water))
    assert pond._plan_pond_line(frame, seg, -1 if scene == "opposite_lock" else 0) == stub


def test_subtile_fragment_cannot_bypass_the_locked_direction_or_water_guard():
    frame, seg = _snowy_bend(-1, 104)
    mask = np.zeros_like(seg.white_line_mask)
    cv2.line(mask, (682, 420), (682, 364), 255, 12)
    water = seg.water_mask.copy()
    water[420:440, 624:656] = 255
    seg = InlandSegResult(mask, water, cv2.countNonZero(mask), cv2.countNonZero(water))
    plan = pond._plan_pond_line(frame, seg, 1)
    assert not plan.found or (plan.bearing_deg > 0 and plan.reach_px < 130)


def _turn(angle, offset, reach):
    return Plan(True, False, bearing_deg=angle, preview_bearing_deg=angle,
                dist_to_line_px=offset, reach_px=reach, mask_px=4200, rear_px=1800)


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("scene", ["bend", "opposite", "stale", "short", "wrong_bank", "stopped", "offset"])
def test_returning_to_a_bend_after_two_walking_checks(side, scene):
    guide = PatrolGuide()
    bank = Bank(-side, 79, 0)
    guide.observe(_turn(side * 11, 24, 300), 0, walking=True, bank=bank)
    guide.leave_line()
    guide.return_to_line(("left" if side == 1 else "right",))
    # Observations from a short straight opening onto a long corner on step two.
    for i, (angle, offset, reach, gap) in enumerate([(15, 78, 191, 26), (15, 78, 195, 0), (13, 48, 158, 33)]):
        guide.observe(_turn(side * angle, offset, reach), 10 + i * 0.25, walking=i == 2,
                      bank=Bank(-side, gap, 0) if gap else None)
    assert guide.trial == 2
    arm = _turn(side * 38, 61, 711)
    if scene == "short":
        arm = replace(arm, reach_px=180)
    if scene == "opposite":
        arm = replace(arm, preview_bearing_deg=-side * 45)
    if scene == "offset":
        arm = replace(arm, dist_to_line_px=85)
    decision = guide.observe(arm, 12 if scene == "stale" else 10.75, walking=scene != "stopped",
                             bank=Bank(side, 40, 0) if scene == "wrong_bank" else None)
    assert decision.hold == guide.searching == (scene != "bend")
    assert guide.return_successes == int(scene == "bend")


@pytest.mark.parametrize("scene", ["clear", "missing", "stale", "stationary", "deadline", "focus", "reversed", "frozen"])
def test_extra_return_frames_only_finish_a_live_walking_trial(scene):
    guide = PatrolGuide()
    guide.return_to_line(("left",))
    guide.begin(0, "return")
    lost = Plan(False, False)
    for i in range(28):
        guide.observe(lost, i * 0.2, walking=False)
    good = _turn(9, 28, 300)
    guide.observe(good, 5.6, walking=False)
    guide.observe(good, 5.8, walking=False)
    assert guide.ticks == 30 and guide.trial == 1
    if scene == "focus":
        guide.interrupt()
    nxt = {"missing": lost, "reversed": _turn(-38, 50, 350), "frozen": good}.get(scene, _turn(8, 23, 284))
    now = {"deadline": 30, "stale": 7}.get(scene, 6)
    decision = guide.observe(nxt, now, walking=scene != "stationary")
    if scene == "clear":
        assert not decision.hold
        guide.observe(_turn(7, 17, 266), 6.2, walking=True)
        assert not guide.searching and guide.return_successes == 1 and guide.ticks == 32
    else:
        assert guide.phase == Phase.FAILED and decision.hold and not decision.yaw and not decision.pulse


@pytest.mark.parametrize("scene", ["end", "too_short", "wrong_bank", "stale_end", "no_rear"])
def test_last_two_return_frames_can_reach_an_open_end(scene):
    guide = PatrolGuide()
    bank = Bank(-1, 80, 0)
    leg = _turn(6, 18, 158)
    guide.observe(leg, 0, walking=True, bank=bank)
    guide.leave_line()
    guide.return_to_line(("left",))
    guide.begin(1, "return")
    for i in range(28):
        guide.observe(Plan(False, False), 1 + i * 0.2, walking=False)
    guide.observe(leg, 6.6, walking=False)
    guide.observe(leg, 6.8, walking=False)
    assert guide.ticks == 30 and guide.trial == 1 and guide.near_end
    first = guide.observe(_turn(8, 16, 85 if scene == "too_short" else 120), 7, walking=True,
                          bank=Bank(1, 80, 0) if scene == "wrong_bank" else bank)
    if scene in ("too_short", "wrong_bank"):
        assert first.hold and guide.phase == Phase.FAILED
        return
    assert not first.hold and guide.trial == 2
    end = Plan(False, True, rear_px=0 if scene == "no_rear" else 1800, mask_px=1800)
    guide.observe(end, 8 if scene == "stale_end" else 7.2, walking=True, bank=bank)
    if scene == "end":
        assert not guide.searching and guide.return_successes == 1 and guide.ticks == 32
    else:
        assert guide.phase == Phase.FAILED


@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("parallel", [True, False])
def test_startup_corrects_heading_but_not_by_steering_onto_a_parallel_lane(side, parallel):
    world = straight()
    world.generation = 0
    lane = replace(_turn(side * 43, 120, 410), seed_xy=(640 + side * 112, 424),
                   preview_xy=(640 + side * 121, 236), preview_bearing_deg=side * 23)
    world.enable_camera_yaw = True
    world.camera_yaw_deg = -side * 35
    first = lane if parallel else pond.plan_white_line_contour_2d(world.capture())
    turns = []
    patrol = pond._ContinuousLinePatrol(
        plan_fn=lambda _: _turn(0, 12, 400) if turns else first,
        camera_move_fn=lambda _, dx, dy: turns.append(dx) if dx else None,
    )
    patrol.guide = PatrolGuide()
    with patch.object(world, "check"):
        ok, *_ = patrol.startup(world, world, align_camera=True)
    assert ok and not world._active_key_codes
    if parallel:
        assert not turns
        assert patrol.guide.observe(lane, 0, walking=False).hold
        assert patrol.guide.reason == "parallel"
    else:
        assert len(turns) == 1 and turns[0] * side > 0
