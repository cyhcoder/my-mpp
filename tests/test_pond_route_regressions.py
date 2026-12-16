"""Offline regression replays for pond return, steering and sprint decisions."""
from dataclasses import replace
from unittest.mock import patch

import pytest

from maapetit.agent.action import inland_lake_fishing as pond
from maapetit.agent.inland_memory import RouteMemory
from maapetit.agent.inland_motion import Bank
from maapetit.agent.inland_patrol import PatrolGuide, Phase
from maapetit.agent.navigation.line_contour import LineContour2DPlan as Plan

from .test_inland_lake_fishing import _patrol_clock, _right_bank, _shadow
from .test_inland_patrol import replay, straight


LINE = Plan(True, False, bearing_deg=2, preview_bearing_deg=3, dist_to_line_px=12,
            reach_px=370, rear_px=2300, mask_px=5200)
BANK = Bank(1, 116, 0)
LOST = Plan(False, False)


@pytest.mark.parametrize("shift", [(0.0, 0.0), None, (-21, 0)])
def test_facing_tap_distinguishes_stationary_unknown_and_translated(shift):
    world = straight()
    target = _shadow(735, 430)
    guide = PatrolGuide()
    guide.observe(LINE, 0, walking=True, bank=BANK)
    guide.leave_line()
    with (_patrol_clock(world), patch.object(pond, "_hold_keys_pulse") as press,
          patch.object(pond, "_measure_ground_shift_px", return_value=shift)):
        result = pond._approach_shore_airwall(
            world, world, target, world.capture(), detect_fish=lambda _: [target],
            plan_line_fn=lambda _: LINE, target_quality="all", skip_zones=[],
            water_mask=_right_bank(710).water_mask, segment_frame=lambda _: _right_bank(710),
            face_fish=True, turn_only=True, on_departure=guide.return_to_line,
        )
        assert result.target == target
        pond._return_to_white_line(world, world, result, plan_line_fn=lambda _: LINE,
                                   skip_zones=[], guide=guide)
    press.assert_called_once_with(world, ("right",), pond.SHORE_FACE_TAP_S)
    assert guide.phase == Phase.RETURN
    stationary = shift == (0.0, 0.0)
    assert guide.returns == int(not stationary) and bool(guide.approach) != stationary
    if shift is None:
        assert any("位移未测得" in line for line in world.logs)
    assert guide.observe(LOST, 10, walking=False).hold
    assert guide.searching != stationary
    if stationary:
        assert not guide.observe(LINE, 10.2, walking=False, bank=BANK).hold
        assert guide.phase == Phase.RETURN
        guide.observe(LINE, 10.4, walking=True, bank=BANK)
        assert guide.phase == Phase.PATROL and not guide.losses
    assert not guide.return_successes


def test_short_straight_after_braking_does_not_restart_sprint():
    world = straight()
    world.generation = 0
    patrol = pond._ContinuousLinePatrol()
    with _patrol_clock(world), patch.object(pond, "_safe_is_sprinting", return_value=False):
        for i in range(5):
            now = i * 0.172
            patrol.step(world, world, world.capture(), LINE, now=now, align_camera=False,
                        loop_at_end=True, brake=i == 0, enable_sprint=True,
                        scan_started=now - 0.172, tracking_fish=False)
        patrol.close(world)
    assert not world._active_key_codes
    assert not any("开启奔跑" in line for line in world.logs)


def _returning():
    guide = PatrolGuide()
    guide.observe(LINE, 0, walking=True, bank=BANK)
    guide.leave_line()
    guide.return_to_line(("right",))
    return guide


def _arm(angle):
    return replace(LINE, bearing_deg=angle, preview_bearing_deg=angle, reach_px=460)


@pytest.mark.parametrize("side", [-1, 1])
def test_frozen_return_arm_brakes_but_a_converging_corner_can_continue(side):
    guide = _returning()
    actions = [guide.observe(_arm(85 * side), 10 + i * 0.2, walking=False, bank=BANK) for i in range(6)]
    assert all(d.hold and not d.pulse for d in actions)
    assert [d.yaw for d in actions if d.yaw] == [side * 230] * 2
    assert guide.observe(_arm(68 * side), 11.2, walking=False, bank=BANK).yaw == side * 230


@pytest.mark.parametrize("after_pitch", ["clear", "lost", "frozen"])
def test_stalled_turn_can_restore_pitch_and_reacquire_without_blind_yaw(after_pitch):
    guide = _returning()
    arm = _arm(-83)
    actions = [guide.observe(arm, 10 + i * 0.2, walking=False, bank=BANK) for i in range(13)]
    assert [d.yaw for d in actions if d.yaw] == [-230, -230]
    assert actions[-1].pitch and sum(d.pitch for d in actions) == 1
    if after_pitch == "frozen":
        for i in range(13, 31):
            decision = guide.observe(arm, 10 + i * 0.2, walking=False, bank=BANK)
            assert decision.hold and not decision.yaw and not decision.pulse
        assert guide.phase == Phase.FAILED and guide.losses == 1
        return
    if after_pitch == "lost":
        decisions = [guide.observe(LOST, 10 + i * 0.2, walking=False) for i in range(13, 18)]
        assert decisions[-1].yaw == 190 and all(d.hold and not d.pulse for d in decisions)
    for i in range(4):
        guide.observe(LINE, 14 + i * 0.2, walking=i >= 2, bank=BANK)
    assert guide.phase == Phase.PATROL and guide.return_successes == 1 and guide.losses == 1


@pytest.mark.parametrize("scene", ["stale", "duplicate", "opposite_preview", "opposite_bank"])
def test_return_corner_needs_fresh_same_arm_even_after_search_begins(scene):
    guide = _returning()
    guide.begin(10, "return")
    arm = _arm(-85)
    assert not guide.observe(arm, 10.1, walking=False, bank=BANK).yaw
    second = replace(arm, preview_bearing_deg=70) if scene == "opposite_preview" else arm
    now = {"stale": 11, "duplicate": 10.1}.get(scene, 10.3)
    bank = Bank(-1, 116, 0) if scene == "opposite_bank" else BANK
    decision = guide.observe(second, now, walking=False, bank=bank)
    assert decision.hold and not decision.yaw and not decision.pulse


@pytest.mark.parametrize("scene", ["stopped", "duplicate", "reversed_bank"])
def test_low_speed_verification_requires_two_live_walking_samples(scene):
    guide = PatrolGuide()
    guide.begin(0, "missing")
    for i in range(3):
        guide.observe(LINE, i * 0.2, walking=i >= 2, bank=BANK)
    result = guide.observe(LINE, 0.4 if scene == "duplicate" else 0.6, walking=scene != "stopped",
                           bank=Bank(-1, 116, 0) if scene == "reversed_bank" else BANK)
    assert result.hold and guide.searching and not guide.successes


@pytest.mark.parametrize("scene", ["true_corner", "s_bend", "single_flash", "return_steer"])
def test_route_memory_does_not_infer_a_right_angle_from_camera_input_alone(scene):
    guide = PatrolGuide()
    route = guide.route = RouteMemory()
    patrol = pond._ContinuousLinePatrol(camera_move_fn=lambda *_: True)
    patrol.guide = guide
    guide.observe(LINE, 0, walking=True, bank=BANK)
    world = straight()
    for i in range(10):
        angle = 45
        if scene == "s_bend" and i in (6, 7):
            angle = -45
        if scene == "single_flash" and i:
            angle = 14
        route.observe(_arm(angle), BANK, None, running=False)
        if scene == "return_steer" and i == 5:
            guide.leave_line()
            guide.return_to_line(("right",))
        patrol.steer(world, world, 150, 0)
    for _ in range(2):
        route.observe(LINE, BANK, None, running=False)
    assert route.corners == int(scene == "true_corner")
    assert not route.laps and not route.maps


@pytest.mark.parametrize("scene", ["aligned", "weak", "stale", "wrong_bank", "other_lane", "moved"])
def test_only_two_centred_views_after_a_stationary_tap_can_replace_the_old_heading(scene):
    guide = PatrolGuide()
    guide.observe(_arm(52), 0, walking=True, bank=BANK)
    guide.leave_line()
    guide.return_to_line(("right",))
    if scene != "moved":
        guide.recheck_facing()
    first = replace(LINE, mask_px=200) if scene == "weak" else LINE
    assert guide.observe(first, 10, walking=False, bank=BANK).hold
    second = {"wrong_bank": Bank(-1, 116, 0), "other_lane": Bank(1, 216, 0)}.get(scene, BANK)
    d = guide.observe(LINE, 10.8 if scene == "stale" else 10.2, walking=False, bank=second)
    assert not d.yaw and not d.pulse
    assert guide.searching == (scene != "aligned")
    if scene == "aligned":
        assert not d.hold and guide.phase == Phase.RETURN
        guide.observe(LINE, 10.4, walking=True, bank=BANK)
        assert guide.phase == Phase.PATROL and not guide.losses
        assert not guide.returns and not guide.return_successes


@pytest.mark.parametrize("scene", ["rear_only", "shifted_bank"])
def test_facing_recheck_never_infers_an_end_or_bank_step_from_a_changed_view(scene):
    guide = PatrolGuide()
    guide.observe(replace(LINE, reach_px=180), 0, walking=True, bank=BANK)
    guide.leave_line()
    guide.return_to_line(("right",))
    guide.recheck_facing()
    changed = Plan(False, True, mask_px=2200, rear_px=2000) if scene == "rear_only" else LOST
    for tick in range(6):
        decision = guide.observe(changed, 10 + tick * 0.2, walking=False, bank=Bank(1, 68, 0))
        assert decision.hold and not decision.pulse
    assert guide.searching and not guide.successes


@pytest.mark.parametrize("elapsed", [0, 0.2, 0.7])
def test_fast_return_cannot_finish_on_a_duplicate_stale_or_reversed_walking_frame(elapsed):
    guide = _returning()
    assert not guide.observe(_arm(35), 10, walking=False, bank=BANK).hold
    d = guide.observe(_arm(-35 if elapsed == 0.2 else 33), 10 + elapsed, walking=True, bank=BANK)
    assert d.hold and guide.searching and not guide.return_successes


@pytest.mark.parametrize("delay", [0.642, 2.0, 2.001])
def test_two_second_relapse_is_separate_from_the_ten_second_memory_penalty(delay):
    guide = _returning()
    route = guide.route = RouteMemory()
    guide.begin(9, "return")
    for i in range(4):
        guide.observe(LINE, 9.25 + i * 0.25, walking=i >= 2, bank=BANK)
    assert guide.successes == guide.return_escalations == 1
    assert guide.last_verified and guide.last_verified.time == 10
    for i in range(2):
        assert guide.observe(LOST, 10 + delay + i / 10, walking=i == 0).hold
    assert guide.quick_relapses == int(delay <= 2)
    assert guide.losses == guide.streak == 2
    assert route.stats["cv:unknown:return:stationary"][-1][2]


def test_corner_then_missing_replay_logs_the_two_views_once():
    world = straight()
    guide = _returning()
    # Synthetic geometry: a genuine converging left arm, two trial steps, then a short relapse.
    plans = iter([LINE, *map(_arm, [-96, -89, -78, -67, -59]), *([LINE] * 4), LOST, LOST])

    def plan(*_, **__):
        current = next(plans, LINE)
        if current is LOST:
            clock.sleep(0.54)
        return current

    with (_patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(pond, "PatrolGuide", return_value=guide), patch.object(pond, "shoreline", return_value=BANK),
          patch.object(pond, "_plan_pond_line", side_effect=plan)):
        result = replay(world)
    assert result.succeeded and not world._active_key_codes
    assert guide.successes == 2 and guide.quick_relapses == 1
    messages = [line for line in world.logs if "2 秒内复发（" in line]
    assert len(messages) == 1 and "corner yaw=920 -> missing" in messages[0]
    assert "2/3/12/116 -> 0/0/0/116" in messages[0]
    assert any("靠岸回线升级 1 次" in line and "2 秒内复发 1 次" in line for line in world.logs)


@pytest.mark.parametrize("hazard", ["鱼影复查", "转角复核", "丢线", "终点"])
def test_sustained_clear_run_still_brakes_immediately_and_logs_why(hazard):
    world = straight()
    world.generation = 0
    patrol = pond._ContinuousLinePatrol()

    def tick(line, *, fish=False):
        start = clock.perf_counter()
        clock.sleep(0.172)
        patrol.step(world, world, world.capture(), line, now=clock.perf_counter(), align_camera=True,
                    loop_at_end=True, brake=fish, enable_sprint=True, scan_started=start, tracking_fish=fish)

    with (_patrol_clock(world) as clock,
          patch.object(pond, "_safe_is_sprinting", side_effect=lambda *_a, **_kw: patrol.currently_sprinting)):
        for _ in range(6):
            tick(LINE)
        assert patrol.currently_sprinting and patrol.sprint_starts == 1
        tick({"转角复核": _arm(80), "丢线": LOST, "终点": Plan(False, True)}.get(hazard, LINE), fish=hazard == "鱼影复查")
        assert not patrol.currently_sprinting and patrol.short_sprints == 1
        assert any("退出奔跑" in line and hazard in line for line in world.logs)
        patrol.close(world)
    assert not world._active_key_codes
