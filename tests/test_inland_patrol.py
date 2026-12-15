"""End-to-end pond replays through the real task, contour solver and input adapter."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from . import test_inland_lake_fishing as lake
from .test_tree_chopping import _VirtualTileWorld


def straight():
    return _VirtualTileWorld({(0, y): "path" for y in range(-8, 4)}, route_style="line")


def replay(world, **kwargs):
    return lake.InlandLakeFishingLoopTests()._run_world(
        world, params={"max_grid_steps": 5, "enable_sprint": False},
        aim_side_effect=None, fish_detector_fn=lambda _: [], **kwargs,
    )


@pytest.mark.parametrize(("yaw", "top", "period", "shadow"), [
    (0, 225, 1, False), (8, 245, 4, False), (-8, 245, 4, False), (0, 225, 1, True),
])
def test_walking_keeps_aligned_ribbons_across_sprite(yaw, top, period, shadow):
    from types import SimpleNamespace
    import numpy as np

    world = straight()
    world.enable_camera_yaw = True
    world.camera_yaw_deg = yaw
    render, move = world.capture, world.wait
    captures = 0

    def capture():
        nonlocal captures
        frame = render()
        if shadow:
            # The model misses both halves in shadow; only the soil-based fallback sees them.
            frame[frame[:, :, 0] == 238] = (104, 107, 110)
            frame[frame[:, :, 1] == 81] = (19, 44, 79)
            frame[frame[:, :, 1] == 146] = (24, 71, 30)
        captures += 1
        # Startup and two clear walking scans, then the animation covers the middle.
        if captures >= 5 and (captures - 5) % period == 0:
            frame[top:465, 575:705] = (35, 105, 92)
        return frame

    def segment(frame, **_):
        line = (frame[:, :, 0] == 238).astype(np.uint8) * 255
        line[:465] = 0  # The model only picked up the ribbon behind the player.
        return lake.InlandSegResult(line, np.zeros_like(line), int(np.count_nonzero(line)), 0)

    with (lake._patrol_clock(world) as clock, patch.object(world, "capture", side_effect=capture),
          patch.object(lake.ilf, "game_hour_now", return_value=12.0)):
        world.wait.side_effect = lambda s, **kw: (move(s, **kw), clock.sleep(s))
        result = replay(world, inland_segmenter=SimpleNamespace(backend="test", segment=segment))
    assert result.stop_reason == "max_steps_reached"
    assert len(world.forward_yaws) == 1
    assert world.wy < -2 and not world._active_key_codes


@pytest.mark.parametrize("model_has_rear", [True, False])
@pytest.mark.parametrize("scene", ["startup", "shifted", "water", "too_far", "no_rear", "grass", "bare_soil"])
def test_extended_sprite_gap_needs_the_same_dry_track(scene, model_has_rear):
    import numpy as np

    frame = straight().capture()
    top = 180 if scene == "too_far" else 225
    frame[top:465, 575:705] = (35, 105, 92)
    water = np.zeros(frame.shape[:2], np.uint8)
    if scene == "shifted":
        frame[465:] = np.roll(frame[465:], 50, axis=1)
    elif scene == "water":
        water[260:300, 580:700] = 255
    elif scene == "no_rear":
        frame[465:] = (32, 146, 120)
    elif scene == "grass":
        frame[top:305] = (32, 146, 120)
    elif scene == "bare_soil":
        frame[top:305, 590:691] = (32, 81, 133)
    rear = np.zeros_like(water)
    if model_has_rear:
        rear[470:, 630:651] = 255
    seg = lake.InlandSegResult(rear, water, int(np.count_nonzero(rear)), int(np.count_nonzero(water)))
    plan = lake.ilf._plan_pond_line(frame, seg, 0, tracking_straight=scene != "startup")
    assert not plan.found or plan.at_dead_end


def test_occlusion_outlasts_old_frame_limit_without_blind_walking():
    world = straight()
    clear = world.capture()
    hidden = clear.copy()
    hidden[:] = (32, 146, 120)
    frames = iter([clear] * 4 + [hidden] * 14 + [clear] * 35)
    held = []

    def capture():
        frame = next(frames)
        if frame is hidden:
            held.append(bool(world._active_key_codes))
        return frame

    with lake._patrol_clock(world), patch.object(world, "capture", side_effect=capture):
        result = replay(world)
    assert result.stop_reason == "max_steps_reached"
    assert held == [True] + [False] * 13
    assert not world._active_key_codes


def test_bounded_recovery_and_focus_changes_do_not_refresh_deadline():
    from maapetit.agent.inland_patrol import PatrolGuide, Phase

    guide = PatrolGuide()
    lost = lake.LineContour2DPlan(False, False)
    assert guide.observe(lost, 0, walking=True).hold
    guide.interrupt()
    assert guide.observe(lost, 30, walking=False).hold
    assert guide.phase == Phase.FAILED


def test_turnaround_relocks_opposite_bank_after_brief_miss_without_renewing_budget():
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide

    world = straight()
    world.generation = 0
    line = lake.LineContour2DPlan(True, False, reach_px=170, mask_px=4000)
    lost = lake.LineContour2DPlan(False, False)
    end = lake.LineContour2DPlan(False, True, rear_px=2400, mask_px=2400)
    patrol = lake.ilf._ContinuousLinePatrol(plan_fn=lambda _: line, camera_move_fn=lambda *_: True)
    guide = patrol.guide = PatrolGuide()
    guide.observe(lost, 0, walking=True)
    for n in range(1, 6):
        guide.observe(line, n / 10, walking=n > 2, bank=Bank(1, 130, 0))
    assert not guide.searching and guide.streak == 1

    for n in range(lake.ilf.DEAD_END_CONFIRM_TICKS):
        now = 0.6 + n / 10
        status, _ = patrol.step(world, world, world.capture(), end, now=now, align_camera=True,
                                loop_at_end=True, brake=True, enable_sprint=False, scan_started=now,
                                tracking_fish=False)
    assert status == "turned_around"
    assert guide.observe(lost, 1.0, walking=False).hold
    assert guide.streak == 2
    for n in range(4):
        decision = guide.observe(line, 1.1 + n / 10, walking=n >= 2, bank=Bank(-1, 130, 0))
        assert not decision.pulse and not decision.yaw
    assert not guide.searching


def test_return_uses_live_shore_and_will_not_lock_on_wrong_side():
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide, Phase

    guide = PatrolGuide()
    straight_line = lake.LineContour2DPlan(True, False, reach_px=320, mask_px=5200)
    lost = lake.LineContour2DPlan(False, False)
    right = Bank(1, 130, 0.02)
    guide.observe(straight_line, 0, walking=True, bank=right)
    guide.leave_line()
    guide.return_to_line(("right",))
    actions = [guide.observe(lost, 45 + n * 0.1, walking=False, bank=Bank(1, 68, 0)) for n in range(9)]
    assert [a.pulse for a in actions if a.pulse] == ["left"]
    for n in range(3):
        assert guide.observe(straight_line, 46 + n * 0.1, walking=False, bank=Bank(-1, 130, 0)).hold
    for n in range(4):
        guide.observe(straight_line, 47 + n * 0.1, walking=n >= 2, bank=right)
    assert guide.phase == Phase.PATROL
    assert guide.return_successes == 1


def test_interrupted_approach_begins_search_before_keys_and_uses_only_live_bank():
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    line = lake.LineContour2DPlan(True, False, reach_px=310, mask_px=4000)
    guide.observe(line, 0, walking=True, bank=Bank(1, 130, 0))
    guide.leave_line()
    guide.begin(10, "return")
    guide.return_to_line(("right",))
    lost = lake.LineContour2DPlan(False, False)
    for n in range(5):
        decision = guide.observe(lost, 10.1 + n / 10, walking=False)
        assert decision.hold and not decision.pulse
    for n in range(3):
        assert guide.observe(line, 10.6 + n / 10, walking=False, bank=Bank(-1, 130, 0)).hold
    for n in range(4):
        guide.observe(line, 11 + n / 10, walking=n >= 2, bank=Bank(1, 130, 0))
    assert not guide.searching and not guide.approach and guide.return_successes == 1


def test_corner_reacquisition_requires_consistent_live_arm_not_wrong_turn():
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    bend = lake.LineContour2DPlan(True, False, bearing_deg=22, preview_bearing_deg=42, reach_px=350, mask_px=4000)
    guide.observe(bend, 0, walking=True)
    guide.observe(lake.LineContour2DPlan(False, False), 0.12, walking=True)
    arm = lake.LineContour2DPlan(True, False, bearing_deg=92, preview_bearing_deg=92, dist_to_line_px=95,
                                 reach_px=180, mask_px=3800)
    from dataclasses import replace
    wrong = replace(arm, bearing_deg=-92, preview_bearing_deg=-92)
    assert not guide.observe(wrong, 0.21, walking=False).yaw
    assert not guide.observe(arm, 0.32, walking=False).yaw
    assert guide.observe(arm, 0.44, walking=False).yaw > 0



def test_full_task_learns_square_from_live_motion_and_restarts(tmp_path):
    import json
    import math
    from types import SimpleNamespace
    import cv2
    import numpy as np

    def run(steps):
        size = 14
        cells = {(x, y): "path" for x in range(size + 1) for y in range(-size, 1)
                 if x in (0, size) or y in (-size, 0)}
        world = _VirtualTileWorld(cells, start_xy=(0, -5), route_style="line", enable_camera_yaw=True)
        original, move = world.capture, world.wait
        rng = np.random.default_rng(23)
        spots = rng.uniform((-5, -19), (19, 5), size=(660, 2))
        pond = np.array([[1.2, -1.2], [12.8, -1.2], [12.8, -12.8], [1.2, -12.8]])

        def project(xy):
            a = math.radians(world.camera_yaw_deg)
            c, s = math.cos(a), math.sin(a)
            return np.rint((xy - (world.wx, world.wy)) @ [[100*c, -75*s], [100*s, 75*c]] + (640, 450)).astype(np.int32)

        def capture():
            frame = original()
            for x, y in project(spots):
                if 0 <= x < 1280 and 0 <= y < 720 and frame[y, x, 0] == 32:
                    cv2.circle(frame, (int(x), int(y)), 6, (24, 84, 68), -1)
            return frame

        def segment(frame, **_):
            white = lake.ilf.detect_route_line(frame)
            water = cv2.fillConvexPoly(np.zeros_like(white), project(pond), 255)
            return lake.InlandSegResult(white, water, cv2.countNonZero(white), cv2.countNonZero(water))

        tracker = lake.FishingSessionTracker("inland_lake", root=tmp_path, record_harvest=False)
        with lake._patrol_clock(world) as clock, patch.object(world, "capture", side_effect=capture):
            world.wait.side_effect = lambda s, **kw: (move(s, **kw), clock.sleep(s))
            result = lake.InlandLakeFishingLoopTests()._run_world(
                world, params={"max_grid_steps": steps, "enable_sprint": False}, stats_tracker=tracker,
                inland_segmenter=SimpleNamespace(backend="test", segment=segment),
                fish_detector_fn=lambda _: [], aim_side_effect=None,
            )
        assert result.stop_reason == "max_steps_reached", world.logs[-5:]
        assert not world._active_key_codes
        return world.logs

    logs = run(155)
    path = tmp_path / "config/pond_memory/routes.json"
    assert path.exists(), logs[-5:]
    profile = json.loads(path.read_text(encoding="utf-8"))["maps"][0]
    assert profile["completed_laps"] >= 1
    next_logs = run(65)
    assert any("历史地图匹配成功" in msg for msg in next_logs), next_logs



def test_shore_probe_in_task_uses_live_bank_then_waits_for_new_line():
    from types import SimpleNamespace
    world = straight()
    clear = world.capture()
    hidden = clear.copy()
    hidden[:] = (32, 146, 120)
    frames = [clear] * 5 + [hidden] * 8 + [clear] * 25

    def segment(frame, **kwargs):
        return lake._right_bank(700 if frame is hidden else 775)

    with lake._patrol_clock(world), patch.object(world, "capture", side_effect=frames):
        result = replay(world, inland_segmenter=SimpleNamespace(backend="test", segment=segment))
    assert result.succeeded
    assert world.stand_lateral == [ord("A")]
    assert not world._active_key_codes


def test_missing_everything_exhausts_budget_without_movement():
    from itertools import chain, repeat
    world = straight()
    clear = world.capture()
    blank = clear.copy()
    blank[:] = (32, 146, 120)
    with lake._patrol_clock(world), patch.object(world, "capture", side_effect=chain([clear]*4, repeat(blank, 40))):
        result = replay(world)
    assert not result.succeeded and result.stop_reason == "line_lost"
    assert world.forward_yaws == [0.0]
    assert not world.stand_lateral and not world._active_key_codes
    assert abs(world.camera_yaw_deg) < 1


def test_task_stopped_during_recovery_propagates_and_releases_input():
    import pytest
    world = straight()
    clear = world.capture()
    hidden = clear.copy()
    hidden[:] = (32, 146, 120)
    with (lake._patrol_clock(world), patch.object(world, "capture", side_effect=[clear] * 4 + [hidden] * 6 +
                                                [lake.ilf.TaskStopped("stop")]), pytest.raises(lake.ilf.TaskStopped)):
        replay(world)
    assert not world._active_key_codes


def test_confirmed_catch_resets_only_recovery_streak():
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    guide.observe(lake.LineContour2DPlan(True, False, reach_px=350, mask_px=4000), 0, walking=True)
    guide.observe(lake.LineContour2DPlan(False, False), 1, walking=True)
    assert guide.streak == 1
    guide.note_catch()
    assert guide.streak == 0 and list(guide.events) == [1]
    assert guide.recent(1.1) is not None and guide.expired(31)


def test_sustained_reloss_exhausts_streak_and_history_is_bounded():
    from maapetit.agent.inland_patrol import PatrolGuide, Phase
    guide = PatrolGuide()
    valid = lake.LineContour2DPlan(True, False, mask_px=4000, reach_px=350)
    for n in range(5000):
        guide.observe(valid, n * 0.01, walking=True)
    assert len(guide.history) <= 48
    for n in range(4):
        guide.observe(lake.LineContour2DPlan(False, False), 50+n, walking=True)
        if n == 3:
            assert guide.phase == Phase.FAILED
            break
        for tick in range(4):
            guide.observe(valid, 50+n+0.1*(tick+1), walking=tick > 1)
        assert not guide.searching


def test_failed_capture_never_continues_to_hold_forward():
    world = straight()
    frames = [world.capture()] * 4 + [None] * 8
    with lake._patrol_clock(world), patch.object(world, "capture", side_effect=frames) as capture:
        result = replay(world)
    assert result.stop_reason == "empty_frame"
    assert not world._active_key_codes
    assert capture.call_count <= 8


def test_transient_null_capture_release_and_recheck():
    world = straight()
    clear = world.capture()
    with lake._patrol_clock(world), patch.object(world, "capture", side_effect=[clear]*4 + [None] + [clear]*35):
        result = replay(world)
    assert result.succeeded
    assert world.forward_yaws == [0.0, 0.0]
    assert not world._active_key_codes



def test_visible_sideways_offset_needs_agreeing_bank_before_one_correction():
    from maapetit.agent.inland_motion import Bank
    from maapetit.agent.inland_patrol import PatrolGuide
    for gap, expected in ((235, ["right"]), (130, [])):
        guide = PatrolGuide()
        for i in range(3):
            guide.observe(lake.LineContour2DPlan(True, False, reach_px=350, mask_px=4200), i / 10,
                          walking=True, bank=Bank(1, 130, 0))
        offset = lake.LineContour2DPlan(True, False, seed_xy=(780, 410), preview_xy=(780, 165),
                                        reach_px=350, mask_px=3400, dist_to_line_px=140)
        probes = [guide.observe(offset, i / 10, walking=False, bank=Bank(1, gap, 0)).pulse for i in range(3, 12)]
        assert [p for p in probes if p] == expected


def test_a_miss_just_before_real_open_end_still_stops_normally():
    from maapetit.agent.inland_patrol import PatrolGuide
    guide = PatrolGuide()
    guide.observe(lake.LineContour2DPlan(True, False, reach_px=170, mask_px=3000), 0, walking=True)
    guide.observe(lake.LineContour2DPlan(False, False), 0.1, walking=True)
    end = lake.LineContour2DPlan(False, True, rear_px=2400, mask_px=2400)
    for i in range(3):
        result = guide.observe(end, 0.2 + 0.1*i, walking=False)
    assert not result.hold and not guide.searching


_SHORT_RETURN = lake.LineContour2DPlan(True, False, reach_px=155, dist_to_line_px=10, mask_px=8100, rear_px=8100)
_REAR_END = lake.LineContour2DPlan(False, True, rear_px=9200, mask_px=9300)


def _fast_return(origin=_SHORT_RETURN, trial=_SHORT_RETURN, route=None):
    from maapetit.agent.inland_patrol import PatrolGuide

    guide = PatrolGuide()
    guide.route = route
    guide.observe(origin, 0, walking=True)
    guide.leave_line()
    guide.return_to_line(("right",))
    return guide, guide.observe(trial, 10, walking=False)


@pytest.mark.parametrize("interval", [0.1, 0.25])
def test_fast_return_walk_to_rear_only_end_needs_consecutive_confirmation(interval):
    guide, trial = _fast_return()
    assert not trial.hold
    for n in range(3):
        decision = guide.observe(_REAR_END, 10 + (n + 1) * interval, walking=n == 0)
        assert not decision.pulse and not decision.yaw
        if n < 2:
            assert decision.hold and guide.searching and not guide.return_successes
    assert not decision.hold and not guide.searching
    assert guide.return_successes == 1 and not guide.approach
    assert not guide.observe(_REAR_END, 10 + 4 * interval, walking=False).hold


@pytest.mark.parametrize("frames", [3, 4], ids=["last-trial", "just-recovered"])
def test_closed_route_cannot_end_during_or_just_after_return_verification(frames):
    from maapetit.agent.inland_memory import RouteMemory
    from maapetit.agent.inland_patrol import PatrolGuide
    from .test_inland_memory import loop

    for closed in (False, True):
        guide = PatrolGuide()
        guide.route = RouteMemory()
        if closed:
            loop(guide.route)
        guide.observe(_SHORT_RETURN, 0, walking=True)
        guide.leave_line()
        guide.return_to_line(("right",))
        guide.begin(10, "return")
        for n in range(frames):
            guide.observe(_SHORT_RETURN, 10.1 + n / 10, walking=n >= 2)
        assert guide.searching == (frames == 3)
        for n in range(3):
            decision = guide.observe(_REAR_END, 10.5 + n / 10, walking=n == 0)
            assert decision.hold == closed, (frames, closed)
            assert guide.searching == closed


def test_closed_route_miss_never_counts_short_end_votes():
    from maapetit.agent.inland_memory import RouteMemory
    from maapetit.agent.inland_patrol import PatrolGuide
    from .test_inland_memory import loop

    guide = PatrolGuide()
    guide.route = RouteMemory()
    loop(guide.route)
    guide.observe(_SHORT_RETURN, 0, walking=True)
    guide.observe(lake.LineContour2DPlan(False, False), 0.1, walking=True)
    for n in range(3):
        assert guide.observe(_REAR_END, 0.2 + n / 10, walking=False).hold
    assert guide.searching


def test_fast_return_rejects_stale_or_contradictory_end_evidence():
    from dataclasses import replace
    from maapetit.agent.inland_memory import RouteMemory
    from maapetit.agent.inland_motion import Bank
    from .test_inland_memory import loop

    line, end = _SHORT_RETURN, _REAR_END
    long = replace(line, reach_px=350)
    bend = replace(line, preview_bearing_deg=32)
    parallel = replace(line, dist_to_line_px=145, seed_xy=(785, 420), preview_xy=(785, 170))
    bank = Bank(1, 130, 0)
    route = RouteMemory()
    loop(route)
    for origin, trial, memory in (
        (long, line, None), (line, long, None), (bend, line, None), (line, bend, None),
        (line, parallel, None), (line, replace(line, rear_px=0), None), (line, line, route),
    ):
        guide, _ = _fast_return(origin, trial, memory)
        for n in range(3):
            assert guide.observe(end, 10.1 + n / 10, walking=n == 0).hold, (origin, trial, memory)
        assert guide.searching and not guide.return_successes

    for walking, late, middle, shore in (
        (False, 0, end, bank), (True, 1, end, bank), (True, 0, end, Bank(-1, 130, 0)),
        (True, 0, parallel, bank), (True, 0, replace(end, rear_px=1000), bank),
        (True, 0, replace(end, rear_px=950, mask_px=1000), bank),
        (True, 0, lake.LineContour2DPlan(False, False), bank),
    ):
        guide, _ = _fast_return()
        for n, plan in enumerate((end, middle, end, end, end)):
            decision = guide.observe(plan, 10.1 + late + n / 10, walking=walking and n == 0,
                                     bank=shore if n == 1 else bank)
            assert decision.hold and not decision.pulse, (walking, late, middle, shore)
        assert guide.searching and not guide.return_successes


@pytest.mark.parametrize("times", [(10.1, 10.1, 10.1), (10.1, 10.8, 10.9), (10.1, 10.2, 10.9)])
def test_rear_only_votes_must_be_fresh_and_distinct(times):
    guide, _ = _fast_return()
    for n, now in enumerate(times):
        assert guide.observe(_REAR_END, now, walking=n == 0).hold
    assert guide.searching and not guide.return_successes


def test_return_rejects_single_weak_fragment():
    from maapetit.agent.inland_patrol import PatrolGuide
    guide = PatrolGuide()
    guide.observe(lake.LineContour2DPlan(True, False, reach_px=310, mask_px=4000), 0, walking=True)
    guide.leave_line()
    guide.return_to_line(("right",))
    weak = lake.LineContour2DPlan(True, False, reach_px=60, mask_px=180)
    assert guide.observe(weak, 40, walking=False).hold
    assert not guide.return_successes



def test_real_frame_parser_missing_capture_is_transient_but_invalid_input_is_fatal():
    from maapetit.agent.game_view import parse_game_frame
    from maapetit.agent.navigation.models import NavigationError
    import pytest

    with pytest.raises(NavigationError) as error:
        parse_game_frame(None)
    for failure, expected in ((error.value, "max_steps_reached"), (NavigationError("input failed"), "navigation_error")):
        world = straight()
        clear = world.capture()
        with lake._patrol_clock(world), patch.object(world, "capture", side_effect=[clear]*4 + [failure] + [clear]*35):
            result = replay(world)
        assert result.stop_reason == expected
        assert not world._active_key_codes


def test_startup_drops_side_arm_when_focus_changes_in_adapter_check():
    world = straight()
    world.generation = 0
    clear = world.capture()
    side = _VirtualTileWorld({(x, 0): "path" for x in range(6)}, route_style="line").capture()
    moved = []
    pending = False

    def capture():
        nonlocal pending
        pending = True
        return clear if world.generation else side

    def check():
        if pending:
            world.generation = 1

    patrol = lake.ilf._ContinuousLinePatrol(camera_move_fn=lambda _, x, y: moved.append(x))
    with patch.object(world, "capture", side_effect=capture), patch.object(world, "check", side_effect=check):
        ok, *_ = patrol.startup(world, world, align_camera=True)
    assert ok
    assert not any(moved)



def test_quiet_stable_walking_can_be_interleaved_with_fishing():
    from maapetit.agent.inland_patrol import PatrolGuide
    guide = PatrolGuide()
    valid = lake.LineContour2DPlan(True, False, mask_px=4000, reach_px=340)
    guide.observe(lake.LineContour2DPlan(False, False), 0, walking=False)
    for n in range(4):
        guide.observe(valid, 0.1 + n / 10, walking=n >= 2)
    for session in range(3):
        for n in range(42):
            guide.observe(valid, 1 + 60 * session + n / 10, walking=True)
        if session < 2:
            assert guide.streak == 1
        guide.leave_line()
    assert guide.streak == 0


def test_reused_sprint_frame_does_not_prevent_braking():
    world = straight()
    frame = world.capture()
    patrol = lake.ilf._ContinuousLinePatrol()
    with patch.object(lake.ilf, "_safe_is_sprinting", side_effect=[False, True]), lake._patrol_clock(world):
        assert patrol.sync_sprint(world, world, frame, 1, want=True)
        frame[20:30, :10] = 0
        assert patrol.sync_sprint(world, world, frame, 2, want=False)
    assert not world._active_key_codes


def test_disabled_memory_keeps_visual_patrol_and_does_not_write(tmp_path, monkeypatch):
    monkeypatch.setenv("MAAPETIT_POND_MEMORY", "0")
    world = straight()
    tracker = lake.FishingSessionTracker("inland_lake", root=tmp_path, record_harvest=False)
    with lake._patrol_clock(world):
        result = replay(world, stats_tracker=tracker)
    assert result.succeeded and world.forward_yaws == [0.0]
    assert not (tmp_path / "config/pond_memory").exists()



def test_detected_square_does_not_treat_truncated_corner_as_turnaround():
    from maapetit.agent.inland_patrol import PatrolGuide
    from maapetit.agent.inland_memory import RouteMemory
    from .test_inland_memory import loop
    guide = PatrolGuide()
    guide.route = RouteMemory()
    loop(guide.route)
    guide.observe(lake.LineContour2DPlan(True, False, preview_bearing_deg=32, reach_px=234, mask_px=3500),
                  1.0, walking=True)
    end = lake.LineContour2DPlan(False, True, rear_px=2200, mask_px=2500)
    actions = [guide.observe(end, 1.1 + 0.1*i, walking=False if i else True) for i in range(12)]
    assert all(d.hold for d in actions)
    assert [d.pulse for d in actions if d.pulse] == ["backward"]


def test_no_probe_after_generation_change_during_recovery():
    world = straight()
    clear = world.capture()
    hidden = clear.copy()
    hidden[:] = (32, 146, 120)
    times = 0

    def check():
        if times == 10:
            world.generation += 1
            world.release()

    def capture():
        nonlocal times
        times += 1
        return hidden if 5 <= times <= 10 else clear

    with (lake._patrol_clock(world), patch.object(world, "capture", side_effect=capture),
          patch.object(world, "check", side_effect=check)):
        result = replay(world)
    assert result.succeeded
    assert world.camera_yaw_deg == 0
    assert not world._active_key_codes
