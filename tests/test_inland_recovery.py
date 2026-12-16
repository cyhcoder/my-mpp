"""Deterministic captures for pond-specific recovery and the real task boundary."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from maapetit.agent import inland_recovery as recovery
from maapetit.agent.action import inland_lake_fishing as pond
from maapetit.agent.fishing_shared import CastCaught, CastMiss, StaminaExhausted
from maapetit.agent.fishing_vision import ReelResult
from maapetit.agent.inland_recovery import Action, Recovery, RodRecovery, Screen
from maapetit.agent.task_control import TaskStopped, task_time

from . import test_inland_lake_fishing as lake
from ._fishing_fakes import FakeFishingVision, FakeForegroundInput, FakeRuntime


@pytest.fixture
def replay(monkeypatch):
    runtime = FakeRuntime()
    adapter = FakeForegroundInput(buttons={0}, bg_left_held=True)
    rod = RodRecovery()
    now = [0.0]
    monkeypatch.setattr(task_time, "monotonic", lambda: now[0])
    runtime.on_sleep = lambda seconds: now.__setitem__(0, now[0] + seconds)
    frame = np.zeros((720, 1280, 3), np.uint8)
    vision = FakeFishingVision(
        rod_action_ready=True, tool_tab_ready=True,
        rod_active_fn=lambda _: rod_state() == "line", rod_equipped_fn=lambda _: rod_state() == "idle",
        tool_visible_fn=lambda _: rod_state() == "idle",
        detect_bite_fn=lambda _: object() if rod_state() == "reel" else None,
    )
    detector = SimpleNamespace(detect=lambda _: SimpleNamespace(kind="waiting") if rod_state() == "book" else None)
    rod.detect_reticle = lambda _: object() if rod_state() == "aim" else None
    monkeypatch.setattr(recovery, "score_catch_toast_frame", lambda _: float(rod_state() == "toast"))
    monkeypatch.setattr(recovery, "has_fishing_blocking_popup_cue", lambda _: rod_state() == "popup")
    monkeypatch.setattr(recovery, "_read_catch_dialogue", lambda *_: SimpleNamespace(name="草鱼"))
    env = SimpleNamespace(runtime=runtime, adapter=adapter, rod=rod, now=now, frozen=False, mode="line")

    def rod_state():
        return env.mode(now[0], len(adapter.mouse_clicks)) if callable(env.mode) else env.mode

    def capture():
        if not env.frozen:
            frame[0, 0, 0] += 1  # The backing array is intentionally reused.
        return frame

    def run(**kwargs):
        return rod.confirm(runtime, adapter, vision, detector, capture(), capture=capture,
                           red_roi=pond.COAST_RED_LINE_ROI, deadline=55.0, **kwargs)

    env.run = run
    env.vision = vision
    return env


@pytest.mark.parametrize("clicks,delay", [(1, 0.0), (2, 0.0), (2, 3.5)])
def test_click_then_verify_idle_with_a_mutating_capture_buffer(replay, clicks, delay):
    replay.mode = lambda now, sent: "idle" if sent >= clicks and now > delay else "line"
    assert replay.run() is not None
    assert replay.adapter.mouse_clicks == [(0, 0.08)] * clicks
    assert not replay.adapter.buttons and not replay.adapter.bg_left_held
    assert replay.rod.screen == Screen.IDLE
    if clicks == 2:
        assert replay.now[0] >= 3.0


@pytest.mark.parametrize("first", ["unknown", "aim", "line"])
def test_transient_miss_or_animation_never_clicks_over_idle(replay, first):
    replay.mode = lambda now, _: first if now == 0 else "idle"
    assert replay.run() is not None
    assert not replay.adapter.mouse_clicks and replay.now[0] >= 0.3


@pytest.mark.parametrize("mode", ["unknown", "aim", "line"])
def test_frozen_or_unknown_screen_has_no_repeated_input(replay, mode):
    replay.mode = mode
    replay.frozen = True
    assert replay.run() is None
    assert len(replay.adapter.mouse_clicks) == int(mode == "line")
    assert not replay.runtime.clicks and not replay.runtime.pressed_keys
    assert 9 < replay.now[0] < 11


@pytest.mark.parametrize("mode", ["toast", "book", "reel"])
def test_land_instead_of_retract_and_only_book_one_receipt(replay, mode):
    replay.mode = lambda now, sent: "line" if not sent else mode if now < 1.2 else "idle"
    replay.rod.pending = (4, True)
    record = Mock()
    replay.rod.on_catch = record
    with (
        patch.object(recovery, "run_reel_loop", return_value=ReelResult("caught", 0, False, toast_detected=True)) as reel,
        patch.object(recovery, "settle_catch_outcome", return_value=CastCaught(name="草鱼")) as settle,
    ):
        assert replay.run() is not None
    assert reel.call_count == int(mode == "reel")
    assert settle.call_count == record.call_count == 1
    assert settle.call_args.kwargs["reel_outcome"] == ("new_catch" if mode == "book" else "caught")
    assert len(replay.adapter.mouse_clicks) == 1


def test_known_popup_rechecked_once_and_idle_must_follow(replay):
    replay.mode = lambda now, _: "popup" if now < 1 else "idle"
    with patch.object(recovery, "dismiss_fishing_blocking_popup") as dismiss:
        assert replay.run() is not None
    assert dismiss.call_count == 1 and not replay.adapter.mouse_clicks
    assert replay.now[0] >= 1.15


def test_stop_raised_from_recovery_wait_is_not_converted_to_failure(replay):
    replay.runtime.on_sleep = Mock(side_effect=TaskStopped("user"))
    with pytest.raises(TaskStopped, match="user"):
        replay.run()
    assert not replay.adapter.buttons and not replay.adapter.bg_left_held
    assert not replay.adapter.mouse_clicks


def test_elapsed_limit_during_recovery_preempts_further_input(replay):
    replay.rod.done = lambda: replay.now[0] >= 0.1
    assert replay.run() is None
    assert not replay.adapter.mouse_clicks


def test_nested_recovery_shares_deadline_and_restart_rate_limit(replay):
    budget = Recovery()
    for n in range(4):
        now = replay.now[0] = n * 100.0
        budget.begin(replay.runtime, "camera", "input")
        assert budget.escalate(now) == Action.RESET
        budget.begin(replay.runtime, "capture", "nested")
        assert budget.deadline == now + 55
        assert budget.escalate(now) == (Action.RESTART if n < 3 else Action.STOP)
        assert budget.escalate(now) == Action.STOP
        if n < 3:
            budget.stable(replay.runtime, replay.rod, now + 1)
    assert budget.restart_count == 3 and budget.successes == 3
    assert budget.counts == {"camera": 4}
    assert budget.expired(now + 55)


def test_rapid_relapse_is_bounded_and_only_stable_patrol_clears_streak(replay):
    budget = Recovery()
    for n in range(5):
        budget.begin(replay.runtime, "input", "test")
        budget.stable(replay.runtime, replay.rod, n)
    budget.begin(replay.runtime, "input", "test")
    assert budget.escalate(1.0) == Action.STOP
    budget.stable(replay.runtime, replay.rod, 6.0)
    budget.stable(replay.runtime, replay.rod, 27.0)
    assert budget.streak > 0  # Ordinary time spent away from the line is not stability.
    for now in range(28, 49):
        budget.stable(replay.runtime, replay.rod, now)
    assert budget.streak == 0


def test_successful_patrol_segments_accumulate_without_counting_fishing_time(replay):
    budget = replay.rod.recovery
    for cycle in range(7):
        start = 60.0 * cycle
        budget.begin(replay.runtime, "overlay", "brief", since=start)
        assert budget.escalate(start) == Action.RESET
        for offset in range(1, 14):
            budget.stable(replay.runtime, replay.rod, start + offset)
        budget.stable(replay.runtime, replay.rod, start + 44)
        assert budget.streak == 1  # The missing 31 seconds were spent fishing.
        for offset in range(45, 55):
            budget.stable(replay.runtime, replay.rod, start + offset)
        assert budget.streak == 0
    assert budget.successes == 7


def run_world(world, vision, **kw):
    return lake.InlandLakeFishingLoopTests()._run_world(
        world, fishing_vision=vision, params=kw.pop("params", {"max_grid_steps": 5}),
        fish_detector_fn=kw.pop("fish_detector_fn", lambda _: []),
        aim_side_effect=kw.pop("aim_side_effect", lambda *_a, **_kw: pytest.fail("unexpected aim")), **kw,
    )


def straight():
    return lake._VirtualTileWorld({(0, y): "path" for y in range(-18, 1)}, route_style="line")


@pytest.mark.parametrize("recover_at,restarts", [(12, 0), (23, 1), (99, 1)])
def test_real_task_recovers_or_fails_closed_after_two_pulses(recover_at, restarts):
    world = straight()
    active_at = None
    original = world.capture

    def capture():
        frame = original()
        frame[0, 0, 0] = int(clock.perf_counter() * 10) % 256
        return frame

    def idle(_):
        nonlocal active_at
        if active_at is None and world.forward_yaws:
            active_at = clock.perf_counter()
        return active_at is None or clock.perf_counter() >= active_at + recover_at

    vision = FakeFishingVision(rod_action_ready=True, tool_tab_ready=True, rod_equipped_fn=idle,
                               tool_visible_fn=idle, rod_active_fn=lambda f: not idle(f) and world.swings < 2)
    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(world, "capture", side_effect=capture)):
        result = run_world(world, vision)
    assert result.succeeded == (recover_at < 55)
    assert world.swings == 2 and not world._active_key_codes
    assert sum("L5 软重启" in log for log in world.logs) == restarts
    assert clock.perf_counter() < 55
    if result.succeeded:
        assert result.grid_steps >= 5 and any("已恢复巡逻" in log for log in world.logs)
    else:
        assert result.stop_reason == "navigation_error"


def test_account_ocr_stop_propagates_for_pond(tmp_path):
    tracker = lake.FishingSessionTracker("inland_lake", root=tmp_path, record_harvest=True)
    runtime = FakeRuntime(ocr_fn=Mock(side_effect=TaskStopped("cancel")))
    with pytest.raises(TaskStopped, match="cancel"):
        tracker.try_detect_account(runtime, np.zeros((720, 1280, 3), np.uint8))


@pytest.mark.parametrize("reason", ["背包已满", "体力耗尽"])
def test_consumable_limit_is_normal_completion_not_a_restart(reason):
    world = straight()
    if reason == "背包已满":
        world.toasts_queue.append(reason)
    with patch.object(pond, "ensure_stamina", return_value=StaminaExhausted(world.capture())) as eat:
        result = run_world(world, lake._DummyFishingVision())
    assert result.succeeded and result.stop_reason == reason
    assert eat.call_count == int(reason == "体力耗尽")
    assert not world._active_key_codes


@pytest.mark.parametrize("mode", ["duration", "no_catch", "manual", "blocked", "unchanged", "idle", "focus"])
def test_time_limit_during_real_bite_wait_needs_verified_idle(mode):
    world = straight()
    casting = False
    params = {"max_grid_steps": 3, "approach_shore": False, "no_catch_stop_minutes": 1}
    if mode != "no_catch":
        params.update(custom_stop=True, custom_max_duration_minutes=1, no_catch_stop_minutes=0)

    def aim(*args, **kwargs):
        nonlocal casting
        casting = True
        clock.sleep(59.5)
        return lake.AimResult("hit_cast", world.capture(), drop_xy=(875, 405))

    def idle(_):
        return not casting or (world.swings and mode != "unchanged") or (mode == "idle" and expired())

    def expired():
        return clock.perf_counter() >= 60.0

    def sleep(seconds):
        clock.sleep(seconds)
        if casting and expired():
            if mode == "manual":
                world.stopped = True
            elif mode == "focus":
                world.generation = 1

    def dialogue(_):
        if mode == "blocked" and expired():
            return SimpleNamespace(kind="choice")
        return None

    vision = FakeFishingVision(rod_action_ready=True, tool_tab_ready=True, tool_visible_fn=idle,
                               rod_equipped_fn=idle, rod_active_fn=lambda f: not idle(f))
    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=sleep),
          patch.object(world, "retract", create=True, side_effect=lambda: world.click_mouse(0, seconds=0.08)) as retract,
          lake._paint_rod_status(world, idle), patch.object(lake._DummyDialogueDetector, "detect", side_effect=dialogue)):
        result = run_world(world, vision, params=params, fish_detector_fn=lambda _: [lake._shadow(875, 405)],
                           aim_side_effect=aim)
    assert retract.call_count == world.swings == int(mode in ("duration", "no_catch", "unchanged"))
    assert result.succeeded == (mode in ("duration", "no_catch", "idle"))
    assert not world._active_key_codes and not world.forward_yaws and clock.perf_counter() < 66
    if result.succeeded:
        assert result.casts == 1 and result.catches == 0
        assert ("未有鱼获" in result.stop_reason) == (mode == "no_catch")
    elif mode == "manual":
        assert result.stop_reason == "stopped"
    else:
        assert result.stop_reason == "rod_not_idle"


@pytest.mark.parametrize("state", ["tab_only", "idle", "line"])
def test_timed_cancelled_cast_requires_verified_idle_without_new_input(state):
    world = straight()
    expired = False
    vision = FakeFishingVision(
        tool_tab_ready=True, rod_action_ready=True,
        tool_visible_fn=lambda _: not expired or state != "line",
        rod_equipped_fn=lambda _: not expired or state == "idle",
        rod_active_fn=lambda _: expired and state == "line",
    )

    def cancel(*args, **kw):
        nonlocal expired
        clock.sleep(60)
        expired = True
        return pond.CastDurationReached(cast_cancelled=True)

    with lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep):
        result = run_world(world, vision, params={"custom_stop": True, "custom_max_duration_minutes": 1},
                           fish_detector_fn=lambda _: [lake._shadow(875, 405)],
                           aim_side_effect=lambda *a, **kw: lake.AimResult("hit_cast", world.capture()),
                           reel_side_effect=cancel)
    assert not world.swings and not world._active_key_codes
    assert result.succeeded == (state == "idle")
    if not result.succeeded:
        assert result.stop_reason == "rod_not_idle"


def test_malformed_pond_params_fail_before_input():
    world = straight()
    result = run_world(world, lake._DummyFishingVision(), params={"bite_timeout": "nan"})
    assert not result.succeeded and result.stop_reason == "invalid_config"
    assert not world.forward_yaws and not world.swings


@pytest.mark.parametrize("stop_on_time", [False, True])
def test_soft_restart_preserves_receipt_tracker_and_original_clock(tmp_path, stop_on_time):
    world = straight()
    tracker = lake.FishingSessionTracker("inland_lake", root=tmp_path, record_harvest=True)
    vision = FakeFishingVision(rod_action_ready=True, tool_tab_ready=True,
                               tool_visible_fn=lambda _: True, rod_equipped_fn=lambda _: True)
    reset_checks = []
    original = RodRecovery.confirm

    def check(self, *args, **kwargs):
        reset_checks.append((self.pending, tracker.catches))
        if len(reset_checks) == 1:
            return None  # A local reset couldn't validate the scene.
        clock.sleep(15)
        return original(self, *args, **kwargs)

    def detect(_):
        if tracker.catches == 0:
            return [lake._shadow(875, 405)]
        if not reset_checks:
            if stop_on_time:
                clock.sleep(48)
            raise pond.PondFault("camera", "temporary camera failure")
        return []

    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(RodRecovery, "confirm", check), patch.object(tracker, "finish", wraps=tracker.finish) as finish):
        result = run_world(
            world, vision, params={"max_grid_steps": 5, "custom_stop": True, "custom_target_catches": 2,
                                   "custom_max_duration_minutes": 1}, stats_tracker=tracker,
            fish_detector_fn=detect, aim_side_effect=lambda *_a, **_kw: lake.AimResult("hit_cast", world.capture()),
            reel_side_effect=lambda *_a, **_kw: CastCaught(name="草鱼"),
        )
    assert reset_checks == [(None, 1), (None, 1)]
    assert result.succeeded and result.catches == result.casts == tracker.catches == 1
    assert tracker.fish == {"草鱼": 1} and finish.call_count == 1
    assert ("分钟" in result.stop_reason) == stop_on_time
    assert sum("L5 软重启" in msg for msg in world.logs) == 1
    assert not world._active_key_codes


@pytest.mark.parametrize("accidental_cast,minute_limit", [(False, False), (True, False), (True, True)])
def test_recovered_rod_does_not_time_out_the_next_school_casts(accidental_cast, minute_limit):
    world = straight()
    started = []

    def idle(_):
        return not accidental_cast or len(started) != 1 or world.swings > 0

    vision = FakeFishingVision(tool_tab_ready=True, rod_action_ready=True, tool_visible_fn=idle,
                               rod_equipped_fn=idle, rod_active_fn=lambda frame: not idle(frame))

    def aim(*args, **kwargs):
        started.append(world.rod.recovery.started)
        return lake.AimResult("hit_cast", world.capture(), drop_xy=(875, 405))

    def reel(*args, **kwargs):
        clock.sleep(12)
        # The simulator's capture does not normally enforce PondRuntime's active deadline.
        recovery.PondRuntime._remaining(world)
        return CastCaught(name="草鱼")

    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          lake._paint_rod_status(world, idle)):
        result = run_world(
            world, vision, params={"max_grid_steps": 2, "max_catches": 7, "custom_stop": minute_limit,
                                   "custom_max_duration_minutes": 1},
            fish_detector_fn=lambda _: [lake._shadow(875, 405)], aim_side_effect=aim, reel_side_effect=reel,
            inland_segmenter=SimpleNamespace(backend="test", segment=lambda *a, **kw: lake._right_bank(755)),
        )
    assert result.succeeded and result.catches == result.casts == (5 if minute_limit else 7)
    assert ("分钟" in result.stop_reason) == minute_limit
    assert started == [None] * result.casts
    assert world.rod.recovery.successes == world.swings == int(accidental_cast)
    assert world.rod.recovery.streak == 0  # A later confirmed catch ended this failure streak.
    assert not world.forward_yaws and not world._active_key_codes


def test_catch_ends_both_failure_streaks_without_erasing_recent_incidents():
    world = straight()
    guide = pond.PatrolGuide()

    def reel(*args, **kw):
        guide.events.extend([1.0, 2.0, 3.0])
        guide.streak = world.rod.recovery.streak = 3
        world.rod.recovery.restarts.append(1.0)
        return CastCaught(name="草鱼")

    with lake._patrol_clock(world), patch.object(pond, "PatrolGuide", return_value=guide):
        result = run_world(world, FakeFishingVision(rod_action_ready=True, rod_equipped_fn=lambda _: True),
                           params={"max_catches": 1, "approach_shore": False},
                           fish_detector_fn=lambda _: [lake._shadow(875, 405)],
                           aim_side_effect=lambda *a, **kw: lake.AimResult("hit_cast", world.capture()),
                           reel_side_effect=reel)
    assert result.succeeded and result.catches == 1
    assert world.rod.recovery.streak == guide.streak == 0
    assert list(guide.events) == [1.0, 2.0, 3.0] and list(world.rod.recovery.restarts) == [1.0]


def test_stamina_retry_waits_for_recovery_after_second_retract():
    world = straight()
    vision = FakeFishingVision(rod_action_ready=True, rod_equipped_fn=lambda _: True)
    started = []

    def aim(*args, **kwargs):
        started.append(world.rod.recovery.started)
        return lake.AimResult("stamina" if len(started) == 1 else "hit_cast", world.capture())

    def confirm(rod, *args, **kwargs):
        rod.attempts = 2
        return world.capture()

    with (lake._patrol_clock(world), patch.object(RodRecovery, "confirm", confirm),
          patch("maapetit.agent.fishing_shared._perform_fishing_eat", return_value=(True, 1, world.capture()))):
        result = run_world(
            world, vision, params={"max_grid_steps": 2, "max_catches": 1, "approach_shore": False},
            fish_detector_fn=lambda _: [lake._shadow(875, 405)], aim_side_effect=aim,
            reel_side_effect=lambda *a, **kw: CastCaught(name="草鱼"),
        )
    assert result.succeeded and result.catches == result.eats == 1
    assert started == [None, None]
    assert not world.forward_yaws and not world._active_key_codes


def test_late_toast_after_missed_cast_meets_goal_once(tmp_path):
    world = straight()
    tracker = lake.FishingSessionTracker("inland_lake", root=tmp_path, record_harvest=True)
    late = False
    vision = FakeFishingVision(rod_action_ready=True, tool_tab_ready=True,
                               tool_visible_fn=lambda _: not late, rod_equipped_fn=lambda _: not late)

    def miss(*args, **kwargs):
        nonlocal late
        late = True
        return CastMiss(cause="reel_incomplete")

    with (lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep),
          patch.object(recovery, "score_catch_toast_frame", side_effect=lambda _: float(late)),
          patch.object(pond, "score_catch_toast_frame", side_effect=lambda _: float(late)),
          patch.object(recovery, "settle_catch_outcome", return_value=CastCaught(name="草鱼")) as settle):
        result = run_world(world, vision, params={"max_catches": 1, "max_grid_steps": 4}, stats_tracker=tracker,
                           fish_detector_fn=lambda _: [lake._shadow(875, 405)],
                           aim_side_effect=lambda *_a, **_kw: lake.AimResult("hit_cast", world.capture()),
                           reel_side_effect=miss)
    assert result.succeeded and "钓够" in result.stop_reason
    assert settle.call_count == result.casts == result.catches == tracker.catches == 1
    assert tracker.fish == {"草鱼": 1}
    assert not world.swings and not world.forward_yaws


def test_recovery_during_user_stop_leaves_no_input():
    world = straight()
    vision = FakeFishingVision(rod_action_ready=True, tool_tab_ready=True,
                               tool_visible_fn=lambda _: True, rod_equipped_fn=lambda _: True)
    with (lake._patrol_clock(world), patch.object(RodRecovery, "confirm", side_effect=TaskStopped("stop")),
          pytest.raises(TaskStopped, match="stop")):
        run_world(world, vision, fish_detector_fn=Mock(side_effect=pond.PondFault("camera", "camera error")))
    assert not world.swings and not world._active_key_codes


def test_weak_line_never_authorizes_reverse_pulse():
    world = straight()
    approach = pond._ShoreApproachResult(None, world.capture(), ("right",), 1, 80, 0, False)
    fragment = pond.LineContour2DPlan(True, False, mask_px=180, reach_px=60, dist_to_line_px=100)
    with patch.object(pond, "_hold_keys_pulse") as move:
        pond._return_to_white_line(world, world, approach, plan_line_fn=lambda _: fragment, skip_zones=[],
                                   guide=pond.PatrolGuide())
    move.assert_not_called()



def test_reentering_confirmation_cannot_renew_click_limit(replay):
    assert replay.run() is None
    assert len(replay.adapter.mouse_clicks) == 2
    assert replay.run() is None
    assert len(replay.adapter.mouse_clicks) == 2


def test_identical_pre_click_pixels_do_not_prove_idle(replay):
    replay.frozen = True
    replay.mode = lambda _, sent: "idle" if sent else "line"
    assert replay.run() is None
    assert len(replay.adapter.mouse_clicks) == 1


def test_red_line_reentry_skips_lift_and_idle_does_not_credit_catch(replay):
    replay.rod.pending = (1, False)
    replay.rod.on_catch = Mock()
    replay.mode = lambda now, _: "unknown" if now < 1 else "idle"
    replay.vision.red_line_fn = lambda *_: (30, 30, 200, 200)
    with patch.object(recovery, "run_reel_loop", return_value=ReelResult("caught", 1, False)) as reel:
        assert replay.run() is not None
    assert reel.call_count == 1 and reel.call_args.kwargs["initial_lift_s"] == 0.0
    assert not replay.adapter.mouse_clicks
    replay.rod.on_catch.assert_not_called()


def test_unknown_dialogue_after_reel_is_not_a_catch(replay):
    replay.mode = "reel"
    replay.rod.pending = (1, False)
    replay.rod.on_catch = Mock()
    with (patch.object(recovery, "run_reel_loop", return_value=ReelResult(
              "new_catch", 0, False, dialogue_frame=np.zeros((720, 1280, 3), np.uint8))),
          patch.object(recovery, "settle_catch_outcome") as settle):
        assert replay.run() is None
    settle.assert_not_called()
    replay.rod.on_catch.assert_not_called()
    assert not replay.runtime.pressed_keys


def test_nested_runtime_blocks_input_at_the_original_deadline(replay):
    runtime = object.__new__(recovery.PondRuntime)
    runtime.rod = replay.rod
    replay.rod.nested_until = 1.0
    replay.now[0] = 1.0
    with patch.object(recovery.Runtime, "_foreground_guard"), pytest.raises(pond.PondFault, match="时限"):
        runtime.click(20, 20)


def test_unknown_dialogue_over_visible_hud_is_bounded():
    world = straight()
    vision = FakeFishingVision(rod_action_ready=True, rod_equipped_fn=lambda _: True)
    counters, state = pond._SessionCounters(), pond._PatrolPopupState()
    detector = SimpleNamespace(detect=lambda _: SimpleNamespace(kind="waiting"))
    with patch.object(world, "press_key", create=True) as skip:
        for _ in range(13):
            status, _ = pond._guard_patrol_frame(
                world, world, pond._ContinuousLinePatrol(), world.capture(), f_vision=vision,
                fd_vision=lake._DummyFoodVision(), detector=detector, net_guard=lake._DummyNetworkGuard(),
                counters=counters, skip_zones=[], auto_eat=False, popup_state=state,
            )
    assert status == "overlay_blocked" and skip.call_count <= 2
    assert not world.swings



@pytest.mark.parametrize("walking,bearing,passes", [(True, -18, True), (False, -18, False), (True, -89, False)])
def test_return_trial_near_route_end_rechecks_shortening_ribbon(walking, bearing, passes):
    guide = pond.PatrolGuide()
    plan = pond.LineContour2DPlan
    guide.observe(plan(True, False, reach_px=195, bearing_deg=20, mask_px=8100), 0.1, walking=True)
    guide.leave_line()
    guide.return_to_line(("right",))
    guide.begin(1.0, "return")
    strong = plan(True, False, reach_px=134, bearing_deg=-12, dist_to_line_px=64, mask_px=9000, rear_px=8096)
    assert guide.observe(strong, 1.1, walking=False).hold
    assert not guide.observe(strong, 1.2, walking=False).hold
    short = plan(True, False, reach_px=94, bearing_deg=bearing, dist_to_line_px=64, mask_px=9000, rear_px=8816)
    decision = guide.observe(short, 1.3, walking=walking)
    assert (not decision.hold) == passes
    assert guide.searching  # No handoff without a second walk and an actual ending.
    if passes:
        guide.observe(plan(False, True, rear_px=9200, mask_px=9300), 1.4, walking=True)
        assert not guide.searching and guide.return_successes == 1
