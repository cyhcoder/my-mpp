"""Pond-only input boundaries: a prior sighting must not authorize a later action."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from maapetit.agent import fishing_shared as shared, fishing_vision as vision
from maapetit.agent.action import inland_lake_fishing as pond
from maapetit.agent import inland_recovery as recovery
from maapetit.agent.daily.runtime import OCRHit
from maapetit.agent.inland_recovery import RodRecovery

from . import test_inland_lake_fishing as lake
from ._fishing_fakes import FakeFishingVision, FakeForegroundInput, FakeRuntime, make_blank_frame
from .test_inland_dialogue_guards import texts
from .test_inland_recovery import run_world, straight


def idle_rod():
    return FakeFishingVision(tool_tab_ready=True, rod_action_ready=True,
                             tool_visible_fn=lambda _: True, rod_equipped_fn=lambda _: True)


def guard(world, state):
    return pond._guard_patrol_frame(
        world, world, pond._ContinuousLinePatrol(), world.capture(), f_vision=idle_rod(),
        fd_vision=lake._DummyFoodVision(), detector=lake._DummyDialogueDetector(),
        net_guard=lake._DummyNetworkGuard(), counters=pond._SessionCounters(), skip_zones=[],
        auto_eat=True, popup_state=state,
    )[0]


def test_resuming_inside_guard_drops_old_incoming_call():
    world = straight()
    world.generation = 0
    state = pond._PatrolPopupState()
    with (patch.object(pond, "detect_incoming_call_popup", return_value=(1146, 160)),
          patch.object(world, "click") as click,
          patch.object(pond._ContinuousLinePatrol, "restore_pitch_quick"),
          lake._patrol_clock(world) as clock):
        def resume():
            world.generation = 1
            return clock.perf_counter()

        pond.task_time.monotonic.side_effect = resume
        assert guard(world, state) == "continue"
        click.assert_not_called()
        assert guard(world, state) == "continue"
        click.assert_called_once_with(1146, 160, post_delay=0.45, hold_alt=True)


@pytest.mark.parametrize("change", ["choice", "確認購買", "确定", "safe"])
def test_patrol_revalidates_dialogue_before_skip(change):
    world = straight()
    after_ocr = False

    def ocr(**_):
        nonlocal after_ocr
        after_ocr = True
        return [] if change in ("choice", "safe") else [SimpleNamespace(text=change)]

    def detect(_):
        return SimpleNamespace(kind="choice" if after_ocr and change == "choice" else "waiting")

    with (patch.object(world, "ocr", side_effect=ocr), patch.object(world, "press_key", create=True) as skip,
          patch.object(lake._DummyDialogueDetector, "detect", side_effect=detect)):
        status = guard(world, pond._PatrolPopupState())
    if change == "safe":
        assert status == "continue"
        skip.assert_called_once_with("skip", post_delay=0.45)
    else:
        skip.assert_not_called()
        assert status == "overlay_blocked"


@pytest.mark.parametrize("ending", ["teardrop", "choice", "unknown", "purchase"])
def test_patrol_waits_for_typing_text_before_deciding_to_skip(ending):
    world = straight()
    frames = [make_blank_frame() for _ in range(4)]
    for i, frame in enumerate(frames):
        frame[570:600, 450:450 + 40 * i] = 200
    settled = frames[-1]

    def detect(frame):
        if frame is not settled:
            return SimpleNamespace(kind="typing")
        return SimpleNamespace(kind="waiting" if ending == "purchase" else ending)

    def ocr(*, roi, frame):
        return texts("确认购买" if frame is settled and ending == "purchase" else "今天天气不错。")

    with (patch.object(world, "capture", side_effect=frames + [settled] * 3),
          patch.object(world, "sleep"), patch.object(world, "ocr", side_effect=ocr),
          patch.object(world, "press_key", create=True) as skip,
          patch.object(lake._DummyDialogueDetector, "detect", side_effect=detect)):
        status = guard(world, pond._PatrolPopupState())
    if ending == "teardrop":
        assert status == "continue"
        skip.assert_called_once_with("skip", post_delay=0.45)
    else:
        assert status == "overlay_blocked"
        skip.assert_not_called()


def test_popup_retry_cooldown_never_authorizes_patrol_under_the_same_popup():
    world, state = straight(), pond._PatrolPopupState()
    with (lake._patrol_clock(world), patch.object(pond, "has_fishing_blocking_popup_cue", return_value=True) as cue,
          patch.object(pond, "dismiss_fishing_blocking_popup", return_value=(False, None)) as dismiss):
        assert guard(world, state) == "continue"
        assert guard(world, state) == "continue"
        dismiss.assert_called_once()
        cue.return_value = False
        assert guard(world, state) == "ok"


def test_choice_after_fish_disappears_never_gets_a_forward_pulse():
    world = straight()
    seen = False

    def fish(_):
        nonlocal seen
        if seen:
            return []
        seen = True
        return [lake._shadow(875, 405)]

    def detect(_):
        return SimpleNamespace(kind="choice") if seen else None

    with lake._patrol_clock(world), patch.object(lake._DummyDialogueDetector, "detect", side_effect=detect):
        result = run_world(world, idle_rod(), fish_detector_fn=fish)
    assert result.stop_reason == "overlay_blocked"
    assert not world.forward_yaws and not world._active_key_codes


@pytest.mark.parametrize("target_x", [875, 960])
def test_choice_during_confirmation_blocks_direct_aim_and_shore_movement(target_x):
    world = straight()
    visible = False

    def fish(_):
        nonlocal visible
        visible = True
        return [lake._shadow(target_x, 405)]

    def dialogue(_):
        return SimpleNamespace(kind="choice") if visible else None

    with (lake._patrol_clock(world), patch.object(lake._DummyDialogueDetector, "detect", side_effect=dialogue),
          patch.object(pond, "_hold_keys_pulse") as walk):
        result = run_world(world, idle_rod(), fish_detector_fn=fish,
                           inland_segmenter=SimpleNamespace(backend="test", segment=lambda *a, **kw: lake._right_bank(755)))
    assert result.stop_reason == "overlay_blocked"
    walk.assert_not_called()
    assert not world._active_key_codes


@pytest.mark.parametrize("reason", ["背包已满", "联机生机值已耗尽"])
@pytest.mark.parametrize("escaped", [False, True])
def test_limit_stops_before_next_school_cast_or_recast(reason, escaped):
    world = straight()
    aim = Mock(side_effect=lambda *a, **kw: lake.AimResult("hit_cast", world.capture(), drop_xy=(875, 405)))

    def reel(*args, **kwargs):
        world.toasts_queue.append(reason)
        if escaped:
            return shared.CastEscaped(frame=world.capture())
        return shared.CastCaught(name="草鱼")

    with lake._patrol_clock(world):
        result = run_world(world, idle_rod(), fish_detector_fn=lambda _: [lake._shadow(875, 405)],
                           params={"max_catches": 6, "max_grid_steps": 1, "approach_shore": False},
                           aim_side_effect=aim, reel_side_effect=reel)
    assert result.succeeded and result.stop_reason == reason
    assert result.casts == aim.call_count == 1
    assert result.catches == int(not escaped)
    assert not world._active_key_codes


def settle_pond_opening(runtime, first, detect):
    detector = SimpleNamespace(detect=detect)
    with (patch.object(shared, "confirm_cast_entered", return_value=shared.CastConfirmed(first)),
          patch.object(shared, "wait_for_bite", return_value=shared.BiteEarlyDialogue(first))):
        return shared.finish_cast_and_reel(
            runtime, FakeForegroundInput(), idle_rod(), detector, lake._DummyFoodVision(),
            policy=pond._INLAND_CAST_REEL_POLICY, bite_timeout=20, reel_timeout=45, record_harvest=True,
            cast_idx=1, verify_dialogue=lambda f: RodRecovery.catch_page(runtime, detector, f),
        )


@pytest.mark.parametrize("ending", ["choice", "other", "unknown", "purchase", "closed"])
def test_incomplete_pond_opening_never_authorizes_a_different_page(ending):
    first, second = make_blank_frame(), make_blank_frame()
    runtime = FakeRuntime(frames=[second])

    def ocr(roi, frame):
        if frame is first or ending == "unknown":
            return texts("钓到了")
        return texts("确认购买" if roi == vision.FULL_ROI else "钓到了草鱼。")

    def detect(frame):
        if frame is first:
            return SimpleNamespace(kind="typing")
        if ending == "closed":
            return None
        return SimpleNamespace(kind=ending if ending in ("choice", "other") else "teardrop")

    runtime.ocr_fn = ocr
    result = settle_pond_opening(runtime, first, detect)
    assert not runtime.pressed_keys
    if ending == "purchase":
        assert result == shared.CastCaught(name="草鱼", dialogue_blocked=True)
    else:
        assert isinstance(result, shared.CastMiss) and result.cause == "dialogue_unconfirmed"


def test_pond_waits_for_typing_book_before_verifying_the_catch():
    first, full, idle = (make_blank_frame() for _ in range(3))
    full[580:610, 490:570] = 230
    hits = [
        OCRHit("钓到了不止会食蚊的食蚊鱼的焕彩个体。", (450, 611, 369, 21), 0.99878),
        OCRHit("更好的生态让生物焕发了新光彩!", (483, 573, 301, 21), 0.973758),
    ]
    runtime = FakeRuntime(ocr_fn=lambda roi, f: texts("更好的") if f is first else hits)
    runtime.capture = lambda: idle if runtime.pressed_keys else full

    def detect(frame):
        if frame is idle:
            return None
        return SimpleNamespace(kind="typing" if frame is first else "teardrop")

    result = settle_pond_opening(runtime, first, detect)
    assert result == shared.CastCaught(name="食蚊鱼", is_radiant=True)
    assert runtime.pressed_keys == ["skip"]


@pytest.mark.parametrize("first_catch", [False, True])
def test_transient_typing_receipt_does_not_authorize_an_unrelated_first_page(first_catch):
    first, unrelated = make_blank_frame(), make_blank_frame()
    unrelated[580:610, 450:680] = 180
    receipt = "第一次钓到了草鱼的焕彩个体！" if first_catch else "钓到了草鱼的焕彩个体！"
    runtime = FakeRuntime(frames=[unrelated], ocr_fn=lambda _, f: texts(
        receipt if f is first else "欢迎来到这里。"))
    result = settle_pond_opening(runtime, first, lambda f: SimpleNamespace(kind="typing" if f is first else "waiting"))
    assert not runtime.pressed_keys
    assert result == shared.CastCaught(name="草鱼", is_new=first_catch, is_radiant=True, dialogue_blocked=True)


def test_pond_does_not_mistake_a_reused_typing_buffer_for_stable_text():
    page = make_blank_frame()

    def fill(index, frame):
        frame[580:610, 490:570] = min(5, index + 1) * 40

    def detect(frame):
        if runtime.pressed_keys:
            return None
        return SimpleNamespace(kind="teardrop" if frame[580, 490, 0] == 200 else "typing")

    runtime = FakeRuntime(frames=[page], on_capture=fill,
                          ocr_fn=lambda _, f: texts("钓到了草鱼。" if f[580, 490, 0] == 200 else "钓到了"))
    result = settle_pond_opening(runtime, page, detect)
    assert result == shared.CastCaught(name="草鱼")
    assert runtime.pressed_keys == ["skip"]


@pytest.mark.parametrize("page,expected", [
    ("choice", 1), ("购买", 1), ("Confirm purchase", 1), ("description", 2), ("radiant", 2), ("catch", 2),
])
def test_pond_rechecks_followup_pages_before_skip(page, expected):
    world = straight()
    first, second, idle = (world.capture() for _ in range(3))

    def ocr(roi, frame):
        if roi == vision.FULL_ROI and frame is second:
            return [SimpleNamespace(text=page)]
        return []

    runtime = FakeRuntime(ocr_fn=ocr)
    runtime.capture = lambda: (first, second, idle)[min(len(runtime.pressed_keys), 2)]

    def detect(frame):
        if frame is idle:
            return None
        return SimpleNamespace(kind="choice" if frame is second and page == "choice" else "waiting")

    detector = SimpleNamespace(detect=detect)

    def read_page(_, frame):
        if frame is first or page in ("choice", "catch"):
            return vision.CatchOcrResult(name="草鱼")
        return vision.CatchOcrResult(is_radiant=page == "radiant")

    with (patch.object(shared, "confirm_cast_entered", return_value=shared.CastConfirmed(first)),
          patch.object(shared, "wait_for_bite", return_value=shared.BiteEarlyDialogue(first)),
          patch.object(vision, "_read_catch_dialogue", side_effect=read_page),
          patch("maapetit.agent.inland_recovery._read_catch_dialogue", side_effect=read_page)):
        result = shared.finish_cast_and_reel(
            runtime, FakeForegroundInput(), idle_rod(), detector, lake._DummyFoodVision(),
            policy=pond._INLAND_CAST_REEL_POLICY, bite_timeout=20, reel_timeout=45, record_harvest=True,
            cast_idx=1, verify_dialogue=lambda f: RodRecovery.catch_page(runtime, detector, f),
        )
    assert runtime.pressed_keys == ["skip"] * expected
    assert isinstance(result, shared.CastCaught) and result.name == "草鱼"
    assert result.is_radiant == (page == "radiant")
    assert result.dialogue_blocked == (expected == 1)


@pytest.mark.parametrize("known_first,expected", [(False, 0), (True, 8)])
def test_pond_requires_known_first_catch_and_caps_continuous_pages(known_first, expected):
    world = straight()
    first, text = world.capture(), world.capture()
    runtime = FakeRuntime()
    runtime.capture = lambda: text if runtime.pressed_keys else first

    def read_page(_, frame):
        return vision.CatchOcrResult(name="草鱼" if frame is first and known_first else None)

    with patch.object(vision, "_read_catch_dialogue", side_effect=read_page):
        info = vision.finish_catch_dialogue(
            runtime, idle_rod(), lambda _: SimpleNamespace(kind="teardrop"), dialogue_frame=first,
            recognize_name=False, guard_pages=True,
        )
    assert info.dialogue_blocked and info.name is None
    assert runtime.pressed_keys == ["skip"] * expected


@pytest.mark.parametrize("purchase", [False, True])
def test_late_pond_catch_advances_plain_pages_but_stops_at_purchase(purchase):
    world = straight()
    first, text, radiant, idle = (world.capture() for _ in range(4))
    pages = (first, text, radiant, idle)
    runtime = object.__new__(recovery.PondRuntime)
    runtime.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    runtime.log = Mock()
    runtime.ocr = lambda *, roi, frame: [SimpleNamespace(text="立即续费")] if purchase and frame is text else []
    detector = SimpleNamespace(detect=lambda f: None if f is idle else SimpleNamespace(kind="teardrop"))
    record = Mock()
    rod = runtime.rod = RodRecovery(
        pending=(1, False), on_catch=record, screen=recovery.Screen.BOOK, nested_until=30,
        dialogue_safe=lambda f: RodRecovery.catch_page(runtime, detector, f),
    )

    def read_page(_, frame):
        return vision.CatchOcrResult(name="草鱼" if frame is first else None, is_radiant=frame is radiant)

    with (lake._patrol_clock(world), patch.object(recovery.Runtime, "press_key", return_value=True) as skip,
          patch.object(recovery.Runtime, "capture", side_effect=lambda **_: pages[skip.call_count]),
          patch.object(vision, "_read_catch_dialogue", side_effect=read_page),
          patch.object(recovery, "_read_catch_dialogue", side_effect=read_page)):
        def land():
            rod._land(runtime, FakeForegroundInput(), idle_rod(), detector, first, pond.COAST_RED_LINE_ROI, 30)

        if purchase:
            with pytest.raises(pond.NavigationError, match="未确认的对话"):
                land()
        else:
            land()
    assert [call.args for call in skip.call_args_list] == [("skip",)] * (1 if purchase else 3)
    record.assert_called_once()
    caught = record.call_args.args[0]
    assert caught.name == "草鱼" and caught.is_radiant == (not purchase)
    assert not caught.is_new
    assert caught.dialogue_blocked == purchase


@pytest.mark.parametrize("late", [False, True])
def test_choice_appearing_during_slow_confirmation_uses_new_image(late):
    world = straight()
    original = world.capture
    scans = 0

    def capture():
        frame = original()
        frame[0, 0, 0] = int(late and scans >= 2)
        return frame

    def fish(_):
        nonlocal scans
        scans += 1
        if scans == 2:
            clock.sleep(0.5)
        return [lake._shadow(875, 405)]

    def detect(frame):
        return SimpleNamespace(kind="choice") if frame[0, 0, 0] else None

    aim = Mock(side_effect=lambda *a, **kw: lake.AimResult("hit_cast", world.capture()))
    with (lake._patrol_clock(world) as clock, patch.object(world, "capture", side_effect=capture),
          patch.object(lake._DummyDialogueDetector, "detect", side_effect=detect)):
        result = run_world(world, idle_rod(), params={"max_catches": 1, "approach_shore": False},
                           fish_detector_fn=fish, aim_side_effect=aim,
                           reel_side_effect=lambda *a, **kw: shared.CastCaught(name="草鱼"))
    assert aim.call_count == int(not late)
    assert result.succeeded is not late


@pytest.mark.parametrize("first_catch", [False, True])
def test_changed_dialogue_preserves_catch_but_prevents_followup_actions(tmp_path, first_catch):
    first, choice = make_blank_frame(), make_blank_frame()
    receipt = "第一次钓到了草鱼的焕彩个体！" if first_catch else "钓到了草鱼的焕彩个体！"
    runtime = FakeRuntime(frames=[choice], ocr_fn=lambda *_: texts(receipt))
    caught = settle_pond_opening(runtime, first, lambda f: SimpleNamespace(kind="choice" if f is choice else "waiting"))
    assert not runtime.pressed_keys
    world = straight()
    tracker = lake.FishingSessionTracker("inland_lake", record_harvest=True, root=tmp_path)
    aim = Mock(side_effect=lambda *a, **kw: lake.AimResult("hit_cast", world.capture()))
    with lake._patrol_clock(world):
        result = run_world(world, idle_rod(), params={"max_catches": 1, "approach_shore": False},
                           fish_detector_fn=lambda _: [lake._shadow(875, 405)], aim_side_effect=aim,
                           reel_side_effect=lambda *a, **kw: caught, stats_tracker=tracker)
    assert not result.succeeded and result.stop_reason == "overlay_blocked"
    assert result.catches == result.casts == aim.call_count == 1
    assert tracker.catches == tracker.radiant_catches == 1
    assert tracker.new_catches == int(first_catch)
    assert not world._active_key_codes


def test_choice_appearing_during_ocr_does_not_receive_skip():
    world = straight()
    page, choice = world.capture(), world.capture()
    runtime = FakeRuntime(frames=[choice])
    detector = lambda frame: SimpleNamespace(kind="choice" if frame is choice else "waiting")
    with patch.object(vision, "_read_catch_dialogue", return_value=vision.CatchOcrResult(name="草鱼")):
        info = vision.finish_catch_dialogue(runtime, idle_rod(), detector, dialogue_frame=page,
                                           recognize_name=True, guard_pages=True)
    assert not runtime.pressed_keys and info.dialogue_blocked and info.name == "草鱼"


@pytest.mark.parametrize("pause", ["focus", "alt"])
def test_pond_alt_click_drops_stale_position_and_releases_cursor_key(pause):
    runtime = object.__new__(recovery.PondRuntime)
    runtime._viewport_generation = 0
    runtime.allow_background = False
    runtime.controller = Mock()
    runtime.game_keys = straight().game_keys
    session = SimpleNamespace(generation=0)

    def resume(*args, **kwargs):
        session.generation += 1

    with (patch.object(recovery, "active_session", return_value=session),
          patch.object(recovery.Runtime, "_foreground_guard", side_effect=resume if pause == "focus" else None),
          patch.object(recovery.Runtime, "sleep", side_effect=resume if pause == "alt" else None),
          pytest.raises(recovery.PondFrameChanged)):
        runtime.click(1146, 160, hold_alt=True)
    runtime.controller.post_click.assert_not_called()
    assert runtime.controller.post_key_down.call_count == runtime.controller.post_key_up.call_count == int(pause == "alt")


def test_focus_change_inside_native_button_check_cancels_retract():
    from .test_cursor_bounds import _FakeWin32User32, _make_win32_adapter
    from .test_humanized_mouse_motion import _FakeSession

    session = _FakeSession(bump_generation_after=1)
    user32 = _FakeWin32User32(cursor=(960, 500))
    adapter = _make_win32_adapter(user32, controller=Mock())
    runtime = object.__new__(recovery.PondRuntime)
    runtime._input = adapter
    runtime._viewport_generation = 0
    runtime.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    with (patch("maapetit.agent.task_control.active_session", return_value=session),
          patch.object(recovery, "active_session", return_value=session), patch.object(adapter, "wait"),
          patch.object(recovery.Runtime, "_foreground_guard"), pytest.raises(recovery.PondFrameChanged)):
        runtime.retract()
    assert not adapter.buttons and not user32.events


def test_raw_mouse_failures_and_interrupted_holds_share_task_limit():
    world = straight()
    attempts = 0

    def aim(*args, **kwargs):
        nonlocal attempts
        attempts += 1
        assert attempts <= 3
        if attempts == 2:
            return lake.AimResult("cancelled", world.capture(), cancel_reason="input_interrupted")
        raise pond.NavigationError("鼠标动作输入失败。")

    with lake._patrol_clock(world) as clock, patch.object(world, "sleep", side_effect=clock.sleep):
        result = run_world(world, idle_rod(), params={"max_grid_steps": 20, "approach_shore": False},
                           fish_detector_fn=lambda _: [lake._shadow(875, 405)], aim_side_effect=aim)
    assert attempts == 3 and not result.succeeded and not world._active_key_codes


def test_blocked_second_shore_step_does_not_press_again():
    world = straight()
    can_move = Mock(side_effect=[True, False])
    with (patch.object(pond, "_hold_keys_pulse") as press,
          patch.object(pond, "_measure_ground_shift_px", return_value=(-20, 0))):
        step = pond._approach_shore_airwall(
            world, world, lake._shadow(985, 405), world.capture(),
            detect_fish=lambda _: [lake._shadow(965, 405)],
            plan_line_fn=lambda _: pond.LineContour2DPlan(True, False, reach_px=360, dist_to_line_px=20),
            target_quality="all", skip_zones=[], water_mask=lake._right_bank(790).water_mask,
            segment_frame=lambda _: lake._right_bank(770), can_move=can_move,
        )
    assert can_move.call_count == 2 and step.target is None
    press.assert_called_once_with(world, ("right",), pond.SHORE_APPROACH_PULSE_S)


def test_late_bag_full_after_reel_check_prevents_next_aim():
    world = straight()
    aim = Mock(side_effect=lambda *a, **kw: lake.AimResult("hit_cast", world.capture()))

    def fish(_):
        if aim.called:
            world.toasts_queue.append("背包已满")
        return [lake._shadow(875, 405)]

    with lake._patrol_clock(world):
        result = run_world(world, idle_rod(), params={"max_catches": 2, "approach_shore": False},
                           fish_detector_fn=fish, aim_side_effect=aim,
                           reel_side_effect=lambda *a, **kw: shared.CastCaught(name="草鱼"))
    assert result.stop_reason == "背包已满"
    assert result.catches == aim.call_count == 1
