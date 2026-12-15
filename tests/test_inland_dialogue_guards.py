"""Offline checks for guarded pond catch pages, using the real catch OCR parser."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from maapetit.agent import fishing_vision as vision
from maapetit.agent.daily.runtime import OCRHit
from maapetit.agent.inland_recovery import PondFrameChanged
from maapetit.agent.task_control import TaskStopped

from ._fishing_fakes import FakeFishingVision, FakeRuntime, make_blank_frame


def texts(*labels):
    return [OCRHit(text, (440, 580, 240, 28)) for text in labels]


def finish(runtime, page, detect, **kwargs):
    return vision.finish_catch_dialogue(
        runtime, FakeFishingVision(), detect, dialogue_frame=page, recognize_name=True, guard_pages=True, **kwargs,
    )


def test_choice_appearing_during_full_screen_ocr_never_receives_skip():
    page, choice = make_blank_frame(), make_blank_frame()
    runtime = FakeRuntime(frames=[page])

    def ocr(roi, frame):
        if roi == vision.FULL_ROI:
            runtime.frames = [choice]
            return []
        return texts("钓到了草鱼。")

    runtime.ocr_fn = ocr
    info = finish(runtime, page, lambda f: SimpleNamespace(kind="choice" if f is choice else "waiting"))
    assert not runtime.pressed_keys
    assert info == vision.CatchOcrResult("草鱼", dialogue_blocked=True)


@pytest.mark.parametrize("labels,blocked", [
    (["可以前往河边观察它。"], False), (["可以出售给商人。"], False),
    (["可以 前 往 河边观察它。"], False), (["它常常前往河口觅食。"], False),
    (["You can sell it to a merchant."], False), (["常见于河流。"], False),
    (["可以前往河边观察它。", "前往"], True), (["出售"], True),
    (["是否可以出售给商人？"], True), (["是否前往河边？"], True),
    (["确定"], True), (["Confirm"], True),
    (["确认购买"], True), (["確認購買"], True), (["確 認", "購", "買"], True),
    (["购", "买"], True), (["Confirm", "purchase"], True), (["Pur", "chase"], True),
])
def test_unnamed_follow_up_distinguishes_prose_from_decisions(labels, blocked):
    first, second, idle = make_blank_frame(), make_blank_frame(), make_blank_frame()
    runtime = FakeRuntime(ocr_fn=lambda roi, f: texts("钓到了草鱼。") if f is first else texts(*labels))
    runtime.capture = lambda: (first, second, idle)[len(runtime.pressed_keys)]
    info = finish(runtime, first, lambda f: None if f is idle else SimpleNamespace(kind="waiting"))
    assert info == vision.CatchOcrResult("草鱼", dialogue_blocked=blocked)
    assert runtime.pressed_keys == ["skip"] * (1 if blocked else 2)


def test_prose_rule_does_not_whitelist_an_action_outside_the_bubble():
    assert vision._catch_page_unsafe([OCRHit("可以出售给商人", (920, 430, 175, 38))])


def test_vanished_typing_page_keeps_original_radiant_frame_when_the_capture_buffer_is_reused():
    page = make_blank_frame()
    page.fill(42)
    runtime = FakeRuntime(frames=[page], on_capture=lambda _, f: f.fill(0),
                          ocr_fn=lambda _, f: texts("钓到了草鱼的焕彩个体！") if f[0, 0, 0] else [])
    with patch.object(vision, "save_image") as save:
        info = finish(runtime, page, lambda f: SimpleNamespace(kind="typing") if f[0, 0, 0] else None,
                      screenshot_dir=Path("screenshots"))
    assert info == vision.CatchOcrResult("草鱼", True)
    assert not runtime.pressed_keys
    save.assert_called_once()
    assert save.call_args.args[1][0, 0, 0] == 42 and save.call_args.kwargs["full_frame"]


@pytest.mark.parametrize("stage", ["typing", "skip", "next"])
def test_focus_change_keeps_one_confirmed_catch_without_more_input_or_toast_ocr(stage):
    first, second = make_blank_frame(), make_blank_frame()
    runtime = FakeRuntime()
    runtime.capture = lambda: second if runtime.pressed_keys else first

    def ocr(roi, frame):
        assert frame is first or frame is second, "no toast fallback after losing focus"
        return texts("钓到了草鱼。") if frame is first else texts("焕彩个体！")

    def press(key, **kwargs):
        if stage == "next" and not runtime.pressed_keys:
            runtime.pressed_keys.append(key)
            return True
        raise PondFrameChanged()

    runtime.ocr_fn = ocr
    runtime.press_key = press
    if stage == "typing":
        runtime.on_sleep = lambda _: press("skip")
    kind = "typing" if stage == "typing" else "waiting"
    info = finish(runtime, first, lambda _: SimpleNamespace(kind=kind),
                  toast_frames=[make_blank_frame()], detect_radiant=True)
    assert info == vision.CatchOcrResult("草鱼", stage == "next")
    assert runtime.pressed_keys == (["skip"] if stage == "next" else [])


@pytest.mark.parametrize("guard,exception", [(False, PondFrameChanged), (True, TaskStopped)])
def test_non_pond_or_task_stop_still_propagates(guard, exception):
    page = make_blank_frame()
    runtime = FakeRuntime(frames=[page], ocr_fn=lambda *_: texts("钓到了草鱼。"))
    with patch.object(runtime, "press_key", side_effect=exception), pytest.raises(exception):
        vision.finish_catch_dialogue(runtime, FakeFishingVision(), lambda _: SimpleNamespace(kind="waiting"),
                                     dialogue_frame=page, recognize_name=True, guard_pages=guard)


@pytest.mark.parametrize("text,blocked", [("確認購買", True), ("可以出售给商人。", False)])
def test_text_change_during_full_screen_ocr_rechecks_decision_but_allows_prose(text, blocked):
    first, changed = make_blank_frame(), make_blank_frame()
    changed[570:580, 500:520] = 200
    runtime = FakeRuntime(frames=[first])

    def ocr(roi, frame):
        if roi == vision.FULL_ROI:
            runtime.frames = [changed]
        return texts(text if frame is changed else "钓到了草鱼。")

    runtime.ocr_fn = ocr
    info = finish(runtime, first, lambda _: None if runtime.pressed_keys else SimpleNamespace(kind="waiting"))
    assert info == vision.CatchOcrResult("草鱼", dialogue_blocked=blocked)
    assert runtime.pressed_keys == ([] if blocked else ["skip"])


def test_unguarded_dialogue_keeps_original_ocr_and_skip_count():
    page, idle = make_blank_frame(), make_blank_frame()

    def ocr(roi, frame):
        assert roi != vision.FULL_ROI and frame is page
        return texts("钓到了草鱼。")

    runtime = FakeRuntime(frames=[idle], ocr_fn=ocr)
    info = vision.finish_catch_dialogue(
        runtime, FakeFishingVision(), lambda f: SimpleNamespace(kind="waiting") if f is page else None,
        dialogue_frame=page, recognize_name=True,
    )
    assert info == vision.CatchOcrResult("草鱼") and runtime.pressed_keys == ["skip"]


def test_focus_change_before_identification_does_not_create_a_receipt():
    runtime = FakeRuntime()
    with patch.object(runtime, "sleep", side_effect=PondFrameChanged), pytest.raises(PondFrameChanged):
        finish(runtime, make_blank_frame(), lambda _: SimpleNamespace(kind="typing"))
    assert not runtime.pressed_keys
